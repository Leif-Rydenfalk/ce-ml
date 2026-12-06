//! `SiCore-AI32` — Co-Designed 2-Tier 3D Hybrid AI Accelerator (`RV32I + 4x4 W4A8 Systolic MXU + SoIC-X V-Cache`)!
//!
//! 100% static NMOS/PMOS CMOS transistors built from `silicon-core` + `silicon-std`:
//! - **Tier 0 (Compute Die — directly against cooler)**:
//!   - `t0_rv32_ctrl`: Minimal 32-bit `RV32I` control core using Kogge-Stone `scalable_alu::<32>`,
//!     `scalable_regfile4::<32>`, 16-bit PC, `CsrTelemetryUnit` cycle/instret CSRs, and `custom-0`
//!     (`0x0B`) Tensor opcode decoder (`TLOAD_W`, `TLOAD_A`, `TMAC`, `TSTORE`).
//!   - `t0_pe_{r}_{c}` (`4x4`): 16 real-transistor `SystolicPeW4A8` PEs (**32 W4A8 ops/cycle**).
//! - **Tier 1 (TSMC SoIC-X 3D V-Cache Bonded On-Chip SRAM)**:
//!   - `t1_sram_w`: On-chip 32-bit L1 Weight/MLA-KV V-Cache SRAM (`scalable_cache_l1::<32>`) + 4:16 weight decoder.
//!   - `t1_sram_a`: 4-row systolic wavefront skew buffer + 4-column deskew output aligner + 4x `ReluQuantUnit`.

use serde::{Deserialize, Serialize};
use silicon_core::prelude::*;
use silicon_std::prelude::*;
use std::time::Instant;

pub const AI32_ARRAY_DIM: usize = 4;
pub const AI32_NUM_PES: usize = AI32_ARRAY_DIM * AI32_ARRAY_DIM;
pub const AI32_SYSTOLIC_LATENCY: usize = 8;

#[inline]
fn buf_bus<const W: usize>(b: &mut CircuitBuilder, bus: Bus<W>) -> Bus<W> {
    bus.map(|bit| {
        let n = inv(b, bit);
        inv(b, n)
    })
}

/// Complete real-transistor 2-Tier 3D Hybrid `SiCore-AI32` chip.
#[allow(dead_code)]
pub struct SiCoreAi32 {
    pub circuit: Circuit,
    pub clk: Signal,
    pub rst_n: Signal,
    pub instr: Bus<32>,
    pub pc_out: Bus<16>,
    pub alu_result: Bus<32>,
    pub rf_regs: [Bus<32>; 4],
    pub mcycle: Bus<16>,
    pub minstret: Bus<16>,
    pub is_tensor_op: Signal,
    pub tensor_f3: Bus<3>,
    pub load_w: Signal,
    pub w_addr: Bus<4>,
    pub w_data: Bus<4>,
    pub do_relu: Signal,
    pub act_in: [Bus<8>; 4],
    pub col_acc: [Bus<16>; 4],
    pub col_q8: [Bus<8>; 4],
    pub pe_weight: [[Bus<4>; 4]; 4],
    pub sram_rdata: Bus<32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Ai32SignOffSummary {
    pub total_transistors: usize,
    pub compile_ms: f64,
    pub erc_passed: bool,
    pub sat_w4a8_proven: bool,
    pub sat_clauses: usize,
    pub sat_decisions: usize,
    pub pvt_all_pass: bool,
    pub ss_signoff_fmax_mhz: f64,
    pub tt_fmax_mhz: f64,
    pub ir_drop_mv: f64,
    pub peak_tj_c: f64,
    pub dynamic_power_mw: f64,
    pub total_power_mw: f64,
    pub die_footprint_mm2: f64,
    pub foundry_drc_passed: bool,
    pub yield_pct: f64,
    pub est_cost_usd: f64,
    pub peak_gops: f64,
    pub peak_gops_per_w: f64,
    pub peak_gops_per_mm2: f64,
}

impl SiCoreAi32 {
    pub fn build() -> Self {
        let mut b = CircuitBuilder::new("SiCore-AI32");

        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let instr = b.input_bus::<32>("instr");
        let load_w = b.input("load_w");
        let w_addr = b.input_bus::<4>("w_addr");
        let w_data = b.input_bus::<4>("w_data");
        let do_relu = b.input("do_relu");
        let act_in = [
            b.input_bus::<8>("act_in_0"),
            b.input_bus::<8>("act_in_1"),
            b.input_bus::<8>("act_in_2"),
            b.input_bus::<8>("act_in_3"),
        ];

        // ── TIER 0A: Minimal 32-bit RV32I Control Core (`t0_rv32_ctrl`) ─────────
        let (
            pc_out,
            alu_result,
            rf_regs,
            mcycle,
            minstret,
            is_tensor_op,
            tensor_f3,
            sram_we,
            sram_addr,
            sram_wdata,
            ctrl_load_w,
        ) = b.with_scope("t0_rv32_ctrl", |b| {
            let op = instr.slice::<0, 7>();
            let op0 = op.bit::<0>();
            let op1 = op.bit::<1>();
            let op2 = op.bit::<2>();
            let op3 = op.bit::<3>();
            let op4 = op.bit::<4>();
            let op5 = op.bit::<5>();
            let op6 = op.bit::<6>();
            let n2 = inv(b, op2);
            let n3 = inv(b, op3);
            let n4 = inv(b, op4);
            let n5 = inv(b, op5);
            let n6 = inv(b, op6);

            let op_01 = and2(b, op0, op1);

            // Match `custom-0` = 0b0001011 (0x0B)
            let is_custom0 = {
                let a1 = and2(b, n2, op3);
                let a2 = and2(b, n4, n5);
                let b0 = and2(b, op_01, a1);
                let b1 = and2(b, a2, n6);
                and2(b, b0, b1)
            };
            // Match `OP-IMM` = 0b0010011 (0x13)
            let is_op_imm = {
                let a1 = and2(b, n2, n3);
                let a2 = and2(b, op4, n5);
                let b0 = and2(b, op_01, a1);
                let b1 = and2(b, a2, n6);
                and2(b, b0, b1)
            };
            // Match `OP` (R-type ALU) = 0b0110011 (0x33)
            let is_op_reg = {
                let a1 = and2(b, n2, n3);
                let a2 = and2(b, op4, op5);
                let b0 = and2(b, op_01, a1);
                let b1 = and2(b, a2, n6);
                and2(b, b0, b1)
            };
            // Match `STORE` = 0b0100011 (0x23)
            let is_store = {
                let a1 = and2(b, n2, n3);
                let a2 = and2(b, n4, op5);
                let b0 = and2(b, op_01, a1);
                let b1 = and2(b, a2, n6);
                and2(b, b0, b1)
            };
            // Match `BRANCH` = 0b1100011 (0x63)
            let is_branch = {
                let a1 = and2(b, n2, n3);
                let a2 = and2(b, n4, op5);
                let b0 = and2(b, op_01, a1);
                let b1 = and2(b, a2, op6);
                and2(b, b0, b1)
            };

            let f3 = instr.slice::<12, 3>();
            let rd = instr.slice::<7, 2>();
            let rs1 = instr.slice::<15, 2>();
            let rs2 = instr.slice::<20, 2>();

            let imm_sign = instr.bit::<31>();
            let imm32 = Bus::<32>::from_fn(|i| {
                if i < 12 {
                    instr.0[20 + i]
                } else {
                    imm_sign
                }
            });

            let rf_we = or2(b, is_op_imm, is_op_reg);
            let wb_bus = b.bus::<32>("rv32_wb");
            let rf = scalable_regfile4::<32>(b, clk, rst_n, rf_we, rd, wb_bus, rs1, rs2);

            let alu_b = mux2_bus(b, is_op_imm, rf.rdata_b, imm32);
            let sub_bit = and2(b, is_op_reg, instr.bit::<30>());
            let alu_op0 = or2(b, f3.bit::<0>(), sub_bit);
            let alu_op = Bus::new([alu_op0, f3.bit::<1>(), f3.bit::<2>()]);
            let alu = scalable_alu::<32>(b, rf.rdata_a, alu_b, alu_op);

            for i in 0..32 {
                let n = inv(b, alu.result.0[i]);
                b.pmos(n, Signal::VDD, wb_bus.0[i]);
                b.nmos(n, Signal::GND, wb_bus.0[i]);
            }

            let pc_next_wire = b.bus::<16>("pc_next");
            let pc_q = Reg::<16>::wire(b, clk, rst_n, pc_next_wire).q;
            let pc_plus4 = RippleAdder::<16>::wire(b, pc_q, bus_const!(16, 4), Signal::GND).sum;
            let branch_take = and2(b, is_branch, alu.flag_z);
            let branch_tgt =
                RippleAdder::<16>::wire(b, pc_q, imm32.slice::<0, 16>(), Signal::GND).sum;
            let pc_d = mux2_bus(b, branch_take, pc_plus4, branch_tgt);
            for i in 0..16 {
                let n = inv(b, pc_d.0[i]);
                b.pmos(n, Signal::VDD, pc_next_wire.0[i]);
                b.nmos(n, Signal::GND, pc_next_wire.0[i]);
            }

            let csr = CsrTelemetryUnit::wire(
                b,
                clk,
                rst_n,
                Signal::VDD,
                Signal::GND,
                Bus::<4>::constant(0),
            );

            let nf3_0 = inv(b, f3.bit::<0>());
            let nf3_1 = inv(b, f3.bit::<1>());
            let nf3_2 = inv(b, f3.bit::<2>());
            let f3_01_lo = and2(b, nf3_0, nf3_1);
            let f3_is_0 = and2(b, f3_01_lo, nf3_2);
            let f3_is_4 = and2(b, f3_01_lo, f3.bit::<2>());
            let ctrl_load_w = and2(b, is_custom0, f3_is_0);
            let tensor_store = and2(b, is_custom0, f3_is_4);
            let sram_we = or2(b, is_store, tensor_store);

            (
                pc_q,
                alu.result,
                rf.regs,
                csr.mcycle,
                csr.minstret,
                is_custom0,
                f3,
                sram_we,
                rs1,
                rf.rdata_b,
                ctrl_load_w,
            )
        });

        // ── TIER 1A: On-Chip Weight / MLA-KV L1 V-Cache + 4:16 PE Weight Decoder (`t1_sram_w`) ──
        let (pe_we, sram_rdata) = b.with_scope("t1_sram_w", |b| {
            let sram_addr6: Bus<6> = sram_addr.concat::<4, 6>(Bus::<4>::constant(0));
            let ram = scalable_cache_l1::<32>(b, clk, rst_n, sram_we, sram_addr6, sram_wdata);

            let eff_load_w = or2(b, load_w, ctrl_load_w);
            let row_dec = Decoder2::wire(b, w_addr.slice::<2, 2>()).one_hot;
            let col_dec = Decoder2::wire(b, w_addr.slice::<0, 2>()).one_hot;
            let we: [[Signal; 4]; 4] = std::array::from_fn(|r| {
                let r_en = and2(b, eff_load_w, row_dec.0[r]);
                std::array::from_fn(|c| and2(b, r_en, col_dec.0[c]))
            });
            (we, ram.rdata)
        });

        // ── TIER 0C: Systolic Activation Wavefront Skew Buffer (`t0_skew`, kept on Compute Die!) ──
        let skewed_acts: [Bus<8>; 4] = b.with_scope("t0_skew", |b| {
            std::array::from_fn(|r| {
                let mut cur = act_in[r];
                for _stage in 0..=r {
                    let d = buf_bus(b, cur);
                    cur = Reg::<8>::wire(b, clk, rst_n, d).q;
                }
                cur
            })
        });

        // ── TIER 0B: 4x4 Weight-Stationary W4A8 Systolic Matrix Unit (`t0_pe_{r}_{c}`) ──
        let mut pe_act = [[Bus::<8>::constant(0); 4]; 4];
        let mut pe_psum = [[Bus::<16>::constant(0); 4]; 4];
        let mut pe_weight = [[Bus::<4>::constant(0); 4]; 4];

        for r in 0..AI32_ARRAY_DIM {
            for c in 0..AI32_ARRAY_DIM {
                let a_in = if c == 0 {
                    skewed_acts[r]
                } else {
                    pe_act[r][c - 1]
                };
                let p_in = if r == 0 {
                    Bus::<16>::constant(0)
                } else {
                    pe_psum[r - 1][c]
                };
                let pe = b.with_scope(&format!("t0_pe_{r}_{c}"), |b| {
                    SystolicPeW4A8::wire(b, clk, rst_n, pe_we[r][c], w_data, a_in, p_in)
                });
                pe_act[r][c] = pe.act_out;
                pe_psum[r][c] = pe.psum_out;
                pe_weight[r][c] = pe.weight_q;
            }
        }

        // ── TIER 0C Deskew + Hardware ReLU-Quantize Post-Processor (on Compute Die, zero 3D TSV choke!) ──
        let (col_acc, col_q8) = b.with_scope("t0_skew", |b| {
            let aligned: [Bus<16>; 4] = std::array::from_fn(|c| {
                let mut cur = pe_psum[3][c];
                for _stage in 0..(3 - c) {
                    let d = buf_bus(b, cur);
                    cur = Reg::<16>::wire(b, clk, rst_n, d).q;
                }
                cur
            });
            let quant: [Bus<8>; 4] =
                std::array::from_fn(|c| ReluQuantUnit::wire(b, aligned[c], do_relu).out8);
            (aligned, quant)
        });

        b.output_bus("pc_out", pc_out);
        b.output_bus("alu_result", alu_result);
        b.output_bus("mcycle", mcycle);
        b.output_bus("minstret", minstret);
        b.output("is_tensor_op", is_tensor_op);
        b.output_bus("sram_rdata", sram_rdata);
        for c in 0..4 {
            b.output_bus(&format!("col_acc_{c}"), col_acc[c]);
            b.output_bus(&format!("col_q8_{c}"), col_q8[c]);
        }

        Self {
            circuit: b.build(),
            clk,
            rst_n,
            instr,
            pc_out,
            alu_result,
            rf_regs,
            mcycle,
            minstret,
            is_tensor_op,
            tensor_f3,
            load_w,
            w_addr,
            w_data,
            do_relu,
            act_in,
            col_acc,
            col_q8,
            pe_weight,
            sram_rdata,
        }
    }

    /// Physical 2-Tier TSMC SoIC-X 3D V-Cache Floorplan:
    /// - Tier 0 (`6x4` grid): `RV32I Ctrl` + `4x4 W4A8 MXU` + local `Skew/Deskew+ReLU` pipeline (zero vertical streaming choke!)
    /// - Tier 1 (`6x4` grid): Bonded 3D V-Cache `Weight/MLA-KV SRAM` over 9 um SoIC-X Cu-Cu hybrid bonds!
    pub fn topology3d(&self, foundry: FoundrySpec, routing_scale: f64) -> Topology3D {
        let mut hints = Vec::with_capacity(19);
        hints.push(PlacementHint {
            scope_match: "t0_rv32_ctrl".into(),
            label: "T0 RV32I Ctrl".into(),
            role: BlockRole::Control,
            tier_z: 0,
            grid_x: 0,
            grid_y: 0,
            grid_w: 1,
            grid_h: 4,
        });
        for r in 0..AI32_ARRAY_DIM {
            for c in 0..AI32_ARRAY_DIM {
                hints.push(PlacementHint {
                    scope_match: format!("t0_pe_{r}_{c}"),
                    label: format!("T0 PE[{r},{c}]"),
                    role: BlockRole::SystolicPE,
                    tier_z: 0,
                    grid_x: 1 + c,
                    grid_y: r,
                    grid_w: 1,
                    grid_h: 1,
                });
            }
        }
        hints.push(PlacementHint {
            scope_match: "t0_skew".into(),
            label: "T0 Skew/ReLU".into(),
            role: BlockRole::Compute,
            tier_z: 0,
            grid_x: 5,
            grid_y: 0,
            grid_w: 1,
            grid_h: 4,
        });
        hints.push(PlacementHint {
            scope_match: "t1_sram_w".into(),
            label: "T1 3D V-Cache SRAM".into(),
            role: BlockRole::Memory,
            tier_z: 1,
            grid_x: 0,
            grid_y: 0,
            grid_w: 6,
            grid_h: 4,
        });

        Topology3D::build_from_grid(&self.circuit, foundry, 2, 6, 4, &hints, routing_scale)
    }

    pub fn reset_and_load_weights(&self, sim: &mut FastSiliconSim, weights: &[[i8; 4]; 4]) {
        sim.set_input(self.clk, false);
        sim.set_input(self.rst_n, false);
        sim.set_input(self.load_w, false);
        sim.set_input(self.do_relu, false);
        sim.set_bus(self.instr, 0x0000_0013);
        sim.set_bus(self.w_addr, 0);
        sim.set_bus(self.w_data, 0);
        for c in 0..4 {
            sim.set_bus(self.act_in[c], 0);
        }
        sim.settle();

        sim.set_input(self.rst_n, true);
        sim.settle();

        sim.set_input(self.load_w, true);
        for (r, row) in weights.iter().enumerate() {
            for (c, &w_val) in row.iter().enumerate() {
                let addr = ((r << 2) | c) as u64;
                sim.set_bus(self.w_addr, addr);
                sim.set_bus(self.w_data, (w_val as u8 & 0xF) as u64);
                sim.settle();
                sim.clock_tick(self.clk);
            }
        }
        sim.set_input(self.load_w, false);
        sim.set_bus(self.w_addr, 0);
        sim.set_bus(self.w_data, 0);
        sim.settle();
    }

    pub fn run_systolic_batch(
        &self,
        sim: &mut FastSiliconSim,
        weights: &[[i8; 4]; 4],
        acts: &[[i8; 4]],
        instrumented: bool,
    ) -> Vec<[i16; 4]> {
        self.reset_and_load_weights(sim, weights);
        let total_cycles = acts.len() + AI32_SYSTOLIC_LATENCY - 1;
        let mut out = Vec::with_capacity(acts.len());
        sim.set_bus(self.instr, 0x0062_A38B);
        for cyc in 0..total_cycles {
            let v = if cyc < acts.len() { acts[cyc] } else { [0; 4] };
            for r in 0..4 {
                sim.set_bus(self.act_in[r], (v[r] as u8) as u64);
            }
            if instrumented {
                sim.settle_instrumented();
                sim.clock_tick_instrumented(self.clk);
            } else {
                sim.settle();
                sim.clock_tick(self.clk);
            }
            if cyc + 1 >= AI32_SYSTOLIC_LATENCY {
                let mut acc = [0i16; 4];
                for c in 0..4 {
                    acc[c] = (sim.get_bus(self.col_acc[c]) as u16) as i16;
                }
                out.push(acc);
            }
        }
        out
    }

    /// 64-Way Bit-Parallel Real-Transistor Batch Execution (`Simd64SiliconSim`)!
    pub fn run_systolic_simd64(
        &self,
        sim: &mut Simd64SiliconSim,
        weights: &[[i8; 4]; 4],
        batch64: &[[i8; 4]; 64],
    ) -> [[i16; 4]; 64] {
        sim.set_input_all(self.clk, false);
        sim.set_input_all(self.rst_n, false);
        sim.set_input_all(self.load_w, false);
        sim.set_input_all(self.do_relu, false);
        sim.set_bus_all(self.instr, 0x0000_0013);
        sim.set_bus_all(self.w_addr, 0);
        sim.set_bus_all(self.w_data, 0);
        for r in 0..4 {
            sim.set_bus_all(self.act_in[r], 0);
        }
        sim.settle();
        sim.set_input_all(self.rst_n, true);
        sim.settle();

        sim.set_input_all(self.load_w, true);
        for (r, row) in weights.iter().enumerate() {
            for (c, &w_val) in row.iter().enumerate() {
                sim.set_bus_all(self.w_addr, ((r << 2) | c) as u64);
                sim.set_bus_all(self.w_data, (w_val as u8 & 0xF) as u64);
                sim.settle();
                sim.clock_tick(self.clk);
            }
        }
        sim.set_input_all(self.load_w, false);
        sim.set_bus_all(self.instr, 0x0062_A38B);

        for r in 0..4 {
            let mut lanes = [0u64; 64];
            for l in 0..64 {
                lanes[l] = (batch64[l][r] as u8) as u64;
            }
            sim.set_bus_lanes(self.act_in[r], &lanes);
        }
        sim.settle();
        sim.clock_tick(self.clk);

        for r in 0..4 {
            sim.set_bus_all(self.act_in[r], 0);
        }
        for _ in 1..AI32_SYSTOLIC_LATENCY {
            sim.settle();
            sim.clock_tick(self.clk);
        }

        let mut res = [[0i16; 4]; 64];
        for c in 0..4 {
            let col_lanes = sim.get_bus_lanes(self.col_acc[c]);
            for l in 0..64 {
                res[l][c] = (col_lanes[l] as u16) as i16;
            }
        }
        res
    }

    pub fn run_rv32_program(
        &self,
        sim: &mut FastSiliconSim,
        program: &[u32],
    ) -> (u16, [u32; 4], u16, u16) {
        sim.set_input(self.clk, false);
        sim.set_input(self.rst_n, false);
        sim.set_input(self.load_w, false);
        sim.set_input(self.do_relu, false);
        sim.set_bus(self.instr, 0x0000_0013);
        sim.settle();
        sim.set_input(self.rst_n, true);
        sim.settle();

        for &word in program {
            sim.set_bus(self.instr, word as u64);
            sim.settle();
            sim.clock_tick(self.clk);
        }
        let pc = sim.get_bus(self.pc_out) as u16;
        let regs = std::array::from_fn(|i| sim.get_bus(self.rf_regs[i]) as u32);
        let mcycle = sim.get_bus(self.mcycle) as u16;
        let minstret = sim.get_bus(self.minstret) as u16;
        (pc, regs, mcycle, minstret)
    }

    /// Formal SAT Equivalence Proof on `SignedMulW4A8` across ALL `2^12 = 4,096` signed `(w4, a8)` pairs!
    pub fn prove_w4a8_mac_sat() -> Result<FormalEquivReport, String> {
        let mut ba = CircuitBuilder::new("w4a8_prod");
        let wa = ba.input_bus::<4>("w4");
        let aa = ba.input_bus::<8>("a8");
        let pa = SignedMulW4A8::wire(&mut ba, wa, aa).prod12;
        ba.output_bus("prod", pa);
        let ca = ba.build();
        let comp_a = CompiledSilicon::compile(&ca)?;

        let mut bb = CircuitBuilder::new("w4a8_spec");
        let wb = bb.input_bus::<4>("w4");
        let ab = bb.input_bus::<8>("a8");
        let asign = ab.bit::<7>();
        let aext = Bus::<12>::from_fn(|i| if i < 8 { ab.0[i] } else { asign });
        let mut acc = Bus::<12>::from_fn(|i| and2(&mut bb, aext.0[i], wb.bit::<0>()));
        for shift in 1..3usize {
            let pp = Bus::<12>::from_fn(|i| {
                if i < shift {
                    Signal::GND
                } else {
                    and2(&mut bb, aext.0[i - shift], wb.0[shift])
                }
            });
            acc = prefix_adder::<12>(&mut bb, acc, pp, Signal::GND).sum;
        }
        let pp3 = Bus::<12>::from_fn(|i| {
            if i < 3 {
                Signal::GND
            } else {
                and2(&mut bb, aext.0[i - 3], wb.bit::<3>())
            }
        });
        let pb = scalable_add_sub::<12>(&mut bb, acc, pp3, wb.bit::<3>()).result;
        bb.output_bus("prod", pb);
        let cb = bb.build();
        let comp_b = CompiledSilicon::compile(&cb)?;

        let in_a: Vec<NetId> = wa.0.iter().chain(aa.0.iter()).map(|s| s.0).collect();
        let out_a: Vec<NetId> = pa.0.iter().map(|s| s.0).collect();
        let in_b: Vec<NetId> = wb.0.iter().chain(ab.0.iter()).map(|s| s.0).collect();
        let out_b: Vec<NetId> = pb.0.iter().map(|s| s.0).collect();

        Ok(prove_combinational_equivalence(
            "SignedMulW4A8 vs KoggeStone Spec (all 4,096 signed pairs)",
            &comp_a,
            &in_a,
            &out_a,
            &comp_b,
            &in_b,
            &out_b,
        ))
    }

    pub fn verify_full_signoff(&self) -> Result<Ai32SignOffSummary, String> {
        let report = analyze_silicon(&self.circuit);
        if !report.erc_passed() {
            return Err(format!(
                "SiCore-AI32 ERC failed: shorted={}, floating={}, undriven={}",
                report.shorted_transistors,
                report.floating_gates.len(),
                report.undriven_outputs.len()
            ));
        }

        let foundry = FoundrySpec::TSMC_N3E_SOIC3D;
        let topo = self.topology3d(foundry, 3.0);

        let t0 = Instant::now();
        let compiled = CompiledSilicon::compile_with_blocks(
            &self.circuit,
            &topo.net_to_block,
            topo.blocks.len(),
        )?;
        let compile_ms = t0.elapsed().as_secs_f64() * 1e3;

        let sat = Self::prove_w4a8_mac_sat()?;
        if !sat.proven_equivalent {
            return Err(format!(
                "SAT Formal Proof FAILED on SignedMulW4A8: counterexample={:?}",
                sat.counterexample
            ));
        }

        let mut sim = FastSiliconSim::from_compiled(compiled.clone());
        let weights: [[i8; 4]; 4] = [
            [3, -5, 7, -8],
            [-2, 4, -1, 6],
            [5, 2, -6, 3],
            [-7, 1, 4, -4],
        ];
        let acts: [[i8; 4]; 6] = [
            [12, -20, 35, -10],
            [-128, 127, -64, 63],
            [1, 2, 3, 4],
            [-50, 40, -30, 20],
            [99, -88, 77, -66],
            [0, -1, 1, -128],
        ];
        sim.clear_block_toggles();
        sim.total_toggles = 0;
        let hw_out = self.run_systolic_batch(&mut sim, &weights, &acts, true);
        let cycles_measured = (acts.len() + AI32_SYSTOLIC_LATENCY - 1) as u64;
        for (idx, (x, got)) in acts.iter().zip(hw_out.iter()).enumerate() {
            let mut exp = [0i16; 4];
            for c in 0..4 {
                let mut sum = 0i32;
                for r in 0..4 {
                    sum += (x[r] as i32) * (weights[r][c] as i32);
                }
                exp[c] = sum as i16;
            }
            if *got != exp {
                return Err(format!(
                    "SiCore-AI32 W4A8 scalar mismatch at vec {idx}: expected {exp:?}, got {got:?}"
                ));
            }
        }

        // Verify real RV32I + custom-0 machine code execution!
        let prog = [
            0x0110_0093u32, // ADDI x1, x0, 17
            0x0190_0113u32, // ADDI x2, x0, 25
            0x0020_81B3u32, // ADD  x3, x1, x2 -> 42!
            0x0062_A38Bu32, // TMAC.4x4 (custom-0 = 0x0B)
        ];
        let (pc, regs, mcycle, minstret) = self.run_rv32_program(&mut sim, &prog);
        if pc != 16 || regs[3] != 42 || mcycle != 4 || minstret != 4 {
            return Err(format!(
                "RV32I exec mismatch: pc={pc} regs={regs:?} mcycle={mcycle} minstret={minstret}"
            ));
        }

        // Verify 64-way batch-parallel Simd64!
        let mut sim64 = Simd64SiliconSim::from_compiled(compiled);
        let mut batch64 = [[0i8; 4]; 64];
        for l in 0..64 {
            batch64[l] = [
                (l as i32 * 13 - 60) as i8,
                (l as i32 * 7 - 120) as i8,
                (64 - l as i32 * 3) as i8,
                ((l as i32 * 17) & 0x7F) as i8 - 64,
            ];
        }
        let hw64 = self.run_systolic_simd64(&mut sim64, &weights, &batch64);
        for l in 0..64 {
            let mut exp = [0i16; 4];
            for c in 0..4 {
                let mut sum = 0i32;
                for r in 0..4 {
                    sum += (batch64[l][r] as i32) * (weights[r][c] as i32);
                }
                exp[c] = sum as i16;
            }
            if hw64[l] != exp {
                return Err(format!("Simd64 mismatch lane {l}"));
            }
        }

        let nom_fmax = report.estimated_fmax_mhz(foundry.process_node, topo.critical_wire_delay_ps());
        let mut therm = Thermal3DEngine::new(&topo, 10, 8);
        therm.cooling_loc = CoolingLocation3D::TopColdplate;
        therm.target_freq_mhz = nom_fmax * 0.70;
        therm.effective_freq_mhz = therm.target_freq_mhz;
        for _ in 0..40 {
            therm.step(&topo, &sim.block_toggles, cycles_measured, 0.05);
        }

        let pvt = SignOffReport::evaluate(&report, &topo, foundry, therm.total_power_mw.max(0.5));
        therm.target_freq_mhz = pvt.signoff_fmax_mhz;
        therm.effective_freq_mhz = pvt.signoff_fmax_mhz;
        for _ in 0..40 {
            therm.step(&topo, &sim.block_toggles, cycles_measured, 0.05);
        }

        let drc = FoundryDrcReport::evaluate(
            foundry,
            topo.num_tiers,
            topo.footprint_um2(),
            topo.vertical_3d_wire_count,
            false,
            therm.peak_temp_c,
        );

        let peak_gops = (AI32_NUM_PES as f64) * 2.0 * pvt.signoff_fmax_mhz / 1000.0;
        let power_w = (therm.total_power_mw * 1e-3).max(1e-6);
        let area_mm2 = (topo.footprint_um2() * 1e-6).max(1e-6);

        Ok(Ai32SignOffSummary {
            total_transistors: report.total_transistors,
            compile_ms,
            erc_passed: report.erc_passed(),
            sat_w4a8_proven: sat.proven_equivalent,
            sat_clauses: sat.cnf_clauses,
            sat_decisions: sat.decisions,
            pvt_all_pass: pvt.all_corners_pass,
            ss_signoff_fmax_mhz: pvt.signoff_fmax_mhz,
            tt_fmax_mhz: pvt.corners[1].fmax_mhz,
            ir_drop_mv: pvt.ir_drop.ir_drop_mv,
            peak_tj_c: therm.peak_temp_c,
            dynamic_power_mw: therm.dynamic_power_mw,
            total_power_mw: therm.total_power_mw,
            die_footprint_mm2: area_mm2,
            foundry_drc_passed: drc.passed,
            yield_pct: drc.yield_pct,
            est_cost_usd: drc.est_cost_per_good_die_usd,
            peak_gops,
            peak_gops_per_w: peak_gops / power_w,
            peak_gops_per_mm2: peak_gops / area_mm2,
        })
    }
}
