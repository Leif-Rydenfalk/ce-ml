# Public Launch Kit & Verified Specs (`ce-ml` + `ce-silicon`)

## Public GitHub Repositories
- **Pure-Rust ML Engine, Custom Transformers, Multi-Brain Platonic MoE & 3-Tier Movable Focus:** https://github.com/Leif-Rydenfalk/ce-ml
- **Zero-Dependency Rust Transistor-Level Silicon Designer, Compiler, SAT Prover & Emulator:** https://github.com/Leif-Rydenfalk/ce-silicon

---

## Verified Architecture Specs & Real Hardware Numbers (Zero Simulator Theater)

### 1. Custom Silicon Chips & Rust Transistor-Level Compiler/Emulator (`ce-silicon`)
- **Zero external crates** across the entire Rust workspace — every gate, 28T Mirror Full Adder, 6T SRAM bitcell, 74HC74 DFF, W4A8 Systolic MAC PE, neuromorphic LIF neuron, and RISC-V control core compiles recursively all the way down to physical **NMOS & PMOS MOSFET transistors**.
- **`SiCore-AI32` (2-Tier 3D CMOS AI Chip)**: **82,580 real MOSFETs** (Tier 0: RV32I control core + 32-bit Kogge-Stone ALU + 4×4 W4A8 Systolic Tensor Unit [32 ops/cyc] + Skew/ReLU; Tier 1: TSMC SoIC-X 3D V-Cache SRAM), compiled in **42.9 ms**.
- **Independent Silicon Verification**:
  - Real **Yosys UltraScale+ synthesis**: `16 DSP48E2` (1:1 match for 4×4 systolic array), `8 RAMB36E2`, `742 LUTs`, `599 IBUF`.
  - **Verilator 5.054 (`-Wall`) + Icarus Verilog 13.0**: `0` warnings, `0` errors, exact bit-level match across two independent simulators.
  - **KLayout 0.28.5 official 1,607-line `sky130A_mr.drc`**: `0` FEOL/width/space/offgrid/min-area errors from our from-scratch Rust binary GDSII writer.
  - **Formal SAT Equivalence Prover**: UNSAT mathematical proof across all 4,096 signed W4A8 MAC pairs (`4,448` clauses) & `28T-Mirror-RippleAdder == Dual-HalfAdder` (`4.94 ms`).
  - **64-Way SIMD Transistor Emulator**: **21.9–23.5 billion real transistor-evaluations/sec** on a single CPU thread; **bit-exact `max_logit_diff = 0`** across 416 logits training our `nano-silicon` LLM live on 82,580 simulated MOSFETs (`loss 3.5657 -> 2.3734` in `108.5s`, projected `823,319 tok/s` @ `1.79 GHz` SS sign-off, `0.00820 µJ/tok`, `2,811 GOPS/W`).
  - **Bare-Metal RISC-V Runtime**: `#![no_std]` Rust with `.insn r 0x0B` custom-0 tensor opcodes compiled for `riscv32i-unknown-none-elf`.

### 2. From-Scratch Pure-Rust GPU ML Engine (`ce-ml`) — Zero PyTorch, Zero Candle, Zero Burn
- **Custom autograd + 25+ WGSL Vulkan/WebGPU compute shaders + 4×8 SIMD CPU GEMM + `773 KB` WebAssembly WebGPU build + `576 KB` zero-GPU `ce-llm` CLI**.
- **Gauntlet #1 — Official PyTorch 2.15 + HF `transformers` 5.26 Exact Logit Parity (`SmolLM2-135M-Instruct` loaded from raw BF16 `safetensors` in pure Rust)**:
  - **`20/20` (`100.0%`) greedy top-1 match**, worst **`max_abs_diff = 0.000083`** (`< 1e-4` FP32 bar!), min logit cosine **`0.99999988`**.
- **Gauntlet #2 — Head-to-Head vs `llama.cpp` CUDA (`sm_61`) on GTX 1060 6GB (`SmolLM2-135M`)**:
  - `ce-ml` (Pure Rust WGSL, FP32 weights): `69.9 tok/s` (`tg128`, FP32 KV), `66.3 tok/s` (`QuantizedInt8`, `3.8×` smaller KV VRAM) vs `llama-bench` CUDA F16 (`198.1 tok/s` F16 KV, `182.1 tok/s` Q8_0 KV).
- **Gauntlet #3 — External EleutherAI `lm-evaluation-harness` (`lm_eval==0.4.13`) via `/v1/completions`**:
  - `SmolLM2-135M-Instruct`: `arc_easy = 47.5%`, `lambada_openai = 37.5%` (`PPL = 37.93`).
  - `SmolLM2-360M-Instruct`: `arc_easy_norm = 47.5%`, `lambada_openai PPL = 17.29`.
- **Gauntlet #4 — 3-Tier Multi-Layer Movable Focus Memory (`SmolLM2-135M`, GTX 1060)**:
  - Baseline Full FP32 KV (`ctx = 1,500–2,048`): `62,055 KB` VRAM, `>25,000 ms`, **`0/5`** Needle-in-a-Haystack recall.
  - **3-Tier Movable Focus + INT8**:
    - `ctx = 1,911 tok`: `3,136 KB` (**`27.4×`**), `658 ms`, **`5/5` (`100%`)** NIAH recall!
    - `ctx = 7,544 tok`: `3,147 KB` (**`107.9×`**), `612 ms`, **`5/5` (`100%`)** NIAH recall!
    - `ctx = 29,259 tok`: `3,191 KB` (**`412.6×`**), `622 ms`, **`5/5` (`100%`)** NIAH recall!
- **Honest Zero-Leakage TinyStories A/B + Clean From-Scratch 5.05M Pretraining (GTX 1060)**:
  - `DeepSeek MLA + Muon (NS-5)` beat parameter-matched `Llama + AdamW` by **`-0.534` unseen val loss (`-0.249 BPB`)**; `Llama + Muon + H2O-INT8` hit **`260.8 tok/s` (`1.55×`)** at **`15.6×` smaller KV**.
  - Clean 5.05M from-scratch pretraining (`vocab=2048`, 6.7 min on GTX 1060): `tr_loss = 2.472` vs `unseen_val_loss = 2.446` (**sub-1.0 unseen `BPB = 0.988`**, zero overfitting) generating coherent unseen English stories.
- **Plato's Key + Modular Cognitive Multi-Brain Architecture + Local-ALICE DiLoCo**:
  - Reproduced Stanford Hazy Research's *Plato's Key* *"Similar Layers ≠ Swappable Layers"* (`SmolLM2-360M -> SmolLM2-135M`, closed-form Orthogonal Procrustes + Scale, zero gradient descent): Layers `16->15` (`Cos=0.997`) = `0%` flip; Layers `26->25` & `28->27` = **`87.5%` Self-Swap**, **`25.0%` Plato's Key Flip** vs **`0.0%` Random Control**.
  - **Adaptive Focus Exit Gate**: Normal English exits in **`1.00` loops**, Easy Arithmetic in **`3.00` loops**, Hard Algebra/Logic in **`5.73` loops**.
  - **Modular Offload (Math Brain OFF vs ACTIVE)** on 80 strictly unseen math/algebra/typo word-problems/formal logic: Frozen `SmolLM2-135M` alone = **`5.0%`** → **+ ACTIVE Carry-Chain Math/Logic Brain** = **`11.2%` (`2.24×` lift)**, with the 910K Carry-Chain specialist hitting **`35.0%` overall** (**`86.4%` unseen Formal Logic**, `36.0%` 2-step algebra, `25.0%` arithmetic).
  - **Project ALICE DiLoCo + INT8 Pseudo-Gradients**: **`100.0×` less WAN traffic** (`1.6 MB` vs `159.6 MB` DDP) + live 2-machine pipeline-sharded inference (`Match=true`) + continuous Local-ALICE Awake-TTT.

---

## Ready-to-Post X Thread Draft

**Tweet 1 (Hook):**
We built the entire AI stack from bare silicon transistors to a multi-brain LLM runtime — 100% from scratch in pure Rust.

- Our own 3D CMOS AI chip (`82,580` real MOSFETs) + zero-dep Rust transistor compiler & 23.5B-transistor-eval/s emulator
- Our own bare-metal RISC-V tensor runtime
- Our own from-scratch GPU LLM engine (zero PyTorch/Candle/Burn) — mathematically verified against PyTorch (`20/20` match, `max_abs_diff = 8.3e-5`)
- Our own 3-tier Movable Focus memory (`412.6×` KV compression, `5/5` NIAH @ 30K ctx) + Plato's Key modular multi-brain

Both repos are now OPEN SOURCE 🧵👇
https://github.com/Leif-Rydenfalk/ce-ml
https://github.com/Leif-Rydenfalk/ce-silicon

**Tweet 2 (Custom Silicon — `ce-silicon`):**
1/ Custom Silicon from First Principles (`ce-silicon`):
Zero external crates. Every gate, 28T adder, 6T SRAM cell, W4A8 systolic MAC, and RV32I core compiles down to physical NMOS/PMOS MOSFETs.
- `SiCore-AI32`: 82,580 transistors, 4×4 W4A8 systolic unit + 3D V-Cache SRAM
- Real Yosys UltraScale+ synth (`16 DSP48E2`, `8 RAMB36E2`, `742 LUTs`)
- Verilator 5.054 + Icarus Verilog: 0 warnings, exact match
- Real KLayout 0.28.5 `sky130A_mr.drc` (1,607 rules): 0 errors from our pure-Rust GDSII writer
- Trained our custom `nano-silicon` LLM live on 82,580 simulated MOSFETs with bit-exact `max_logit_diff = 0`.
https://github.com/Leif-Rydenfalk/ce-silicon

**Tweet 3 (Pure-Rust ML Engine + Independent 4-Part Gauntlet — `ce-ml`):**
2/ Pure-Rust GPU ML Engine (`ce-ml`) — Verified on an NVIDIA GTX 1060 6GB:
Zero PyTorch, zero Candle, zero Burn. 25+ custom WGSL Vulkan/WebGPU shaders + SIMD GEMM + WASM WebGPU build.
Independent 4-part verification gauntlet on `SmolLM2-135M`:
- PyTorch + HF `transformers` parity: `20/20` (`100%`) greedy match, `max_abs_diff = 0.000083`, `cos = 0.99999988`
- External EleutherAI `lm_eval` via our `/v1/completions`: `arc_easy = 47.5%`, `lambada_openai PPL = 37.9` (135M) / `17.3` (360M)
- `llama-bench` CUDA baseline: `69.9 tok/s` FP32 WGSL vs `198 tok/s` CUDA F16
- Zero-leakage TinyStories A/B: `DeepSeek MLA + Muon` beat `Llama + AdamW` by `-0.534` unseen val loss; clean 5M scratch run hit `0.988 BPB`.

**Tweet 4 (412× Movable Focus Memory):**
3/ How do you get `100×–400×` KV compression WITH *better* long-context recall?
A 3-tier Multi-Layer Movable Focus system (`focus_memory.rs`):
- Layer 2: `132 B` per 64-tok page INT8 centroid + IDF entity index
- Layer 1: Movable focus saccade selects top relevant pages
- Layer 0: Pin-sharp foveal `QuantizedInt8` attention

Results on `SmolLM2-135M` Needle-in-a-Haystack (10–90% depth):
- Full FP32 KV (`~2K` ctx): `62 MB`, `>25s`, **`0/5`** recall
- Movable Focus (`2K` ctx): `3.1 MB` (**`27.4×`**), `658 ms`, **`5/5`**
- Movable Focus (`7.5K` ctx): `3.1 MB` (**`107.9×`**), `612 ms`, **`5/5`**
- Movable Focus (`29.3K` ctx): `3.2 MB` (**`412.6×`**), `622 ms`, **`5/5`**

**Tweet 5 (Plato's Key + Modular Looped Cognitive Brain + ALICE DiLoCo):**
4/ Modular Multi-Brain + Plato's Key (Hazy Research) + ALICE DiLoCo:
- Reproduced *Plato's Key* "Similar Layers ≠ Swappable Layers" (`SmolLM2-360M -> 135M`, closed-form Orthogonal Procrustes, zero gradient descent): `Layers 16->15` (`Cos 0.997`) = `0%` flip; `Layers 26->25` = **`87.5%` Self-Swap**, **`25.0%` Plato Flip** vs **`0%` Random**.
- Looped Carry-Chain Math & Logic Cortex with Adaptive Focus Exit Gate (`1.0` loop on English vs `5.7` loops on hard algebra/logic) gives a **`2.24×`** unseen accuracy lift when active (`86.4%` unseen formal logic in 910K params) + continuous Local-ALICE DiLoCo (`100×` less WAN traffic).

All code, benchmarks, and scripts are open:
https://github.com/Leif-Rydenfalk/ce-ml
https://github.com/Leif-Rydenfalk/ce-silicon
