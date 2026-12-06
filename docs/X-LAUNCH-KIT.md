# Public Launch Kit & Verified Specs (`ce-ml` + `ce-silicon`)

## Public GitHub Repositories
- **Pure-Rust ML Engine, Custom Transformers, Paged Saccade Retrieval & Modular Multi-Brain:** https://github.com/Leif-Rydenfalk/ce-ml
- **Zero-Dependency Rust Transistor-Level Silicon Designer, Compiler, SAT Prover & Emulator:** https://github.com/Leif-Rydenfalk/ce-silicon

---

## Verified Architecture Specs & Real Hardware Numbers (Honest Framing)

### 1. Custom Silicon Chips & Rust Transistor-Level Compiler/Emulator (`ce-silicon`)
- **Zero external crates** across the entire Rust workspace — every gate, 28T Mirror Full Adder, 6T SRAM bitcell, 74HC74 DFF, W4A8 Systolic MAC PE, neuromorphic LIF neuron, and RISC-V control core compiles recursively down to physical **NMOS & PMOS MOSFET transistors**.
- **`SiCore-AI32` (2-Tier 3D CMOS AI Chip)**: **82,580 real MOSFETs** (Tier 0: RV32I control core + 32-bit Kogge-Stone ALU + 4x4 W4A8 Systolic Tensor Unit [32 ops/cyc] + Skew/ReLU; Tier 1: TSMC SoIC-X 3D V-Cache SRAM), compiled in **42.9 ms**.
- **Independent Silicon Verification**:
  - Real **Yosys UltraScale+ synthesis**: `16 DSP48E2` (1:1 match for 4x4 systolic array), `8 RAMB36E2`, `742 LUTs`, `599 IBUF`.
  - **Verilator 5.054 (`-Wall`) + Icarus Verilog 13.0**: `0` warnings, `0` errors, exact bit-level match across two independent simulators.
  - **KLayout 0.28.5 official 1,607-line `sky130A_mr.drc`**: `0` FEOL/width/space/offgrid/min-area errors from our from-scratch Rust binary GDSII writer (next step: Magic + Netgen LVS).
  - **Formal SAT Equivalence Prover**: UNSAT mathematical proof across all 4,096 signed W4A8 MAC pairs (`4,448` clauses) & `28T-Mirror-RippleAdder == Dual-HalfAdder` (`4.94 ms`).
  - **64-Way SIMD Transistor Emulator**: **21.9–23.5 billion transistor-evaluations/sec** on a single CPU thread; bit-exact `max_logit_diff = 0` across 416 logits training a tiny `nano-silicon` (`d=16, L=2`) LLM on 82,580 simulated MOSFETs (`loss 3.5657 -> 2.3734` in `108.5s`).
  - **Bare-Metal RISC-V Runtime**: `#![no_std]` Rust with `.insn r 0x0B` custom-0 tensor opcodes compiled for `riscv32i-unknown-none-elf`.

### 2. From-Scratch Pure-Rust GPU ML Engine (`ce-ml`) — Zero PyTorch, Zero Candle, Zero Burn
- **Custom autograd + 25+ WGSL Vulkan/WebGPU compute shaders + 4x8 SIMD CPU GEMM + `773 KB` WebAssembly WebGPU build + `576 KB` zero-GPU `ce-llm` CLI**.
- **Gauntlet #1 — Official PyTorch 2.15 + HF `transformers` 5.26 Exact Logit Parity (`SmolLM2-135M-Instruct` loaded from raw BF16 `safetensors` in pure Rust)**:
  - `20/20` (`100.0%`) greedy top-1 match, worst `max_abs_diff = 0.000083` (`< 1e-4` FP32 bar), min logit cosine `0.99999988`.
- **Gauntlet #2 — Head-to-Head vs `llama.cpp` CUDA (`sm_61`) on GTX 1060 6GB (`SmolLM2-135M`)**:
  - `ce-ml` (Pure Rust WGSL, FP32 weights): `pp512 = 625.4 tok/s`, `tg128 = 69.9 tok/s` (FP32 KV) / `66.3 tok/s` (`QuantizedInt8`, `3.8x` smaller KV VRAM).
  - `llama-bench` (CUDA F16 `-fa 1`): `pp512 = 8,034.0 tok/s`, `tg128 = 198.1 tok/s` (`182.1 tok/s` Q8_0). Native CUDA is `2.8x` faster on decode because `ce-ml` currently runs FP32 weights on WebGPU and is bottlenecked by per-layer GPU dispatch overhead (~15 ms/tok).
  - Model size scaling (`SmolLM2-135M -> 360M`, `2.69x` params): `tg64 = 61.7 -> 52.9 tok/s` (`57.9 -> 50.0` INT8, only 14% slower because both have ~30–32 layers).
- **Gauntlet #3 — External EleutherAI `lm-evaluation-harness` (`lm_eval==0.4.13`, `n=100`, INT8 KV) via `/v1/completions`**:
  - `SmolLM2-135M-Instruct`: `piqa = 62.0%`, `arc_easy = 46.0%`, `lambada_openai = 35.0%` (`PPL = 36.78`).
  - `SmolLM2-360M-Instruct`: `piqa = 66.0%`, `arc_easy = 48.0%`, `lambada_openai = 37.0%` (`PPL = 23.24` — big real perplexity drop; note `n=100` has ~±5% accuracy noise).
- **Gauntlet #4 — Paged Saccade Retrieval Memory (`focus_memory.rs`, RAG over 64-tok pages, NOT native 128K KV attention)**:
  - Indexes 64-token pages (`17 ms` for a `119,699`-token doc, `120–240 KB` index RAM), retrieves top-3 matching pages per query, and runs exact `QuantizedInt8` attention only over that short active foveal window (`3.1–3.3 MB` VRAM, `~570–628 ms` query latency).
  - Single-needle NIAH (`2K / 7.5K / 29.3K` tok): `5/5` (`100%`) in `612–658 ms` (vs `0/5` for full `~2K` FP32 attention on `SmolLM2-135M`).
  - 60K Multi-Needle Saccade (`59,893` tok, `120.7 KB` index): `3/3` (`100%`) distinct facts retrieved in `572–605 ms` each.
- **Zero-Leakage TinyStories A/B + Clean 5.05M Scratch Pretraining (GTX 1060)**:
  - `DeepSeek MLA + Muon (NS-5)` beat parameter-matched `Llama + AdamW` by `-0.534` unseen val loss (`-0.249 BPB`); `Llama + Muon + H2O-INT8` hit `260.8 tok/s` (`1.55x`) at `15.6x` smaller KV.
  - Clean 5.05M scratch pretraining (`vocab=2048`, 6.7 min): `tr_loss = 2.472` vs `unseen_val_loss = 2.446` (`unseen_BPB = 0.988`, zero overfitting).
- **Plato's Key + Modular Cognitive Brain + ALICE DiLoCo**:
  - Reproduced Stanford Hazy Research's *Plato's Key* ("Similar Layers != Swappable Layers", `SmolLM2-360M -> 135M`, closed-form Orthogonal Procrustes + Scale, zero gradient descent): `Layers 16->15` (`Cos=0.997`) = `0%` flip; `Layers 26->25` & `28->27` = `87.5%` Self-Swap ceiling, `25.0%` Plato's Key flip vs `0.0%` Random Control. (Honest caveat: Platonic MoE is NOT yet proven to beat `SmolLM2-360M` alone on `lm_eval`.)
  - Causal Adaptive Focus Exit Gate (`MathLogicSeqBrain`): Normal English `1.67` loops -> Easy Math `2.00` loops -> Hard Algebra/Logic `4.00` loops (`95.5%` unseen formal logic in 400 steps).
  - Modular Offload on 80 strictly unseen math/algebra/typo word/logic prompts: Frozen `SmolLM2-135M` alone = `5.0%` -> + ACTIVE Carry-Chain Math/Logic Brain = `11.2%` (`2.24x` lift); 910K specialist solo = `35.0%` overall (`86.4%` logic).
  - Project ALICE 2-machine Tailscale DiLoCo + INT8 Pseudo-Gradients: `100.0x` less WAN traffic (`1.63 MB` vs `159.6 MB` DDP); 2-machine pipeline inference (`14.16M` params) = `78.36 ms/hop` (`12.7 tok/s` WAN ceiling, `Match=true`).

---

## Ready-to-Post X Thread Draft (Plain Human Prose, Zero Emojis, Zero Hype)

Tweet 1:
We open-sourced our entire pure-Rust AI stack from transistor-level silicon design up to a zero-CUDA WebGPU LLM engine.

- ce-silicon: zero-dependency Rust RTL/GDSII compiler and MOSFET emulator. Passed Verilator, Yosys UltraScale+ synthesis (16 DSP48E2), and KLayout's official 1,607-line sky130A_mr.drc with 0 errors.
- ce-ml: pure-Rust autograd + 25+ WGSL Vulkan/WebGPU shaders (no PyTorch, no CUDA, no llama.cpp). Runs SmolLM2-360M at 52.9 tok/s (50.0 with INT8 KV) on a 10-year-old GTX 1060 6GB.

Both repos are public now:
https://github.com/Leif-Rydenfalk/ce-ml
https://github.com/Leif-Rydenfalk/ce-silicon

Tweet 2:
We verified ce-ml against independent open-source tools on the same GTX 1060 instead of grading our own homework:

- PyTorch 2.15 + HF transformers parity (SmolLM2-135M, 20 prompts): 20/20 greedy top-1 match, worst max_abs_diff = 0.000083, min cosine = 0.99999988.
- External EleutherAI lm_eval (n=100, INT8 KV): SmolLM2-135M hits PIQA 62%, ARC-Easy 46%, LAMBADA PPL 36.78; SmolLM2-360M scales to PIQA 66%, ARC-Easy 48%, LAMBADA PPL 23.24.
- Honest llama.cpp CUDA comparison (SmolLM2-135M, tg128): ce-ml FP32 WGSL runs at 69.9 tok/s (66.3 INT8 KV) vs llama-bench CUDA F16 at 198.1 tok/s. We are 2.8x behind CUDA right now because our weights are FP32 and WebGPU has ~15ms/tok per-layer dispatch overhead.

Tweet 3:
On long documents, instead of pretending a 135M model can attend over 128K tokens natively, we built a paged "saccade" retrieval memory (focus_memory.rs) in pure Rust:

- Indexes a 120K-token document into 64-token pages in 17 ms (120-240 KB index RAM)
- Pulls the top 3 matching pages into a short active INT8 foveal window (3.1-3.3 MB VRAM)
- 3/3 multi-needle recall across a 60K-token document in ~580 ms per query on the GTX 1060

Plus an adaptive focus exit gate on our 910K looped math/logic specialist that dynamically scales compute from 1.67 loops on plain English to 2.00 on easy math and 4.00 on hard formal logic (95.5% unseen logic accuracy).

Tweet 4:
For hardware co-design in ce-silicon (zero external crates):

Every gate, 28T adder, 6T SRAM cell, 4x4 W4A8 systolic unit, and RV32I core compiles down to physical NMOS/PMOS MOSFETs (82,580 transistors for SiCore-AI32 in 42.9 ms).
We verified the emitted SystemVerilog in Verilator + Icarus + Yosys, verified our Rust binary GDSII writer against KLayout's real 1,607-line Sky130 DRC deck (0 errors; Magic/Netgen LVS is next), and trained a tiny nano-silicon model bit-exact (max_logit_diff = 0) on our 64-way SIMD transistor simulator.

Code and benchmarks:
https://github.com/Leif-Rydenfalk/ce-ml
https://github.com/Leif-Rydenfalk/ce-silicon
