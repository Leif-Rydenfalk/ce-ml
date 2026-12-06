# Multi-Platform Public Launch Kit (`ce-ml` + `ce-silicon`)

**Live Public Repositories (100% Open Source, Privacy-Audited & Secret-Scanned Clean):**
- **`ce-ml`** (Pure-Rust WebGPU/WGSL LLM Engine, INT8/H2O KV Caches, DeepSeek MLA + Muon, Paged Saccade Retrieval, Plato's Key & Modular Brain Experiments, ALICE DiLoCo): https://github.com/Leif-Rydenfalk/ce-ml
- **`ce-silicon`** (Zero-Dep Rust Transistor-Level Silicon Compiler, SAT Prover, GDSII Sky130 0-DRC, 23.5B-eval/s Emulator): https://github.com/Leif-Rydenfalk/ce-silicon

---

## Hard Verified Numbers (Zero Hype, Honest Baselines)

### Hardware & Silicon (`ce-silicon`)
- **Zero external crates** — compiles gates, 28T adders, 6T SRAM, 4x4 W4A8 systolic arrays, and RV32I cores down to physical **NMOS/PMOS MOSFETs**.
- **`SiCore-AI32` (2-Tier 3D CMOS AI Chip)**: **82,580 MOSFETs** (RV32I control core + 4x4 W4A8 systolic tensor unit + TSMC SoIC-X 3D V-Cache), compiled in **42.9 ms**.
- **Real Yosys UltraScale+ synth**: `16 DSP48E2`, `8 RAMB36E2`, `742 LUTs`, `599 IBUF`.
- **Verilator 5.054 (`-Wall`) + Icarus Verilog 13.0**: `0` warnings, `0` errors, bit-exact match.
- **KLayout 0.28.5 official 1,607-line `sky130A_mr.drc`**: **`0` errors** from our from-scratch Rust GDSII writer (next step: Magic + Netgen LVS).
- **64-Way SIMD Transistor Emulator**: **23.5B transistor-evals/sec** on 1 CPU thread; trained a tiny `nano-silicon` (`d=16, L=2`) LLM on 82,580 simulated MOSFETs with **bit-exact `max_logit_diff = 0`** (`loss 3.57 -> 2.37` in 108s).

### Pure-Rust WebGPU/WGSL LLM Engine & Real Scaling (`ce-ml`, NVIDIA GTX 1060 6GB)
- **Zero PyTorch, zero CUDA, zero llama.cpp, zero Candle/Burn** — custom autograd + 25+ WGSL Vulkan/WebGPU compute shaders + 4x8 SIMD CPU GEMM + `773 KB` WASM WebGPU bundle.
- **Gauntlet #1 — PyTorch 2.15 + HF `transformers` 5.26 Logit Parity (`SmolLM2-135M`)**:
  - `20/20` (`100.0%`) greedy match, worst `max_abs_diff = 0.000083` (`< 1e-4`), min cosine `0.99999988`.
- **Gauntlet #2 — Honest Head-to-Head vs `llama.cpp` CUDA `sm_61` (`SmolLM2-135M`, GTX 1060)**:
  - `ce-ml` (Pure Rust WGSL, FP32 weights): `pp512 = 625.4 tok/s`, `tg128 = 69.9 tok/s` (FP32 KV) / `66.3 tok/s` (`QuantizedInt8`, `3.8x` smaller KV).
  - `llama-bench` (CUDA F16 `-fa 1`): `pp512 = 8,034.0 tok/s`, `tg128 = 198.1 tok/s` (`182.1 tok/s` Q8_0). Native CUDA is `2.8x` faster on decode because `ce-ml` currently uses FP32 weights and is bottlenecked by per-layer WebGPU dispatch overhead (~15 ms/tok).
  - **Model Scaling (`135M -> 360M`, `2.69x` larger)**: `pp512 = 637.1 -> 253.6 tok/s`, `tg64 = 61.7 -> 52.9 tok/s` (`57.9 -> 50.0` INT8, only 14% slower because both have ~30–32 layers).
- **Gauntlet #3 — External EleutherAI `lm_eval` (`n=100`, INT8 KV) via our `/v1/completions`**:
  - `SmolLM2-135M`: `piqa 62.0%` | `arc_easy 46.0%` | `lambada_openai 35.0%` (`PPL 36.78`)
  - `SmolLM2-360M`: `piqa 66.0%` | `arc_easy 48.0%` | `lambada_openai 37.0%` (`PPL 23.24` — real perplexity drop; note `n=100` has ~±5% accuracy noise).
- **Gauntlet #4 — Paged Saccade Retrieval Memory (`focus_memory.rs`, RAG — NOT native 128K KV attention)**:
  - Indexes 64-token pages (`17 ms` for `119,699` tokens, `120–240 KB` index RAM), pulls top-3 matching pages into a short active INT8 foveal window (`3.1–3.3 MB` VRAM), and answers in `~570–628 ms`.
  - Single-needle NIAH (`2K / 7.5K / 29.3K` doc): `5/5` (`100%`) in `612–658 ms` (vs `0/5` for dense `~2K` FP32 attention on `SmolLM2-135M`).
  - 60K Multi-Needle Saccade (`59,893` tokens, `120.7 KB` index): `3/3` (`100%`) distinct facts retrieved in `572–605 ms` each.
- **TinyStories Zero-Leakage A/B & Clean 5.05M Scratch Pretraining**:
  - `DeepSeek MLA + Muon` beat `Llama + AdamW` by `-0.534` unseen val loss (`-0.249 BPB`).
  - Clean 5.05M scratch pretraining (6.7 min on GTX 1060): `tr_loss 2.472` vs `unseen_val 2.446` (`0.988` unseen BPB, fluent English stories).
- **Plato's Key + Modular Looped Cognitive Brain + Multi-Node ALICE**:
  - Reproduced Stanford Hazy Research's *Plato's Key* ("Similar Layers != Swappable Layers", `360M -> 135M`, closed-form Procrustes, zero gradient descent): `Layers 16->15` (`Cos 0.997`) = `0%` flip; `Layers 26->25` = `87.5%` Self-Swap ceiling, `25.0%` Plato Flip vs `0%` Random. (Honest caveat: Platonic MoE has NOT yet been shown to beat `SmolLM2-360M` alone on `lm_eval`.)
  - Causal Adaptive Focus Exit Gate (`MathLogicSeqBrain`, 910K params): `1.67` loops English -> `2.00` easy math -> `4.00` hard algebra/logic (`95.5%` unseen formal logic in 400 steps; `2.24x` unseen math/logic accuracy lift `5.0% -> 11.2%` when active alongside frozen `SmolLM2-135M`).
  - 2-machine Tailscale ALICE: DiLoCo + INT8 Pseudo-Gradients cuts WAN traffic `100.0x` (`1.63 MB` vs `159.6 MB` DDP); 2-machine pipeline inference (`14.16M` params) runs at `78.36 ms/hop` (`~12.7 tok/s` WAN latency ceiling, `Match=true`).

---

## Strict Framing Rules for ALL Platforms (CRITICAL)
1. NEVER call `focus_memory.rs` "128K native context" or "1,631x KV-cache compression". Call it what it is: a fast paged "saccade" retrieval memory (17 ms index, 3.3 MB active INT8 foveal VRAM) that searches 60K–120K-token docs in ~600 ms.
2. ALWAYS show the real `llama-bench` CUDA baseline (`198.1 tok/s` F16) next to `ce-ml` (`69.9 tok/s` FP32 WGSL) and state honestly that `ce-ml` is `2.8x` behind native CUDA today.
3. NEVER claim Platonic MoE beats `SmolLM2-360M` on `lm_eval` (no `lm_eval` row exists for Platonic MoE yet).
4. ZERO emojis and ZERO literal `**` bold markers in X/LinkedIn posts — write plain, direct engineering prose.

---

## Platform-Specific Ready Posts

### 1. Hacker News (`Show HN`)
- **Title:** `Show HN: From-scratch Rust CMOS silicon compiler + pure-Rust WebGPU LLM engine (PyTorch-parity verified)`
- **Body:**
  I open-sourced two pure-Rust workspaces built from scratch:

  - `ce-silicon` (https://github.com/Leif-Rydenfalk/ce-silicon): Zero-dependency Rust RTL/GDSII compiler, SAT equivalence prover, and 64-way SIMD MOSFET emulator (23.5B transistor-evals/s). Verified with external tools: Verilator 5.054 + Icarus Verilog (0 warnings), real Yosys UltraScale+ synthesis (16 DSP48E2 for our 4x4 W4A8 systolic unit, 8 RAMB36E2, 742 LUTs), and KLayout 0.28.5's official 1,607-line `sky130A_mr.drc` (0 errors; Magic/Netgen LVS is next). Also trained a tiny `nano-silicon` (d=16, L=2) model bit-exact (`max_logit_diff = 0`) on 82,580 simulated MOSFETs.

  - `ce-ml` (https://github.com/Leif-Rydenfalk/ce-ml): Pure-Rust autograd + 25+ WGSL Vulkan/WebGPU compute shaders (zero PyTorch, zero CUDA, zero llama.cpp) running real pretrained SmolLM2 weights on a 10-year-old GTX 1060 6GB:
    1. PyTorch 2.15 + HF transformers parity (`SmolLM2-135M`, 20 prompts): 20/20 greedy match, worst `max_abs_diff = 8.3e-5`.
    2. Speed vs `llama-bench` CUDA on the exact same GTX 1060 (`SmolLM2-135M`, `tg128`): `ce-ml` FP32 WGSL gets 69.9 tok/s (66.3 with INT8 KV) vs `llama-bench` CUDA F16 at 198.1 tok/s. We are 2.8x behind CUDA today because weights are FP32 and WebGPU dispatch overhead (~15 ms/tok across 30-32 layers) dominates; `SmolLM2-360M` (2.69x params) runs at 52.9 tok/s (50.0 INT8, only 14% slower).
    3. External EleutherAI `lm_eval` (n=100, INT8 KV) via `/v1/completions`: `135M -> 360M` matches normal reference quality (PIQA 62% -> 66%, ARC-Easy 46% -> 48%, LAMBADA PPL 36.78 -> 23.24).
    4. Paged "saccade" retrieval memory (`focus_memory.rs`): indexes 120K tokens in 17 ms and pulls top-3 64-token pages into a 3.3 MB INT8 foveal window (3/3 multi-needle recall on a 60K doc in ~580 ms).
    5. Modular cognitive experiments: causal adaptive exit gate scales 1.67 loops (English) -> 2.00 (easy math) -> 4.00 (hard formal logic, 95.5% unseen accuracy in 910K params), plus Plato's Key closed-form Procrustes layer-swap tests.

  Would love critique on reducing WebGPU per-layer dispatch overhead, finishing Magic/Netgen LVS for our Sky130 GDSII exporter, and scaling the modular brain offload experiments.

### 2. Reddit (`r/LocalLLaMA`, `r/rust`, `r/MachineLearning`)
- **`r/LocalLLaMA` Title:** `Built a zero-CUDA pure-Rust WebGPU LLM engine from scratch — runs SmolLM2-360M at 53 tok/s (50 INT8 KV) on a GTX 1060, verified against PyTorch (8.3e-5), llama-bench, and EleutherAI lm_eval`
- **`r/rust` Title:** `Open-sourced two pure-Rust projects: a zero-dep RTL/GDSII silicon compiler (KLayout sky130 0-DRC) and a from-scratch wgpu/WGSL LLM engine (PyTorch-parity verified)`
- **`r/MachineLearning` Title:** `[P] Pure-Rust WebGPU engine + reproducible experiments on Plato's Key layer swaps, causal adaptive exit gates (1.67 -> 4.00 loops), and zero-leakage DeepSeek MLA + Muon`
- **Body:** Use the exact honest tables above (explicitly calling `focus_memory.rs` paged saccade retrieval / RAG, showing `llama-bench` CUDA 198.1 tok/s beside `ce-ml` 69.9 tok/s, and noting `lm_eval` n=100 noise and no Platonic MoE `lm_eval` claim yet).
