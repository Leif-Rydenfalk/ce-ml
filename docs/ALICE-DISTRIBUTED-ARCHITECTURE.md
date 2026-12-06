# Project ALICE × `ce-ml` Distributed Multi-Device Architecture Critique & Blueprint

> **Design Question:** Does running & training a much larger multi-transformer reasoning LLM across **Phone + MacBook + `debian` (GTX 1060) + many GPUs over consumer internet (`ce-net` / Project ALICE)** make sense?

**Short Verdict: YES — 100% physically and mathematically viable, IF AND ONLY IF you match the synchronization algorithm and KV cache to WAN physics instead of using datacenter DDP.**

---

## 1. Where Standard Datacenter Training Breaks Over Internet (and How ALICE Solves It)

| Bottleneck | Naive Datacenter Approach | Why It Fails Over Internet (`ce-net`) | ALICE × `ce-ml` Solution |
|---|---|---|---|
| **Training Sync** | Standard All-Reduce DDP (sync every step) | 50–120 ms RTT + 100 Mbps upload stalls GPUs 98% of the time | **Decoupled DiLoCo + Muon (`ce-dist`)**: each node runs `H = 25–100` local Muon steps, compresses `Δθ = θ_global - θ_local` to **INT8** (**4× smaller × H steps = 100×–400× less WAN traffic!**), syncs asynchronously via Nesterov outer momentum |
| **Inference KV Memory** | FP32 MHA Concat KV cache | 100+ MB per request blows up consumer 6 GB GPUs & phone RAM | **YOCO + DeepSeek MLA + H2O Heavy-Hitter INT8**: **40×–120× smaller KV cache**, keeps permanent sinks + high-salience heavy-hitter numbers/theorems + recent window in O(1) VRAM |
| **Multi-Node Inference Latency** | Tensor Parallelism (All-Reduce every layer × 2) | 64+ WAN round-trips per token → < 1 tok/s | **Pipeline Sharding + INT8 Activations (`ce-dist stage0/stage1`)** + **Phone Speculative Draft Decoding**: only 1 WAN hop per stage (~12 KB INT8), and Phone WebGPU drafts 4–6 tokens locally while the big GPU cluster verifies all of them in 1 pass |
| **Heterogeneous Compute** | Monolithic single dense model | Fast GPUs wait for slow phones/laptops | **Cortical Multi-Transformer + Latent Routing (`ce-brain`)** + **Async DiLoCo**: fast GPUs run heavy specialist cortices / more local steps; laptops & phones run edge cortices, WASM WebGPU draft heads, or verifier nodes |

---

## 2. Exact Role of Each Device on `ce-net`

1. **`debian` GTX 1060 + Future GPU Fleet (`gpu-0..N`)**:
   - **Training**: Primary **ALICE-Train DiLoCo + Muon** workers (running `H=30–100` local steps per round on Lean 4 / math / code shards) + Coordinator hosting outer Nesterov merge & `ce-drive` CID checkpoints.
   - **Inference**: Host upper Transformer pipeline stages (`Layers L/2..L`) and specialist cortices (`VisualCortex`, `MathCortex`, `LeanCortex`, `PrefrontalBrain` ACT orchestrator) with **W4A32 + YOCO + MLA + H2O-INT8**.
2. **MacBook (Apple Silicon M1/M2/M3/M4)**:
   - **Training**: Secondary DiLoCo worker or `ce-llm` zero-GPU controller (keeping Mac cool & responsive while `debian` + GPU fleet do heavy lifting).
   - **Inference**: Optional Stage-0 pipeline peer (`Layers 0..L/2`) sending 4× INT8-compressed activations over `ce-net`, OR ultra-light `ce-llm` CLI (`575 KB`).
3. **Phone (iOS / Android Browser over Tailscale / `ce-net`)**:
   - **Inference**: Opens `http://<node>:8787` (zero-install mobile UI with `H2O+INT8` cache selector) OR runs `ce-wasm` WebGPU locally as a **Speculative Draft Model** (drafting tokens on-device at zero latency, verified by the big GPU cluster!).
   - **Training / Verification**: Acts as an **ALICE-Gate Verifier** (spot-checking Lean/math/coherence gates) or low-duty-cycle plugged-in WebGPU DiLoCo contributor when charging on Wi-Fi (never battery-draining during normal use).
4. **Custom `SiCore-AI32` Silicon (`ce-silicon`)**:
   - Edge/on-chip SRAM tier (`W4A8 + YOCO + MLA + 2-Tier SoIC-X V-Cache`, `0.0082 µJ/tok`, `2,811 GOPS/W`) — scales cleanly by tiling `1 -> 16 -> 144` identical cores on `MeshNoC` as our models grow.

---

## 3. Why Scaling Multi-Transformer + Fault-Tolerant Curriculum Works

- **Curriculum Fault Injection** (progressively introducing typos, wrong words, transposed letters, and false premises during training) forces the model to rely on **latent semantic & mathematical structure** rather than fragile surface token memorization.
- **Looped Continuous Thinking (ACT)** lets the *same* parameters scale test-time compute dynamically (`1..16+` loops) on hard math/Lean proofs without increasing VRAM or WAN weight-sync size!
