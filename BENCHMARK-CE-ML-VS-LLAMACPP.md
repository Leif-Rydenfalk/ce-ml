# ce-ml (Pure Rust) vs llama.cpp Benchmark on Debian GTX 1060 6GB + CPU

Date: 2026-12-16
Host: `debian` (Intel Core i5-7600K @ 3.80 GHz, 4 cores, AVX2+FMA; 15 GiB RAM with ~2.5-3.1 GiB available during tests; NVIDIA GeForce GTX 1060 6GB, Vulkan 1.4.312 / CUDA 6.1, driver 580.167.08)
Note: A production `llama-server` (`Qwen3.5-4B-Q4_K_M.gguf`, `-ngl 99`, port 8081) remained live on the GTX 1060 throughout testing, so new GPU benchmarks used hybrid offload (`ngl=8` / `ngl=12`) to share the 6 GB VRAM without interrupting the running service.

## 1. Head-to-Head on Real `Qwen3-4B-Q4_K_M.gguf` (2.32 GiB, 36 Layers, 4.02B Params)

Both engines read the exact same file (`/home/asdfghj/models/image/Qwen3-4B-Q4_K_M.gguf`, 2375.2 MB on disk: 216 `Q4_K` tensors, 37 `Q6_K` tensors, 145 `F32` norms).

| Engine | Backend / Offload | Prompt Eval (tok/s) | Decode (tok/s) | TTFT (ms) | Load (ms) | Peak RSS (MB) | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `ce-ml` (`ce-dist bench-gguf`) | CPU AVX2+FMA+Rayon, `ngl=0/36` | 0.26 | **0.69** | 30,381.1 | 255.7 | **2,381.6** | Zero-copy `libc::mmap`, +6.4 MB overhead over file size; cold page faults on prefill |
| `llama.cpp` (`llama-bench`) | CPU (`-t 4`), `ngl=0/36` | **0.55** | 0.06 | 14,545.5* | n/a | ~2,129 | Throttled by Linux page-cache/swap thrash (`Dl+` state, 12.6 GB VSZ under 3.1 GiB free RAM) |
| `ce-ml` (`ce-dist bench-gguf`) | GTX 1060 Vulkan `wgpu` + CPU, `ngl=8/36` | 0.44 | **0.46** | 18,107.5 | 3,051.5 | **2,295.6** | Fused warp-32 `Q4_K`/`Q6_K` WGSL; bottlenecked by per-projection PCIe readbacks |
| `llama.cpp` (`llama-bench`) | GTX 1060 CUDA + CPU (`-t 4`), `ngl=8/36` | **0.54** | 0.14 | 14,814.8* | n/a | n/a | Same 28 CPU layers still hit host page-cache pressure during `tg12` |
| `llama.cpp` (`llama-server`, live ref) | GTX 1060 CUDA, `ngl=99/99` (`Qwen3.5-4B-Q4_K_M.gguf`) | **55.97** | **26.72** | **178.7** | n/a | 277 (host) | 100% GPU-resident (~3.8 GB VRAM), FlashAttention, Q8_0 KV cache |

\* `llama-bench` reports `pp8` tok/s rather than wall TTFT; derived as `8 / pp8_tps * 1000`.

### Honest Gap Analysis

1. **Where `ce-ml` wins today**:
   - True zero-copy `libc::mmap` (`GgufFile::open_mmap`) loads a 2.38 GB GGUF in `255.7 ms` with only `6.4 MB` of extra RSS overhead (`2381.6 MB` Peak RSS), avoiding the virtual-memory/buffer thrashing that dropped `llama-bench` CPU `tg12` to `0.06 tok/s` on this memory-constrained host.
   - Single pure-Rust codebase with zero C/C++/CUDA toolchain dependencies, running verified `< 1e-3` parity across CPU AVX2+FMA and GTX 1060 Vulkan `wgpu` on real `Q4_K`, `Q6_K`, and `Q8_0` tensors.
2. **Where `llama.cpp` wins today (and why)**:
   - Full-GPU CUDA `llama-server` (`26.72 tok/s`) is **39x faster** than `ce-ml` CPU (`0.69 tok/s`) and **58x faster** than `ce-ml` hybrid `ngl=8` (`0.46 tok/s`).
   - Two specific engineering reasons explain the gap in `ce-ml`'s hybrid GPU path (`crates/ce-nn/src/qwen4_moe.rs`):
     1. `run_linear` currently uploads `x` and reads back `y` over PCIe on every single linear projection (`Q`, `K`, `V`, `O`, `FFN`) instead of keeping activations and KV cache GPU-resident across layers in one `wgpu::CommandEncoder` batch.
     2. Prompt prefill currently loops token-by-token (`GEMV`) instead of dispatching batched `GEMM` over `prompt_len` tokens at once.
   - Removing per-projection GPU readbacks and batching prompt prefill are the two highest-impact next steps to close the gap to `llama.cpp` on GPU.

## 2. Qwen 4 35B-A3B Sparse MoE (Active-3B) + Authenticated Distributed INT8 Pipeline

Configuration: 40 layers, `d_model = 2048`, 16 query heads / 2 KV heads (GQA + QK-RMSNorm), 256 routed experts (top-8 active = 320 routed expert SwiGLU passes/token) + 1 shared expert (`d_moe = 512`, `d_shared = 512`), 33.36B total parameters / 1.84B active backbone parameters per token (excluding LM head).
Disclosure: Because the 20 GB Qwen 4 35B-A3B GGUF checkpoint is not present on debian's 4 GB free root disk, these runs execute real quantized `Q4_K` / `Q8_0` weights with an 8-expert physical bank per layer while running the full 256-way router and all 8 top-K routed + 1 shared expert GEMVs per layer (exact active FLOPs and active memory traffic per token, lower RAM footprint than all 256 cold experts).

| Mode (`ce-dist bench-qwen4-a3b`) | Quant | Offload | Local TTFT (ms) | Local Decode (tok/s) | 2-Shard Ed25519 INT8 Pipeline (tok/s) | INT8 Wire / Tok | Peak RSS (MB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| CPU AVX2+FMA+Rayon | `Q4_K` | `ngl=0/40` | 943.9 | 1.89 | 1.15 | 2,064 B (4.0x vs FP32) | 908.6 |
| CPU AVX2+FMA+Rayon | `Q8_0` | `ngl=0/40` | **584.7** | 1.89 | 1.83 | 2,064 B (4.0x vs FP32) | 1,648.4 |
| GTX 1060 Vulkan `wgpu` + CPU | `Q4_K` | `ngl=12/40` | 765.8 | **2.19** | **1.87** | 2,064 B (4.0x vs FP32) | 1,057.8 |

## 3. Emergent `ce-scale` Cluster Sharding Verification

Command: `ce-dist qwen4-plan` (zero hardcoded endpoints; reads live approved peers from `ce-scale status`).
- Discovered **14 online approved peers** on `ce-scale` (+ local = 15 shards).
- Partitioned all 40 layers of Qwen 4 35B-A3B into 2-3 layers per shard (`92.1M - 138.2M` active params per shard, `2,064 B/tok` INT8 hidden-state hop).

## 4. Security & Regression Proof (Wave-3 RT-21 P0)

All 4 Wave-3 RT-21 P0 fixes in `crates/ce-dist` (`secure.rs`, `main.rs`, `arch_lab.rs`) are covered by live TCP adversarial regression tests (`cargo test -p ce-dist`, 5/5 passing):
1. Fail-closed Ed25519 `ce-cap` request authentication (`X-CE-Id`, `X-CE-Ts`, `X-CE-Nonce`, `X-CE-Sig`), replay cache, 60s skew limit, `OPTIONS -> 405`, and zero `Access-Control-Allow-Origin` headers.
2. Strict finite (`!NaN && !Inf`) validation on scales, dequantized INT8 deltas, activations, coordinator merges, and safetensors loads.
3. `MAX_BODY_BYTES` (`413 Payload Too Large`), header/line caps, checked integer/slice arithmetic (`t=0` underflow and `u32::MAX` overflow return `400`), `catch_unwind` per-request isolation (zero server crash).
4. Multi-peer stage1 failover over emergent `ce-scale` discovery (tested with dead peer + HTTP 503 peer -> automatic failover to healthy peer 3).

## 5. Reproduction Commands

```bash
CARGO_TARGET_DIR=/dev/shm/cargo-ceml CARGO_BUILD_BUILD_DIR=/dev/shm/cargo-ceml \
  CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0 ~/.cargo/bin/cargo build --release -p ce-dist

/dev/shm/cargo-ceml/release/ce-dist bench-gguf \
  --gguf /home/asdfghj/models/image/Qwen3-4B-Q4_K_M.gguf \
  --device cpu --ngl 0 --prompt 8 --gen 12 --with-head

/dev/shm/cargo-ceml/release/ce-dist bench-qwen4-a3b \
  --quant q4_k --device gpu --ngl 12 --tokens 8

/home/asdfghj/opt/llama-src/build-cuda/bin/llama-bench \
  -m /home/asdfghj/models/image/Qwen3-4B-Q4_K_M.gguf -ngl 0 -t 4 -p 8 -n 12 -r 2
```
