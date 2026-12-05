# `ce-ml` — From-Scratch Composable Rust Training & Inference Libraries

Pure-Rust, from-scratch machine learning training and inference libraries for designing, composing, training, and serving custom Transformer architectures across **Native GPUs (Vulkan / Metal / DX12)**, **Browser WebGPU (WebAssembly)**, and **Low-Level SIMD CPUs (x86_64 SSE2 / ARM64 NEON FMA / WASM SIMD128)**.

Zero PyTorch, zero Candle, zero Burn, zero external ML runtimes — every tensor op, reverse-mode autograd node, WGSL compute shader, VRAM slab pool, SIMD GEMM microkernel, KV-cache engine, DeepSeek MLA layer, optimizer, and BPE tokenizer is built from scratch in Rust + WGSL.

---

## Workspace Crates

| Crate | Purpose |
|---|---|
| `ce-tensor` | N-D `Tensor`, reverse-mode autograd (`no_grad`), 25+ custom WGSL GPU compute shaders, power-of-two VRAM slab `BufferPool`, 4x8 register-blocked SIMD CPU GEMM (`NEON` / `SSE2` / `SIMD128`), and zero-dep async WebGPU readback. |
| `ce-nn` | Composable `Module` combinators (`.then()`, `.residual()`, `.with_pre_norm()`, `.parallel()`, `pipe!`), `VarMap` + binary `.ceml` checkpoints, Llama/GPT/MoE Transformers, **5 KV-cache engines**, and **DeepSeek-V2/V3 Multi-Head Latent Attention (MLA)** with weight absorption. |
| `ce-train` | GPU-resident fused `AdamW` & `SGD`, `CosineSchedule`, single-sync global `clip_grad_norm`, `LmDataset`, assistant-masked `ChatSftDataset`, and callback-driven `Trainer`. |
| `ce-infer` | Byte-level trainable `BpeTokenizer` & `CharTokenizer`, `NucleusSampler` (temperature, top-k, top-p, repetition penalty), KV-cached `Generator`, and multi-turn `ChatSession` (sync & async WebGPU). |
| `ce-wasm` | `wasm-bindgen` WebAssembly + WebGPU crate (`772 KB` `.wasm`) + standalone browser chat & live in-browser WebGPU fine-tuning UI. |
| `ce-chatbot` | End-to-end CLI & zero-dep HTTP server (`train`, `eval`, `chat`, `serve`, `bench`, `kv-bench`) demonstrating training and serving **BitBot** on GPU. |

---

## Composable Architecture DSL

Build arbitrary neural systems cleanly with static or dynamic combinators:

```rust
use ce_nn::{Activation, Linear, Module, ModuleExt, RmsNorm, VarMap, pipe};
use ce_tensor::Device;

let vm = VarMap::new(Device::best());
let vb = vm.builder();

let custom_swiglu_block = Linear::no_bias(128, 384, vb.pp("gate"))?
    .then(Activation::SiLU)
    .parallel(Linear::no_bias(128, 384, vb.pp("up"))?)
    .map_out(|(g, u)| g.mul(&u))
    .then(Linear::no_bias(384, 128, vb.pp("down"))?)
    .with_pre_norm(RmsNorm::new(128, 1e-5, vb.pp("norm"))?);

let model = pipe!(custom_swiglu_block, Linear::new(128, 32, vb.pp("head"))?);
```

---

## Multi-Variant KV Caches & DeepSeek-V2/V3 MLA

- **`Concat`**: Baseline dynamic `Tensor::cat`.
- **`PreallocFlash`**: Zero-allocation pre-allocated VRAM slab + in-place `KV_SCATTER_WRITE` + fused online-softmax Split-K `FLASH_DECODE_ATTN`.
- **`SlidingSink` (StreamingLLM)**: Constant O(1) VRAM ring buffer preserving initial attention-sink tokens + rolling window.
- **`QuantizedInt8`**: Per-token symmetric INT8 packed (4x `i8` per `u32`) with fused on-the-fly register dequantization (`FLASH_DECODE_ATTN_INT8`).
- **`Paged` (vLLM-style PagedAttention)**: Dynamic physical `BlockAllocator` + `page_table` + fused `FLASH_DECODE_ATTN_PAGED`.
- **`DeepSeekMlaLM` (FP32 & INT8 Absorbed)**: Joint low-rank KV compression (`c_kv = RmsNorm(x @ W_DKV)`), decoupled shared RoPE key (`k_rope`), and **weight-absorbed Flash-Decode** (`q_abs = q_nope @ W_UK`) that attends directly over the compressed latent cache without ever decompressing `K` or `V` (`max_err = 0.000000` vs full uncompressed forward).

---

## Benchmarks (NVIDIA GeForce GTX 1060 6GB, Vulkan)

### 1. Training Throughput (`batch=16, seq=128, d_model=256, layers=4`)

| Backend | Throughput | Latency / Step | Speedup |
|---|---:|---:|---:|
| CPU (x86_64 SSE2 4x8 SIMD GEMM) | 342 tok/s | 5994.9 ms | 1.0x |
| **NVIDIA GTX 1060 6GB (Vulkan WGSL)** | **8,424 tok/s** | **243.1 ms** | **24.6x** |

### 2. KV-Cache & DeepSeek MLA Decode (`d_model=256, layers=4, heads=8`, VRAM Pool `99.9%` hit rate)

| Architecture / KV Cache | VRAM @ 1024 ctx | Compression | Speed @ 1024 ctx | VRAM @ 2048 ctx | Compression @ 2048 | Speed @ 2048 ctx |
|---|---:|---:|---:|---:|---:|---:|
| 1. MHA (8:8) Concat `[baseline]` | 8,728.0 KB | 1.0x | 265.4 tok/s | 16,920.0 KB | 1.0x | 242.8 tok/s |
| 2. GQA (8:2) Concat | 2,182.0 KB | 4.0x | 162.9 tok/s | 4,230.0 KB | 4.0x | 277.3 tok/s |
| 3. GQA (8:2) Prealloc + FlashDecode | 2,182.0 KB | 4.0x | **411.6 tok/s** | 4,230.0 KB | 4.0x | 232.4 tok/s |
| 4. GQA (8:2) SlidingSink (4+124) | 256.0 KB | **34.1x** | **433.6 tok/s** | 256.0 KB | **66.1x** | **343.6 tok/s** |
| 5. GQA (8:2) INT8 Quant + FlashDecode | 613.7 KB | **14.2x** | **402.5 tok/s** | 1,189.7 KB | **14.2x** | 278.4 tok/s |
| 6. GQA (8:2) PagedAttn (blk=16) | 2,208.0 KB | 4.0x | 298.4 tok/s | 4,256.0 KB | 4.0x | 204.3 tok/s |
| 7. DeepSeek MLA (FP32 Absorbed) | 1,091.0 KB | **8.0x** | 278.6 tok/s | 2,115.0 KB | **8.0x** | 263.0 tok/s |
| 8. DeepSeek MLA (INT8 Absorbed) | 494.4 KB | **17.7x** | 283.9 tok/s | 958.4 KB | **17.7x** | **297.7 tok/s** |

### 3. End-to-End Chatbot Training (`BitBot`, 0.85M params on GTX 1060)

- Trained 400 steps in **32.12s** at **21,203 tok/s** (`loss 6.2695 -> 0.0006`, `ppl 528.22 -> 1.00`)
- KV-cached chat inference at **263.0 tok/s**

---

## Quick Start

```bash
# Run full CPU/GPU parity, autograd, KV-cache, and DeepSeek MLA tests
cargo test --workspace --release

# Train BitBot from scratch on GPU
cargo run --release -p ce-chatbot -- train --device gpu --steps 400

# Launch the browser LLM chat UI (Native GPU Server + Client-Side Browser WebGPU!)
cargo run --release -p ce-chatbot -- serve --device gpu --addr 127.0.0.1:8787

# Terminal interactive chat
cargo run --release -p ce-chatbot -- chat --device gpu

# Benchmark all 8 KV-cache & DeepSeek MLA architectures
cargo run --release -p ce-chatbot -- kv-bench --device gpu

# Compile WebAssembly + WebGPU + SIMD128 browser bundle
RUSTFLAGS="-C target-feature=+simd128" wasm-pack build --target web --release crates/ce-wasm
```
