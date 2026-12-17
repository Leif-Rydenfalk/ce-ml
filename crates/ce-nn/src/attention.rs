//! Attention primitives: `RotaryEmbedding` (RoPE), `KvCache`, and `MultiHeadAttention`
//! supporting MHA, GQA, MQA, causal masking, cross-attention, and incremental KV-cache decoding.

use ce_tensor::{Device, Result, Tensor, TensorError};

use crate::layers::Linear;
use crate::module::Module;
use crate::var_map::{Init, VarBuilder};

/// Precomputed Rotary Positional Embedding (RoPE) cosine/sine tables `[max_seq_len, head_dim / 2]`.
#[derive(Clone, Debug)]
pub struct RotaryEmbedding {
    pub cos: Tensor,
    pub sin: Tensor,
    pub head_dim: usize,
    pub max_seq_len: usize,
    pub theta: f32,
}

impl RotaryEmbedding {
    pub fn new(head_dim: usize, max_seq_len: usize, theta: f32, device: &Device) -> Result<Self> {
        if head_dim % 2 != 0 {
            return Err(TensorError::InvalidArg(format!(
                "RoPE requires even head_dim, got {head_dim}"
            )));
        }
        let half = head_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0 / theta.powf((2 * i) as f32 / head_dim as f32))
            .collect();

        let mut cos_data = Vec::with_capacity(max_seq_len * half);
        let mut sin_data = Vec::with_capacity(max_seq_len * half);
        for pos in 0..max_seq_len {
            let p = pos as f32;
            for &freq in &inv_freq {
                let angle = p * freq;
                cos_data.push(angle.cos());
                sin_data.push(angle.sin());
            }
        }
        let cos = Tensor::from_vec(cos_data, [max_seq_len, half], device)?;
        let sin = Tensor::from_vec(sin_data, [max_seq_len, half], device)?;
        Ok(Self {
            cos,
            sin,
            head_dim,
            max_seq_len,
            theta,
        })
    }

    /// Apply rotary positional embedding to `x: [B, H, T, D]` starting at position `pos_offset`.
    pub fn apply(&self, x: &Tensor, pos_offset: usize) -> Result<Tensor> {
        x.rope(&self.cos, &self.sin, pos_offset)
    }

    /// Fused single-dispatch RoPE across `B <= 16` heterogeneous-position agents `[B, H, 1, D]`.
    pub fn apply_batch_positions(&self, x: &Tensor, pos_offsets: &[usize]) -> Result<Tensor> {
        x.rope_batch_positions(&self.cos, &self.sin, pos_offsets)
    }
}

/// Per-layer key/value cache storing tensors of shape `[B, n_kv_heads, cached_len, head_dim]`.
#[derive(Clone, Debug, Default)]
pub struct LayerKvCache {
    pub k: Option<Tensor>,
    pub v: Option<Tensor>,
}

impl LayerKvCache {
    pub fn seq_len(&self) -> usize {
        self.k.as_ref().map(|t| t.dims()[2]).unwrap_or(0)
    }

    pub fn append(&mut self, new_k: Tensor, new_v: Tensor) -> Result<(Tensor, Tensor)> {
        let (k, v) = match (self.k.take(), self.v.take()) {
            (Some(old_k), Some(old_v)) => (
                Tensor::cat(&[old_k, new_k], 2)?,
                Tensor::cat(&[old_v, new_v], 2)?,
            ),
            _ => (new_k, new_v),
        };
        self.k = Some(k.clone());
        self.v = Some(v.clone());
        Ok((k, v))
    }

    pub fn clear(&mut self) {
        self.k = None;
        self.v = None;
    }

    /// Keep only the most recent `max_len` tokens (sliding window support).
    pub fn keep_last(&mut self, max_len: usize) -> Result<()> {
        let cur = self.seq_len();
        if cur > max_len {
            let start = cur - max_len;
            if let Some(k) = &self.k {
                self.k = Some(k.slice(2, start, max_len)?);
            }
            if let Some(v) = &self.v {
                self.v = Some(v.slice(2, start, max_len)?);
            }
        }
        Ok(())
    }
}

/// Multi-layer KV cache for fast O(T) autoregressive decoding.
#[derive(Clone, Debug)]
pub struct KvCache {
    pub layers: Vec<LayerKvCache>,
}

impl KvCache {
    pub fn new(n_layers: usize) -> Self {
        Self {
            layers: vec![LayerKvCache::default(); n_layers],
        }
    }

    pub fn seq_len(&self) -> usize {
        self.layers.first().map(|l| l.seq_len()).unwrap_or(0)
    }

    pub fn clear(&mut self) {
        for layer in &mut self.layers {
            layer.clear();
        }
    }

    pub fn keep_last(&mut self, max_len: usize) -> Result<()> {
        for layer in &mut self.layers {
            layer.keep_last(max_len)?;
        }
        Ok(())
    }
}

/// Multi-Head / Grouped-Query / Multi-Query Attention layer.
///
/// Supports:
/// - Standard MHA (`n_kv_heads == n_heads`), GQA (`n_kv_heads < n_heads`), MQA (`n_kv_heads == 1`)
/// - Optional RoPE (`rope: Option<RotaryEmbedding>`)
/// - Causal or bidirectional masking
/// - Incremental KV-cache decoding (`forward_with_cache`)
/// - Cross-attention (`forward_qkv(q_in, kv_in, ...)`)
#[derive(Clone, Debug)]
pub struct MultiHeadAttention {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub causal: bool,
    pub rope: Option<RotaryEmbedding>,
}

impl MultiHeadAttention {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: usize,
        n_heads: usize,
        n_kv_heads: usize,
        causal: bool,
        use_bias: bool,
        rope: Option<RotaryEmbedding>,
        out_init_std: f32,
        vb: VarBuilder,
    ) -> Result<Self> {
        if d_model % n_heads != 0 {
            return Err(TensorError::InvalidArg(format!(
                "d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )));
        }
        if n_heads % n_kv_heads != 0 {
            return Err(TensorError::InvalidArg(format!(
                "n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})"
            )));
        }
        let head_dim = d_model / n_heads;
        let kv_dim = n_kv_heads * head_dim;

        let q_proj = Linear::new_with_opts(
            d_model,
            d_model,
            use_bias,
            Init::ScaledNormal(0.02),
            vb.pp("q_proj"),
        )?;
        let k_proj = Linear::new_with_opts(
            d_model,
            kv_dim,
            use_bias,
            Init::ScaledNormal(0.02),
            vb.pp("k_proj"),
        )?;
        let v_proj = Linear::new_with_opts(
            d_model,
            kv_dim,
            use_bias,
            Init::ScaledNormal(0.02),
            vb.pp("v_proj"),
        )?;
        let o_proj = Linear::new_with_opts(
            d_model,
            d_model,
            use_bias,
            Init::ScaledNormal(out_init_std),
            vb.pp("o_proj"),
        )?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            n_heads,
            n_kv_heads,
            head_dim,
            causal,
            rope,
        })
    }

    /// General attention forward supporting self-attention, cross-attention, and optional KV-cache.
    pub fn forward_qkv(
        &self,
        q_in: &Tensor,
        kv_in: &Tensor,
        cache: Option<&mut LayerKvCache>,
    ) -> Result<Tensor> {
        let q_dims = q_in.dims();
        let kv_dims = kv_in.dims();
        if q_dims.len() != 3 || kv_dims.len() != 3 {
            return Err(TensorError::InvalidShape(format!(
                "attention expects 3D [B, T, D], got q={:?} kv={:?}",
                q_dims, kv_dims
            )));
        }
        let (b, t_q, d_model) = (q_dims[0], q_dims[1], q_dims[2]);
        let t_kv = kv_dims[1];

        let pos_offset = cache.as_ref().map(|c| c.seq_len()).unwrap_or(0);

        // Project Q, K, V and reshape to [B, H, T, head_dim]
        let mut q = self
            .q_proj
            .forward(q_in.clone())?
            .reshape_exact([b, t_q, self.n_heads, self.head_dim])?
            .permute(&[0, 2, 1, 3])?;

        let mut k = self
            .k_proj
            .forward(kv_in.clone())?
            .reshape_exact([b, t_kv, self.n_kv_heads, self.head_dim])?
            .permute(&[0, 2, 1, 3])?;

        let mut v = self
            .v_proj
            .forward(kv_in.clone())?
            .reshape_exact([b, t_kv, self.n_kv_heads, self.head_dim])?
            .permute(&[0, 2, 1, 3])?;

        if let Some(rope) = &self.rope {
            q = rope.apply(&q, pos_offset)?;
            k = rope.apply(&k, pos_offset)?;
        }

        if let Some(layer_cache) = cache {
            let (full_k, full_v) = layer_cache.append(k, v)?;
            k = full_k;
            v = full_v;
        }

        // GQA head expansion
        let n_rep = self.n_heads / self.n_kv_heads;
        let k_exp = k.repeat_kv(n_rep)?;
        let v_exp = v.repeat_kv(n_rep)?;

        // Scaled dot-product attention: scores = (Q @ K^T) / sqrt(head_dim)
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let scores = q.matmul_t(&k_exp)?.scale(scale)?;

        let attn_weights = if self.causal {
            scores.causal_softmax(pos_offset)?
        } else {
            scores.softmax_last()?
        };

        // Weighted sum of values: [B, H, T_q, head_dim] -> [B, T_q, D]
        let ctx = attn_weights
            .matmul(&v_exp)?
            .permute(&[0, 2, 1, 3])?
            .reshape_exact([b, t_q, d_model])?;

        self.o_proj.forward(ctx)
    }

    pub fn forward_with_cache(
        &self,
        x: &Tensor,
        cache: Option<&mut LayerKvCache>,
    ) -> Result<Tensor> {
        self.forward_qkv(x, x, cache)
    }

    /// High-efficiency forward pass using any `SmartLayerKvCache` variant (Concat, PreallocFlash,
    /// SlidingSink, QuantizedInt8, or vLLM PagedAttention).
    ///
    /// - For prefill (`T_q > 1`): computes causal attention and populates the smart cache.
    /// - For decode (`T_q == 1`): appends in-place and executes the cache's fused single-pass
    ///   Flash-Decode WGSL GPU kernel with ZERO score tensor materialization!
    pub fn forward_with_smart_cache(
        &self,
        x: &Tensor,
        cache: &mut crate::kv_cache::SmartLayerKvCache,
    ) -> Result<Tensor> {
        let dims = x.dims();
        let (b, t_q, d_model) = (dims[0], dims[1], dims[2]);
        let pos_offset = cache.seq_len();
        let scale = 1.0 / (self.head_dim as f32).sqrt();

        let mut q = self
            .q_proj
            .forward(x.clone())?
            .reshape_exact([b, t_q, self.n_heads, self.head_dim])?
            .permute(&[0, 2, 1, 3])?;
        let mut k = self
            .k_proj
            .forward(x.clone())?
            .reshape_exact([b, t_q, self.n_kv_heads, self.head_dim])?
            .permute(&[0, 2, 1, 3])?;
        let v = self
            .v_proj
            .forward(x.clone())?
            .reshape_exact([b, t_q, self.n_kv_heads, self.head_dim])?
            .permute(&[0, 2, 1, 3])?;

        if let Some(rope) = &self.rope {
            q = rope.apply(&q, pos_offset)?;
            k = rope.apply(&k, pos_offset)?;
        }

        // Fast single-token Flash-Decode path!
        if t_q == 1 {
            cache.append(&k, &v)?;
            let ctx = cache
                .decode_attend(&q, self.n_heads, scale)?
                .permute(&[0, 2, 1, 3])?
                .reshape_exact([b, 1, d_model])?;
            return self.o_proj.forward(ctx);
        }

        // Batched suffix / chunked prefill path (T_q > 1 on a NON-EMPTY cache — e.g. forked
        // shared prefix or resumed multi-turn AgentKvPool session!). Q/K/V/O and FFN all run as
        // single batched GEMMs while causal KV append + Flash-Decode stays 100% exact.
        if pos_offset > 0 {
            let ctx = cache
                .append_and_attend_chunk(&q, &k, &v, self.n_heads, scale)?
                .permute(&[0, 2, 1, 3])?
                .reshape_exact([b, t_q, d_model])?;
            return self.o_proj.forward(ctx);
        }

        // Cold prefill path (T_q > 1, starting from empty cache)
        cache.append(&k, &v)?;
        let n_rep = self.n_heads / self.n_kv_heads;
        let k_exp = k.repeat_kv(n_rep)?;
        let v_exp = v.repeat_kv(n_rep)?;
        let scores = q.matmul_t(&k_exp)?.scale(scale)?;
        let probs = if self.causal {
            scores.causal_softmax(pos_offset)?
        } else {
            scores.softmax_last()?
        };
        let ctx = probs
            .matmul(&v_exp)?
            .permute(&[0, 2, 1, 3])?
            .reshape_exact([b, t_q, d_model])?;
        self.o_proj.forward(ctx)
    }

    /// Continuous batched single-token decode across `B` simultaneous agents (`x: [B, 1, D]`)
    /// with arbitrary heterogeneous sequence lengths (`caches[i].seq_len()`).
    ///
    /// Executes Q/K/V and O projections as single batched `M = B` GEMMs (`W4_GEMM_BATCH` TILE_M=8),
    /// amortizing 95% of weight GDDR5 bandwidth across all `B` agents while preserving bit-exact
    /// per-agent RoPE offsets and per-agent `SmartLayerKvCache` engines (PreallocFlash, KIVI-Q4,
    /// Duo+KIVI-Q4, TurboQuant, BasinKV).
    pub fn forward_decode_batch(
        &self,
        x: &Tensor,
        caches: &mut [&mut crate::kv_cache::SmartLayerKvCache],
    ) -> Result<Tensor> {
        let dims = x.dims();
        let (b, t_q, d_model) = (dims[0], dims[1], dims[2]);
        if t_q != 1 || caches.len() != b {
            return Err(ce_tensor::TensorError::InvalidShape(format!(
                "forward_decode_batch expects x=[B,1,D] matching caches.len()={}, got {:?}",
                caches.len(),
                dims
            )));
        }
        if b == 1 {
            return self.forward_with_smart_cache(x, caches[0]);
        }
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        // Because t_q == 1, [B, 1, H*D_h] is bit-for-bit contiguous with [B, H, 1, D_h] (zero permute!).
        let mut q_all = self
            .q_proj
            .forward(x.clone())?
            .reshape_exact([b, self.n_heads, 1, self.head_dim])?;
        let mut k_all = self
            .k_proj
            .forward(x.clone())?
            .reshape_exact([b, self.n_kv_heads, 1, self.head_dim])?;
        let v_all = self
            .v_proj
            .forward(x.clone())?
            .reshape_exact([b, self.n_kv_heads, 1, self.head_dim])?;

        let batched_rope = self.rope.is_some() && b <= 16;
        if batched_rope {
            let pos_offsets: Vec<usize> = caches.iter().map(|c| c.seq_len()).collect();
            let rope = self.rope.as_ref().unwrap();
            q_all = rope.apply_batch_positions(&q_all, &pos_offsets)?;
            k_all = rope.apply_batch_positions(&k_all, &pos_offsets)?;
        }

        let mut outs = Vec::with_capacity(b);
        for (i, cache) in caches.iter_mut().enumerate() {
            let pos_offset = cache.seq_len();
            let mut qi = q_all.slice(0, i, 1)?;
            let mut ki = k_all.slice(0, i, 1)?;
            let vi = v_all.slice(0, i, 1)?;
            if !batched_rope {
                if let Some(rope) = &self.rope {
                    qi = rope.apply(&qi, pos_offset)?;
                    ki = rope.apply(&ki, pos_offset)?;
                }
            }
            cache.append(&ki, &vi)?;
            let ctx_i = cache
                .decode_attend(&qi, self.n_heads, scale)?
                .reshape_exact([1, 1, d_model])?;
            outs.push(ctx_i);
        }
        let ctx = Tensor::cat(&outs, 0)?;
        self.o_proj.forward(ctx)
    }
}

impl Module<Tensor> for MultiHeadAttention {
    type Out = Tensor;
    fn forward(&self, x: Tensor) -> Result<Tensor> {
        self.forward_qkv(&x, &x, None)
    }
}
