//! Low-level cache-blocked SIMD GEMM microkernels built from scratch.
//!
//! Uses hardware SIMD intrinsics (`aarch64` NEON FMA, `x86_64` SSE2, `wasm32` SIMD128)
//! with a 4x8 register-blocked microkernel and L1/L2 cache blocking (`MC=64, KC=128, NC=64`).

const MC: usize = 64;
const KC: usize = 128;
const NC: usize = 64;

/// Low-level cache-blocked SIMD matrix multiply: `C += A @ B` for row-major contiguous matrices.
/// `a` is `[m, k]`, `b` is `[k, n]`, `c` is `[m, n]` (zero-initialized by caller).
pub fn gemm_nn(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }

    // Cache-blocked outer loops (j -> p -> i) keep B panels in L1/L2 cache
    let mut j0 = 0;
    while j0 < n {
        let j_end = (j0 + NC).min(n);
        let mut p0 = 0;
        while p0 < k {
            let p_end = (p0 + KC).min(k);
            let mut i0 = 0;
            while i0 < m {
                let i_end = (i0 + MC).min(m);
                gemm_block(i0, i_end, j0, j_end, p0, p_end, k, n, a, b, c);
                i0 = i_end;
            }
            p0 = p_end;
        }
        j0 = j_end;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn gemm_block(
    i0: usize,
    i_end: usize,
    j0: usize,
    j_end: usize,
    p0: usize,
    p_end: usize,
    lda: usize,
    ldb: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
) {
    let mut i = i0;
    while i + 4 <= i_end {
        let mut j = j0;
        while j + 8 <= j_end {
            // SAFETY: Bounds verified by i + 4 <= m, j + 8 <= n, p0..p_end <= k.
            unsafe {
                microkernel_4x8(
                    p_end - p0,
                    a.as_ptr().add(i * lda + p0),
                    lda,
                    b.as_ptr().add(p0 * ldb + j),
                    ldb,
                    c.as_mut_ptr().add(i * ldb + j),
                    ldb,
                );
            }
            j += 8;
        }
        // Tail columns (< 8)
        if j < j_end {
            for ii in i..i + 4 {
                let c_row = &mut c[ii * ldb..ii * ldb + j_end];
                for p in p0..p_end {
                    let av = a[ii * lda + p];
                    let b_row = &b[p * ldb..p * ldb + j_end];
                    for jj in j..j_end {
                        c_row[jj] += av * b_row[jj];
                    }
                }
            }
        }
        i += 4;
    }

    // Tail rows (< 4)
    while i < i_end {
        let c_row = &mut c[i * ldb..i * ldb + j_end];
        for p in p0..p_end {
            let av = a[i * lda + p];
            let b_row = &b[p * ldb..p * ldb + j_end];
            for jj in j0..j_end {
                c_row[jj] += av * b_row[jj];
            }
        }
        i += 1;
    }
}

/// 4x8 register-blocked SIMD microkernel using ARM64 NEON FMA (`vfmaq_f32`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn microkernel_4x8(
    k_len: usize,
    a_ptr: *const f32,
    lda: usize,
    b_ptr: *const f32,
    ldb: usize,
    c_ptr: *mut f32,
    ldc: usize,
) {
    use std::arch::aarch64::*;
    unsafe {
        let mut c00 = vld1q_f32(c_ptr);
        let mut c01 = vld1q_f32(c_ptr.add(4));
        let mut c10 = vld1q_f32(c_ptr.add(ldc));
        let mut c11 = vld1q_f32(c_ptr.add(ldc + 4));
        let mut c20 = vld1q_f32(c_ptr.add(2 * ldc));
        let mut c21 = vld1q_f32(c_ptr.add(2 * ldc + 4));
        let mut c30 = vld1q_f32(c_ptr.add(3 * ldc));
        let mut c31 = vld1q_f32(c_ptr.add(3 * ldc + 4));

        let a0 = a_ptr;
        let a1 = a_ptr.add(lda);
        let a2 = a_ptr.add(2 * lda);
        let a3 = a_ptr.add(3 * lda);

        for p in 0..k_len {
            let bp = b_ptr.add(p * ldb);
            let b0 = vld1q_f32(bp);
            let b1 = vld1q_f32(bp.add(4));

            let va0 = vdupq_n_f32(*a0.add(p));
            c00 = vfmaq_f32(c00, va0, b0);
            c01 = vfmaq_f32(c01, va0, b1);

            let va1 = vdupq_n_f32(*a1.add(p));
            c10 = vfmaq_f32(c10, va1, b0);
            c11 = vfmaq_f32(c11, va1, b1);

            let va2 = vdupq_n_f32(*a2.add(p));
            c20 = vfmaq_f32(c20, va2, b0);
            c21 = vfmaq_f32(c21, va2, b1);

            let va3 = vdupq_n_f32(*a3.add(p));
            c30 = vfmaq_f32(c30, va3, b0);
            c31 = vfmaq_f32(c31, va3, b1);
        }

        vst1q_f32(c_ptr, c00);
        vst1q_f32(c_ptr.add(4), c01);
        vst1q_f32(c_ptr.add(ldc), c10);
        vst1q_f32(c_ptr.add(ldc + 4), c11);
        vst1q_f32(c_ptr.add(2 * ldc), c20);
        vst1q_f32(c_ptr.add(2 * ldc + 4), c21);
        vst1q_f32(c_ptr.add(3 * ldc), c30);
        vst1q_f32(c_ptr.add(3 * ldc + 4), c31);
    }
}

/// 4x8 register-blocked SIMD microkernel using x86_64 SSE2 (`__m128`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn microkernel_4x8(
    k_len: usize,
    a_ptr: *const f32,
    lda: usize,
    b_ptr: *const f32,
    ldb: usize,
    c_ptr: *mut f32,
    ldc: usize,
) {
    use std::arch::x86_64::*;
    unsafe {
        let mut c00 = _mm_loadu_ps(c_ptr);
        let mut c01 = _mm_loadu_ps(c_ptr.add(4));
        let mut c10 = _mm_loadu_ps(c_ptr.add(ldc));
        let mut c11 = _mm_loadu_ps(c_ptr.add(ldc + 4));
        let mut c20 = _mm_loadu_ps(c_ptr.add(2 * ldc));
        let mut c21 = _mm_loadu_ps(c_ptr.add(2 * ldc + 4));
        let mut c30 = _mm_loadu_ps(c_ptr.add(3 * ldc));
        let mut c31 = _mm_loadu_ps(c_ptr.add(3 * ldc + 4));

        let a0 = a_ptr;
        let a1 = a_ptr.add(lda);
        let a2 = a_ptr.add(2 * lda);
        let a3 = a_ptr.add(3 * lda);

        for p in 0..k_len {
            let bp = b_ptr.add(p * ldb);
            let b0 = _mm_loadu_ps(bp);
            let b1 = _mm_loadu_ps(bp.add(4));

            let va0 = _mm_set1_ps(*a0.add(p));
            c00 = _mm_add_ps(c00, _mm_mul_ps(va0, b0));
            c01 = _mm_add_ps(c01, _mm_mul_ps(va0, b1));

            let va1 = _mm_set1_ps(*a1.add(p));
            c10 = _mm_add_ps(c10, _mm_mul_ps(va1, b0));
            c11 = _mm_add_ps(c11, _mm_mul_ps(va1, b1));

            let va2 = _mm_set1_ps(*a2.add(p));
            c20 = _mm_add_ps(c20, _mm_mul_ps(va2, b0));
            c21 = _mm_add_ps(c21, _mm_mul_ps(va2, b1));

            let va3 = _mm_set1_ps(*a3.add(p));
            c30 = _mm_add_ps(c30, _mm_mul_ps(va3, b0));
            c31 = _mm_add_ps(c31, _mm_mul_ps(va3, b1));
        }

        _mm_storeu_ps(c_ptr, c00);
        _mm_storeu_ps(c_ptr.add(4), c01);
        _mm_storeu_ps(c_ptr.add(ldc), c10);
        _mm_storeu_ps(c_ptr.add(ldc + 4), c11);
        _mm_storeu_ps(c_ptr.add(2 * ldc), c20);
        _mm_storeu_ps(c_ptr.add(2 * ldc + 4), c21);
        _mm_storeu_ps(c_ptr.add(3 * ldc), c30);
        _mm_storeu_ps(c_ptr.add(3 * ldc + 4), c31);
    }
}

/// 4x8 register-blocked SIMD microkernel using WebAssembly SIMD128 (`v128`).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn microkernel_4x8(
    k_len: usize,
    a_ptr: *const f32,
    lda: usize,
    b_ptr: *const f32,
    ldb: usize,
    c_ptr: *mut f32,
    ldc: usize,
) {
    use std::arch::wasm32::*;
    unsafe {
        let mut c00 = v128_load(c_ptr as *const v128);
        let mut c01 = v128_load(c_ptr.add(4) as *const v128);
        let mut c10 = v128_load(c_ptr.add(ldc) as *const v128);
        let mut c11 = v128_load(c_ptr.add(ldc + 4) as *const v128);
        let mut c20 = v128_load(c_ptr.add(2 * ldc) as *const v128);
        let mut c21 = v128_load(c_ptr.add(2 * ldc + 4) as *const v128);
        let mut c30 = v128_load(c_ptr.add(3 * ldc) as *const v128);
        let mut c31 = v128_load(c_ptr.add(3 * ldc + 4) as *const v128);

        let a0 = a_ptr;
        let a1 = a_ptr.add(lda);
        let a2 = a_ptr.add(2 * lda);
        let a3 = a_ptr.add(3 * lda);

        for p in 0..k_len {
            let bp = b_ptr.add(p * ldb);
            let b0 = v128_load(bp as *const v128);
            let b1 = v128_load(bp.add(4) as *const v128);

            let va0 = f32x4_splat(*a0.add(p));
            c00 = f32x4_add(c00, f32x4_mul(va0, b0));
            c01 = f32x4_add(c01, f32x4_mul(va0, b1));

            let va1 = f32x4_splat(*a1.add(p));
            c10 = f32x4_add(c10, f32x4_mul(va1, b0));
            c11 = f32x4_add(c11, f32x4_mul(va1, b1));

            let va2 = f32x4_splat(*a2.add(p));
            c20 = f32x4_add(c20, f32x4_mul(va2, b0));
            c21 = f32x4_add(c21, f32x4_mul(va2, b1));

            let va3 = f32x4_splat(*a3.add(p));
            c30 = f32x4_add(c30, f32x4_mul(va3, b0));
            c31 = f32x4_add(c31, f32x4_mul(va3, b1));
        }

        v128_store(c_ptr as *mut v128, c00);
        v128_store(c_ptr.add(4) as *mut v128, c01);
        v128_store(c_ptr.add(ldc) as *mut v128, c10);
        v128_store(c_ptr.add(ldc + 4) as *mut v128, c11);
        v128_store(c_ptr.add(2 * ldc) as *mut v128, c20);
        v128_store(c_ptr.add(2 * ldc + 4) as *mut v128, c21);
        v128_store(c_ptr.add(3 * ldc) as *mut v128, c30);
        v128_store(c_ptr.add(3 * ldc + 4) as *mut v128, c31);
    }
}

/// Scalar unrolled 4x8 fallback for non-SIMD targets (e.g. plain wasm32 without simd128).
#[cfg(not(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
#[inline(always)]
unsafe fn microkernel_4x8(
    k_len: usize,
    a_ptr: *const f32,
    lda: usize,
    b_ptr: *const f32,
    ldb: usize,
    c_ptr: *mut f32,
    ldc: usize,
) {
    unsafe {
        let mut acc = [[0.0f32; 8]; 4];
        for r in 0..4 {
            for j in 0..8 {
                acc[r][j] = *c_ptr.add(r * ldc + j);
            }
        }
        for p in 0..k_len {
            let bp = b_ptr.add(p * ldb);
            let mut bv = [0.0f32; 8];
            for j in 0..8 {
                bv[j] = *bp.add(j);
            }
            for r in 0..4 {
                let av = *a_ptr.add(r * lda + p);
                for j in 0..8 {
                    acc[r][j] += av * bv[j];
                }
            }
        }
        for r in 0..4 {
            for j in 0..8 {
                *c_ptr.add(r * ldc + j) = acc[r][j];
            }
        }
    }
}
