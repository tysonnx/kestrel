//! Dense primitives. Row-major everywhere; weights are stored `[out, in]` so every
//! output element is one contiguous dot product (vectorizes cleanly, and the result
//! for a row never depends on which other rows share the batch: bitwise determinism).

use std::thread;

pub fn threads() -> usize {
    thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// 8-lane accumulator dot product; LLVM turns this into packed FMAs.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0f32; 8];
    let chunks = n / 8;
    for i in 0..chunks {
        let o = i * 8;
        for l in 0..8 {
            acc[l] += a[o + l] * b[o + l];
        }
    }
    let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for i in chunks * 8..n {
        s += a[i] * b[i];
    }
    s
}

/// `y[t, n] = x[t, k] · w[n, k]ᵀ`, parallel over output columns.
pub fn matmul(x: &[f32], t: usize, k: usize, w: &[f32], n: usize) -> Vec<f32> {
    debug_assert_eq!(x.len(), t * k);
    debug_assert_eq!(w.len(), n * k);
    let mut y = vec![0f32; t * n];
    let nt = if t * n * k < (1 << 20) { 1 } else { threads().min(n) };
    if nt <= 1 {
        for r in 0..t {
            let xr = &x[r * k..(r + 1) * k];
            for c in 0..n {
                y[r * n + c] = dot(xr, &w[c * k..(c + 1) * k]);
            }
        }
        return y;
    }
    let per = n.div_ceil(nt);
    let parts: Vec<(usize, usize, Vec<f32>)> = thread::scope(|s| {
        let hs: Vec<_> = (0..nt)
            .filter_map(|i| {
                let c0 = i * per;
                let c1 = ((i + 1) * per).min(n);
                (c0 < c1).then(|| {
                    s.spawn(move || {
                        let w_ = c1 - c0;
                        let mut out = vec![0f32; t * w_];
                        for r in 0..t {
                            let xr = &x[r * k..(r + 1) * k];
                            for c in c0..c1 {
                                out[r * w_ + (c - c0)] = dot(xr, &w[c * k..(c + 1) * k]);
                            }
                        }
                        (c0, c1, out)
                    })
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (c0, c1, out) in parts {
        let w_ = c1 - c0;
        for r in 0..t {
            y[r * n + c0..r * n + c1].copy_from_slice(&out[r * w_..(r + 1) * w_]);
        }
    }
    y
}

pub fn rmsnorm_rows(x: &[f32], t: usize, d: usize, w: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; t * d];
    for r in 0..t {
        let row = &x[r * d..(r + 1) * d];
        let inv = 1.0 / (dot(row, row) / d as f32 + eps).sqrt();
        for i in 0..d {
            out[r * d + i] = row[i] * inv * w[i];
        }
    }
    out
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// NeoX-style rotary embedding (rotate halves) applied in place to `n_heads` heads.
pub fn rope(x: &mut [f32], pos: usize, n_heads: usize, hd: usize, theta: f32) {
    let half = hd / 2;
    for i in 0..half {
        let freq = theta.powf(-((2 * i) as f32) / hd as f32);
        let (s, c) = (pos as f32 * freq).sin_cos();
        for h in 0..n_heads {
            let b = h * hd;
            let (x0, x1) = (x[b + i], x[b + i + half]);
            x[b + i] = x0 * c - x1 * s;
            x[b + i + half] = x0 * s + x1 * c;
        }
    }
}
