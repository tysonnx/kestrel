//! Llama-architecture decoder (RMSNorm, RoPE, grouped-query attention, SwiGLU) whose
//! attention reads K/V through per-sequence block tables. One `forward` call runs a
//! ragged batch: any mix of prefill chunks and single-token decodes, each at its own
//! position, with no padding.

use crate::sampler::Rng;
use crate::tensor::{dot, matmul, rmsnorm_rows, rope, silu, threads};
use crate::tokenizer;

#[derive(Clone, Debug)]
pub struct Config {
    pub vocab: usize,
    pub dim: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub rope_theta: f32,
    pub eps: f32,
}

impl Config {
    /// ~3M params: small enough to serve thousands of tokens/s on a laptop CPU.
    pub fn tiny() -> Self {
        Config { vocab: tokenizer::VOCAB, dim: 256, layers: 4, heads: 8, kv_heads: 2, head_dim: 32, ffn: 688, rope_theta: 10_000.0, eps: 1e-5 }
    }
    /// ~25M params.
    pub fn small() -> Self {
        Config { vocab: tokenizer::VOCAB, dim: 512, layers: 8, heads: 8, kv_heads: 4, head_dim: 64, ffn: 1376, rope_theta: 10_000.0, eps: 1e-5 }
    }
    /// For unit tests.
    pub fn test() -> Self {
        Config { vocab: tokenizer::VOCAB, dim: 64, layers: 2, heads: 4, kv_heads: 2, head_dim: 16, ffn: 128, rope_theta: 10_000.0, eps: 1e-5 }
    }
    pub fn by_name(name: &str) -> Option<Self> {
        match name {
            "tiny" => Some(Self::tiny()),
            "small" => Some(Self::small()),
            "test" => Some(Self::test()),
            _ => None,
        }
    }
    pub fn params(&self) -> usize {
        let (d, q, kv) = (self.dim, self.heads * self.head_dim, self.kv_heads * self.head_dim);
        let layer = 2 * d + d * q + 2 * d * kv + q * d + 3 * d * self.ffn;
        2 * self.vocab * d + d + self.layers * layer
    }
    /// Bytes of K+V per token across all layers.
    pub fn kv_bytes_per_token(&self) -> usize {
        2 * self.layers * self.kv_heads * self.head_dim * 4
    }
}

struct Layer {
    attn_norm: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    ffn_norm: Vec<f32>,
    w1: Vec<f32>,
    w3: Vec<f32>,
    w2: Vec<f32>,
}

pub struct Model {
    pub cfg: Config,
    embed: Vec<f32>,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    lm_head: Vec<f32>,
}

/// Paged K/V storage: per layer, `num_blocks * block_size` slots of `kv_heads * head_dim`.
pub struct KvCache {
    pub block_size: usize,
    pub num_blocks: usize,
    kv_dim: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl KvCache {
    pub fn new(cfg: &Config, block_size: usize, num_blocks: usize) -> Self {
        let kv_dim = cfg.kv_heads * cfg.head_dim;
        let n = block_size * num_blocks * kv_dim;
        KvCache {
            block_size,
            num_blocks,
            kv_dim,
            k: (0..cfg.layers).map(|_| vec![0f32; n]).collect(),
            v: (0..cfg.layers).map(|_| vec![0f32; n]).collect(),
        }
    }
    #[inline]
    fn slot(&self, table: &[u32], pos: usize) -> usize {
        (table[pos / self.block_size] as usize * self.block_size + pos % self.block_size) * self.kv_dim
    }
    pub fn bytes(&self) -> usize {
        2 * self.k.len() * self.k.first().map_or(0, |l| l.len()) * 4
    }
}

/// One sequence's slice of a batch: `tokens` occupy positions
/// `start_pos..start_pos + tokens.len()`; earlier positions are already in the cache.
pub struct ChunkRef<'a> {
    pub tokens: &'a [u32],
    pub start_pos: usize,
    pub block_table: &'a [u32],
    /// Produce logits for the chunk's last token.
    pub want_logits: bool,
}

fn randn(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| rng.normal() * scale).collect()
}

impl Model {
    /// Deterministic random weights with fan-in scaling. The serving engine does not
    /// care where weights come from; see README for the real-weights loader plan.
    pub fn random(cfg: Config, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let (d, q, kv, f) = (cfg.dim, cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim, cfg.ffn);
        let sd = 1.0 / (d as f32).sqrt();
        let sq = 1.0 / (q as f32).sqrt();
        let sf = 1.0 / (f as f32).sqrt();
        let layers = (0..cfg.layers)
            .map(|_| Layer {
                attn_norm: vec![1.0; d],
                wq: randn(&mut rng, q * d, sd),
                wk: randn(&mut rng, kv * d, sd),
                wv: randn(&mut rng, kv * d, sd),
                wo: randn(&mut rng, d * q, sq),
                ffn_norm: vec![1.0; d],
                w1: randn(&mut rng, f * d, sd),
                w3: randn(&mut rng, f * d, sd),
                w2: randn(&mut rng, d * f, sf),
            })
            .collect();
        let embed = randn(&mut rng, cfg.vocab * d, 1.0);
        let lm_head = randn(&mut rng, cfg.vocab * d, sd * 4.0);
        Model { final_norm: vec![1.0; d], cfg, embed, layers, lm_head }
    }

    /// Run one ragged batch. Writes each chunk's K/V into its blocks, returns logits
    /// (or `None`) per chunk in input order.
    pub fn forward(&self, kv: &mut KvCache, chunks: &[ChunkRef]) -> Vec<Option<Vec<f32>>> {
        let c = &self.cfg;
        let (d, qd, kd) = (c.dim, c.heads * c.head_dim, c.kv_heads * c.head_dim);
        let meta: Vec<(usize, usize)> = chunks
            .iter()
            .enumerate()
            .flat_map(|(ci, ch)| (0..ch.tokens.len()).map(move |j| (ci, ch.start_pos + j)))
            .collect();
        let t = meta.len();
        if t == 0 {
            return vec![None; chunks.len()];
        }

        let mut x = Vec::with_capacity(t * d);
        for ch in chunks {
            for &tok in ch.tokens {
                let r = tok as usize * d;
                x.extend_from_slice(&self.embed[r..r + d]);
            }
        }

        for (li, l) in self.layers.iter().enumerate() {
            let h = rmsnorm_rows(&x, t, d, &l.attn_norm, c.eps);
            let mut q = matmul(&h, t, d, &l.wq, qd);
            let mut k = matmul(&h, t, d, &l.wk, kd);
            let v = matmul(&h, t, d, &l.wv, kd);
            for (r, &(ci, pos)) in meta.iter().enumerate() {
                rope(&mut q[r * qd..(r + 1) * qd], pos, c.heads, c.head_dim, c.rope_theta);
                rope(&mut k[r * kd..(r + 1) * kd], pos, c.kv_heads, c.head_dim, c.rope_theta);
                let o = kv.slot(chunks[ci].block_table, pos);
                kv.k[li][o..o + kd].copy_from_slice(&k[r * kd..(r + 1) * kd]);
                kv.v[li][o..o + kd].copy_from_slice(&v[r * kd..(r + 1) * kd]);
            }
            let att = self.paged_attention(&q, &meta, chunks, kv, li);
            let o = matmul(&att, t, qd, &l.wo, d);
            for (xi, oi) in x.iter_mut().zip(&o) {
                *xi += oi;
            }
            let h = rmsnorm_rows(&x, t, d, &l.ffn_norm, c.eps);
            let mut g = matmul(&h, t, d, &l.w1, c.ffn);
            let u = matmul(&h, t, d, &l.w3, c.ffn);
            for (gi, ui) in g.iter_mut().zip(&u) {
                *gi = silu(*gi) * ui;
            }
            let dn = matmul(&g, t, c.ffn, &l.w2, d);
            for (xi, di) in x.iter_mut().zip(&dn) {
                *xi += di;
            }
        }

        let mut rows = Vec::new();
        let mut which = Vec::new();
        let mut end = 0;
        for (ci, ch) in chunks.iter().enumerate() {
            end += ch.tokens.len();
            if ch.want_logits && !ch.tokens.is_empty() {
                which.push(ci);
                rows.extend_from_slice(&x[(end - 1) * d..end * d]);
            }
        }
        let mut out = vec![None; chunks.len()];
        if which.is_empty() {
            return out;
        }
        let n = which.len();
        let hn = rmsnorm_rows(&rows, n, d, &self.final_norm, c.eps);
        let lg = matmul(&hn, n, d, &self.lm_head, c.vocab);
        for (j, &ci) in which.iter().enumerate() {
            out[ci] = Some(lg[j * c.vocab..(j + 1) * c.vocab].to_vec());
        }
        out
    }

    /// Causal attention for every token in the batch against its own sequence's
    /// paged K/V, using a single-pass online softmax (no score buffer).
    fn paged_attention(&self, q: &[f32], meta: &[(usize, usize)], chunks: &[ChunkRef], kv: &KvCache, li: usize) -> Vec<f32> {
        let qd = self.cfg.heads * self.cfg.head_dim;
        let t = meta.len();
        let mut out = vec![0f32; t * qd];
        let (kc, vc) = (&kv.k[li][..], &kv.v[li][..]);
        let work: usize = meta.iter().map(|&(_, p)| p + 1).sum::<usize>() * qd;
        let nt = if work < (1 << 18) { 1 } else { threads().min(t) };
        let rows_per = t.div_ceil(nt);
        let run = |r0: usize, oc: &mut [f32]| {
            for (rr, orow) in oc.chunks_mut(qd).enumerate() {
                let r = r0 + rr;
                let (ci, pos) = meta[r];
                self.attend_one(&q[r * qd..(r + 1) * qd], pos, chunks[ci].block_table, kc, vc, kv, orow);
            }
        };
        if nt <= 1 {
            run(0, &mut out);
        } else {
            std::thread::scope(|s| {
                for (ti, oc) in out.chunks_mut(rows_per * qd).enumerate() {
                    let run = &run;
                    s.spawn(move || run(ti * rows_per, oc));
                }
            });
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_one(&self, q: &[f32], pos: usize, table: &[u32], kc: &[f32], vc: &[f32], kv: &KvCache, out: &mut [f32]) {
        let c = &self.cfg;
        let hd = c.head_dim;
        let group = c.heads / c.kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();
        for h in 0..c.heads {
            let kh = h / group;
            let qh = &q[h * hd..(h + 1) * hd];
            let acc = &mut out[h * hd..(h + 1) * hd];
            let mut m = f32::NEG_INFINITY;
            let mut l = 0f32;
            for j in 0..=pos {
                let o = kv.slot(table, j) + kh * hd;
                let s = dot(qh, &kc[o..o + hd]) * scale;
                if s > m {
                    let corr = (m - s).exp();
                    l *= corr;
                    for a in acc.iter_mut() {
                        *a *= corr;
                    }
                    m = s;
                }
                let p = (s - m).exp();
                l += p;
                for (a, &vv) in acc.iter_mut().zip(&vc[o..o + hd]) {
                    *a += p * vv;
                }
            }
            let inv = 1.0 / l;
            for a in acc.iter_mut() {
                *a *= inv;
            }
        }
    }

    /// Unpaged, unbatched, two-pass-softmax forward over a whole sequence. Exists only
    /// as an independent oracle for tests.
    pub fn reference_logits(&self, tokens: &[u32]) -> Vec<f32> {
        let c = &self.cfg;
        let (d, qd, kd, hd) = (c.dim, c.heads * c.head_dim, c.kv_heads * c.head_dim, c.head_dim);
        let n = tokens.len();
        let mut x: Vec<f32> = tokens.iter().flat_map(|&t| self.embed[t as usize * d..(t as usize + 1) * d].to_vec()).collect();
        for l in &self.layers {
            let h = rmsnorm_rows(&x, n, d, &l.attn_norm, c.eps);
            let mut q = matmul(&h, n, d, &l.wq, qd);
            let mut k = matmul(&h, n, d, &l.wk, kd);
            let v = matmul(&h, n, d, &l.wv, kd);
            for p in 0..n {
                rope(&mut q[p * qd..(p + 1) * qd], p, c.heads, hd, c.rope_theta);
                rope(&mut k[p * kd..(p + 1) * kd], p, c.kv_heads, hd, c.rope_theta);
            }
            let mut att = vec![0f32; n * qd];
            for i in 0..n {
                for h_ in 0..c.heads {
                    let kh = h_ / (c.heads / c.kv_heads);
                    let qi = &q[i * qd + h_ * hd..i * qd + (h_ + 1) * hd];
                    let scores: Vec<f32> = (0..=i)
                        .map(|j| dot(qi, &k[j * kd + kh * hd..j * kd + (kh + 1) * hd]) / (hd as f32).sqrt())
                        .collect();
                    let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let e: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
                    let z: f32 = e.iter().sum();
                    for (j, ej) in e.iter().enumerate() {
                        for dd in 0..hd {
                            att[i * qd + h_ * hd + dd] += ej / z * v[j * kd + kh * hd + dd];
                        }
                    }
                }
            }
            let o = matmul(&att, n, qd, &l.wo, d);
            for (xi, oi) in x.iter_mut().zip(&o) {
                *xi += oi;
            }
            let h = rmsnorm_rows(&x, n, d, &l.ffn_norm, c.eps);
            let mut g = matmul(&h, n, d, &l.w1, c.ffn);
            let u = matmul(&h, n, d, &l.w3, c.ffn);
            for (gi, ui) in g.iter_mut().zip(&u) {
                *gi = silu(*gi) * ui;
            }
            let dn = matmul(&g, n, c.ffn, &l.w2, d);
            for (xi, di) in x.iter_mut().zip(&dn) {
                *xi += di;
            }
        }
        let last = &x[(n - 1) * d..n * d];
        let hn = rmsnorm_rows(last, 1, d, &self.final_norm, c.eps);
        matmul(&hn, 1, d, &self.lm_head, c.vocab)
    }
}
