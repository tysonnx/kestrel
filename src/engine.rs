//! Continuous-batching engine.
//!
//! Every `step()` builds one ragged batch under a token budget:
//!
//! 1. **Running sequences first**, in admission order. A decoding sequence needs 1
//!    token; a sequence mid-prefill needs `min(remaining, budget)` (chunked prefill).
//!    If its next block cannot be allocated, the *most recently admitted* running
//!    sequence is preempted (blocks freed, re-queued at the front of `waiting`, its KV
//!    recomputed later) until the allocation fits.
//! 2. **Then admit waiting sequences** FCFS while budget, `max_seqs` and blocks allow.
//!    On admission the prompt is matched block-by-block against the prefix cache, so
//!    shared prefixes skip prefill entirely.
//!
//! After the forward pass, sequences whose chunk reached their last token sample one
//! token; full blocks are published to the prefix cache; finished sequences free
//! their blocks.
//!
//! Invariant (tested): with greedy sampling, a request's output is bitwise identical
//! regardless of batch composition, chunking, preemption, or prefix-cache hits.

use crate::block::{hash_block, BlockManager};
use crate::model::{ChunkRef, KvCache, Model};
use crate::sampler::{sample, Rng, SamplingParams};
use crate::tokenizer::EOS;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub block_size: usize,
    pub num_blocks: usize,
    /// Upper bound on tokens computed per step (prefill chunks + decodes).
    pub max_batched_tokens: usize,
    /// Upper bound on concurrently running sequences.
    pub max_seqs: usize,
    pub max_model_len: usize,
    pub prefix_caching: bool,
    /// Baseline mode: form a batch, run it to completion, only then admit more.
    pub static_batching: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        EngineConfig {
            block_size: 16,
            num_blocks: 2048,
            max_batched_tokens: 512,
            max_seqs: 64,
            max_model_len: 2048,
            prefix_caching: true,
            static_batching: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
        }
    }
}

#[derive(Clone, Debug)]
pub struct SeqStats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
    pub preemptions: u32,
    pub ttft: Duration,
    pub e2e: Duration,
}

#[derive(Clone, Debug)]
pub enum Event {
    Token { id: u64, token: u32 },
    Done { id: u64, reason: FinishReason, tokens: Vec<u32>, stats: SeqStats },
}

#[derive(Clone, Debug, Default)]
pub struct Metrics {
    pub requests_total: u64,
    pub requests_rejected: u64,
    pub requests_finished: u64,
    pub requests_aborted: u64,
    pub prompt_tokens: u64,
    pub generated_tokens: u64,
    pub computed_tokens: u64,
    pub cached_prompt_tokens: u64,
    pub preemptions: u64,
    pub steps: u64,
    pub step_seconds: f64,
    pub running: usize,
    pub waiting: usize,
    pub blocks_total: usize,
    pub blocks_free: usize,
    pub blocks_cached: usize,
    pub cache_evictions: u64,
    pub last_batch_tokens: usize,
}

struct Seq {
    id: u64,
    tokens: Vec<u32>,
    prompt_len: usize,
    /// Tokens whose K/V is in the cache.
    computed: usize,
    blocks: Vec<u32>,
    /// Prefix hash of each full, computed block.
    hashes: Vec<u64>,
    params: SamplingParams,
    rng: Rng,
    arrival: Instant,
    first_token: Option<Instant>,
    cached_tokens: usize,
    preemptions: u32,
}

pub struct Engine {
    model: Model,
    kv: KvCache,
    bm: BlockManager,
    pub cfg: EngineConfig,
    waiting: VecDeque<Seq>,
    running: Vec<Seq>,
    next_id: u64,
    pub metrics: Metrics,
}

impl Engine {
    pub fn new(model: Model, cfg: EngineConfig) -> Self {
        let kv = KvCache::new(&model.cfg, cfg.block_size, cfg.num_blocks);
        let bm = BlockManager::new(cfg.num_blocks, cfg.block_size, cfg.prefix_caching);
        let metrics = Metrics { blocks_total: cfg.num_blocks, blocks_free: cfg.num_blocks, ..Default::default() };
        Engine { model, kv, bm, cfg, waiting: VecDeque::new(), running: Vec::new(), next_id: 1, metrics }
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    pub fn kv_bytes(&self) -> usize {
        self.kv.bytes()
    }

    pub fn has_work(&self) -> bool {
        !self.running.is_empty() || !self.waiting.is_empty()
    }

    pub fn add(&mut self, prompt: Vec<u32>, params: SamplingParams) -> Result<u64, String> {
        self.metrics.requests_total += 1;
        let check = || -> Result<(), String> {
            if prompt.is_empty() {
                return Err("prompt is empty".into());
            }
            if params.max_tokens == 0 {
                return Err("max_tokens must be >= 1".into());
            }
            if let Some(&t) = prompt.iter().find(|&&t| t as usize >= self.model.cfg.vocab) {
                return Err(format!("token {t} out of vocabulary"));
            }
            let total = prompt.len() + params.max_tokens;
            if total > self.cfg.max_model_len {
                return Err(format!("prompt ({}) + max_tokens ({}) exceeds max_model_len ({})", prompt.len(), params.max_tokens, self.cfg.max_model_len));
            }
            if total.div_ceil(self.cfg.block_size) > self.cfg.num_blocks {
                return Err("request needs more KV blocks than the cache holds".into());
            }
            Ok(())
        };
        if let Err(e) = check() {
            self.metrics.requests_rejected += 1;
            return Err(e);
        }
        let id = self.next_id;
        self.next_id += 1;
        self.metrics.prompt_tokens += prompt.len() as u64;
        self.waiting.push_back(Seq {
            id,
            prompt_len: prompt.len(),
            tokens: prompt,
            computed: 0,
            blocks: Vec::new(),
            hashes: Vec::new(),
            rng: Rng::new(params.seed),
            params,
            arrival: Instant::now(),
            first_token: None,
            cached_tokens: 0,
            preemptions: 0,
        });
        self.refresh_gauges();
        Ok(id)
    }

    /// Drop a request (e.g. client disconnected). Returns whether it was found.
    pub fn abort(&mut self, id: u64) -> bool {
        let found = if let Some(i) = self.running.iter().position(|s| s.id == id) {
            let mut s = self.running.remove(i);
            release_seq(&mut self.bm, &mut s);
            true
        } else if let Some(i) = self.waiting.iter().position(|s| s.id == id) {
            let mut s = self.waiting.remove(i).unwrap();
            release_seq(&mut self.bm, &mut s);
            true
        } else {
            false
        };
        if found {
            self.metrics.requests_aborted += 1;
            self.refresh_gauges();
        }
        found
    }

    pub fn step(&mut self) -> Vec<Event> {
        let t0 = Instant::now();
        let bs = self.cfg.block_size;
        let mut budget = self.cfg.max_batched_tokens;
        let mut plan: Vec<(usize, usize)> = Vec::new();

        // 1. running sequences, preempting from the back when blocks run out.
        let mut i = 0;
        while i < self.running.len() && budget > 0 {
            let need = {
                let s = &self.running[i];
                (s.tokens.len() - s.computed).min(budget)
            };
            let mut scheduled = true;
            loop {
                let target = self.running[i].computed + need;
                if grow_seq(&mut self.bm, &mut self.running[i], target, bs) {
                    break;
                }
                let victim = self.running.len() - 1;
                let mut s = self.running.remove(victim);
                release_seq(&mut self.bm, &mut s);
                s.preemptions += 1;
                self.metrics.preemptions += 1;
                self.waiting.push_front(s);
                if victim == i {
                    scheduled = false;
                    break;
                }
            }
            if !scheduled {
                break;
            }
            plan.push((i, need));
            budget -= need;
            i += 1;
        }

        // 2. admit waiting sequences.
        let static_mode = self.cfg.static_batching;
        if !static_mode || self.running.is_empty() {
            while self.running.len() < self.cfg.max_seqs && (budget > 0 || static_mode) {
                let Some(mut s) = self.waiting.pop_front() else { break };
                if s.computed == 0 && s.blocks.is_empty() {
                    match_prefix(&mut self.bm, &mut s, bs);
                }
                let need = (s.tokens.len() - s.computed).min(budget);
                // Static batching reserves the whole sequence up front, like a padded batch.
                let target = if static_mode { s.prompt_len + s.params.max_tokens } else { s.computed + need };
                if !grow_seq(&mut self.bm, &mut s, target, bs) {
                    release_seq(&mut self.bm, &mut s);
                    self.waiting.push_front(s);
                    break;
                }
                self.running.push(s);
                if need > 0 {
                    plan.push((self.running.len() - 1, need));
                    budget -= need;
                }
            }
        }

        let mut events = Vec::new();
        if plan.is_empty() {
            self.refresh_gauges();
            return events;
        }

        // 3. one forward pass over the ragged batch.
        let logits = {
            let chunks: Vec<ChunkRef> = plan
                .iter()
                .map(|&(i, n)| {
                    let s = &self.running[i];
                    ChunkRef {
                        tokens: &s.tokens[s.computed..s.computed + n],
                        start_pos: s.computed,
                        block_table: &s.blocks,
                        want_logits: s.computed + n == s.tokens.len(),
                    }
                })
                .collect();
            self.model.forward(&mut self.kv, &chunks)
        };

        // 4. advance, publish full blocks, sample, detect completion.
        let now = Instant::now();
        let mut finished: Vec<(usize, FinishReason)> = Vec::new();
        let mut batch_tokens = 0;
        for (k, &(i, n)) in plan.iter().enumerate() {
            batch_tokens += n;
            let s = &mut self.running[i];
            s.computed += n;
            while s.hashes.len() < s.computed / bs {
                let idx = s.hashes.len();
                let parent = if idx == 0 { 0 } else { s.hashes[idx - 1] };
                let h = hash_block(parent, &s.tokens[idx * bs..(idx + 1) * bs]);
                s.hashes.push(h);
                self.bm.register(s.blocks[idx], h);
            }
            let Some(lg) = &logits[k] else { continue };
            let tok = sample(lg, &s.params, &mut s.rng);
            s.tokens.push(tok);
            s.first_token.get_or_insert(now);
            self.metrics.generated_tokens += 1;
            events.push(Event::Token { id: s.id, token: tok });
            let generated = s.tokens.len() - s.prompt_len;
            let reason = if s.params.stop_on_eos && tok == EOS {
                Some(FinishReason::Stop)
            } else if generated >= s.params.max_tokens || s.tokens.len() >= self.cfg.max_model_len {
                Some(FinishReason::Length)
            } else {
                None
            };
            if let Some(r) = reason {
                finished.push((i, r));
            }
        }
        self.metrics.computed_tokens += batch_tokens as u64;
        self.metrics.last_batch_tokens = batch_tokens;

        finished.sort_by(|a, b| b.0.cmp(&a.0));
        for (i, reason) in finished {
            let mut s = self.running.remove(i);
            release_seq(&mut self.bm, &mut s);
            let stats = SeqStats {
                prompt_tokens: s.prompt_len,
                completion_tokens: s.tokens.len() - s.prompt_len,
                cached_tokens: s.cached_tokens,
                preemptions: s.preemptions,
                ttft: s.first_token.unwrap_or(now) - s.arrival,
                e2e: now - s.arrival,
            };
            self.metrics.requests_finished += 1;
            self.metrics.cached_prompt_tokens += s.cached_tokens as u64;
            let tokens = s.tokens.split_off(s.prompt_len);
            events.push(Event::Done { id: s.id, reason, tokens, stats });
        }

        self.metrics.steps += 1;
        self.metrics.step_seconds += t0.elapsed().as_secs_f64();
        self.refresh_gauges();
        events
    }

    fn refresh_gauges(&mut self) {
        self.metrics.running = self.running.len();
        self.metrics.waiting = self.waiting.len();
        self.metrics.blocks_free = self.bm.num_free();
        self.metrics.blocks_cached = self.bm.num_cached();
        self.metrics.cache_evictions = self.bm.evictions;
    }
}

/// Make sure `s` owns enough blocks for `target` tokens. All-or-nothing.
fn grow_seq(bm: &mut BlockManager, s: &mut Seq, target: usize, bs: usize) -> bool {
    let want = target.div_ceil(bs);
    if want <= s.blocks.len() {
        return true;
    }
    let extra = want - s.blocks.len();
    if extra > bm.num_free() {
        return false;
    }
    for _ in 0..extra {
        s.blocks.push(bm.allocate().expect("num_free said a block was available"));
    }
    true
}

fn release_seq(bm: &mut BlockManager, s: &mut Seq) {
    for b in s.blocks.drain(..) {
        bm.release(b);
    }
    s.hashes.clear();
    s.computed = 0;
}

/// Reuse cached blocks for the longest block-aligned prefix of `s.tokens`. At least
/// one token is always left to compute, since the last position must produce logits.
fn match_prefix(bm: &mut BlockManager, s: &mut Seq, bs: usize) {
    let full = (s.tokens.len() - 1) / bs;
    let mut parent = 0u64;
    for idx in 0..full {
        let h = hash_block(parent, &s.tokens[idx * bs..(idx + 1) * bs]);
        match bm.lookup(h) {
            Some(b) => {
                s.blocks.push(b);
                s.hashes.push(h);
                parent = h;
            }
            None => break,
        }
    }
    s.computed = s.blocks.len() * bs;
    if s.preemptions == 0 {
        s.cached_tokens = s.computed;
    }
}
