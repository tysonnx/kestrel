use kestrel::block::{hash_block, BlockManager};
use kestrel::engine::{Engine, EngineConfig, Event};
use kestrel::json;
use kestrel::model::{ChunkRef, Config, KvCache, Model};
use kestrel::sampler::{Rng, SamplingParams};
use kestrel::tokenizer::{self, Utf8Stream, BOS};
use std::collections::HashMap;

fn prompt(rng: &mut Rng, n: usize) -> Vec<u32> {
    std::iter::once(BOS).chain((1..n).map(|_| rng.below(256) as u32)).collect()
}

fn greedy(max_tokens: usize) -> SamplingParams {
    SamplingParams { max_tokens, temperature: 0.0, stop_on_eos: false, ..Default::default() }
}

/// Run every request to completion; return outputs keyed by submission order.
fn run_all(engine: &mut Engine, reqs: &[(Vec<u32>, SamplingParams)]) -> Vec<Vec<u32>> {
    let ids: Vec<u64> = reqs.iter().map(|(p, s)| engine.add(p.clone(), s.clone()).unwrap()).collect();
    let mut out: HashMap<u64, Vec<u32>> = HashMap::new();
    let mut guard = 0;
    while engine.has_work() {
        for ev in engine.step() {
            if let Event::Done { id, tokens, .. } = ev {
                out.insert(id, tokens);
            }
        }
        guard += 1;
        assert!(guard < 100_000, "engine made no progress");
    }
    ids.iter().map(|id| out.remove(id).expect("missing output")).collect()
}

#[test]
fn paged_chunked_forward_matches_reference() {
    let model = Model::random(Config::test(), 1);
    let mut rng = Rng::new(9);
    let toks = prompt(&mut rng, 53);
    let bs = 4;
    let mut kv = KvCache::new(&model.cfg, bs, 64);
    // Deliberately scattered, non-contiguous physical blocks.
    let table: Vec<u32> = (0..14u32).map(|i| (i * 37 + 5) % 64).collect();
    let mut logits = None;
    let mut pos = 0;
    for len in [7, 1, 13, 5, 27] {
        let end = (pos + len).min(toks.len());
        let ch = ChunkRef { tokens: &toks[pos..end], start_pos: pos, block_table: &table, want_logits: end == toks.len() };
        logits = model.forward(&mut kv, &[ch]).pop().unwrap();
        pos = end;
    }
    assert_eq!(pos, toks.len());
    let got = logits.expect("logits for final chunk");
    let want = model.reference_logits(&toks);
    let max_err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(max_err < 1e-3, "max abs err {max_err}");
}

#[test]
fn ragged_batch_is_independent_of_neighbours() {
    // The same sequence must produce bitwise-identical logits alone or in a batch.
    let model = Model::random(Config::test(), 2);
    let mut rng = Rng::new(3);
    let a = prompt(&mut rng, 40);
    let b = prompt(&mut rng, 23);
    let (ta, tb): (Vec<u32>, Vec<u32>) = ((0..10).collect(), (10..20).collect());
    let mut kv = KvCache::new(&model.cfg, 8, 20);
    let alone = model.forward(&mut kv, &[ChunkRef { tokens: &a, start_pos: 0, block_table: &ta, want_logits: true }]);
    let mut kv = KvCache::new(&model.cfg, 8, 20);
    let both = model.forward(
        &mut kv,
        &[
            ChunkRef { tokens: &b, start_pos: 0, block_table: &tb, want_logits: true },
            ChunkRef { tokens: &a, start_pos: 0, block_table: &ta, want_logits: true },
        ],
    );
    assert_eq!(alone[0], both[1]);
}

#[test]
fn block_manager_refcounts_and_prefix_cache() {
    let mut bm = BlockManager::new(4, 16, true);
    let a = bm.allocate().unwrap();
    let h = hash_block(0, &[1, 2, 3]);
    bm.register(a, h);
    assert_eq!(bm.lookup(h), Some(a));
    assert_eq!(bm.refcount(a), 2);
    bm.release(a);
    bm.release(a);
    assert_eq!(bm.num_free(), 4);
    // Freed but cached: still found, and uncached blocks are handed out first.
    let others: Vec<u32> = (0..3).map(|_| bm.allocate().unwrap()).collect();
    assert!(!others.contains(&a));
    assert_eq!(bm.lookup(h), Some(a));
    assert_eq!(bm.num_free(), 0);
    assert_eq!(bm.allocate(), None);
    bm.release(a);
    // Allocation pressure evicts it.
    assert_eq!(bm.allocate(), Some(a));
    assert_eq!(bm.lookup(h), None);
    assert_ne!(hash_block(0, &[1, 2, 3]), hash_block(1, &[1, 2, 3]));
}

fn mixed_requests(seed: u64, n: usize) -> Vec<(Vec<u32>, SamplingParams)> {
    let mut rng = Rng::new(seed);
    let shared = prompt(&mut rng, 40);
    (0..n)
        .map(|i| {
            let mut p = if i % 2 == 0 { shared.clone() } else { vec![BOS] };
            p.extend((0..5 + rng.below(60)).map(|_| rng.below(256) as u32));
            let params = if i % 3 == 0 {
                SamplingParams { max_tokens: 10 + rng.below(30), temperature: 0.9, top_k: 40, top_p: 0.95, seed: i as u64, stop_on_eos: false }
            } else {
                greedy(10 + rng.below(30))
            };
            (p, params)
        })
        .collect()
}

#[test]
fn output_invariant_under_batching_chunking_preemption_and_caching() {
    let reqs = mixed_requests(11, 12);
    // Oracle: one request at a time, huge budget, no prefix cache.
    let solo: Vec<Vec<u32>> = reqs
        .iter()
        .map(|r| {
            let cfg = EngineConfig { num_blocks: 64, max_seqs: 1, max_batched_tokens: 4096, prefix_caching: false, ..Default::default() };
            run_all(&mut Engine::new(Model::random(Config::test(), 5), cfg), std::slice::from_ref(r)).pop().unwrap()
        })
        .collect();

    // Batched, tiny chunks, tight memory (forces preemption), prefix cache on.
    let cfg = EngineConfig { block_size: 4, num_blocks: 40, max_batched_tokens: 24, max_seqs: 8, prefix_caching: true, ..Default::default() };
    let mut engine = Engine::new(Model::random(Config::test(), 5), cfg);
    let batched = run_all(&mut engine, &reqs);
    assert!(engine.metrics.preemptions > 0, "test should exercise preemption");
    assert!(engine.metrics.cached_prompt_tokens > 0, "test should exercise the prefix cache");
    assert_eq!(engine.metrics.blocks_free, 40, "all blocks returned");
    assert_eq!(solo, batched);

    // Static batching baseline must agree too.
    let cfg = EngineConfig { block_size: 4, num_blocks: 400, max_batched_tokens: 64, max_seqs: 4, prefix_caching: false, static_batching: true, ..Default::default() };
    assert_eq!(solo, run_all(&mut Engine::new(Model::random(Config::test(), 5), cfg), &reqs));
}

#[test]
fn prefix_cache_skips_shared_prefill() {
    let mut rng = Rng::new(4);
    let sys = prompt(&mut rng, 64);
    let cfg = EngineConfig { block_size: 16, num_blocks: 64, ..Default::default() };
    let mut engine = Engine::new(Model::random(Config::test(), 6), cfg);
    let mut a = sys.clone();
    a.extend([65, 66, 67]);
    let mut b = sys.clone();
    b.extend([97, 98]);
    run_all(&mut engine, &[(a, greedy(4))]);
    engine.add(b, greedy(4)).unwrap();
    let mut cached = None;
    while engine.has_work() {
        for ev in engine.step() {
            if let Event::Done { stats, .. } = ev {
                cached = Some(stats.cached_tokens);
            }
        }
    }
    assert_eq!(cached, Some(64));
}

#[test]
fn rejects_oversized_requests() {
    let cfg = EngineConfig { block_size: 16, num_blocks: 4, max_model_len: 1000, ..Default::default() };
    let mut engine = Engine::new(Model::random(Config::test(), 1), cfg);
    assert!(engine.add(vec![BOS; 60], greedy(10)).is_err()); // 70 tokens > 64 slots
    assert!(engine.add(vec![], greedy(10)).is_err());
    assert!(engine.add(vec![BOS; 10], greedy(10)).is_ok());
    assert!(engine.abort(1));
    assert!(!engine.has_work());
}

#[test]
fn json_roundtrip_and_utf8_stream() {
    let v = json::parse(r#"{"prompt":"hé\n\"x\" 😀","n":[1,-2.5e3,true,null],"o":{}}"#).unwrap();
    let s = v.get("prompt").unwrap().as_str().unwrap();
    assert_eq!(s, "hé\n\"x\" 😀");
    assert_eq!(json::parse(&json::quote(s)).unwrap().as_str(), Some(s));
    assert!(json::parse("{\"a\":}").is_err());
    let mut d = Utf8Stream::default();
    let out: String = tokenizer::encode("héllo 😀").into_iter().map(|t| d.push(t)).collect();
    assert_eq!(out, "héllo 😀");
}
