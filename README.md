# kestrel

zero-dependency llm serving engine in rust. continuous batching, paged attention, chunked prefill, prefix caching, preemption, openai-compatible streaming api. no crates, just `std`.

qinfer answers "how fast can one sequence go". kestrel answers the serving question: what happens when 64 requests show up at once and the kv cache doesn't fit them all.

```
                    ┌──────────────────── engine thread (owns everything, no locks) ───────────────────┐
 http/sse  ──mpsc──▶│ waiting ─admit─▶ running ──▶ ragged batch ──▶ forward ──▶ sample ──▶ events ────│──▶ clients
 conn threads       │   ▲    prefix-cache match       ≤ budget tok    paged attn     per-seq rng         │
                    │   └──────── preempt (free blocks, recompute later) ◀── out of kv blocks          │
                    │                          block manager: refcounts · lru · hash-chained prefixes  │
                    └──────────────────────────────────────────────────────────────────────────────────┘
```

## numbers

same workload replayed against three configs: 64 requests, poisson 6 req/s, 256-token shared system prompt + 32–256 unique tokens, 16–160 output tokens, greedy. 16-thread laptop cpu, `kestrel-tiny` (2.9M params).

| config | wall s | gen tok/s | ttft p50 ms | ttft p99 ms | e2e p50 ms | e2e p99 ms | prefix hit | tokens computed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| static batching | 33.7 | 181 | 7405 | 17114 | 17439 | 26347 | 0% | 31285 |
| continuous batching | 26.3 | 233 | 1754 | 10368 | 15140 | 20645 | 0% | 31285 |
| continuous + prefix cache | 22.3 | 274 | **243** | 5992 | 11454 | 15242 | 64% | **15157** |

- continuous batching: ttft p50 **4.2× lower** than static. new requests join the next step instead of waiting for the slowest member of the batch to finish.
- prefix cache: another **7× on ttft p50**, and the model does **52% less work**. 64% of all prompt tokens never touch the model.
- single-stream decode: ~2.6 ms/token.

reproduce: `cargo run --release --bin kestrel-bench` (flags: `--requests --rate --shared-prefix --blocks --max-seqs --max-batched-tokens --model`).

## how it works

**paged kv cache** ([src/model.rs](src/model.rs), [src/block.rs](src/block.rs)). kv lives in a pool of fixed 16-token blocks. each sequence has a block table; position `p` is at `table[p/16]`, slot `p%16`. no per-sequence max-length reservation, no fragmentation. attention walks the block table with a single-pass online softmax, so there's no score buffer and no contiguous kv copy.

**ragged batches.** one forward pass takes any mix of prefill chunks and single-token decodes, each at its own position. no padding. weights are `[out, in]` so each output is one contiguous dot product. a row's result never depends on what else is in the batch.

**scheduler** ([src/engine.rs](src/engine.rs)). every step has a token budget (`--max-batched-tokens`).
1. running sequences first. decode = 1 token, unfinished prefill = `min(remaining, budget)` (chunked prefill, so a 2k-token prompt can't stall everyone's decode).
2. if a sequence needs a block and none are free, preempt the most recently admitted sequence: free its blocks, push it to the front of the queue, recompute later. recompute beats swapping when prefill is cheap relative to pcie/disk, and it often hits its own cached prefix anyway.
3. admit waiting requests fcfs while budget, `max_seqs` and blocks allow.

**prefix cache.** a full block is registered under `fnv(parent_hash, tokens)`, so a hash identifies the whole prefix up to that block, not just its 16 tokens. admission walks the prompt block by block and takes refs on matches. freed blocks keep their hash and stay reusable until the allocator needs them: uncached blocks go to the front of the free list, cached ones to the back (lru). the last prompt token is always recomputed because it has to produce logits.

**determinism invariant.** with greedy sampling, a request's output is bitwise identical whether it ran alone, in a batch, split into chunks, preempted and recomputed, or served from the prefix cache. sampling rng is per-request. this is the main test.

**server** ([src/server.rs](src/server.rs)). one engine thread owns the engine and gets requests over an mpsc channel, so the scheduler never takes a lock. connections are thread-per-request. if a client disconnects mid-stream, the next token send fails and the sequence is aborted, freeing its blocks right away.

## run

```sh
cargo run --release --bin kestrel -- --addr 127.0.0.1:8080 --blocks 4096 --max-batched-tokens 512

curl localhost:8080/v1/completions -d '{"prompt":"hello","max_tokens":32,"temperature":0.8,"top_p":0.95,"seed":1}'
curl -N localhost:8080/v1/completions -d '{"prompt":"hello","max_tokens":32,"stream":true}'
curl localhost:8080/metrics
```

endpoints: `POST /v1/completions` (openai shape, sse with `stream:true`, plus `usage.cached_tokens` and `timings`), `GET /v1/models`, `GET /health`, `GET /metrics` (prometheus: queue depth, kv blocks free/cached, prefix hits, preemptions, evictions, step time).

**the weights are random.** output text is noise on purpose: this repo is the serving engine, and the model sits behind `Model::forward(kv, chunks)`. real weights are the next milestone (below).

## tests

```sh
cargo test --release
```

- chunked paged forward over scattered physical blocks vs an unpaged two-pass-softmax reference (max abs err < 1e-3)
- a sequence's logits are bitwise identical alone vs in a ragged batch
- block manager: refcounts, cached-block revival, lru eviction order
- **end-to-end invariant**: 12 mixed greedy/sampled requests through a 40-block cache with 24-token steps (forces preemption and prefix hits, both asserted) match one-at-a-time execution exactly, and all blocks come back
- prefix cache skips exactly the shared full blocks
- admission rejects requests that can never fit
- json parser (escapes, surrogate pairs), streaming utf-8 decoder

## layout

```
src/tensor.rs     dot, matmul, rmsnorm, rope
src/model.rs      llama decoder (gqa, rope, swiglu), paged kv, paged attention, reference forward
src/block.rs      block allocator + prefix cache
src/engine.rs     scheduler: budget, chunked prefill, preemption, completion
src/sampler.rs    greedy / temperature / top-k / top-p, splitmix64
src/server.rs     http/1.1, sse, prometheus
src/json.rs       parser + escaper
src/bin/          kestrel (server), kestrel-bench
```

## next

- [ ] real weights: safetensors (bf16→f32) + byte-level bpe for llama-family models (smollm2-135m first), checked against reference logits
- [ ] persistent worker pool instead of per-op scoped threads
- [ ] cuda paged-attention kernel behind the same `ChunkRef` interface
- [ ] speculative decoding (draft model, batched verify, rejection sampling)
- [ ] int8 / q4 weights, reuse qinfer kernels via c abi
- [ ] kv offload tier via kvpage (cold prefixes to disk instead of evicting)
- [ ] tensor parallel workers via tpar

## license

mit
