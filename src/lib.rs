//! kestrel: a zero-dependency LLM serving engine.
//!
//! Layers, bottom to top:
//! - [`tensor`]    dot / matmul / rmsnorm primitives, scoped-thread parallelism
//! - [`model`]     llama-style decoder (GQA, RoPE, SwiGLU) reading K/V through block tables
//! - [`block`]     KV block allocator: refcounts, LRU free list, hash-chained prefix cache
//! - [`engine`]    continuous-batching scheduler: chunked prefill, token budget, preemption
//! - [`sampler`]   greedy / temperature / top-k / top-p with per-request seeded RNG
//! - [`server`]    HTTP/1.1 + SSE, OpenAI-compatible `/v1/completions`, Prometheus `/metrics`

pub mod block;
pub mod engine;
pub mod json;
pub mod model;
pub mod sampler;
pub mod server;
pub mod tensor;
pub mod tokenizer;
