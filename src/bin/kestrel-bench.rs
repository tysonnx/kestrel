//! Replays one synthetic workload (Poisson arrivals, a shared system prompt plus a
//! unique tail per request, varied output lengths) against several engine configs
//! and reports throughput and latency percentiles.

use kestrel::engine::{Engine, EngineConfig, Event};
use kestrel::model::{Config, Model};
use kestrel::sampler::{Rng, SamplingParams};
use kestrel::tokenizer::BOS;
use std::time::{Duration, Instant};

fn arg<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map(|v| v.parse().unwrap_or_else(|_| panic!("bad value for {name}")))
        .unwrap_or(default)
}

struct Req {
    arrival: f64,
    prompt: Vec<u32>,
    max_tokens: usize,
}

fn workload(n: usize, rate: f64, shared: usize, seed: u64) -> Vec<Req> {
    let mut rng = Rng::new(seed);
    let system: Vec<u32> = std::iter::once(BOS).chain((1..shared).map(|_| 32 + rng.below(95) as u32)).collect();
    let mut t = 0.0;
    (0..n)
        .map(|_| {
            if rate.is_finite() {
                t += -(1.0 - rng.f32() as f64).max(1e-9).ln() / rate;
            }
            let tail = 32 + rng.below(225);
            let mut prompt = if shared > 0 { system.clone() } else { vec![BOS] };
            prompt.extend((0..tail).map(|_| 32 + rng.below(95) as u32));
            Req { arrival: t, prompt, max_tokens: 16 + rng.below(145) }
        })
        .collect()
}

struct Report {
    name: String,
    wall: f64,
    gen_tokens: usize,
    ttft: Vec<f64>,
    e2e: Vec<f64>,
    tpot: Vec<f64>,
    preemptions: u64,
    computed: u64,
    cached: u64,
    prompt: u64,
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() as f64 - 1.0) * p).round() as usize]
}

fn run(name: &str, mcfg: &Config, seed: u64, ecfg: EngineConfig, reqs: &[Req]) -> Report {
    let mut engine = Engine::new(Model::random(mcfg.clone(), seed), ecfg);
    let mut rep = Report { name: name.into(), wall: 0.0, gen_tokens: 0, ttft: vec![], e2e: vec![], tpot: vec![], preemptions: 0, computed: 0, cached: 0, prompt: 0 };
    let start = Instant::now();
    let (mut next, mut done) = (0, 0);
    while done < reqs.len() {
        let now = start.elapsed().as_secs_f64();
        while next < reqs.len() && reqs[next].arrival <= now {
            let r = &reqs[next];
            let p = SamplingParams { max_tokens: r.max_tokens, temperature: 0.0, stop_on_eos: false, ..Default::default() };
            engine.add(r.prompt.clone(), p).expect("request rejected");
            next += 1;
        }
        if !engine.has_work() {
            std::thread::sleep(Duration::from_secs_f64((reqs[next].arrival - now).max(0.0)));
            continue;
        }
        for ev in engine.step() {
            if let Event::Done { stats, .. } = ev {
                done += 1;
                rep.gen_tokens += stats.completion_tokens;
                let (ttft, e2e) = (stats.ttft.as_secs_f64(), stats.e2e.as_secs_f64());
                rep.ttft.push(ttft * 1e3);
                rep.e2e.push(e2e * 1e3);
                if stats.completion_tokens > 1 {
                    rep.tpot.push((e2e - ttft) * 1e3 / (stats.completion_tokens - 1) as f64);
                }
            }
        }
    }
    rep.wall = start.elapsed().as_secs_f64();
    let m = &engine.metrics;
    (rep.preemptions, rep.computed, rep.cached, rep.prompt) = (m.preemptions, m.computed_tokens, m.cached_prompt_tokens, m.prompt_tokens);
    rep
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n: usize = arg(&args, "--requests", 64);
    let rate: f64 = arg(&args, "--rate", 6.0);
    let shared: usize = arg(&args, "--shared-prefix", 256);
    let model_name: String = arg(&args, "--model", "tiny".to_string());
    let blocks: usize = arg(&args, "--blocks", 1024);
    let max_seqs: usize = arg(&args, "--max-seqs", 32);
    let budget: usize = arg(&args, "--max-batched-tokens", 512);
    let seed: u64 = arg(&args, "--seed", 7);
    let mcfg = Config::by_name(&model_name).expect("unknown model");
    let reqs = workload(n, rate, shared, seed);
    let ptoks: usize = reqs.iter().map(|r| r.prompt.len()).sum();
    let otoks: usize = reqs.iter().map(|r| r.max_tokens).sum();
    println!(
        "workload: {n} requests, poisson {rate} req/s, {shared}-token shared prefix, {ptoks} prompt + {otoks} output tokens\n\
         model kestrel-{model_name} ({:.1}M params), {blocks} KV blocks x 16, max_seqs {max_seqs}, budget {budget} tok/step, {} threads\n",
        mcfg.params() as f64 / 1e6,
        kestrel::tensor::threads()
    );
    let base = EngineConfig { block_size: 16, num_blocks: blocks, max_batched_tokens: budget, max_seqs, max_model_len: 4096, prefix_caching: false, static_batching: false };
    let configs = [
        ("static batching", EngineConfig { static_batching: true, ..base.clone() }),
        ("continuous batching", base.clone()),
        ("continuous + prefix cache", EngineConfig { prefix_caching: true, ..base.clone() }),
    ];
    let mut reports = Vec::new();
    for (name, c) in configs {
        eprint!("running {name}... ");
        let r = run(name, &mcfg, 42, c, &reqs);
        eprintln!("{:.1}s", r.wall);
        reports.push(r);
    }
    println!("| config | wall s | gen tok/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | E2E p50 ms | E2E p99 ms | prefix hit | tokens computed | preempt |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for r in &mut reports {
        println!(
            "| {} | {:.2} | {:.0} | {:.0} | {:.0} | {:.1} | {:.0} | {:.0} | {:.0}% | {} | {} |",
            r.name,
            r.wall,
            r.gen_tokens as f64 / r.wall,
            pct(&mut r.ttft, 0.5),
            pct(&mut r.ttft, 0.99),
            pct(&mut r.tpot, 0.5),
            pct(&mut r.e2e, 0.5),
            pct(&mut r.e2e, 0.99),
            100.0 * r.cached as f64 / r.prompt.max(1) as f64,
            r.computed,
            r.preemptions
        );
    }
}
