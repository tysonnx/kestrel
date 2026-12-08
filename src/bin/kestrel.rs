use kestrel::engine::{Engine, EngineConfig};
use kestrel::model::{Config, Model};

fn arg<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map(|v| v.parse().unwrap_or_else(|_| panic!("bad value for {name}")))
        .unwrap_or(default)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!(
            "kestrel: llm serving engine\n\n\
             --addr ADDR                listen address        [127.0.0.1:8080]\n\
             --model tiny|small         model size            [tiny]\n\
             --seed N                   weight seed           [42]\n\
             --block-size N             tokens per KV block   [16]\n\
             --blocks N                 KV blocks             [4096]\n\
             --max-batched-tokens N     token budget per step [512]\n\
             --max-seqs N               concurrent sequences  [64]\n\
             --max-model-len N          context limit         [2048]\n\
             --no-prefix-cache          disable prefix caching"
        );
        return;
    }
    let model_name: String = arg(&args, "--model", "tiny".to_string());
    let cfg = Config::by_name(&model_name).unwrap_or_else(|| panic!("unknown model {model_name}"));
    let ecfg = EngineConfig {
        block_size: arg(&args, "--block-size", 16),
        num_blocks: arg(&args, "--blocks", 4096),
        max_batched_tokens: arg(&args, "--max-batched-tokens", 512),
        max_seqs: arg(&args, "--max-seqs", 64),
        max_model_len: arg(&args, "--max-model-len", 2048),
        prefix_caching: !args.iter().any(|a| a == "--no-prefix-cache"),
        static_batching: false,
    };
    let addr: String = arg(&args, "--addr", "127.0.0.1:8080".to_string());
    let params = cfg.params();
    let model = Model::random(cfg, arg(&args, "--seed", 42));
    let engine = Engine::new(model, ecfg.clone());
    eprintln!(
        "model kestrel-{model_name}: {:.1}M params | kv cache: {} blocks x {} tokens = {} tokens, {:.1} MiB | budget {} tok/step, {} seqs",
        params as f64 / 1e6,
        ecfg.num_blocks,
        ecfg.block_size,
        ecfg.num_blocks * ecfg.block_size,
        engine.kv_bytes() as f64 / (1 << 20) as f64,
        ecfg.max_batched_tokens,
        ecfg.max_seqs
    );
    if let Err(e) = kestrel::server::serve(engine, &addr, &format!("kestrel-{model_name}")) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
