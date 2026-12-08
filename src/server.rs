//! HTTP/1.1 front end. One thread per connection; a single engine thread owns the
//! `Engine` and is fed over a channel, so the scheduler never takes a lock.
//!
//! Routes:
//! - `POST /v1/completions`  OpenAI-compatible, `"stream": true` gives server-sent events
//! - `GET  /v1/models`
//! - `GET  /health`
//! - `GET  /metrics`         Prometheus text format
//!
//! A client that disconnects mid-stream is detected on the next token send and its
//! sequence is aborted, which frees its KV blocks immediately.

use crate::engine::{Engine, Event, Metrics};
use crate::json::{self, quote, Value};
use crate::sampler::SamplingParams;
use crate::tokenizer::{self, Utf8Stream};
use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_BODY: usize = 1 << 20;

pub struct Submit {
    pub prompt: Vec<u32>,
    pub params: SamplingParams,
    pub reply: Sender<Reply>,
}

pub enum Reply {
    Rejected(String),
    Event(Event),
}

#[derive(Clone)]
struct Shared {
    tx: Sender<Submit>,
    metrics: Arc<Mutex<Metrics>>,
    model_name: Arc<String>,
}

pub fn serve(engine: Engine, addr: &str, model_name: &str) -> io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    let (tx, rx) = channel::<Submit>();
    let metrics = Arc::new(Mutex::new(engine.metrics.clone()));
    {
        let metrics = metrics.clone();
        thread::Builder::new().name("engine".into()).spawn(move || engine_loop(engine, rx, metrics))?;
    }
    let shared = Shared { tx, metrics, model_name: Arc::new(model_name.to_string()) };
    eprintln!("kestrel listening on http://{addr}");
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let shared = shared.clone();
        thread::spawn(move || {
            let _ = handle(stream, &shared);
        });
    }
    Ok(())
}

fn engine_loop(mut engine: Engine, rx: Receiver<Submit>, metrics: Arc<Mutex<Metrics>>) {
    let mut subs: HashMap<u64, Sender<Reply>> = HashMap::new();
    let admit = |engine: &mut Engine, subs: &mut HashMap<u64, Sender<Reply>>, s: Submit| match engine.add(s.prompt, s.params) {
        Ok(id) => {
            subs.insert(id, s.reply);
        }
        Err(e) => {
            let _ = s.reply.send(Reply::Rejected(e));
        }
    };
    loop {
        if !engine.has_work() {
            *metrics.lock().unwrap() = engine.metrics.clone();
            match rx.recv() {
                Ok(s) => admit(&mut engine, &mut subs, s),
                Err(_) => return,
            }
        }
        while let Ok(s) = rx.try_recv() {
            admit(&mut engine, &mut subs, s);
        }
        for ev in engine.step() {
            let (id, done) = match &ev {
                Event::Token { id, .. } => (*id, false),
                Event::Done { id, .. } => (*id, true),
            };
            let delivered = subs.get(&id).is_some_and(|t| t.send(Reply::Event(ev)).is_ok());
            if done {
                subs.remove(&id);
            } else if !delivered {
                subs.remove(&id);
                engine.abort(id);
            }
        }
        *metrics.lock().unwrap() = engine.metrics.clone();
    }
}

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_request(stream: &TcpStream) -> io::Result<Request> {
    let mut r = BufReader::new(stream);
    let mut line = String::new();
    r.read_line(&mut line)?;
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").split('?').next().unwrap_or("").to_string();
    let mut len = 0usize;
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                len = v.trim().parse().map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad content-length"))?;
            }
        }
    }
    if len > MAX_BODY {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "body too large"));
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body)?;
    Ok(Request { method, path, body })
}

fn respond(s: &mut TcpStream, code: u16, ctype: &str, body: &str) -> io::Result<()> {
    let reason = match code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Internal Server Error",
    };
    write!(s, "HTTP/1.1 {code} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())?;
    s.flush()
}

fn error_json(msg: &str) -> String {
    format!("{{\"error\":{{\"message\":{},\"type\":\"invalid_request_error\"}}}}", quote(msg))
}

fn handle(mut stream: TcpStream, sh: &Shared) -> io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    stream.set_nodelay(true)?;
    let req = match read_request(&stream) {
        Ok(r) => r,
        Err(e) => return respond(&mut stream, 400, "application/json", &error_json(&e.to_string())),
    };
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => respond(&mut stream, 200, "application/json", "{\"status\":\"ok\"}"),
        ("GET", "/metrics") => {
            let m = sh.metrics.lock().unwrap().clone();
            respond(&mut stream, 200, "text/plain; version=0.0.4", &prometheus(&m))
        }
        ("GET", "/v1/models") => {
            let body = format!("{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"owned_by\":\"kestrel\"}}]}}", quote(&sh.model_name));
            respond(&mut stream, 200, "application/json", &body)
        }
        ("POST", "/v1/completions") => completions(&mut stream, &req.body, sh),
        _ => respond(&mut stream, 404, "application/json", &error_json("not found")),
    }
}

fn parse_params(v: &Value) -> Result<(String, SamplingParams, bool), String> {
    let prompt = v.get("prompt").and_then(Value::as_str).ok_or("\"prompt\" (string) is required")?.to_string();
    let num = |k: &str| v.get(k).and_then(Value::as_f64);
    let seed = num("seed").map(|s| s as u64).unwrap_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64);
    let p = SamplingParams {
        max_tokens: num("max_tokens").unwrap_or(64.0).max(0.0) as usize,
        temperature: num("temperature").unwrap_or(1.0) as f32,
        top_k: num("top_k").unwrap_or(0.0).max(0.0) as usize,
        top_p: num("top_p").unwrap_or(1.0).clamp(0.0, 1.0) as f32,
        seed,
        stop_on_eos: !v.get("ignore_eos").and_then(Value::as_bool).unwrap_or(false),
    };
    let stream = v.get("stream").and_then(Value::as_bool).unwrap_or(false);
    Ok((prompt, p, stream))
}

fn completions(stream: &mut TcpStream, body: &[u8], sh: &Shared) -> io::Result<()> {
    let parsed = std::str::from_utf8(body).map_err(|e| e.to_string()).and_then(json::parse).and_then(|v| parse_params(&v));
    let (prompt, params, streaming) = match parsed {
        Ok(x) => x,
        Err(e) => return respond(stream, 400, "application/json", &error_json(&e)),
    };
    let (rtx, rrx) = channel();
    if sh.tx.send(Submit { prompt: tokenizer::encode(&prompt), params, reply: rtx }).is_err() {
        return respond(stream, 500, "application/json", &error_json("engine stopped"));
    }
    let created = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
    let model = quote(&sh.model_name);
    let first = match rrx.recv() {
        Ok(Reply::Rejected(e)) => return respond(stream, 400, "application/json", &error_json(&e)),
        Ok(Reply::Event(ev)) => ev,
        Err(_) => return respond(stream, 500, "application/json", &error_json("engine dropped request")),
    };
    let id = match &first {
        Event::Token { id, .. } | Event::Done { id, .. } => format!("cmpl-{id}"),
    };
    let events = std::iter::once(first).chain(rrx.iter().filter_map(|r| match r {
        Reply::Event(e) => Some(e),
        Reply::Rejected(_) => None,
    }));

    if !streaming {
        for ev in events {
            if let Event::Done { reason, tokens, stats, .. } = ev {
                let body = format!(
                    "{{\"id\":\"{id}\",\"object\":\"text_completion\",\"created\":{created},\"model\":{model},\
                     \"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":\"{}\"}}],\
                     \"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"cached_tokens\":{}}},\
                     \"timings\":{{\"ttft_ms\":{:.2},\"total_ms\":{:.2},\"preemptions\":{}}}}}",
                    quote(&tokenizer::decode(&tokens)),
                    reason.as_str(),
                    stats.prompt_tokens,
                    stats.completion_tokens,
                    stats.prompt_tokens + stats.completion_tokens,
                    stats.cached_tokens,
                    stats.ttft.as_secs_f64() * 1e3,
                    stats.e2e.as_secs_f64() * 1e3,
                    stats.preemptions,
                );
                return respond(stream, 200, "application/json", &body);
            }
        }
        return respond(stream, 500, "application/json", &error_json("engine dropped request"));
    }

    write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
    let mut dec = Utf8Stream::default();
    let chunk = |text: &str, finish: &str, extra: &str| {
        format!(
            "data: {{\"id\":\"{id}\",\"object\":\"text_completion\",\"created\":{created},\"model\":{model},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":{finish}}}]{extra}}}\n\n",
            quote(text)
        )
    };
    for ev in events {
        match ev {
            Event::Token { token, .. } => {
                let text = dec.push(token);
                if !text.is_empty() {
                    stream.write_all(chunk(&text, "null", "").as_bytes())?;
                    stream.flush()?;
                }
            }
            Event::Done { reason, stats, .. } => {
                let usage = format!(
                    ",\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"cached_tokens\":{},\"ttft_ms\":{:.2},\"total_ms\":{:.2}}}",
                    stats.prompt_tokens,
                    stats.completion_tokens,
                    stats.cached_tokens,
                    stats.ttft.as_secs_f64() * 1e3,
                    stats.e2e.as_secs_f64() * 1e3
                );
                let tail = dec.flush();
                stream.write_all(chunk(&tail, &format!("\"{}\"", reason.as_str()), &usage).as_bytes())?;
                stream.write_all(b"data: [DONE]\n\n")?;
                return stream.flush();
            }
        }
    }
    Ok(())
}

pub fn prometheus(m: &Metrics) -> String {
    let mut o = String::new();
    let mut put = |name: &str, kind: &str, help: &str, v: String| {
        o.push_str(&format!("# HELP kestrel_{name} {help}\n# TYPE kestrel_{name} {kind}\nkestrel_{name} {v}\n"));
    };
    put("requests_total", "counter", "Requests received.", m.requests_total.to_string());
    put("requests_rejected_total", "counter", "Requests rejected at admission.", m.requests_rejected.to_string());
    put("requests_finished_total", "counter", "Requests completed.", m.requests_finished.to_string());
    put("requests_aborted_total", "counter", "Requests aborted (client gone).", m.requests_aborted.to_string());
    put("prompt_tokens_total", "counter", "Prompt tokens received.", m.prompt_tokens.to_string());
    put("generated_tokens_total", "counter", "Tokens generated.", m.generated_tokens.to_string());
    put("computed_tokens_total", "counter", "Tokens run through the model (prefill + decode + recompute).", m.computed_tokens.to_string());
    put("prefix_cache_hit_tokens_total", "counter", "Prompt tokens served from the prefix cache.", m.cached_prompt_tokens.to_string());
    put("preemptions_total", "counter", "Sequences preempted for KV memory.", m.preemptions.to_string());
    put("cache_evictions_total", "counter", "Cached prefix blocks evicted.", m.cache_evictions.to_string());
    put("steps_total", "counter", "Engine steps.", m.steps.to_string());
    put("step_seconds_total", "counter", "Time spent in engine steps.", format!("{:.6}", m.step_seconds));
    put("running", "gauge", "Running sequences.", m.running.to_string());
    put("waiting", "gauge", "Queued sequences.", m.waiting.to_string());
    put("kv_blocks_total", "gauge", "KV cache blocks.", m.blocks_total.to_string());
    put("kv_blocks_free", "gauge", "Allocatable KV blocks (incl. evictable cached).", m.blocks_free.to_string());
    put("kv_blocks_cached", "gauge", "Blocks registered in the prefix cache.", m.blocks_cached.to_string());
    put("last_batch_tokens", "gauge", "Tokens in the most recent step.", m.last_batch_tokens.to_string());
    o
}
