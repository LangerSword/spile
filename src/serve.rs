//! Minimal HTTP serving for Qwen4 checkpoints: `GET /health` and
//! `POST /completion`, shaped after llama.cpp's server so the same curl
//! commands work against either engine. One request at a time (the model
//! state is per-request; generation itself is sequential anyway), greedy
//! unless `temperature > 0`. CPU by default; `SPILE_GPU_MB`,
//! `SPILE_CUDA_MB`, `SPILE_CUDA_DELTA_MB`, `SPILE_KV` and `SPILE_KV_MB`
//! behave exactly as in the CLI generation paths.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::time::Instant;

use crate::gguf::GgufFile;
use crate::ops::{sample, Rng, Sampler};
use crate::qwen4::block::{self, ModelState};
use crate::qwen4::Qwen4Model;
use crate::tokenizer::Tokenizer;

pub struct Cfg {
    host: String,
    port: u16,
    ctx: usize,
    cache_mb: usize,
}

fn parse_args(args: &[String]) -> Result<(Cfg, std::path::PathBuf), String> {
    let mut cfg = Cfg {
        host: "0.0.0.0".into(),
        port: 8080,
        ctx: 8192,
        cache_mb: 1024,
    };
    let mut path: Option<std::path::PathBuf> = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--host" => cfg.host = it.next().ok_or("missing --host value")?.clone(),
            "--port" => {
                cfg.port = it
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or("invalid --port")?
            }
            "--ctx" => {
                cfg.ctx = it
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or("invalid --ctx")?
            }
            "--expert-cache-mb" => {
                cfg.cache_mb = it
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or("invalid --expert-cache-mb")?
            }
            other if !other.starts_with('-') => path = Some(std::path::PathBuf::from(other)),
            other => return Err(format!("unknown flag {other}")),
        }
    }
    let path = path.ok_or("missing model path")?;
    if cfg.ctx == 0 {
        return Err("--ctx must be positive".into());
    }
    Ok((cfg, path))
}

fn env_mb(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .and_then(|v| v.checked_mul(1 << 20))
        .filter(|&v| v > 0)
}

struct Shared {
    model: Qwen4Model,
    tok: Tokenizer,
    ctx: usize,
    cache_bytes: usize,
    half: bool,
    /// Serializes generation; health/probe routes bypass it so a long
    /// generation never makes the server look dead to monitors.
    gen_lock: std::sync::Mutex<()>,
}

/// Serve forever. Returns only on a bind/accept failure.
pub fn run(path: &Path, cfg: &Cfg) -> Result<(), Box<dyn std::error::Error>> {
    let file = GgufFile::open(path)?;
    let g = file.parse()?;
    let mut model = Qwen4Model::load(&g, Some(file.mapping()))?;
    let tok = Tokenizer::from_gguf(&g).ok_or("model has no tokenizer")?;
    if let Some(budget) = env_mb("SPILE_GPU_MB") {
        if let Err(e) = model.output.offload(budget) {
            eprintln!("GPU unavailable: {e}; using CPU");
        }
    }
    if let Some(budget) = env_mb("SPILE_CUDA_MB") {
        if let Err(e) = model.output.offload_cuda(budget) {
            eprintln!("CUDA unavailable: {e}; using CPU");
        }
    }
    let half = std::env::var("SPILE_KV").as_deref() == Ok("f16");
    let limit = std::env::var("SPILE_KV_MB")
        .unwrap_or_else(|_| "2048".into())
        .parse::<usize>()?
        .checked_mul(1 << 20)
        .ok_or("KV budget overflow")?;
    let kv_bytes = ModelState::kv_bytes_with_mtp(&model.cfg, cfg.ctx, half, false)
        .ok_or("KV size overflow")?;
    if kv_bytes > limit {
        return Err(format!(
            "KV needs {kv_bytes} bytes for {} positions; raise SPILE_KV_MB or lower --ctx",
            cfg.ctx
        )
        .into());
    }
    let cache_bytes = cfg
        .cache_mb
        .checked_mul(1 << 20)
        .ok_or("expert cache size overflow")?;
    let listener = TcpListener::bind((cfg.host.as_str(), cfg.port))?;
    eprintln!(
        "spile serve: {} listening on {}:{} ctx={} kv={} bytes expert_cache={} MiB",
        path.display(),
        cfg.host,
        cfg.port,
        cfg.ctx,
        kv_bytes,
        cfg.cache_mb
    );
    let shared = std::sync::Arc::new(Shared {
        model,
        tok,
        ctx: cfg.ctx,
        cache_bytes,
        half,
        gen_lock: std::sync::Mutex::new(()),
    });
    for stream in listener.incoming() {
        match stream {
            Ok(mut s) => {
                let shared = std::sync::Arc::clone(&shared);
                std::thread::spawn(move || {
                    if let Err(e) = handle(&mut s, &shared) {
                        eprintln!("serve: request failed: {e}");
                        let _ = respond(
                            &mut s,
                            "500 Internal Server Error",
                            &json_error(&e.to_string()),
                        );
                    }
                });
            }
            Err(e) => eprintln!("serve: accept failed: {e}"),
        }
    }
    Ok(())
}

fn handle(s: &mut TcpStream, sh: &Shared) -> Result<(), Box<dyn std::error::Error>> {
    s.set_read_timeout(Some(std::time::Duration::from_secs(120)))
        .ok();
    let Some((head, body)) = read_request(s) else {
        return respond(s, "400 Bad Request", &json_error("bad request"));
    };
    let mut parts = head.split_whitespace();
    let method = parts.next().unwrap_or("");
    let route = parts.next().unwrap_or("");
    eprintln!("serve: {method} {route} ({} body bytes)", body.len());
    let model = &sh.model;
    let tok = &sh.tok;
    let _gen_guard = if method == "POST" {
        Some(sh.gen_lock.lock().unwrap_or_else(|p| p.into_inner()))
    } else {
        None
    };
    match (method, route) {
        ("GET", "/health") => respond(s, "200 OK", "{\"status\":\"ok\"}"),
        ("GET", "/v1/models") => respond(
            s,
            "200 OK",
            "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4-local\",\"object\":\"model\",\"owned_by\":\"spile\"}]}",
        ),
        ("GET", "/slots") => {
            let busy = sh.gen_lock.try_lock().is_err();
            respond(
                s,
                "200 OK",
                &format!(
                    "[{{\"id\":0,\"n_ctx\":{},\"is_processing\":{},\"task_id\":0}}]",
                    sh.ctx,
                    if busy { "true" } else { "false" }
                ),
            )
        }
        ("GET", "/props") => respond(
            s,
            "200 OK",
            &format!(
                "{{\"default_generation_settings\":{{\"n_ctx\":{}}},\"total_slots\":1}}",
                sh.ctx
            ),
        ),
        ("GET", "/version") => respond(s, "200 OK", "{\"version\":\"spile-0.1.0\"}"),
        ("GET", "/api/tags") => {
            respond(s, "200 OK", "{\"models\":[{\"name\":\"qwen4-local\"}]}")
        }
        ("POST", "/v1/chat/completions") => {
            chat(s, model, tok, sh.ctx, sh.cache_bytes, sh.half, &body)
        }
        ("POST", "/completion") => match completion_args(&body) {
            Ok((prompt, n_req, sampler)) => {
                let tokens = tok.encode(&prompt, false);
                let stop_ids: Vec<u32> = tok.eos.into_iter().collect();
                match generate(
                    model,
                    tok,
                    sh.ctx,
                    sh.cache_bytes,
                    sh.half,
                    tokens,
                    n_req,
                    sampler,
                    &stop_ids,
                ) {
                    Ok((content, n, secs, _)) => {
                        let body = format!(
                            "{{\"content\":\"{}\",\"timings\":{{\"predicted_n\":{n},\"predicted_ms\":{:.1},\"predicted_per_second\":{:.2}}}}}",
                            json_escape(&content),
                            secs * 1e3,
                            n as f64 / secs.max(1e-9)
                        );
                        respond(s, "200 OK", &body)
                    }
                    Err(e) => respond(s, "400 Bad Request", &json_error(&e)),
                }
            }
            Err(e) => respond(s, "400 Bad Request", &json_error(&e)),
        },
        _ => respond(s, "404 Not Found", &json_error("not found")),
    }
}

#[allow(clippy::too_many_arguments)]
fn generate(
    model: &Qwen4Model,
    tok: &Tokenizer,
    ctx: usize,
    cache_bytes: usize,
    half: bool,
    tokens: Vec<u32>,
    n_predict_req: usize,
    sampler: Sampler,
    stop_ids: &[u32],
) -> Result<(String, usize, f64, usize), String> {
    if tokens.is_empty() {
        return Err("empty prompt".into());
    }
    if tokens.len() >= ctx {
        return Err(format!(
            "prompt is {} tokens, context is {ctx}",
            tokens.len()
        ));
    }
    let mut n_predict = if n_predict_req == 0 {
        64
    } else {
        n_predict_req
    };
    n_predict = n_predict.min(ctx - tokens.len()).min(4096);
    let mut st = ModelState::with_kv(model, ctx, cache_bytes, half);
    #[cfg(feature = "cuda")]
    if let Some(bytes) = env_mb("SPILE_CUDA_DELTA_MB") {
        match st.offload_cuda_delta(model, bytes) {
            Ok(n) => eprintln!("CUDA DeltaNet: {n} resident layers"),
            Err(e) => eprintln!("DeltaNet on CPU: {e}"),
        }
    }
    #[cfg(not(feature = "cuda"))]
    if env_mb("SPILE_CUDA_DELTA_MB").is_some() {
        eprintln!("DeltaNet on CPU: build with --features cuda");
    }
    #[cfg(feature = "cuda")]
    if let Some(bytes) = env_mb("SPILE_CUDA_ATTN_MB") {
        match st.offload_cuda_attention(model, bytes) {
            Ok(n) => eprintln!("CUDA attention: {n} resident layers"),
            Err(e) => eprintln!("attention on CPU: {e}"),
        }
    }
    #[cfg(not(feature = "cuda"))]
    if env_mb("SPILE_CUDA_ATTN_MB").is_some() {
        eprintln!("attention on CPU: build with --features cuda");
    }
    let started = Instant::now();
    // Wall-clock cap per request: a pathological prompt must not hold the
    // generation lock (and the whole server) for hours.
    let max_secs: f64 = std::env::var("SPILE_SERVE_MAX_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(600.);
    let mut pos = 0usize;
    let mut logits: Vec<f32> = Vec::new();
    for &t in &tokens {
        if started.elapsed().as_secs_f64() > max_secs {
            break;
        }
        if pos + 1 < tokens.len() {
            block::prefill_token(model, t, pos, &mut st);
            st.check().map_err(|e| e.to_string())?;
            pos += 1;
        } else {
            logits = block::forward(model, t, pos, &mut st);
            st.check().map_err(|e| e.to_string())?;
        }
    }
    if logits.is_empty() {
        return Err("generation timed out during prefill".into());
    }
    let mut out: Vec<u8> = Vec::new();
    let mut rng = Rng::new(42);
    let mut done = 0usize;
    for _ in 0..n_predict {
        if started.elapsed().as_secs_f64() > max_secs {
            break;
        }
        let next = sample(&logits, &sampler, &mut rng) as u32;
        done += 1;
        if stop_ids.contains(&next) {
            break;
        }
        out.extend_from_slice(&tok.decode_bytes(&[next], false));
        if done == n_predict {
            break;
        }
        pos += 1;
        if pos >= ctx {
            break;
        }
        logits = block::forward(model, next, pos, &mut st);
        st.check().map_err(|e| e.to_string())?;
    }
    Ok((
        String::from_utf8_lossy(&out).into_owned(),
        done,
        started.elapsed().as_secs_f64(),
        tokens.len(),
    ))
}

fn request_sampler(body: &str) -> Sampler {
    Sampler {
        temp: json_num(body, "temperature").unwrap_or(0.) as f32,
        top_k: json_num(body, "top_k").unwrap_or(0.) as usize,
        top_p: json_num(body, "top_p").unwrap_or(1.) as f32,
    }
}

fn completion_args(body: &str) -> Result<(String, usize, Sampler), String> {
    Ok((
        json_string(body, "prompt").ok_or("missing string field prompt")?,
        json_num(body, "n_predict").unwrap_or(0.) as usize,
        request_sampler(body),
    ))
}

/// Parse a JSON string at the start of `s` (after optional whitespace),
/// returning the decoded value and the unconsumed remainder.
fn parse_json_string(s: &str) -> Option<(String, &str)> {
    let rest = s.trim_start().strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = rest.chars();
    loop {
        match chars.next()? {
            '"' => return Some((out, chars.as_str())),
            '\\' => match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'n' => out.push('\n'),
                't' => out.push('\t'),
                'r' => out.push('\r'),
                'b' => out.push('\u{8}'),
                'f' => out.push('\u{c}'),
                'u' => {
                    let mut hex = String::new();
                    for _ in 0..4 {
                        hex.push(chars.next()?);
                    }
                    out.push(char::from_u32(u32::from_str_radix(&hex, 16).ok()?)?);
                }
                other => out.push(other),
            },
            c => out.push(c),
        }
    }
}

/// Extract (role, content) pairs from a chat request body. Content may be a
/// string or an array of parts with `text` fields.
fn json_messages(body: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut rest = body;
    while let Some(rp) = rest.find("\"role\"") {
        let after = &rest[rp + 6..];
        let Some(cp) = after.find(':') else { break };
        let Some((role, _)) = parse_json_string(&after[cp + 1..]) else {
            break;
        };
        let tail = &after[cp + 1..];
        let Some(cp2) = tail.find("\"content\"") else {
            break;
        };
        let vtail = &tail[cp2 + 9..];
        let Some(cp3) = vtail.find(':') else { break };
        let v = vtail[cp3 + 1..].trim_start();
        let content = if v.starts_with('"') {
            parse_json_string(v).map(|(s, _)| s).unwrap_or_default()
        } else if v.starts_with('[') {
            let end = v.find(']').unwrap_or(v.len());
            let arr = &v[..end];
            let mut parts = Vec::new();
            let mut r = arr;
            while let Some(tp) = r.find("\"text\"") {
                let a = &r[tp + 6..];
                let Some(c2) = a.find(':') else { break };
                let Some((text, rem)) = parse_json_string(&a[c2 + 1..]) else {
                    break;
                };
                parts.push(text);
                r = rem;
            }
            parts.join("")
        } else {
            String::new()
        };
        out.push((role, content));
        rest = &tail[cp2 + 9..];
    }
    out
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn chat(
    s: &mut TcpStream,
    model: &Qwen4Model,
    tok: &Tokenizer,
    ctx: usize,
    cache_bytes: usize,
    half: bool,
    body: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let msgs = json_messages(body);
    if msgs.is_empty() {
        return respond(s, "400 Bad Request", &json_error("missing messages"));
    }
    // No chat-template application in v1: contents joined in order (a single
    // user message passes through verbatim).
    let prompt = msgs
        .iter()
        .map(|(_, c)| c.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    // ChatML assembly when the vocab carries the special tokens (the Qwen
    // template); otherwise the raw joined contents as a plain completion.
    let im_start = tok.id_for_piece("<|im_start|>");
    let im_end = tok.id_for_piece("<|im_end|>");
    let tokens: Vec<u32> = match (im_start, im_end) {
        (Some(start), Some(end)) => {
            let mut seq = Vec::new();
            for (role, content) in &msgs {
                seq.push(start);
                seq.extend(tok.encode(role, false));
                seq.extend(tok.encode("\n", false));
                seq.extend(tok.encode(content, false));
                seq.push(end);
                seq.extend(tok.encode("\n", false));
            }
            seq.push(start);
            seq.extend(tok.encode("assistant", false));
            seq.extend(tok.encode("\n", false));
            seq
        }
        _ => tok.encode(&prompt, false),
    };
    let mut stop_ids: Vec<u32> = tok.eos.into_iter().collect();
    if let Some(end) = im_end {
        if !stop_ids.contains(&end) {
            stop_ids.push(end);
        }
    }
    let n_req = json_num(body, "max_tokens")
        .or_else(|| json_num(body, "n_predict"))
        .unwrap_or(0.) as usize;
    // Chat replies are capped so one agent turn cannot monopolize the
    // single generation slot for tens of minutes (SPILE_SERVE_CHAT_MAX).
    let chat_cap: usize = std::env::var("SPILE_SERVE_CHAT_MAX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    let n_req = if n_req == 0 { 0 } else { n_req.min(chat_cap) };
    let stream = body.contains("\"stream\":true") || body.contains("\"stream\": true");
    match generate(
        model,
        tok,
        ctx,
        cache_bytes,
        half,
        tokens,
        n_req,
        request_sampler(body),
        &stop_ids,
    ) {
        Ok((content, done, _secs, ptoks)) => {
            if stream {
                stream_chat(s, &content)
            } else {
                let created = unix_now();
                let total = ptoks + done;
                let resp = format!(
                    "{{\"id\":\"chatcmpl-spile\",\"object\":\"chat.completion\",\"created\":{created},\"model\":\"qwen4-local\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{ptoks},\"completion_tokens\":{done},\"total_tokens\":{total}}}}}",
                    json_escape(&content)
                );
                respond(s, "200 OK", &resp)
            }
        }
        Err(e) => respond(s, "400 Bad Request", &json_error(&e)),
    }
}

fn stream_chat(s: &mut TcpStream, content: &str) -> Result<(), Box<dyn std::error::Error>> {
    let created = unix_now();
    let chunk = |delta: &str, finish: &str| {
        format!(
            "data: {{\"id\":\"chatcmpl-spile\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"qwen4-local\",\"choices\":[{{\"index\":0,\"delta\":{delta},\"logprobs\":null,\"finish_reason\":{finish}}}]}}\n\n"
        )
    };
    write!(
        s,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
    )?;
    write!(
        s,
        "{}",
        chunk("{\"role\":\"assistant\",\"content\":\"\"}", "null")
    )?;
    write!(
        s,
        "{}",
        chunk(
            &format!("{{\"content\":\"{}\"}}", json_escape(content)),
            "null"
        )
    )?;
    write!(s, "{}", chunk("{}", "\"stop\""))?;
    write!(s, "data: [DONE]\n\n")?;
    s.flush()?;
    Ok(())
}

fn respond(s: &mut TcpStream, code: &str, body: &str) -> Result<(), Box<dyn std::error::Error>> {
    write!(
        s,
        "HTTP/1.1 {code}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    s.flush()?;
    Ok(())
}

fn json_error(msg: &str) -> String {
    format!("{{\"error\":\"{}\"}}", json_escape(msg))
}

fn json_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn read_request(s: &mut TcpStream) -> Option<(String, String)> {
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match s.read(&mut chunk) {
            Ok(0) => return None,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(_) => return None,
        }
        if buf.len() > (16 << 20) {
            return None;
        }
        let Some(pos) = find_subslice(&buf, b"\r\n\r\n") else {
            continue;
        };
        let head = String::from_utf8_lossy(&buf[..pos]).into_owned();
        let clen: usize = head
            .lines()
            .find_map(|l| {
                let (k, v) = l.split_once(':')?;
                k.trim()
                    .eq_ignore_ascii_case("content-length")
                    .then(|| v.trim().parse().ok())
                    .flatten()
            })
            .unwrap_or(0);
        if buf.len() >= pos + 4 + clen {
            let body = String::from_utf8_lossy(&buf[pos + 4..pos + 4 + clen]).into_owned();
            return Some((head, body));
        }
    }
}

fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn json_string(body: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let at = body.find(&pat)?;
    let rest = &body[at + pat.len()..];
    let rest = rest[rest.find(':')? + 1..].trim_start();
    let mut chars = rest.chars();
    if chars.next()? != '"' {
        return None;
    }
    let mut out = String::new();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'n' => out.push('\n'),
                't' => out.push('\t'),
                'r' => out.push('\r'),
                'b' => out.push('\u{8}'),
                'f' => out.push('\u{c}'),
                'u' => {
                    let hex: String = chars.by_ref().take(4).collect();
                    out.push(char::from_u32(u32::from_str_radix(&hex, 16).ok()?)?);
                }
                other => out.push(other),
            },
            c => out.push(c),
        }
    }
    None
}

fn json_num(body: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{key}\"");
    let at = body.find(&pat)?;
    let rest = &body[at + pat.len()..];
    let rest = rest[rest.find(':')? + 1..].trim_start();
    let num: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E'))
        .collect();
    num.parse().ok()
}

/// CLI entry for `spile serve <model.gguf> [--host H] [--port P] [--ctx N]
/// [--expert-cache-mb N]`.
pub fn main(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let (cfg, path) = parse_args(args).map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    run(&path, &cfg)
}
