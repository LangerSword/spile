//! Minimal HTTP serving for Qwen4 checkpoints: `GET /health` and
//! `POST /completion`, shaped after llama.cpp's server so the same curl
//! commands work against either engine. One request at a time (the model
//! state is per-request; generation itself is sequential anyway), greedy
//! unless `temperature > 0`. CPU by default; `SPILE_GPU_MB`,
//! `SPILE_CUDA_MB`, `SPILE_CUDA_DELTA_MB`, `SPILE_KV`, `SPILE_KV_MB` and
//! `SPILE_PREFIX_MIN` behave exactly as in the CLI generation paths.
//!
//! Repeated agent turns resend a long system+tools preamble. The last prefix
//! this server prefilled is kept as a [`StateSnapshot`] and reinstated for the
//! next request that starts with the same tokens, so only the new suffix is
//! processed; `SPILE_PREFIX_MIN` (default 1024) is the shortest prefix worth
//! keeping.
//!
//! Long prefills are *checkpointed*: `SPILE_PREFILL_CHECKPOINT_TOKENS`
//! (default 1024, `0` = off, the pre-wave-22 behaviour) stores the prefix
//! snapshot every that many tokens instead of only once at the end, and the
//! timeout path stores whatever it reached. A request killed by
//! `SPILE_SERVE_MAX_SECS` therefore resumes from its furthest checkpoint
//! rather than restarting from token 0, and a longer cap (or a later turn whose
//! prompt starts the same way) picks up the progress. One slot, overwritten in
//! place: memory is unchanged (the snapshot is a full-capacity KV clone, so it
//! already cost the same before checkpoints existed).

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::time::Instant;

use crate::config::{Config, KvKind};
use crate::gguf::GgufFile;
use crate::ops::{sample, Rng, Sampler};
use crate::qwen4::block::{self, ModelState, StateSnapshot};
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

/// The prefix state this server last prefilled: the tokens it covers and the
/// sequence state right after them. Only touched by the request holding
/// `gen_lock`, so a plain `Mutex` is enough.
///
/// [`StateSnapshot`] is only as portable as the per-layer snapshots behind it:
/// a DeltaNet state clones into any fresh state, but
/// `attention::AttnCache`'s snapshot is a *rewind* record (a position, not the
/// key/value rows), so restoring one into a fresh cache is rejected by that
/// type's own assertion. `usable` records the first such rejection and turns
/// the whole cache off instead of paying for a panic per request.
struct PrefixCache {
    slot: std::sync::Mutex<Option<(Vec<u32>, StateSnapshot)>>,
    usable: std::sync::atomic::AtomicBool,
}

impl PrefixCache {
    fn new() -> Self {
        Self {
            slot: std::sync::Mutex::new(None),
            usable: std::sync::atomic::AtomicBool::new(true),
        }
    }

    /// Whether a snapshot may be offered to a fresh state at all.
    fn usable(&self) -> bool {
        self.usable.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Reinstate `snap` into `st`, returning whether `st` now sits at the
    /// snapshot's position. A rejected snapshot disables the cache: the layers
    /// themselves decide whether a capture is portable, and serve must keep
    /// answering either way.
    fn restore_into(&self, st: &mut ModelState, snap: &StateSnapshot) -> bool {
        if !self.usable() {
            return false;
        }
        let done =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| st.restore_state(snap)));
        if done.is_ok() {
            return true;
        }
        self.usable
            .store(false, std::sync::atomic::Ordering::Relaxed);
        *self.slot.lock().unwrap_or_else(|p| p.into_inner()) = None;
        eprintln!(
            "prefix cache: off for this process - a layer's snapshot cannot be \
             restored into a fresh state"
        );
        false
    }

    /// Store the state at `pos` (the state covering `tokens[..pos]`) as this
    /// server's prefix, so the next request with the same prefix resumes here.
    /// Same rules as the original end-of-prefill store: a prefix shorter than
    /// `prefix_min` is not worth a 1.3 GiB clone, an unusable cache is off, and
    /// an MTP draft carries state the snapshot does not cover. Returns whether
    /// a snapshot was taken.
    fn store(
        &self,
        tokens: &[u32],
        pos: usize,
        st: &ModelState,
        prefix_min: usize,
        why: &str,
    ) -> bool {
        if pos < prefix_min || !self.usable() || st.draft_stats().is_some() {
            return false;
        }
        let Some(snap) = st.snapshot_state() else {
            // Device-resident layers: the snapshot API cannot see their state.
            return false;
        };
        *self.slot.lock().unwrap_or_else(|p| p.into_inner()) = Some((tokens[..pos].to_vec(), snap));
        eprintln!("prefix cache: stored {pos} tokens ({why})");
        true
    }
}

/// `SPILE_PREFILL_CHECKPOINT_TOKENS`: how many prefilled tokens may pass
/// between prefix snapshots (`0` disables checkpointing, leaving only the
/// end-of-prefill store — the pre-wave-22 behaviour).
fn checkpoint_interval_from_env() -> usize {
    parse_checkpoint(
        std::env::var("SPILE_PREFILL_CHECKPOINT_TOKENS")
            .ok()
            .as_deref(),
    )
}

/// Unset or unparsable → the default; `0` → off; a number → itself.
fn parse_checkpoint(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.trim().parse().ok()).unwrap_or(1024)
}

/// Whether a checkpoint is due at `pos`: the interval is on, `pos` is at least
/// `prefix_min` (worth cloning), `pos` advanced `interval` past the last
/// checkpoint, and `pos` is *before* the final position (which the regular
/// end-of-prefill store covers — checkpointing there would clone twice).
fn checkpoint_due(
    interval: usize,
    last: usize,
    pos: usize,
    prefill_end: usize,
    prefix_min: usize,
) -> bool {
    interval > 0 && pos >= prefix_min && pos < prefill_end && pos - last >= interval
}

struct Shared {
    model: Qwen4Model,
    tok: Tokenizer,
    ctx: usize,
    cache_bytes: usize,
    half: bool,
    /// The startup environment: the per-request knobs (`SPILE_PREFIX_MIN`,
    /// `SPILE_SERVE_MAX_SECS`, `SPILE_PREFILL_CHUNK`, ...) are read from here,
    /// never from `std::env`.
    config: Config,
    /// `SPILE_PREFILL_CHECKPOINT_TOKENS` (default 1024, `0` = off): store the
    /// prefix snapshot every this many prefilled tokens, and once on the
    /// timeout path, so a cap-killed prefill leaves resumable progress behind.
    /// Read once in [`run`] next to `Config::from_env` (`Config` lives in a
    /// file another lane owns this wave, so this one knob stays local).
    prefill_checkpoint: usize,
    /// Serializes generation; health/probe routes bypass it so a long
    /// generation never makes the server look dead to monitors.
    gen_lock: std::sync::Mutex<()>,
    /// System+tools preamble reuse across turns; see [`PrefixCache`].
    prefix_cache: PrefixCache,
}

/// Serve forever. Returns only on a bind/accept failure.
pub fn run(path: &Path, cfg: &Cfg) -> Result<(), Box<dyn std::error::Error>> {
    // The one `Config` read in this module: every `SPILE_*` knob the server
    // honours comes from here, plus the prefill-checkpoint interval below,
    // which `Config` does not carry yet (see `Shared::prefill_checkpoint`).
    let config = Config::from_env();
    let prefill_checkpoint = checkpoint_interval_from_env();
    let file = GgufFile::open(path)?;
    let g = file.parse()?;
    let mut model = Qwen4Model::load(&g, Some(file.mapping()))?;
    let tok = Tokenizer::from_gguf(&g).ok_or("model has no tokenizer")?;
    if let Some(budget) = config.gpu_mb.bytes() {
        if let Err(e) = model.output.offload(budget) {
            eprintln!("GPU unavailable: {e}; using CPU");
        }
    }
    if let Some(budget) = config.cuda_mb.bytes() {
        if let Err(e) = model.output.offload_cuda(budget) {
            eprintln!("CUDA unavailable: {e}; using CPU");
        }
    }
    let half = config.kv == KvKind::F16;
    let limit = config.kv_limit_bytes()?;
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
        "spile serve: {} listening on {}:{} ctx={} kv={} bytes expert_cache={} MiB prefill_checkpoint={}",
        path.display(),
        cfg.host,
        cfg.port,
        cfg.ctx,
        kv_bytes,
        cfg.cache_mb,
        if prefill_checkpoint == 0 {
            "off".to_string()
        } else {
            format!("{prefill_checkpoint} tokens")
        }
    );
    let shared = std::sync::Arc::new(Shared {
        model,
        tok,
        ctx: cfg.ctx,
        cache_bytes,
        half,
        config,
        prefill_checkpoint,
        gen_lock: std::sync::Mutex::new(()),
        prefix_cache: PrefixCache::new(),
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
        ("POST", "/v1/chat/completions") => chat(
            s,
            model,
            tok,
            sh.ctx,
            sh.cache_bytes,
            sh.half,
            &sh.config,
            &sh.prefix_cache,
            sh.prefill_checkpoint,
            &body,
        ),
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
                    &sh.config,
                    tokens,
                    n_req,
                    sampler,
                    &stop_ids,
                    &sh.prefix_cache,
                    sh.prefill_checkpoint,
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

/// Build a sequence state for this server, placing layers on the device
/// exactly as [`run`] configured them. A restored snapshot is only valid in a
/// state built the same way (same ctx, same KV budget, same half).
fn fresh_state(
    model: &Qwen4Model,
    ctx: usize,
    cache_bytes: usize,
    half: bool,
    config: &Config,
) -> ModelState {
    #[allow(unused_mut)]
    let mut st = ModelState::with_kv(model, ctx, cache_bytes, half).with_config(config.clone());
    #[cfg(feature = "cuda")]
    if let Some(bytes) = config.cuda_delta_mb.bytes() {
        match st.offload_cuda_delta(model, bytes) {
            Ok(n) => eprintln!("CUDA DeltaNet: {n} resident layers"),
            Err(e) => eprintln!("DeltaNet on CPU: {e}"),
        }
    }
    #[cfg(not(feature = "cuda"))]
    if config.cuda_delta_mb.bytes().is_some() {
        eprintln!("DeltaNet on CPU: build with --features cuda");
    }
    #[cfg(feature = "cuda")]
    if let Some(bytes) = config.cuda_attn_mb.bytes() {
        match st.offload_cuda_attention(model, bytes) {
            Ok(n) => eprintln!("CUDA attention: {n} resident layers"),
            Err(e) => eprintln!("Attention on CPU: {e}"),
        }
    }
    #[cfg(not(feature = "cuda"))]
    if config.cuda_attn_mb.bytes().is_some() {
        eprintln!("attention on CPU: build with --features cuda");
    }
    st
}

/// Length of the common token prefix of `a` and `b`.
fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

#[allow(clippy::too_many_arguments)]
fn generate(
    model: &Qwen4Model,
    tok: &Tokenizer,
    ctx: usize,
    cache_bytes: usize,
    half: bool,
    config: &Config,
    tokens: Vec<u32>,
    n_predict_req: usize,
    sampler: Sampler,
    stop_ids: &[u32],
    prefix: &PrefixCache,
    checkpoint: usize,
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
    let prefix_min = config.prefix_min;
    // Everything but the last token is prefilled; the last one is forwarded
    // for its logits. A snapshot is captured exactly at this boundary.
    let prefill_end = tokens.len() - 1;
    // A cached snapshot holds the state after `cached.len()` tokens, so it can
    // only be reinstated when that whole prefix is a prefix of this prompt: a
    // shorter common prefix would need a state we never captured.
    let mut start = 0usize;
    let mut st = fresh_state(model, ctx, cache_bytes, half, config);
    // One cached prefix: taken out of the slot so a restore never runs under
    // the lock; a prefix that does not apply is put straight back.
    let hit = prefix.slot.lock().unwrap_or_else(|p| p.into_inner()).take();
    if let Some((hit_tokens, snap)) = hit {
        let applies = hit_tokens.len() >= prefix_min
            && hit_tokens.len() < tokens.len()
            && common_prefix(&hit_tokens, &tokens) == hit_tokens.len();
        // Restore into a candidate, never into the state being built: a
        // rejected restore leaves its target half-rewritten, and the fallback
        // must be a genuinely fresh state.
        let restored = applies && {
            let mut cand = fresh_state(model, ctx, cache_bytes, half, config);
            if prefix.restore_into(&mut cand, &snap) {
                st = cand;
                true
            } else {
                false
            }
        };
        if restored {
            start = hit_tokens.len();
            eprintln!(
                "prefix cache: restored {} tokens, prefill {} left",
                hit_tokens.len(),
                tokens.len() - hit_tokens.len()
            );
        } else {
            *prefix.slot.lock().unwrap_or_else(|p| p.into_inner()) = Some((hit_tokens, snap));
        }
    }
    let started = Instant::now();
    // Wall-clock cap per request: a pathological prompt must not hold the
    // generation lock (and the whole server) for hours.
    let max_secs = config.serve_max_secs;
    let mut pos = start;
    // Explicit chunk semantics: `SPILE_PREFILL_CHUNK` > 0 selects the batched
    // prefill and is its chunk size; unset or 0 keeps the per-token loop. The
    // chunk path is skipped for an MTP draft (it owns the last token itself,
    // which would move the snapshot boundary).
    let prefill_chunk = config.prefill_chunk;
    let chunked = prefill_chunk.is_some() && prefill_end > start && st.draft_stats().is_none();
    // Furthest position a prefix snapshot was taken at this request. Only a
    // successful store moves it, so a state the snapshot API cannot see (device
    // layers) is retried at the next interval instead of silently skipped.
    let mut last_checkpoint = start;
    if chunked {
        // Batched prefill in checkpoint-sized steps: `prefill_tokens` is the
        // batched form of the per-token loop and chunk-size independent (see
        // its doc and `chunked_prefill_matches_sequential`), so calling it per
        // step leaves the state exactly as one whole-prompt call would. The
        // step is the chunk size, narrowed to the checkpoint interval so a
        // snapshot is never more than one step stale.
        let step = match (prefill_chunk, checkpoint) {
            (Some(chunk), 0) => chunk,
            (Some(chunk), n) => chunk.min(n).max(1),
            (None, _) => usize::MAX,
        };
        while pos < prefill_end {
            if started.elapsed().as_secs_f64() > max_secs {
                break;
            }
            let end = pos.saturating_add(step).min(prefill_end);
            block::prefill_tokens(model, &tokens[pos..end], pos, &mut st);
            st.check().map_err(|e| e.to_string())?;
            pos = end;
            if checkpoint_due(checkpoint, last_checkpoint, pos, prefill_end, prefix_min)
                && prefix.store(&tokens, pos, &st, prefix_min, "checkpoint")
            {
                last_checkpoint = pos;
            }
        }
    } else {
        while pos < prefill_end {
            if started.elapsed().as_secs_f64() > max_secs {
                break;
            }
            block::prefill_token(model, tokens[pos], pos, &mut st);
            st.check().map_err(|e| e.to_string())?;
            pos += 1;
            if checkpoint_due(checkpoint, last_checkpoint, pos, prefill_end, prefix_min)
                && prefix.store(&tokens, pos, &st, prefix_min, "checkpoint")
            {
                last_checkpoint = pos;
            }
        }
    }
    if pos < prefill_end {
        // Timed out mid-prefill: keep the furthest progress so the identical
        // request (with a cap that fits, or a later turn on the same preamble)
        // resumes there instead of re-prefilling from token 0.
        if checkpoint > 0 && pos > last_checkpoint {
            prefix.store(&tokens, pos, &st, prefix_min, "timeout");
        }
        return Err("generation timed out during prefill".into());
    }
    // Prefill complete: the state exactly before the last token is what this
    // server caches (too short a prompt, or a state a snapshot cannot see,
    // stores nothing and still answers).
    prefix.store(&tokens, prefill_end, &st, prefix_min, "prefill complete");
    let mut logits = block::forward(model, tokens[prefill_end], prefill_end, &mut st);
    st.check().map_err(|e| e.to_string())?;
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

#[allow(clippy::too_many_arguments)]
fn chat(
    s: &mut TcpStream,
    model: &Qwen4Model,
    tok: &Tokenizer,
    ctx: usize,
    cache_bytes: usize,
    half: bool,
    config: &Config,
    prefix: &PrefixCache,
    checkpoint: usize,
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
    let chat_cap = config.serve_chat_max;
    let n_req = if n_req == 0 { 0 } else { n_req.min(chat_cap) };
    let stream = body.contains("\"stream\":true") || body.contains("\"stream\": true");
    match generate(
        model,
        tok,
        ctx,
        cache_bytes,
        half,
        config,
        tokens,
        n_req,
        request_sampler(body),
        &stop_ids,
        prefix,
        checkpoint,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_interval_reads_off_as_zero_and_junk_as_default() {
        assert_eq!(parse_checkpoint(None), 1024, "unset keeps the default");
        assert_eq!(parse_checkpoint(Some("")), 1024, "blank keeps the default");
        assert_eq!(
            parse_checkpoint(Some("off")),
            1024,
            "junk keeps the default"
        );
        assert_eq!(parse_checkpoint(Some("0")), 0, "0 disables checkpointing");
        assert_eq!(parse_checkpoint(Some(" 2048 ")), 2048, "whitespace trimmed");
    }

    #[test]
    fn checkpoint_is_due_on_the_interval_and_not_at_the_end() {
        let (min, end) = (1024usize, 6000usize);
        // off never fires, however far pos got
        assert!(!checkpoint_due(0, 0, 5000, end, min));
        // below prefix_min is not worth a full-capacity KV clone
        assert!(!checkpoint_due(1024, 0, 1023, end, min));
        // fires exactly on the interval, not one token early
        assert!(checkpoint_due(1024, 0, 1024, end, min));
        assert!(!checkpoint_due(1024, 1024, 2047, end, min));
        assert!(checkpoint_due(1024, 1024, 2048, end, min));
        // the final position belongs to the end-of-prefill store (one clone)
        assert!(!checkpoint_due(1024, 0, end, end, min));
        // a restored start counts from the restore position
        assert!(checkpoint_due(1024, 3000, 4024, 5000, min));
        assert!(!checkpoint_due(1024, 3000, 4023, 5000, min));
    }
}
