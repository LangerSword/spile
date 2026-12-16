//! `spile` command line.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use spile::config::{Config, KvKind, Mb};
use spile::gguf::GgufFile;

const USAGE: &str = "usage: spile inspect <model.gguf> [--tensors] [--metadata] [--dump NAME]
       spile serve <model.gguf> [--host H] [--port P] [--ctx N] [--expert-cache-mb N]
       spile qwen4 <model.gguf>
       spile dequant <block.bin> --type TYPE
       spile forward <model.gguf> [-p TEXT | --tokens ID,ID,...] [-n N] [--ctx N] [--mmap]
                     [--temp T] [--top-k K] [--top-p P] [--seed S]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // The only environment read in this binary: every `SPILE_*` knob below
    // comes from here.
    let config = Config::from_env();
    match args.first().map(String::as_str) {
        Some("inspect") => {
            let mut path: Option<PathBuf> = None;
            let mut show_tensors = false;
            let mut show_metadata = false;
            let mut dump: Option<String> = None;
            let mut it = args[1..].iter();
            while let Some(a) = it.next() {
                match a.as_str() {
                    "--tensors" => show_tensors = true,
                    "--metadata" => show_metadata = true,
                    "--dump" => dump = it.next().cloned(),
                    other if !other.starts_with('-') => path = Some(PathBuf::from(other)),
                    other => {
                        eprintln!("unknown flag {other}\n{USAGE}");
                        return ExitCode::from(2);
                    }
                }
            }
            let Some(path) = path else {
                eprintln!("{USAGE}");
                return ExitCode::from(2);
            };
            if let Some(name) = dump {
                return match dump_tensor(&path, &name) {
                    Ok(()) => ExitCode::SUCCESS,
                    Err(e) => {
                        eprintln!("spile: {path}: {e}", path = path.display());
                        ExitCode::FAILURE
                    }
                };
            }
            match inspect(&path, show_tensors, show_metadata) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("spile: {path}: {e}", path = path.display());
                    ExitCode::FAILURE
                }
            }
        }
        Some("dequant") => {
            let mut path: Option<PathBuf> = None;
            let mut ty_name: Option<String> = None;
            let mut it = args[1..].iter();
            while let Some(a) = it.next() {
                match a.as_str() {
                    "--type" => ty_name = it.next().cloned(),
                    other if !other.starts_with('-') => path = Some(PathBuf::from(other)),
                    other => {
                        eprintln!("unknown flag {other}\n{USAGE}");
                        return ExitCode::from(2);
                    }
                }
            }
            let (Some(path), Some(ty_name)) = (path, ty_name) else {
                eprintln!("{USAGE}");
                return ExitCode::from(2);
            };
            let Some(ty) = spile::quant::GgmlType::from_name(&ty_name) else {
                eprintln!("unknown type {ty_name}\n{USAGE}");
                return ExitCode::from(2);
            };
            match dequant_file(&path, ty) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("spile: {path}: {e}", path = path.display());
                    ExitCode::FAILURE
                }
            }
        }
        Some("serve") => match spile::serve::main(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("spile serve: {e}\n{USAGE}");
                ExitCode::FAILURE
            }
        },
        Some("qwen4") => {
            let mut path: Option<PathBuf> = None;
            let mut tokens: Vec<u32> = Vec::new();
            let mut prompt_text: Option<String> = None;
            let mut n_new = 0usize;
            let mut ctx = 512usize;
            let mut cache_mb = 1024usize;
            let mut it = args[1..].iter();
            while let Some(a) = it.next() {
                match a.as_str() {
                    "--tokens" => tokens = it.next().map(|s| parse_ids(s)).unwrap_or_default(),
                    "-p" => prompt_text = Some(it.next().cloned().unwrap_or_default()),
                    "-n" => n_new = it.next().and_then(|s| s.parse().ok()).unwrap_or(0),
                    "--ctx" => ctx = it.next().and_then(|s| s.parse().ok()).unwrap_or(512),
                    "--expert-cache-mb" => {
                        cache_mb = it.next().and_then(|s| s.parse().ok()).unwrap_or(1024)
                    }
                    other if !other.starts_with('-') => path = Some(PathBuf::from(other)),
                    other => {
                        eprintln!("unknown flag {other}\n{USAGE}");
                        return ExitCode::from(2);
                    }
                }
            }
            let Some(path) = path else {
                eprintln!("{USAGE}");
                return ExitCode::from(2);
            };
            match load_qwen4(
                &path,
                prompt_text.as_deref(),
                &tokens,
                n_new,
                ctx,
                cache_mb,
                &config,
            ) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("spile: {path}: {e}", path = path.display());
                    ExitCode::FAILURE
                }
            }
        }
        Some("forward") => {
            let mut path: Option<PathBuf> = None;
            let mut tokens: Vec<u32> = Vec::new();
            let mut prompt_text: Option<String> = None;
            let mut n_new = 0usize;
            let mut ctx: Option<usize> = None;
            let mut use_mmap = false;
            let mut sampler = spile::ops::Sampler::default();
            let mut seed = 0u64;
            let mut it = args[1..].iter();
            while let Some(a) = it.next() {
                match a.as_str() {
                    "--tokens" => match it.next().map(|s| parse_ids(s)) {
                        Some(ids) => tokens = ids,
                        None => return ExitCode::from(2),
                    },
                    "-p" => prompt_text = it.next().cloned(),
                    "-n" => n_new = it.next().and_then(|s| s.parse().ok()).unwrap_or(0),
                    "--ctx" => ctx = it.next().and_then(|s| s.parse().ok()),
                    "--temp" => {
                        sampler.temp = it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0)
                    }
                    "--top-k" => {
                        sampler.top_k = it.next().and_then(|s| s.parse().ok()).unwrap_or(0)
                    }
                    "--top-p" => {
                        sampler.top_p = it.next().and_then(|s| s.parse().ok()).unwrap_or(1.0)
                    }
                    "--seed" => seed = it.next().and_then(|s| s.parse().ok()).unwrap_or(0),
                    "--mmap" => use_mmap = true,
                    other if !other.starts_with('-') => path = Some(PathBuf::from(other)),
                    other => {
                        eprintln!("unknown flag {other}\n{USAGE}");
                        return ExitCode::from(2);
                    }
                }
            }
            let Some(path) = path else {
                eprintln!("{USAGE}");
                return ExitCode::from(2);
            };
            if tokens.is_empty() && prompt_text.is_none() {
                eprintln!("{USAGE}");
                return ExitCode::from(2);
            }
            match forward(
                &path,
                prompt_text.as_deref(),
                &tokens,
                &GenOptions {
                    n_new,
                    ctx,
                    use_mmap,
                    sampler,
                    seed,
                },
                &config,
            ) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("spile: {path}: {e}", path = path.display());
                    ExitCode::FAILURE
                }
            }
        }
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn parse_ids(s: &str) -> Vec<u32> {
    s.split(',').filter_map(|t| t.trim().parse().ok()).collect()
}

/// Write one tensor's raw bytes to stdout.
fn dump_tensor(path: &Path, name: &str) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::Write;
    let file = GgufFile::open(path)?;
    let g = file.parse()?;
    let data = g
        .tensor_data(name)
        .ok_or(format!("no tensor named {name}"))?;
    std::io::stdout().write_all(data)?;
    Ok(())
}

/// Dequantize a raw block file and print one value per line.
fn dequant_file(path: &Path, ty: spile::quant::GgmlType) -> Result<(), Box<dyn std::error::Error>> {
    let src = std::fs::read(path)?;
    let (be, bb) = ty.block();
    if src.len() % bb != 0 {
        return Err(format!(
            "{} bytes is not a whole number of {bb}-byte blocks",
            src.len()
        )
        .into());
    }
    let n = src.len() / bb * be;
    let mut out = vec![0.0f32; n];
    spile::quant::dequantize(ty, &src, &mut out)?;
    for v in out {
        println!("{v}");
    }
    Ok(())
}

fn configure_cuda(
    config: &Config,
    offload: impl FnOnce(usize) -> Result<(), String>,
) -> Result<(), String> {
    match config.cuda_mb {
        Mb::Unset => Ok(()),
        // An explicit zero is the documented "off"; anything unreadable is an
        // error the CLI has always reported under this name.
        Mb::Bytes(0) => Ok(()),
        Mb::Bytes(budget) => {
            if let Err(e) = offload(budget) {
                eprintln!("CUDA unavailable: {e}; using CPU");
            }
            Ok(())
        }
        Mb::Invalid(_) | Mb::Overflow => Err("invalid SPILE_CUDA_MB".into()),
    }
}

fn configure_gpu(
    config: &Config,
    offload: impl FnOnce(usize) -> Result<(), String>,
) -> Result<(), String> {
    match config.gpu_mb {
        Mb::Unset => Ok(()),
        Mb::Bytes(0) => Ok(()),
        Mb::Bytes(budget) => {
            if let Err(e) = offload(budget) {
                eprintln!("GPU unavailable: {e}; using CPU");
            }
            Ok(())
        }
        Mb::Invalid(_) | Mb::Overflow => Err("invalid SPILE_GPU_MB".into()),
    }
}

fn positions(tokens: &[u32], vocab: usize, new: usize, ctx: usize) -> Result<usize, String> {
    if tokens.is_empty() {
        return Err("empty prompt".into());
    }
    if tokens.iter().any(|&id| id as usize >= vocab) {
        return Err("token outside vocabulary".into());
    }
    let needed = tokens
        .len()
        .checked_add(new.saturating_sub(1))
        .ok_or("context overflow")?;
    if needed > ctx {
        return Err(format!(
            "need {needed} positions, context is {ctx}; increase --ctx"
        ));
    }
    Ok(needed)
}

#[test]
fn context_counts_only_consumed_tokens() {
    assert_eq!(positions(&[1, 2], 3, 2, 3), Ok(3));
    assert!(positions(&[1, 2], 3, 3, 3).is_err());
    assert!(positions(&[], 3, 1, 3).is_err());
    assert!(positions(&[3], 3, 1, 3).is_err());
    assert!(positions(&[1, 2], 3, usize::MAX, 3).is_err());
}

/// `MemAvailable` from `/proc/meminfo` in bytes, or `None` where unreadable
/// (the expert-cache pressure shrink then simply does not run).
fn mem_available() -> Option<usize> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = info.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kb: usize = line.split_whitespace().nth(1)?.parse().ok()?;
    kb.checked_mul(1024)
}

/// Bytes kept free for the OS when shrinking the expert cache under pressure.
const CACHE_RESERVE: usize = 256 << 20;

fn apply_cache_pressure(st: &mut spile::qwen4::block::ModelState) {
    if let Some(available) = mem_available() {
        st.expert_cache_pressure(available, CACHE_RESERVE);
    }
}

/// Bind every Qwen4 tensor through the mapping, then optionally run a forward.
fn load_qwen4(
    path: &Path,
    prompt_text: Option<&str>,
    prompt_ids: &[u32],
    n_new: usize,
    ctx: usize,
    cache_mb: usize,
    config: &Config,
) -> Result<(), Box<dyn std::error::Error>> {
    let file = GgufFile::open(path)?;
    let g = file.parse()?;
    let mut model = spile::qwen4::Qwen4Model::load(&g, Some(file.mapping()))?;
    let total = g.tensor_count();
    let unbound = &model.unbound;
    println!(
        "qwen4    {} layers, {} tensors bound, {} unbound",
        model.cfg.n_layers,
        total - unbound.len(),
        unbound.len()
    );
    if !unbound.is_empty() {
        for name in unbound.iter().take(20) {
            println!("  unbound: {name}");
        }
    }
    let l0 = &model.layers[0];
    match (&l0.linear, &l0.full) {
        (Some(s), _) => println!(
            "blk0     linear qkv_gate {:?}x{:?} out {:?}x{:?}",
            s.qkv_gate.rows(),
            s.qkv_gate.cols(),
            s.out.rows(),
            s.out.cols()
        ),
        (_, Some(a)) => println!(
            "blk0     attention q {:?}x{:?} v {:?}x{:?}",
            a.q.rows(),
            a.q.cols(),
            a.v.rows(),
            a.v.cols()
        ),
        _ => println!("blk0     neither linear nor attention"),
    }
    if prompt_text.is_none() && prompt_ids.is_empty() {
        return Ok(());
    }
    let tok = spile::tokenizer::Tokenizer::from_gguf(&g).ok_or("model has no tokenizer")?;
    let tokens: Vec<u32> = match prompt_text {
        Some(text) => tok.encode(text, false),
        None => prompt_ids.to_vec(),
    };

    let ctx = positions(&tokens, model.cfg.vocab, n_new, ctx)?;
    let half = config.kv_strict()? == KvKind::F16;
    let limit = config.kv_limit_bytes()?;
    let mtp = config.mtp;
    // Depth-K drafting is measurement mode: sequential verification cannot
    // beat one target forward per token, but acceptance at depth tells us
    // whether batched verification would pay. Output tokens never change.
    let mtp_depth = config.mtp_depth;
    let chain_mode = mtp && mtp_depth > 1;
    let bytes = spile::qwen4::block::ModelState::kv_bytes_with_mtp(&model.cfg, ctx, half, mtp)
        .ok_or("KV size overflow")?;
    eprintln!(
        "KV + index: {bytes} bytes for {ctx} positions ({})",
        if half { "f16" } else { "f32" }
    );
    if bytes > limit {
        return Err(format!(
            "KV exceeds {limit} bytes; shorten request, use SPILE_KV=f16 or raise SPILE_KV_MB"
        )
        .into());
    }
    configure_gpu(config, |budget| model.output.offload(budget))?;
    configure_cuda(config, |budget| model.output.offload_cuda(budget))?;
    let dump_stages = config.dump_stages;
    let mut stage_sink = |stage: spile::qwen4::block::Stage, pos: usize, values: &[f32]| {
        // Every stage of one forward carries the position, which is the block
        // index inside the loop: name it the way the reference graph does.
        let name = stage.name();
        let label = match stage {
            spile::qwen4::block::Stage::HcInit
            | spile::qwen4::block::Stage::ResultNorm
            | spile::qwen4::block::Stage::ResultOutput => name.to_string(),
            _ => format!("blk{pos}.{name}"),
        };
        println!("# {label} {pos}");
        for v in values {
            println!("{v:.8}");
        }
    };

    let mut st = spile::qwen4::block::ModelState::with_kv(
        &model,
        ctx,
        cache_mb
            .checked_mul(1 << 20)
            .ok_or("expert cache size overflow")?,
        half,
    )
    .with_config(config.clone());
    if mtp {
        st.enable_mtp(&model, half)?;
    }
    if chain_mode {
        st.set_draft_internal(false);
    }
    if let Some(bytes) = config.delta_mb.strict("DeltaNet budget overflow")? {
        #[cfg(feature = "gpu")]
        match st.offload_delta(&model, bytes) {
            Ok(n) => eprintln!("Vulkan DeltaNet: {n} resident layers"),
            Err(e) => eprintln!("DeltaNet on CPU: {e}"),
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = bytes;
            eprintln!("DeltaNet on CPU: build with --features gpu");
        }
    }
    if let Some(bytes) = config
        .cuda_delta_mb
        .strict("CUDA DeltaNet budget overflow")?
    {
        #[cfg(feature = "cuda")]
        match st.offload_cuda_delta(&model, bytes) {
            Ok(n) => eprintln!("CUDA DeltaNet: {n} resident layers"),
            Err(e) => eprintln!("DeltaNet on CPU: {e}"),
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = bytes;
            eprintln!("DeltaNet on CPU: build with --features cuda");
        }
    }
    if let Some(bytes) = config
        .cuda_attn_mb
        .strict("CUDA attention budget overflow")?
    {
        #[cfg(feature = "cuda")]
        match st.offload_cuda_attention(&model, bytes) {
            Ok(n) => eprintln!("CUDA attention: {n} resident layers"),
            Err(e) => eprintln!("attention on CPU: {e}"),
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = bytes;
            eprintln!("attention on CPU: build with --features cuda");
        }
    }
    if let Some(bytes) = config
        .cuda_expert_mb
        .strict("CUDA expert budget overflow")?
    {
        #[cfg(feature = "cuda")]
        match st.enable_cuda_experts(bytes) {
            Ok(()) => eprintln!("CUDA expert: {} MiB routed-expert slab", bytes >> 20),
            Err(e) => eprintln!("experts on CPU: {e}"),
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = bytes;
            eprintln!("experts on CPU: build with --features cuda");
        }
    }
    spile::qwen4::block::take_times();
    let started = std::time::Instant::now();
    let mut pos = 0usize;
    let mut next = 0u32;
    // Batched chunked prefill is the default for every prompt: it is the
    // per-token loop's batched form (identical state, see
    // `chunked_prefill_matches_sequential`) with the chunk size from
    // `SPILE_PREFILL_CHUNK` or the arm's default (`default_prefill_chunk`).
    // `SPILE_DUMP_STAGES` needs the per-token forward, and an MTP draft owns
    // the last token itself, so both keep the sequential path.
    let chunked = !dump_stages && st.draft_stats().is_none() && tokens.len() > 1;
    if chunked {
        apply_cache_pressure(&mut st);
        spile::qwen4::block::prefill_tokens(&model, &tokens[..tokens.len() - 1], 0, &mut st);
        st.check()?;
        pos = tokens.len() - 1;
    }
    for &t in &tokens[pos..] {
        apply_cache_pressure(&mut st);
        if !dump_stages && pos + 1 < tokens.len() {
            spile::qwen4::block::prefill_token(&model, t, pos, &mut st);
            st.check()?;
            pos += 1;
            continue;
        }
        let logits = run_forward(&model, t, pos, &mut st, dump_stages, &mut stage_sink);
        st.check()?;
        next = spile::model::argmax(&logits) as u32;
        pos += 1;
    }
    let mut ids: Vec<u32> = tokens.clone();
    print!("{}", tok.decode(&tokens, false));
    let debug_margin = config.debug_margin;
    let decode = std::time::Instant::now();
    // Depth-K chain verification state: draft tokens still awaiting their
    // target argmax, and the rollback point taken before that chain.
    let mut pending: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
    let mut snap = st.draft_snapshot();
    let (mut chain_accepted, mut chain_drafted) = (0usize, 0usize);
    // Batched verification arm: one target forward per speculative batch, not
    // one per draft token (see `verify_tokens`). Opt-in on top of the depth-K
    // chain; the sequential chain stays the default until this measures a win.
    let batch_mode = chain_mode && std::env::var("SPILE_MTP_BATCH").as_deref() == Ok("1");
    let (mut batch_secs, mut batches) = (0.0f64, 0usize);
    if batch_mode {
        let mut emitted = 0usize;
        while emitted < n_new {
            apply_cache_pressure(&mut st);
            ids.push(next);
            {
                use std::io::Write;
                std::io::stdout()
                    .write_all(&tok.decode_bytes(&[next], false))
                    .ok();
                std::io::stdout().flush().ok();
            }
            emitted += 1;
            if emitted == n_new {
                break;
            }
            // One sequential forward: the fallback whenever the batch cannot be
            // undone (device-resident attention) or the draft has nothing.
            let snap = st.draft_snapshot();
            let chain = st.draft_chain(&model, next, mtp_depth);
            let k = chain.len();
            let Some(vsnap) = st.snapshot_light().filter(|_| k > 0) else {
                let logits = run_forward(&model, next, pos, &mut st, dump_stages, &mut stage_sink);
                st.check()?;
                pos += 1;
                next = spile::model::argmax(&logits) as u32;
                continue;
            };
            let mut toks = Vec::with_capacity(k + 1);
            toks.push(next);
            toks.extend_from_slice(&chain);
            let t_batch = std::time::Instant::now();
            let rows = spile::qwen4::block::verify_tokens(&model, &toks, pos, &mut st);
            batch_secs += t_batch.elapsed().as_secs_f64();
            batches += 1;
            st.check()?;
            chain_drafted += k;
            // Greedy exactness: the draft token is kept exactly when the target
            // row's argmax is that same id, which is the bit-identity a temp-0
            // baseline produces.
            let mut acc = 0usize;
            while acc < k && rows[acc] == chain[acc] {
                acc += 1;
            }
            chain_accepted += acc;
            // Rewind: the batch consumed k + 1 positions, the target keeps
            // acc + 1. Attention is truncated by the light snapshot's lengths;
            // the recurrent blocks cannot be truncated, so the accepted prefix
            // is replayed from the snapshot (acc + 1 forward-prefill steps).
            if let Some(s) = &snap {
                st.draft_restore(s);
            }
            if acc < k {
                st.restore_state(&vsnap);
                for (j, &tok) in toks.iter().enumerate().take(acc + 1) {
                    spile::qwen4::block::prefill_token(&model, tok, pos + j, &mut st);
                    st.check()?;
                }
            } else {
                // Nothing to rewind: the whole batch is kept, and only the
                // draft's own history has to be walked to match it.
                for &tok in toks.iter().take(k + 1) {
                    st.draft_advance(&model, tok);
                }
            }
            pos += acc + 1;
            for &r in rows.iter().take(acc + 1) {
                next = r;
                if emitted >= n_new {
                    break;
                }
                ids.push(next);
                use std::io::Write;
                std::io::stdout()
                    .write_all(&tok.decode_bytes(&[next], false))
                    .ok();
                std::io::stdout().flush().ok();
                emitted += 1;
            }
        }
    } else {
        for i in 0..n_new {
            apply_cache_pressure(&mut st);
            ids.push(next);
            use std::io::Write;
            std::io::stdout()
                .write_all(&tok.decode_bytes(&[next], false))
                .ok();
            std::io::stdout().flush().ok();
            if i + 1 == n_new {
                break;
            }
            let fed = next;
            let logits = run_forward(&model, next, pos, &mut st, dump_stages, &mut stage_sink);
            st.check()?;
            if debug_margin {
                let mut order: Vec<usize> = (0..logits.len()).collect();
                order.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
                eprintln!(
                    "step {pos} best {} ({:.6}) second {} ({:.6}) margin {:.6}",
                    order[0],
                    logits[order[0]],
                    order[1],
                    logits[order[1]],
                    logits[order[0]] - logits[order[1]]
                );
            }
            pos += 1;
            next = spile::model::argmax(&logits) as u32;
            if chain_mode && !dump_stages {
                // Each token is verified exactly once: either as a pending chain
                // entry from an earlier iteration, or as the first entry of a
                // chain drafted now (free, against the argmax just computed).
                // A mismatch rewinds the whole chain; the draft history then
                // lags the target by the accepted prefix, which only degrades
                // draft quality, never the emitted tokens.
                let had_pending = !pending.is_empty();
                if let Some(expected) = pending.pop_front() {
                    if expected == next {
                        chain_accepted += 1;
                    } else {
                        if let Some(s) = &snap {
                            st.draft_restore_history(s);
                        }
                        pending.clear();
                        snap = None;
                    }
                }
                if !had_pending {
                    snap = st.draft_snapshot();
                    let chain = st.draft_chain(&model, fed, mtp_depth);
                    chain_drafted += chain.len();
                    match chain.first() {
                        Some(&d0) if d0 == next => {
                            chain_accepted += 1;
                            pending.extend(&chain[1..]);
                        }
                        _ => {
                            if let Some(s) = &snap {
                                st.draft_restore_history(s);
                            }
                            snap = None;
                        }
                    }
                }
            }
        }
    }
    let secs = started.elapsed().as_secs_f64();
    if n_new > 1 {
        eprintln!(
            "decode: {:.2} tok/s ({} steps)",
            (n_new - 1) as f64 / decode.elapsed().as_secs_f64(),
            n_new - 1
        );
    }
    println!();
    let s = st.expert_cache_stats();
    if let Some(a) = st.draft_stats() {
        eprintln!("Speculative first blocks reused: {}", st.reused_prefixes());
        eprintln!("MTP verified: {}/{} accepted", a.accepted(), a.drafted());
    }
    if chain_mode {
        eprintln!("MTP depth-{mtp_depth} chain: {chain_accepted}/{chain_drafted} accepted");
    }
    if batch_mode {
        eprintln!(
            "MTP batch verify: {batches} batches, {:.1} ms/batch, {:.2} batches per 100 tokens",
            batch_secs * 1e3 / batches.max(1) as f64,
            100.0 * batches.max(1) as f64 / (n_new.max(1)) as f64
        );
    }
    println!(
        "ids {ids:?}\n{pos} positions in {secs:.2} s ({:.2} tok/s), expert cache: {} hits {} misses {} evictions {} MiB",
        pos as f64 / secs, s.hits, s.misses, s.evictions, s.bytes_used / (1024 * 1024)
    );
    if config.profile {
        let t = spile::qwen4::block::take_times();
        let total: f64 = t.iter().sum();
        eprintln!("profile over {pos} forwards ({:.0} ms):", total * 1e3);
        for (name, v) in ["attn", "moe", "head"].iter().zip(t) {
            eprintln!(
                "  {name:8} {:8.1} ms {:5.1}%",
                v * 1e3,
                100.0 * v / total.max(1e-9)
            );
        }
        let m = spile::qwen4::moe::take_moe_times();
        let mt =
            m.route + m.gate_up + m.gate + m.up + m.down + m.shared + m.cache_get + m.expert_copy;
        eprintln!("  moe breakdown ({:.1} ms of moe phase):", mt * 1e3);
        for (name, v) in [
            ("route", m.route),
            ("gate_up", m.gate_up),
            ("gate", m.gate),
            ("up", m.up),
            ("down", m.down),
            ("shared", m.shared),
            ("cache_get", m.cache_get),
            ("expert_copy", m.expert_copy),
        ] {
            eprintln!("    {name:<12} {:8.1} ms", v * 1e3);
        }
        eprintln!(
            "  expert traffic: {} experts ({} hits, {} misses, {} copies), {:.0} MiB total, {:.0} MiB/token",
            m.experts,
            m.hits,
            m.misses,
            m.copies,
            m.bytes as f64 / (1024.0 * 1024.0),
            m.bytes as f64 / (1024.0 * 1024.0) / pos.max(1) as f64
        );
        #[cfg(feature = "cuda")]
        if let Some(c) = st.cuda_expert_stats() {
            eprintln!(
                "  cuda experts: {} hits {} uploads {} evictions {} refusals {} batches ({} staged), {} MiB resident",
                c.hits,
                c.uploads,
                c.evictions,
                c.refuses,
                c.batches,
                c.staged,
                c.bytes_used / (1024 * 1024)
            );
        }
    }
    Ok(())
}

/// One Qwen4 forward, handing its stages to `sink` only when `dump` is set.
fn run_forward(
    model: &spile::qwen4::Qwen4Model,
    token: u32,
    pos: usize,
    st: &mut spile::qwen4::block::ModelState,
    dump: bool,
    sink: &mut dyn FnMut(spile::qwen4::block::Stage, usize, &[f32]),
) -> Vec<f32> {
    if dump {
        spile::qwen4::block::forward_with_stages(model, token, pos, st, Some(sink))
    } else {
        spile::qwen4::block::forward(model, token, pos, st)
    }
}

/// Everything one generation run needs beyond the model and prompt.
struct GenOptions {
    n_new: usize,
    ctx: Option<usize>,
    use_mmap: bool,
    sampler: spile::ops::Sampler,
    seed: u64,
}

fn forward(
    path: &Path,
    prompt_text: Option<&str>,
    prompt_ids: &[u32],
    opts: &GenOptions,
    config: &Config,
) -> Result<(), Box<dyn std::error::Error>> {
    let GenOptions {
        n_new,
        ctx,
        use_mmap,
        sampler,
        seed,
    } = *opts;
    let file = GgufFile::open(path)?;
    let g = file.parse()?;
    let mut model = if use_mmap {
        spile::model::Model::load_mapped(&g, file.mapping())?
    } else {
        spile::model::Model::load(&g)?
    };
    let tok = spile::tokenizer::Tokenizer::from_gguf(&g).ok_or("model has no tokenizer")?;

    let prompt: Vec<u32> = match prompt_text {
        Some(text) => tok.encode(text, true),
        None => prompt_ids.to_vec(),
    };
    let needed = positions(
        &prompt,
        model.cfg.vocab,
        n_new,
        ctx.unwrap_or(model.cfg.ctx),
    )?;
    configure_gpu(config, |budget| model.offload_head(budget))?;
    configure_cuda(config, |budget| model.offload_head_cuda(budget))?;
    let mut cache = spile::model::KvCache::with_ctx(&model.cfg, needed);
    let mut scratch = spile::model::Scratch::new(&model.cfg);
    let profiling = config.profile;
    if profiling {
        spile::model::profile_start();
    }
    let mut ids = prompt.clone();
    let dump_logits = config.dump_logits;
    let dump = |pos: usize, logits: &[f32]| {
        if dump_logits {
            eprintln!("# {pos}");
            for v in logits {
                eprintln!("{v:.6}");
            }
        }
    };
    let mut pos = 0;
    let mut next = 0;
    let mut rng = spile::ops::Rng::new(seed);
    for &t in &prompt {
        let logits = model.forward_with_scratch(t, pos, &mut cache, &mut scratch);
        dump(pos, &logits);
        next = spile::ops::sample(&logits, &sampler, &mut rng) as u32;
        pos += 1;
    }
    print!("{}", tok.decode(&prompt, false));
    let debug_margin = config.debug_margin;
    let mut raw_out = std::io::stdout();
    for i in 0..n_new {
        ids.push(next);
        use std::io::Write;
        raw_out.write_all(&tok.decode_bytes(&[next], false)).ok();
        raw_out.flush().ok();
        if i + 1 == n_new {
            break;
        }
        let logits = model.forward_with_scratch(next, pos, &mut cache, &mut scratch);
        dump(pos, &logits);
        if debug_margin {
            let mut order: Vec<usize> = (0..logits.len()).collect();
            order.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
            eprintln!(
                "step {pos} best {} ({:.6}) second {} ({:.6}) margin {:.6}",
                order[0],
                logits[order[0]],
                order[1],
                logits[order[1]],
                logits[order[0]] - logits[order[1]]
            );
        }
        next = spile::ops::sample(&logits, &sampler, &mut rng) as u32;
        pos += 1;
    }
    println!();
    if profiling {
        if let Some(p) = spile::model::profile_take() {
            let total = p.embed
                + p.attn_proj
                + p.attn_core
                + p.attn_out
                + p.ffn_norm
                + p.ffn_router
                + p.ffn_experts
                + p.head;
            eprintln!("profile over {pos} forwards ({total:.0} ms):");
            for (name, v) in [
                ("embed", p.embed),
                ("attn_proj", p.attn_proj),
                ("attn_core", p.attn_core),
                ("attn_out", p.attn_out),
                ("ffn_norm", p.ffn_norm),
                ("ffn_router", p.ffn_router),
                ("ffn_experts", p.ffn_experts),
                ("head", p.head),
            ] {
                eprintln!("  {name:<12} {v:9.1} ms {:5.1}%", 100.0 * v / total);
            }
        }
    }
    eprintln!("ids {ids:?}");
    Ok(())
}

fn inspect(
    path: &Path,
    show_tensors: bool,
    show_metadata: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let file = GgufFile::open(path)?;
    let g = file.parse()?;
    println!("file     {}", path.display());
    println!("version  {}", g.version);
    println!("align    {}", g.alignment());
    println!("metadata {}", g.metadata_count());
    println!("tensors  {}", g.tensor_count());
    if let Some(v) = g.get("general.architecture").and_then(|v| v.as_str()) {
        println!("arch     {v}");
    }
    if let Some(v) = g.get("general.name").and_then(|v| v.as_str()) {
        println!("name     {v}");
    }
    if g.get("general.architecture").and_then(|v| v.as_str()) == Some("qwen4exp") {
        match spile::qwen4::Qwen4Config::from_gguf(&g) {
            Ok(q) => println!(
                "qwen4    hidden {} layers {} ({}+{} MTP) heads {}/{} head_dim {} experts {}x{} ssm {}x{} ctx {}",
                q.hidden, q.n_layers, q.n_layers - q.n_nextn, q.n_nextn, q.n_heads, q.n_kv_heads,
                q.head_dim, q.n_experts, q.n_experts_used, q.ssm_inner, q.ssm_state, q.ctx
            ),
            Err(e) => println!("qwen4    {e}"),
        }
    }
    if show_metadata {
        println!();
        for (k, v) in g.metadata() {
            let shown = match v {
                spile::gguf::Value::Array(items) if items.len() > 8 => {
                    format!("array of {} ({} …)", items.len(), items[0].short())
                }
                other => other.short(),
            };
            println!("{k} = {shown}");
        }
    }
    if show_tensors {
        println!();
        println!(
            "{:<48} {:>20} {:>7} {:>12}",
            "tensor", "shape", "type", "MiB"
        );
        for t in g.tensors() {
            // dims[0] is innermost; print the conventional outermost-first shape.
            let shape: Vec<String> = t.dims.iter().rev().map(|d| d.to_string()).collect();
            let bytes = t.n_bytes().unwrap_or(0);
            println!(
                "{:<48} {:>20} {:>7} {:>12.2}",
                t.name,
                shape.join("x"),
                t.ty.name(),
                bytes as f64 / (1024.0 * 1024.0)
            );
        }
    }
    Ok(())
}
