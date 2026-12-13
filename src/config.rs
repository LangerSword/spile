//! One typed view of the `SPILE_*` environment.
//!
//! Every knob the Qwen4 CLI and the HTTP server read is parsed here once, at
//! startup, so the hot paths ([`crate::qwen4::block::forward`] and the whole
//! per-token loop under it) never touch `std::env`. Names, defaults and
//! failure modes are exactly what the call sites used to spell out; the
//! doc comments on each field say which call site and which behaviour they
//! carry.
//!
//! Two reader styles existed before this module and both are kept:
//!
//! * the CLI is strict — a budget it cannot parse is an error (`spile qwen4`);
//! * the server and the block placement are tolerant — an unreadable budget
//!   simply leaves that path on the CPU.
//!
//! [`Mb`] models exactly that split instead of collapsing it into an
//! `Option<usize>` that would silently swallow a typo the CLI used to report.

/// A MiB-denominated budget as it was found in the environment.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Mb {
    /// The variable was not set (or was not valid UTF-8): the path stays off.
    #[default]
    Unset,
    /// Set, parsed as a `usize`, and converted to bytes (`value << 20`).
    /// `Bytes(0)` is the explicit "off" spelling.
    Bytes(usize),
    /// Set but not a `usize`. Carries the parse error's message so a strict
    /// reader keeps reporting the text it always reported.
    Invalid(String),
    /// Set and parsed, but `value << 20` overflowed (only reachable for
    /// values above `usize::MAX >> 20`).
    Overflow,
}

impl Mb {
    /// Read `name` once and classify it.
    fn read(name: &str) -> Self {
        match std::env::var(name) {
            Err(_) => Mb::Unset,
            Ok(v) => match v.parse::<usize>() {
                Err(e) => Mb::Invalid(e.to_string()),
                Ok(mib) => match mib.checked_mul(1 << 20) {
                    Some(bytes) => Mb::Bytes(bytes),
                    None => Mb::Overflow,
                },
            },
        }
    }

    /// Bytes to spend, or `None` when the path is off (unset, zero, or a value
    /// that did not parse). This is the tolerant reader `spile serve` and the
    /// CUDA placements have always used.
    pub fn bytes(&self) -> Option<usize> {
        match *self {
            Mb::Bytes(b) if b > 0 => Some(b),
            _ => None,
        }
    }

    /// The CLI's strict reader: `Ok(None)` when the variable is unset or zero,
    /// `Ok(Some(bytes))` for a positive budget, and `Err` for a value that did
    /// not parse (its original message) or overflowed (`overflow`, the call
    /// site's own wording).
    pub fn strict(&self, overflow: &str) -> Result<Option<usize>, String> {
        match self {
            Mb::Unset => Ok(None),
            Mb::Bytes(b) if *b == 0 => Ok(None),
            Mb::Bytes(b) => Ok(Some(*b)),
            Mb::Invalid(e) => Err(e.clone()),
            Mb::Overflow => Err(overflow.into()),
        }
    }
}

/// `SPILE_KV`: the KV payload width. `f32` is the default; `f16` halves it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvKind {
    /// `SPILE_KV` unset or `f32`.
    #[default]
    F32,
    /// `SPILE_KV=f16`.
    F16,
}

/// Whether `name` is present at all (`SPILE_PROFILE` and friends: any value
/// turns the feature on).
fn flag(name: &str) -> bool {
    std::env::var_os(name).is_some()
}

/// `name` parsed, or `None` when unset/unparsable.
fn num<T: std::str::FromStr>(name: &str) -> Option<T> {
    std::env::var(name).ok()?.parse().ok()
}

/// `name` parsed, or `default` when unset/unparsable.
fn num_or<T: std::str::FromStr>(name: &str, default: T) -> T {
    num(name).unwrap_or(default)
}

/// Every `SPILE_*` knob the CLI, the server and the Qwen4 block state read.
///
/// [`Config::default`] is every pre-existing default with no environment
/// access; [`Config::from_env`] is the one place that reads the environment.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// `SPILE_GPU_MB`: Vulkan lm-head budget in MiB (`spile forward`,
    /// `spile qwen4` and `spile serve`).
    pub gpu_mb: Mb,
    /// `SPILE_CUDA_MB`: CUDA lm-head/output budget in MiB.
    pub cuda_mb: Mb,
    /// `SPILE_DELTA_MB`: Vulkan DeltaNet layer budget in MiB.
    pub delta_mb: Mb,
    /// `SPILE_CUDA_DELTA_MB`: CUDA DeltaNet layer budget in MiB.
    pub cuda_delta_mb: Mb,
    /// `SPILE_CUDA_ATTN_MB`: CUDA full-attention budget in MiB.
    pub cuda_attn_mb: Mb,
    /// `SPILE_CUDA_EXPERT_MB`: routed-expert device slab in MiB.
    pub cuda_expert_mb: Mb,
    /// `SPILE_CUDA_HC_MB`: hyper-connection projection budget in MiB.
    pub cuda_hc_mb: Mb,
    /// `SPILE_KV`, as every reader but the CLI's strict one interprets it.
    pub kv: KvKind,
    /// `SPILE_KV` when it named neither `f16` nor `f32`; only
    /// [`Config::kv_strict`] looks at this.
    kv_unparsed: Option<String>,
    /// `SPILE_KV_MB`: KV payload budget in MiB (default 2048, see
    /// [`Config::kv_limit_bytes`]).
    pub kv_mb: Mb,
    /// `SPILE_MTP`: `SPILE_MTP=1` enables the MTP draft head.
    pub mtp: bool,
    /// `SPILE_MTP_DEPTH`: draft chain depth (default 1, never below 1).
    pub mtp_depth: usize,
    /// `SPILE_PREFILL_CHUNK`: `Some(n > 0)` selects batched prefill with chunk
    /// size `n`; `None` keeps the per-token loop. The block prefill falls back
    /// to its own `PREFILL_CHUNK` when this is `None`.
    pub prefill_chunk: Option<usize>,
    /// `SPILE_PROFILE`: phase timers on.
    pub profile: bool,
    /// `SPILE_DUMP_STAGES`: per-token forward with stage dumps on stdout.
    pub dump_stages: bool,
    /// `SPILE_DUMP_LOGITS`: logits dumped after every position (`spile
    /// forward`).
    pub dump_logits: bool,
    /// `SPILE_DEBUG_MARGIN`: print the top-2 logit margin per step.
    pub debug_margin: bool,
    /// `SPILE_PREFIX_MIN`: shortest cached prefix worth keeping (`spile
    /// serve`, default 1024 tokens).
    pub prefix_min: usize,
    /// `SPILE_SERVE_MAX_SECS`: per-request wall-clock cap (default 600 s).
    pub serve_max_secs: f64,
    /// `SPILE_SERVE_CHAT_MAX`: chat `max_tokens` cap (default 512).
    pub serve_chat_max: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            gpu_mb: Mb::Unset,
            cuda_mb: Mb::Unset,
            delta_mb: Mb::Unset,
            cuda_delta_mb: Mb::Unset,
            cuda_attn_mb: Mb::Unset,
            cuda_expert_mb: Mb::Unset,
            cuda_hc_mb: Mb::Unset,
            kv: KvKind::F32,
            kv_unparsed: None,
            kv_mb: Mb::Unset,
            mtp: false,
            mtp_depth: 1,
            prefill_chunk: None,
            profile: false,
            dump_stages: false,
            dump_logits: false,
            debug_margin: false,
            prefix_min: 1024,
            serve_max_secs: 600.0,
            serve_chat_max: 512,
        }
    }
}

impl Config {
    /// Read every knob once. Call this at startup; nothing below it needs the
    /// environment again.
    pub fn from_env() -> Self {
        let (kv, kv_unparsed) = match std::env::var("SPILE_KV").as_deref() {
            Ok("f16") => (KvKind::F16, None),
            Ok("f32") | Err(_) => (KvKind::F32, None),
            Ok(other) => (KvKind::F32, Some(other.to_string())),
        };
        Self {
            gpu_mb: Mb::read("SPILE_GPU_MB"),
            cuda_mb: Mb::read("SPILE_CUDA_MB"),
            delta_mb: Mb::read("SPILE_DELTA_MB"),
            cuda_delta_mb: Mb::read("SPILE_CUDA_DELTA_MB"),
            cuda_attn_mb: Mb::read("SPILE_CUDA_ATTN_MB"),
            cuda_expert_mb: Mb::read("SPILE_CUDA_EXPERT_MB"),
            cuda_hc_mb: Mb::read("SPILE_CUDA_HC_MB"),
            kv,
            kv_unparsed,
            kv_mb: Mb::read("SPILE_KV_MB"),
            mtp: std::env::var("SPILE_MTP").as_deref() == Ok("1"),
            mtp_depth: num_or("SPILE_MTP_DEPTH", 1).max(1),
            prefill_chunk: num("SPILE_PREFILL_CHUNK").filter(|&n| n > 0),
            profile: flag("SPILE_PROFILE"),
            dump_stages: flag("SPILE_DUMP_STAGES"),
            dump_logits: flag("SPILE_DUMP_LOGITS"),
            debug_margin: flag("SPILE_DEBUG_MARGIN"),
            prefix_min: num_or("SPILE_PREFIX_MIN", 1024),
            serve_max_secs: num_or("SPILE_SERVE_MAX_SECS", 600.0),
            serve_chat_max: num_or("SPILE_SERVE_CHAT_MAX", 512),
        }
    }

    /// The CLI's view of `SPILE_KV`: a value that is neither `f16` nor `f32`
    /// is an error (the server treats it as `f32` instead, via [`Self::kv`]).
    pub fn kv_strict(&self) -> Result<KvKind, String> {
        match self.kv_unparsed {
            Some(_) => Err("SPILE_KV must be f16 or f32".into()),
            None => Ok(self.kv),
        }
    }

    /// `SPILE_KV_MB` as a byte ceiling, default 2048 MiB. A malformed value
    /// reports the parse error the CLI used to propagate; a value whose byte
    /// conversion overflows reports `KV budget overflow`.
    pub fn kv_limit_bytes(&self) -> Result<usize, String> {
        match &self.kv_mb {
            Mb::Unset => Ok(2048 << 20),
            Mb::Bytes(b) => Ok(*b),
            Mb::Invalid(e) => Err(e.clone()),
            Mb::Overflow => Err("KV budget overflow".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_the_documented_ones() {
        let c = Config::default();
        assert_eq!(c.kv, KvKind::F32);
        assert_eq!(c.mtp_depth, 1);
        assert_eq!(c.prefill_chunk, None);
        assert_eq!(c.prefix_min, 1024);
        assert_eq!(c.serve_max_secs, 600.0);
        assert_eq!(c.serve_chat_max, 512);
        assert_eq!(c.kv_limit_bytes(), Ok(2048 << 20));
        assert_eq!(c.kv_strict(), Ok(KvKind::F32));
        assert_eq!(c.cuda_expert_mb.bytes(), None);
    }

    #[test]
    fn mb_readers_agree_on_the_off_cases() {
        for off in [
            Mb::Unset,
            Mb::Bytes(0),
            Mb::Invalid("x".into()),
            Mb::Overflow,
        ] {
            assert_eq!(off.bytes(), None);
        }
        assert_eq!(Mb::Bytes(8 << 20).bytes(), Some(8 << 20));
        // The tolerant reader is the strict one minus the errors.
        assert_eq!(Mb::Bytes(8 << 20).strict("over"), Ok(Some(8 << 20)));
        assert_eq!(Mb::Bytes(0).strict("over"), Ok(None));
        assert_eq!(Mb::Unset.strict("over"), Ok(None));
        assert_eq!(Mb::Overflow.strict("over"), Err("over".into()));
        assert_eq!(
            Mb::Invalid("invalid digit found in string".into()).strict("over"),
            Err("invalid digit found in string".into())
        );
    }
}
