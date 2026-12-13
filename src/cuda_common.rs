//! Shared CUDA plumbing for the four device modules (feature `cuda`).
//!
//! Every module used to open its own `CudaContext`, disable event tracking,
//! hand-roll the same NVRTC arch loop and load its own module image. That is
//! four copies of the same code and, worse, four *independent* module loads for
//! the same kernel source: `cuda.rs` did not cache the PTX at all, so each
//! `CudaHead::new` (one per offloaded projection) paid a full NVRTC compile.
//!
//! This module is the single place for:
//!
//! - the device: one [`CudaShared`] behind a `OnceLock`, holding the context and
//!   its `(major, minor)`. `CudaContext::new` retains the *primary* context, so
//!   sharing one wrapper is driver-identical to opening four.
//! - the NVRTC arch policy ([`archs`]) and a compile cache keyed by
//!   `(source, arch list, extra options)`;
//! - a module cache keyed the same way, so a kernel image is loaded once per
//!   process no matter how many blocks ask for it;
//! - the created-stream factory ([`make_stream`]) that also disables cudarc's
//!   per-slice event tracking, which is what makes graph capture legal on this
//!   engine's single-owner buffers;
//! - pinned host staging ([`pinned_f32`]).
//!
//! Behaviour is preserved exactly: same sources, same `-D` macros, same arch
//! candidates (`compute_XXa` then `compute_XX`), same last-resort compile with
//! NVRTC's own default arch. Only the number of times each of those runs
//! changes.

use cudarc::driver::{CudaContext, CudaModule, CudaStream, PinnedHostSlice};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions, Ptx};
use std::sync::{Arc, Mutex, OnceLock};

/// The one device this engine runs on, plus its compute capability.
///
/// `CudaContext::new(0)` retains the device's primary context, so every module
/// that used to call it was already sharing the driver's context; this makes
/// the sharing explicit and pays the arch probe once.
pub struct CudaShared {
    pub ctx: Arc<CudaContext>,
    /// `(major, minor)`. Read once at open: the device cannot change under us,
    /// and the per-dispatch knobs (staging defaults, arch choice) key on it.
    pub cc: (i32, i32),
}

/// The process-wide device, or the reason it could not be created.
///
/// A failure is sticky: a broken driver does not heal mid-generation, and every
/// call would otherwise pay the same failing context creation.
static SHARED: OnceLock<Result<CudaShared, String>> = OnceLock::new();

/// Open (once) and return the shared device.
pub fn shared() -> Result<&'static CudaShared, String> {
    SHARED
        .get_or_init(|| {
            let ctx = CudaContext::new(0).map_err(|e| format!("CUDA context: {e}"))?;
            let cc = capability(&ctx);
            Ok(CudaShared { ctx, cc })
        })
        .as_ref()
        .map_err(|e| e.clone())
}

/// The device's compute capability, used to pick an NVRTC arch.
pub fn capability(ctx: &Arc<CudaContext>) -> (i32, i32) {
    use cudarc::driver::sys::CUdevice_attribute as A;
    let read = |a: A| ctx.attribute(a).unwrap_or(0);
    (
        read(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR),
        read(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR),
    )
}

/// Arch candidates for NVRTC: `compute_XXa` first when the family has an
/// accelerated variant (90a, 120a), then the plain arch.
pub fn archs(cc: (i32, i32)) -> Vec<String> {
    let base = format!("compute_{}{}", cc.0, cc.1);
    vec![format!("{base}a"), base]
}

/// One compiled kernel image, and the key it belongs to.
struct Entry {
    key: Key,
    module: Arc<CudaModule>,
}

/// Cache key: the source's identity and length, the arch candidates, the extra
/// compile options, the device capability and the owning context.
///
/// The source pointer is stable because every caller passes an `include_str!`
/// constant (or a `OnceLock`-backed built string), and the length guards against
/// a pointer being reused by a different literal.
#[derive(Clone, PartialEq, Eq, Debug)]
struct Key {
    src: usize,
    len: usize,
    archs: String,
    extra: String,
    cc: (i32, i32),
    ctx: usize,
}

/// Loaded modules, one per distinct `(source, archs, options)`.
///
/// Compiled under the lock: a duplicate compile would cost seconds, and the
/// only contention here is the first construction of each module.
static MODULES: Mutex<Vec<Entry>> = Mutex::new(Vec::new());

/// PTX-level cache, for callers that need the image (and its compile time)
/// rather than a loaded module.
static IMAGES: Mutex<Vec<(Key, Vec<u8>)>> = Mutex::new(Vec::new());

fn key_of(src: &'static str, cc: (i32, i32), extra: &[String], arch_list: &[String]) -> Key {
    Key {
        src: src.as_ptr() as usize,
        len: src.len(),
        archs: arch_list.join(" "),
        extra: extra.join(" "),
        cc,
        ctx: 0,
    }
}

/// Compile `src` for `cc` and return the PTX image, plus how long the compile
/// took when this call is the one that did it.
pub fn compile_cached(
    src: &'static str,
    cc: (i32, i32),
    extra: &[String],
    arch_list: &[String],
) -> Result<(Vec<u8>, Option<f64>), String> {
    let key = key_of(src, cc, extra, arch_list);
    {
        let images = IMAGES.lock().map_err(|_| "CUDA PTX cache poisoned")?;
        if let Some((_, bytes)) = images.iter().find(|(k, _)| *k == key) {
            return Ok((bytes.clone(), None));
        }
    }
    let start = std::time::Instant::now();
    let ptx = compile(src, extra, arch_list)?;
    let ms = start.elapsed().as_secs_f64() * 1e3;
    let bytes = ptx
        .as_bytes()
        .ok_or("NVRTC: compiled PTX has no image")?
        .to_vec();
    let mut images = IMAGES.lock().map_err(|_| "CUDA PTX cache poisoned")?;
    if let Some((_, slot)) = images.iter_mut().find(|(k, _)| *k == key) {
        *slot = bytes.clone();
        return Ok((bytes, None));
    }
    images.push((key, bytes.clone()));
    Ok((bytes, Some(ms)))
}

/// Compile `src` for `cc` and return its loaded module, plus how long the
/// compile took when this call is the one that compiled it.
///
/// The module is cached: `CudaHead::new` per projection used to recompile the
/// matvec source every time, which is minutes of startup for a fully offloaded
/// model.
pub fn module_cached(
    src: &'static str,
    ctx: &Arc<CudaContext>,
    cc: (i32, i32),
    extra: &[String],
    arch_list: &[String],
) -> Result<(Arc<CudaModule>, Option<f64>), String> {
    let mut key = key_of(src, cc, extra, arch_list);
    key.ctx = Arc::as_ptr(ctx) as usize;
    {
        let modules = MODULES.lock().map_err(|_| "CUDA module cache poisoned")?;
        if let Some(e) = modules.iter().find(|e| e.key == key) {
            return Ok((e.module.clone(), None));
        }
    }
    let (bytes, ms) = compile_cached(src, cc, extra, arch_list)?;
    let module = ctx
        .load_module(Ptx::from_binary(bytes))
        .map_err(|e| format!("CUDA load: {e}"))?;
    let mut modules = MODULES.lock().map_err(|_| "CUDA module cache poisoned")?;
    if let Some(e) = modules.iter().find(|e| e.key == key) {
        return Ok((e.module.clone(), ms));
    }
    modules.push(Entry {
        key,
        module: module.clone(),
    });
    Ok((module, ms))
}

/// Compile `src` for this device. `compute_XXa` exists for architectures with an
/// accelerated variant (90a, 120a); fall back to the plain arch when NVRTC will
/// not take the suffix, and to NVRTC's own default as a last resort so a driver
/// newer than the runtime's arch table still has a path onto the GPU.
fn compile(src: &'static str, extra: &[String], arch_list: &[String]) -> Result<Ptx, String> {
    let mut last = String::new();
    for arch in arch_list {
        let mut options = vec![format!("--gpu-architecture={arch}")];
        options.extend(extra.iter().cloned());
        let opts = CompileOptions {
            options,
            ..Default::default()
        };
        match compile_ptx_with_opts(src, opts) {
            Ok(ptx) => return Ok(ptx),
            Err(e) => last = format!("{arch}: {e}"),
        }
    }
    compile_ptx_with_opts(src, CompileOptions::default())
        .map_err(|e| format!("NVRTC: {last}; default: {e}"))
}

/// A created (non-blocking) stream for this context, with cudarc's per-slice
/// event tracking disabled.
///
/// Capture-safe: every caller owns its own buffers on its own stream, so the
/// tracking buys nothing and costs the graph path — each captured launch would
/// carry a wait on an event recorded before `begin_capture`, which the driver
/// rejects with `CUDA_ERROR_STREAM_CAPTURE_ISOLATION`.
pub fn make_stream(ctx: &Arc<CudaContext>) -> Result<Arc<CudaStream>, String> {
    let stream = ctx.new_stream().map_err(|e| format!("CUDA stream: {e}"))?;
    // SAFETY: single stream, single owner per buffer (callers' invariant).
    unsafe { ctx.disable_event_tracking() };
    Ok(stream)
}

/// Pinned (page-locked) host staging for one readback buffer.
///
/// Plain flags, not `WRITECOMBINED`: WC writes are not ordered against the
/// driver's DMA read without a fence, and a stale activation word would make a
/// replayed path diverge from the direct one; WC also slows the dtoh readback.
pub fn pinned_f32(ctx: &Arc<CudaContext>, n: usize) -> Result<PinnedHostSlice<f32>, String> {
    // SAFETY: the caller only touches the staging bytes through `as_slice` /
    // `as_mut_slice`, which wait for the previous copy on the stream first.
    unsafe { ctx.alloc_pinned_with_flags::<f32>(n, 0) }
        .map_err(|e| format!("CUDA pinned staging: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The cache must return the same image for the same key and a different
    /// one (a fresh compile) for a different arch list, without touching the
    /// device: this only exercises the key/cache bookkeeping.
    #[test]
    fn compile_cache_is_keyed_by_source_and_arch() {
        let cc = (1, 2);
        let a = archs(cc);
        assert_eq!(a, vec!["compute_12a".to_string(), "compute_12".to_string()]);
        let b = vec!["compute_12".to_string()];
        assert_ne!(a, b);
        let k1 = key_of("__kernel void k(){}", cc, &[], &a);
        let k2 = key_of("__kernel void k(){}", cc, &[], &a);
        let k3 = key_of("__kernel void k(){}", cc, &[], &b);
        assert_eq!(k1, k2);
        assert_ne!(k1, k3);
    }
}
