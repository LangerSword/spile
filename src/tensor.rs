//! Quantized tensors and the matvec kernels that read them.

use std::sync::Arc;

use memmap2::Mmap;
use rayon::prelude::*;

use crate::quant::{
    dequantize, dot_row, dot_row_multi, dot_row_pair_q8_act_multi_k, dot_row_q8_act,
    dot_row_q8_act_multi_k, multi_act_kernel, multi_act_rowpair_supported, multi_f32_supported,
    multi_q8_act_supported, ActSel, GgmlType, MultiActKernel, Q8Act, MULTI_ACT_MIN_TOKENS,
};

/// `SPILE_QUANT_ACT=1` swaps the f32 activation dots for the int8
/// (`Q8_0` activation x quantized weights) kernels where a type has one.
///
/// Read once: the flag decides a per-call branch, and the environment cannot
/// change under a running process in a way callers expect to observe.
fn quant_act_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SPILE_QUANT_ACT").as_deref() == Ok("1"))
}

/// Fewest output rows a window needs before the once-per-window activation
/// quantization is worth paying.
///
/// `Q8Act::quantize` is scalar and allocates two vectors: ~26 us for an
/// 8192-wide activation, versus ~1.6 us for one f32 row dot. The int8 kernels
/// only save a fraction of a row dot per row, so a handful of rows is a large
/// net loss -- the 4-row hyper-connection inject was 5x slower with
/// `SPILE_QUANT_ACT=1` (6.6 -> 32.7 us/call). Windows below this floor take the
/// plain f32 `dot_row` path, which also keeps their results bit-identical to
/// the flag-off build instead of drifting.
const MIN_QUANT_ACT_ROWS: usize = 128;

/// Fewest tokens a window needs before the register-tile (`dot_row_multi`)
/// kernels beat a per-token `dot_row` loop.
///
/// The tiles hold four tokens and the kernels clamp the last tile, so a
/// two-token window already decodes the row once instead of twice; one token
/// is left to `dot_row`, whose unrolled single-row kernel is faster than
/// tile setup.
const MULTI_MIN_TOKENS: usize = 2;

/// Most tokens a window can hold and still prefer the register-tile kernels
/// over the f32 [`lattice`] path on a type both support.
///
/// `lattice` decodes a row once for the whole window but writes the expanded
/// values back to memory (~10x the block bytes, plus group scales); that only
/// wins once enough tokens reuse the buffer. Grouped MoE windows hold
/// `chunk / experts` tokens -- 2 at chunk 64, 8 at chunk 256 -- and the
/// expansion there cost more than the decode it saved (chunk-64 base prefill:
/// 114 ms/token routed vs 37 per-token). Above this count `lattice`'s single
/// decode per row starts paying for the writes.
const MULTI_WINDOW_MAX_TOKENS: usize = 8;

/// Types [`crate::quant::dot_row_q8_act`] has an integer kernel for.
fn quant_act_type(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::IQ3_XXS | GgmlType::IQ4_XS | GgmlType::Q8_0 | GgmlType::Q5_K | GgmlType::Q6_K
    )
}

/// Smallest tensor window that gets [`Advice::Sequential`] on the weight map.
///
/// The three per-layer expert tensors (`ffn_{gate,up,down}_exps`) are 100+ MiB
/// each and are streamed front-to-back once per prefill chunk; every other
/// tensor in the checkpoint (attention, router, norms, embeddings) is small
/// enough that the page cache keeps it across chunks on its own, and advising
/// it sequential would make the kernel drop those reusable pages. 64 MiB
/// splits the two classes cleanly. Override with `SPILE_MADVISE_MIN_MB`.
const MADVISE_MIN_BYTES: usize = 64 << 20;

/// The mapping advice in force, from `SPILE_MADVISE`:
/// `seq` (default), `random`, `willneed`, `normal`, or `off` to leave the
/// mapping alone. Parsed once per process.
fn mapped_advice() -> Option<memmap2::Advice> {
    use std::sync::OnceLock;
    static ADVICE: OnceLock<Option<memmap2::Advice>> = OnceLock::new();
    *ADVICE.get_or_init(|| match std::env::var("SPILE_MADVISE").ok().as_deref() {
        Some("off") => None,
        Some("normal") => Some(memmap2::Advice::Normal),
        Some("random") => Some(memmap2::Advice::Random),
        Some("willneed") => Some(memmap2::Advice::WillNeed),
        _ => Some(memmap2::Advice::Sequential),
    })
}

/// Read-path advice for one mapped weight window.
///
/// The checkpoint (28 GB) is bigger than RAM on the serving box (15.7 GB, no
/// swap), so a chunked prefill re-reads the expert stream from the device
/// every chunk: pages faulted for layer 3 are evicted long before layer 40
/// ends, and the next chunk starts over. Fault-at-a-time readahead is
/// [128 KiB][ra]; `MADV_SEQUENTIAL` lets the kernel widen that window and drop
/// pages behind the faulting address instead of holding dead expert bytes
/// against the following tensors. The advice only changes reclaim and
/// readahead policy, never the bytes a kernel reads, so results stay
/// bit-identical.
///
/// [ra]: https://man7.org/linux/man-pages/man2/madvise.2.html
fn advise_window(map: &Mmap, start: usize, len: usize) {
    use std::sync::OnceLock;
    static MIN: OnceLock<usize> = OnceLock::new();
    let Some(advice) = mapped_advice() else {
        return;
    };
    let min = *MIN.get_or_init(|| {
        std::env::var("SPILE_MADVISE_MIN_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|m| m << 20)
            .unwrap_or(MADVISE_MIN_BYTES)
    });
    if len < min {
        return;
    }
    // Best effort: a kernel that rejects the advice (or a VMA count limit)
    // must not fail the load, since the advice is a hint.
    let _ = map.advise_range(advice, start, len);
}

/// Where a tensor's bytes live.
#[derive(Clone)]
pub enum Storage {
    /// Copied into memory at load.
    Owned(Vec<u8>),
    /// A window of a mapped file: the OS pages it in on demand and can evict it,
    /// which is what makes a model bigger than RAM runnable.
    Mapped {
        map: Arc<Mmap>,
        start: usize,
        len: usize,
    },
}

impl Storage {
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v,
            Self::Mapped { map, start, len } => &map[*start..*start + *len],
        }
    }
}

/// The byte window of a mapped tensor, movable to another thread so the read
/// can be started while the current layer computes.
///
/// Only the page-cache advice uses it: the bytes a kernel reads are the same
/// with or without a readahead, so a prefetched run stays bit-identical.
#[derive(Clone)]
pub struct MappedRange {
    map: Arc<Mmap>,
    start: usize,
    len: usize,
}

impl MappedRange {
    /// Bytes covered by the window.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Ask the kernel to start pulling the window into the page cache now
    /// (`MADV_WILLNEED`), returning the bytes the advice covered.
    ///
    /// On a file mapping this queues readahead rather than waiting for it, so
    /// the caller can overlap the read with compute. Best effort: a kernel that
    /// rejects the advice returns 0 and the pages fault in as they would have.
    pub fn willneed(&self) -> usize {
        if self.len == 0 {
            return 0;
        }
        match self
            .map
            .advise_range(memmap2::Advice::WillNeed, self.start, self.len)
        {
            Ok(()) => self.len,
            Err(_) => 0,
        }
    }
}

impl std::fmt::Debug for Storage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Owned(v) => write!(f, "Owned({} bytes)", v.len()),
            Self::Mapped { start, len, .. } => {
                write!(f, "Mapped({start}..{}, {} bytes)", start + len, len)
            }
        }
    }
}

/// A 2D tensor kept in its quantized form: `rows` output rows of `cols` values each.
///
/// The data is row-major with no padding between rows, so each row is a whole
/// number of quant blocks.
#[derive(Debug, Clone)]
pub struct Qt {
    ty: GgmlType,
    rows: usize,
    cols: usize,
    data: Storage,
    #[cfg(feature = "gpu")]
    gpu: Option<Arc<std::sync::Mutex<crate::gpu::Head>>>,
    #[cfg(feature = "cuda")]
    cuda: Option<Arc<std::sync::Mutex<crate::cuda::CudaHead>>>,
}

/// One expert window for [`Qt::matmul_groups_acts_rowmajor`].
///
/// `start .. start + rows` is the window's slice of the tensor (one expert's
/// gate/up rows, or its down rows) and `order` names the activations -- by
/// index into the call's `acts` -- it is dotted against, in output order.
#[derive(Clone, Copy)]
pub struct ActGroup<'a> {
    pub start: usize,
    pub rows: usize,
    pub order: &'a [usize],
}

impl Qt {
    /// Build from raw bytes. Returns None unless `data` is exactly the size the
    /// shape and type call for.
    pub fn from_parts(ty: GgmlType, rows: usize, cols: usize, data: Vec<u8>) -> Option<Self> {
        let row_bytes = ty.n_bytes_for(cols)?;
        if data.len() != row_bytes.checked_mul(rows)? {
            return None;
        }
        Some(Self {
            ty,
            rows,
            cols,
            data: Storage::Owned(data),
            #[cfg(feature = "gpu")]
            gpu: None,
            #[cfg(feature = "cuda")]
            cuda: None,
        })
    }

    /// Build over a window of a mapped file: no copy, pages read on demand.
    pub fn from_mapped(
        ty: GgmlType,
        rows: usize,
        cols: usize,
        map: Arc<Mmap>,
        start: usize,
    ) -> Option<Self> {
        let row_bytes = ty.n_bytes_for(cols)?;
        let len = row_bytes.checked_mul(rows)?;
        if start.checked_add(len)? > map.len() {
            return None;
        }
        advise_window(&map, start, len);
        Some(Self {
            ty,
            rows,
            cols,
            data: Storage::Mapped { map, start, len },
            #[cfg(feature = "gpu")]
            gpu: None,
            #[cfg(feature = "cuda")]
            cuda: None,
        })
    }

    pub fn ty(&self) -> GgmlType {
        self.ty
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn data(&self) -> &[u8] {
        self.data.as_slice()
    }

    /// The tensor's window into the model mapping, for starting a read ahead of
    /// the layer that will read it. `None` for a copied tensor, which is
    /// already resident and needs no readahead.
    pub fn mapped_range(&self) -> Option<MappedRange> {
        match &self.data {
            Storage::Owned(_) => None,
            Storage::Mapped { map, start, len } => Some(MappedRange {
                map: map.clone(),
                start: *start,
                len: *len,
            }),
        }
    }

    /// Dequantize one row into `out` (`out.len() == cols`).
    pub fn row(&self, r: usize, out: &mut [f32]) {
        assert!(r < self.rows, "row out of range");
        assert_eq!(out.len(), self.cols, "row buffer has the wrong length");
        let (block_elems, block_bytes) = self.ty.block();
        let blocks = self.cols / block_elems;
        let data = self.data.as_slice();
        let row = &data[r * blocks * block_bytes..(r + 1) * blocks * block_bytes];
        for b in 0..blocks {
            dequantize(
                self.ty,
                &row[b * block_bytes..(b + 1) * block_bytes],
                &mut out[b * block_elems..(b + 1) * block_elems],
            )
            .expect("row data validated at construction");
        }
    }

    /// Try to keep this projection on Vulkan within a buffer budget in bytes.
    pub fn offload(&mut self, budget: usize) -> Result<(), String> {
        #[cfg(feature = "gpu")]
        {
            self.gpu = Some(Arc::new(std::sync::Mutex::new(crate::gpu::Head::new(
                self, budget,
            )?)));
            Ok(())
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = budget;
            Err("build with --features gpu".into())
        }
    }

    /// Try to keep this projection on CUDA within a buffer budget in bytes.
    pub fn offload_cuda(&mut self, budget: usize) -> Result<(), String> {
        #[cfg(feature = "cuda")]
        {
            self.cuda = Some(Arc::new(std::sync::Mutex::new(crate::cuda::CudaHead::new(
                self, budget,
            )?)));
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = budget;
            Err("build with --features cuda".into())
        }
    }

    /// `out[r] = dot(row r, x)` for a single token vector.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &self.gpu {
            if x.len() == self.cols
                && out.len() == self.rows
                && gpu.lock().is_ok_and(|mut g| g.run(x, out))
            {
                return;
            }
        }
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &self.cuda {
            if x.len() == self.cols
                && out.len() == self.rows
                && cuda.lock().is_ok_and(|mut c| c.run(x, out))
            {
                return;
            }
        }
        self.matvec_rows(0, x, out);
    }

    /// `out[r] = dot(row start + r, x)`: one matvec over a window of rows, for
    /// tensors that stack several matrices (experts) along the row axis.
    pub fn matvec_rows(&self, start: usize, x: &[f32], out: &mut [f32]) {
        /// Below this row count the thread hand-off costs more than it saves.
        const PAR_MIN_ROWS: usize = 256;
        assert_eq!(x.len(), self.cols, "matvec input has the wrong length");
        assert!(
            start + out.len() <= self.rows,
            "matvec row window out of range"
        );
        let (block_elems, block_bytes) = self.ty.block();
        let blocks_per_row = self.cols / block_elems;
        let row_bytes = blocks_per_row * block_bytes;
        let data = self.data.as_slice();
        let ty = self.ty;
        static INT8: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var("SPILE_INT8").as_deref() == Ok("1"));
        if ty == GgmlType::Q8_0
            && out.len() >= PAR_MIN_ROWS
            && *INT8
            && crate::q8::matvec(
                &data[start * row_bytes..(start + out.len()) * row_bytes],
                x,
                out,
            )
        {
            return;
        }
        // Env-gated fast path: quantize the activation once for the whole
        // matvec and run the int8 kernels. The quantization cost is amortized
        // over every row, and the numbers drift by the 8-bit rounding of `x`
        // (see `quant::Q8Act`), which is why it is off by default. Narrow
        // windows (the hyper-connection inject is 4 rows over 8192 columns)
        // cannot amortize it, so they stay on the f32 path below.
        if quant_act_on() && quant_act_type(ty) && out.len() >= MIN_QUANT_ACT_ROWS {
            let act = Q8Act::quantize(x);
            let dot = |r: usize| {
                let row = &data[(start + r) * row_bytes..(start + r + 1) * row_bytes];
                dot_row_q8_act(ty, row, &act).unwrap_or_else(|| dot_row(ty, row, x))
            };
            if out.len() >= PAR_MIN_ROWS {
                out.par_iter_mut()
                    .enumerate()
                    .for_each(|(r, o)| *o = dot(r));
            } else {
                for (r, o) in out.iter_mut().enumerate() {
                    *o = dot(r);
                }
            }
            return;
        }
        let dot = |r: usize| {
            dot_row(
                ty,
                &data[(start + r) * row_bytes..(start + r + 1) * row_bytes],
                x,
            )
        };
        if out.len() >= PAR_MIN_ROWS {
            out.par_iter_mut()
                .enumerate()
                .for_each(|(r, o)| *o = dot(r));
        } else {
            for (r, o) in out.iter_mut().enumerate() {
                *o = dot(r);
            }
        }
    }

    /// Batched matvec: `out[t * rows + r] = dot(row start + r, xs[t])` for every
    /// chunk row `t`.
    ///
    /// This is chunked prefill's whole point: each weight row is dequantized
    /// once and dotted against every token of the chunk, so the projection's
    /// bytes are read from the page cache once per chunk instead of once per
    /// token. Every value is still a `dot_row` in the same order as
    /// [`Qt::matvec_rows`], so the result is bit-identical to looping the
    /// matvec over the chunk's rows.
    pub fn matmul_rows(
        &self,
        start: usize,
        rows: usize,
        xs: &[f32],
        tokens: usize,
        out: &mut [f32],
    ) {
        // Row-major scratch: one weight row's dots for the whole chunk are
        // contiguous, so the parallel worker owns a whole row's output and the
        // row's bytes are read once for every token in the chunk.
        let mut tmp = vec![0.0f32; rows * tokens];
        self.matmul_rows_scratch(start, rows, xs, tokens, out, &mut tmp);
    }

    /// [`Qt::matmul_rows`] with the row-major transpose scratch supplied by the
    /// caller.
    ///
    /// A caller that runs many windows in a row (the grouped MoE runs one per
    /// expert, three per expert) would otherwise allocate `rows * tokens`
    /// floats -- and fault in a fresh page range -- for every window. The
    /// buffer is resized to `rows * tokens` and fully overwritten here, so a
    /// reused buffer cannot leak a previous window's values.
    pub fn matmul_rows_scratch(
        &self,
        start: usize,
        rows: usize,
        xs: &[f32],
        tokens: usize,
        out: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        assert!(tokens > 0, "matmul needs at least one row");
        assert_eq!(
            xs.len(),
            tokens * self.cols,
            "matmul input has the wrong length"
        );
        assert_eq!(
            out.len(),
            tokens * rows,
            "matmul output has the wrong length"
        );
        assert!(start + rows <= self.rows, "matmul row window out of range");
        let (block_elems, block_bytes) = self.ty.block();
        let blocks_per_row = self.cols / block_elems;
        let row_bytes = blocks_per_row * block_bytes;
        let data = self.data.as_slice();
        let ty = self.ty;
        let cols = self.cols;
        let window = &data[start * row_bytes..(start + rows) * row_bytes];
        // Every kernel below writes all `rows * tokens` slots before
        // `transpose_token_major` reads them, so a reused buffer's stale values
        // are never observed. Grow only: `clear()` + `resize(_, 0.0)` rewrote
        // the whole buffer (12.6 MB at 12288 x 256) with zeros the kernel then
        // overwrote, and the clear forced the zero-fill to repeat on every
        // reuse instead of only when the window outgrows the buffer.
        if scratch.len() < rows * tokens {
            scratch.resize(rows * tokens, 0.0);
        }
        let tmp = &mut scratch[..rows * tokens];
        // Env-gated fast path for prefill: quantize each token's activation
        // once, then every row dots all of them with the int8 kernels. Unlike
        // the `lattice` path below this re-reads each row's grid/packed bytes
        // per token, so it only pays off when the integer dot's extra
        // throughput beats the once-per-row decode, and when there are enough
        // rows to amortize the per-token quantization (see
        // [`MIN_QUANT_ACT_ROWS`]). Grouped MoE windows hand this a whole
        // expert (hundreds of rows) per expert, however few tokens that expert
        // drew, so they clear the floor.
        if quant_act_on() && quant_act_type(ty) && rows >= MIN_QUANT_ACT_ROWS {
            let acts: Vec<Q8Act> = (0..tokens)
                .map(|t| Q8Act::quantize(&xs[t * cols..(t + 1) * cols]))
                .collect();
            // Decode-once/dot-N: one row's blocks are decoded once and dotted
            // against the whole chunk (bit-exact with the per-token loop).
            // Resolve the kernel once per window: the per-row safe entry would
            // re-run two validation loops and read SPILE_MULTI_AVX512 from the
            // environment for every row of the window.
            let kern = (tokens >= MULTI_ACT_MIN_TOKENS && multi_q8_act_supported(ty))
                .then(|| multi_act_kernel(ty))
                .flatten();
            if let Some(k) = kern {
                let sel = ActSel {
                    acts: &acts,
                    order: None,
                };
                let step = if multi_act_rowpair_supported(k) { 2 } else { 1 };
                if rows >= 256 || rows * tokens >= 4096 {
                    tmp.par_chunks_mut(step * tokens)
                        .enumerate()
                        .for_each(|(p, slots)| {
                            let first = p * step;
                            dot_rows_multi_k(
                                k,
                                window,
                                first,
                                (rows - first).min(step),
                                row_bytes,
                                sel,
                                slots,
                                tokens,
                            );
                        });
                } else {
                    dot_rows_multi_k(k, window, 0, rows, row_bytes, sel, tmp, tokens);
                }
                transpose_token_major(tmp, tokens, rows, out);
                return;
            }
            let run = |r: usize, slot: &mut [f32]| {
                let row = &window[r * row_bytes..(r + 1) * row_bytes];
                for (t, o) in slot.iter_mut().enumerate() {
                    *o = dot_row_q8_act(ty, row, &acts[t])
                        .unwrap_or_else(|| dot_row(ty, row, &xs[t * cols..(t + 1) * cols]));
                }
            };
            if rows >= 256 || rows * tokens >= 4096 {
                tmp.par_chunks_mut(tokens)
                    .enumerate()
                    .for_each(|(r, slot)| run(r, slot));
            } else {
                for (r, slot) in tmp.chunks_exact_mut(tokens).enumerate() {
                    run(r, slot);
                }
            }
            transpose_token_major(tmp, tokens, rows, out);
            return;
        }
        // Register-tile fast path for narrow windows: these types all have a
        // `lattice` plan too, and the lattice branch below used to shadow this
        // one for every window size, so the tile kernels were unreachable for
        // exactly the types they support. A narrow window (grouped MoE at
        // prefill chunk <= 256) decodes a row once into registers and dots the
        // window's tokens from there, which is the same single decode without
        // the f32 expansion and its write traffic.
        let multi_narrow = (MULTI_MIN_TOKENS..=MULTI_WINDOW_MAX_TOKENS).contains(&tokens)
            && multi_f32_supported(ty);
        // Fast path: decode each row's blocks into the exact per-element
        // lattice plus its group scales once, then dot every token of the
        // chunk against that buffer. Reproduces `dot_row`'s per-output
        // summation order exactly (see [`lattice`]).
        if lattice::supported(ty) && !multi_narrow {
            let mut deq = lattice::Decoded::new(cols);
            // Grouped calls arrive with a handful of tokens per expert (chunk
            // 64 over 256 experts is ~2), so `rows * tokens` stays far below
            // 4096 and the grouped path used to run serial while the per-token
            // matvec_rows path parallelised over rows (`PAR_MIN_ROWS = 256`).
            // Parallelise on the row count too, matching matvec_rows.
            if rows >= 256 || rows * tokens >= 4096 {
                tmp.par_chunks_mut(tokens).enumerate().for_each_init(
                    || lattice::Decoded::new(cols),
                    |deq, (r, slot)| {
                        deq.decode(ty, &window[r * row_bytes..(r + 1) * row_bytes]);
                        deq.dot_chunk(xs, cols, slot);
                    },
                );
            } else {
                for (r, slot) in tmp.chunks_exact_mut(tokens).enumerate() {
                    deq.decode(ty, &window[r * row_bytes..(r + 1) * row_bytes]);
                    deq.dot_chunk(xs, cols, slot);
                }
            }
            transpose_token_major(tmp, tokens, rows, out);
            return;
        }
        let multi = tokens >= MULTI_MIN_TOKENS && multi_f32_supported(ty);
        let run = |r: usize, slot: &mut [f32]| {
            let row = &window[r * row_bytes..(r + 1) * row_bytes];
            if multi && dot_row_multi(ty, row, xs, cols, slot) {
                return;
            }
            for (t, o) in slot.iter_mut().enumerate() {
                *o = dot_row(ty, row, &xs[t * cols..(t + 1) * cols]);
            }
        };
        // Same parallel floor as the lattice branch above: a grouped window is
        // a whole expert (hundreds of rows) even when it drew two tokens.
        if rows >= 256 || rows * tokens >= 4096 {
            tmp.par_chunks_mut(tokens)
                .enumerate()
                .for_each(|(r, slot)| run(r, slot));
        } else {
            for (r, slot) in tmp.chunks_exact_mut(tokens).enumerate() {
                run(r, slot);
            }
        }
        // Transpose into the token-major layout the callers read.
        transpose_token_major(tmp, tokens, rows, out);
    }

    /// Whether [`Qt::matmul_rows_scratch_acts`] (and the flag-gated int8 path
    /// inside [`Qt::matmul_rows_scratch`]) would run integer dots for this
    /// tensor: `SPILE_QUANT_ACT=1` and a type with an integer activation
    /// kernel.
    ///
    /// A prefill caller that walks many windows over the same chunk rows (the
    /// grouped MoE runs one per expert per matrix) uses this to decide once
    /// whether paying one `Q8Act::quantize` per chunk row up front is worth
    /// it.
    pub fn wants_quant_act(&self) -> bool {
        quant_act_on() && quant_act_type(self.ty)
    }

    /// [`Qt::matmul_rows_scratch`] with the chunk's activation quantization
    /// hoisted out of the call.
    ///
    /// `acts[t]` must be `Q8Act::quantize(&xs[t * cols..(t + 1) * cols])`. The
    /// values are the ones the flag-gated fast path inside
    /// [`Qt::matmul_rows_scratch`] computes for itself, so results are
    /// identical to calling that per window -- only the number of scalar
    /// quantization passes changes: a grouped prefill run visits
    /// `experts x matrices` windows over the same chunk rows, and each of them
    /// would otherwise re-quantize every token it drew.
    ///
    /// Falls back to [`Qt::matmul_rows_scratch`] when this tensor's type has no
    /// integer kernel, so an unsupported-type window is exact and unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_rows_scratch_acts(
        &self,
        start: usize,
        rows: usize,
        xs: &[f32],
        tokens: usize,
        out: &mut [f32],
        scratch: &mut Vec<f32>,
        acts: &[Q8Act],
    ) {
        if !self.wants_quant_act() {
            self.matmul_rows_scratch(start, rows, xs, tokens, out, scratch);
            return;
        }
        assert_eq!(acts.len(), tokens, "one activation per chunk row");
        assert_eq!(
            xs.len(),
            tokens * self.cols,
            "matmul input has the wrong length"
        );
        assert_eq!(
            out.len(),
            tokens * rows,
            "matmul output has the wrong length"
        );
        assert!(start + rows <= self.rows, "matmul row window out of range");
        let (block_elems, block_bytes) = self.ty.block();
        let blocks_per_row = self.cols / block_elems;
        let row_bytes = blocks_per_row * block_bytes;
        let data = self.data.as_slice();
        let ty = self.ty;
        let cols = self.cols;
        let window = &data[start * row_bytes..(start + rows) * row_bytes];
        // Every kernel below writes all `rows * tokens` slots before
        // `transpose_token_major` reads them, so a reused buffer's stale values
        // are never observed. Grow only: `clear()` + `resize(_, 0.0)` rewrote
        // the whole buffer (12.6 MB at 12288 x 256) with zeros the kernel then
        // overwrote, and the clear forced the zero-fill to repeat on every
        // reuse instead of only when the window outgrows the buffer.
        if scratch.len() < rows * tokens {
            scratch.resize(rows * tokens, 0.0);
        }
        let tmp = &mut scratch[..rows * tokens];
        // Decode-once/dot-N over the window's tokens: the row is decoded once
        // and dotted against every activation, bit-exact with the loop below.
        // Consecutive rows pair (one activation load feeds two weight rows).
        let kern = (tokens >= MULTI_ACT_MIN_TOKENS && multi_q8_act_supported(ty))
            .then(|| multi_act_kernel(ty))
            .flatten();
        if let Some(k) = kern {
            let sel = ActSel { acts, order: None };
            let step = if multi_act_rowpair_supported(k) { 2 } else { 1 };
            if rows >= 256 || rows * tokens >= 4096 {
                tmp.par_chunks_mut(step * tokens)
                    .enumerate()
                    .for_each(|(p, slots)| {
                        let first = p * step;
                        dot_rows_multi_k(
                            k,
                            window,
                            first,
                            (rows - first).min(step),
                            row_bytes,
                            sel,
                            slots,
                            tokens,
                        );
                    });
            } else {
                dot_rows_multi_k(k, window, 0, rows, row_bytes, sel, tmp, tokens);
            }
            transpose_token_major(tmp, tokens, rows, out);
            return;
        }
        let run = |r: usize, slot: &mut [f32]| {
            let row = &window[r * row_bytes..(r + 1) * row_bytes];
            for (t, o) in slot.iter_mut().enumerate() {
                *o = dot_row_q8_act(ty, row, &acts[t])
                    .unwrap_or_else(|| dot_row(ty, row, &xs[t * cols..(t + 1) * cols]));
            }
        };
        if rows >= 256 || rows * tokens >= 4096 {
            tmp.par_chunks_mut(tokens)
                .enumerate()
                .for_each(|(r, slot)| run(r, slot));
        } else {
            for (r, slot) in tmp.chunks_exact_mut(tokens).enumerate() {
                run(r, slot);
            }
        }
        transpose_token_major(tmp, tokens, rows, out);
    }

    /// [`Qt::matmul_rows_scratch_acts`] with a per-row activation *order*.
    ///
    /// `order[t]` names the `acts` entry (and so the chunk row) that output row
    /// `t` is dotted against, while `xs` stays the caller's gathered block in
    /// the order the rows are visited. A grouped prefill that gathers an
    /// expert's tokens into `xs_e` therefore hands in each token's
    /// already-quantized activation by index instead of cloning a `Q8Act`
    /// (a `Vec` of the whole hidden width) once per `(token, expert)` pair.
    /// The dots and their order are unchanged, so the values are identical to
    /// [`Qt::matmul_rows_scratch_acts`] called with cloned acts.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_rows_scratch_acts_ord(
        &self,
        start: usize,
        rows: usize,
        xs: &[f32],
        order: &[usize],
        out: &mut [f32],
        scratch: &mut Vec<f32>,
        acts: &[Q8Act],
    ) {
        if !self.wants_quant_act() {
            self.matmul_rows_scratch(start, rows, xs, order.len(), out, scratch);
            return;
        }
        let tokens = order.len();
        assert!(!order.is_empty(), "matmul needs at least one row");
        assert_eq!(
            xs.len(),
            tokens * self.cols,
            "matmul input has the wrong length"
        );
        assert_eq!(
            out.len(),
            tokens * rows,
            "matmul output has the wrong length"
        );
        assert!(start + rows <= self.rows, "matmul row window out of range");
        let (block_elems, block_bytes) = self.ty.block();
        let blocks_per_row = self.cols / block_elems;
        let row_bytes = blocks_per_row * block_bytes;
        let data = self.data.as_slice();
        let ty = self.ty;
        let cols = self.cols;
        let window = &data[start * row_bytes..(start + rows) * row_bytes];
        // Every kernel below writes all `rows * tokens` slots before
        // `transpose_token_major` reads them, so a reused buffer's stale values
        // are never observed. Grow only: `clear()` + `resize(_, 0.0)` rewrote
        // the whole buffer (12.6 MB at 12288 x 256) with zeros the kernel then
        // overwrote, and the clear forced the zero-fill to repeat on every
        // reuse instead of only when the window outgrows the buffer.
        if scratch.len() < rows * tokens {
            scratch.resize(rows * tokens, 0.0);
        }
        let tmp = &mut scratch[..rows * tokens];
        // Decode-once/dot-N, activation looked up through `order` so a grouped
        // expert window dots its gathered rows in one pass over the weights.
        // Consecutive rows pair (one activation load feeds two weight rows).
        let kern = (tokens >= MULTI_ACT_MIN_TOKENS && multi_q8_act_supported(ty))
            .then(|| multi_act_kernel(ty))
            .flatten();
        if let Some(k) = kern {
            let sel = ActSel {
                acts,
                order: Some(order),
            };
            let step = if multi_act_rowpair_supported(k) { 2 } else { 1 };
            if rows >= 256 || rows * tokens >= 4096 {
                tmp.par_chunks_mut(step * tokens)
                    .enumerate()
                    .for_each(|(p, slots)| {
                        let first = p * step;
                        dot_rows_multi_k(
                            k,
                            window,
                            first,
                            (rows - first).min(step),
                            row_bytes,
                            sel,
                            slots,
                            tokens,
                        );
                    });
            } else {
                dot_rows_multi_k(k, window, 0, rows, row_bytes, sel, tmp, tokens);
            }
            transpose_token_major(tmp, tokens, rows, out);
            return;
        }
        let run = |r: usize, slot: &mut [f32]| {
            let row = &window[r * row_bytes..(r + 1) * row_bytes];
            for (t, o) in slot.iter_mut().enumerate() {
                *o = dot_row_q8_act(ty, row, &acts[order[t]])
                    .unwrap_or_else(|| dot_row(ty, row, &xs[t * cols..(t + 1) * cols]));
            }
        };
        if rows >= 256 || rows * tokens >= 4096 {
            tmp.par_chunks_mut(tokens)
                .enumerate()
                .for_each(|(r, slot)| run(r, slot));
        } else {
            for (r, slot) in tmp.chunks_exact_mut(tokens).enumerate() {
                run(r, slot);
            }
        }
        transpose_token_major(tmp, tokens, rows, out);
    }

    /// Rows of one window per rayon job in [`Qt::matmul_groups_acts_rowmajor`]:
    /// an expert that drew two tokens still splits into dozens of independent
    /// dots, so the flat pass has thousands of jobs instead of one per expert.
    /// `SPILE_GROUP_ROWS` overrides [`GROUP_ROWS_DEFAULT`] for job-shape probes.
    #[inline]
    fn group_rows() -> usize {
        use std::sync::OnceLock;
        static N: OnceLock<usize> = OnceLock::new();
        *N.get_or_init(|| {
            std::env::var("SPILE_GROUP_ROWS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|n| *n > 0)
                .unwrap_or(Self::GROUP_ROWS_DEFAULT)
        })
    }

    /// Default rows per job when no override is set.
    const GROUP_ROWS_DEFAULT: usize = 32;

    /// Many expert windows of this tensor as ONE parallel pass.
    ///
    /// This is [`Qt::matmul_rows_scratch_acts_ord`] with the windows stacked:
    /// the grouped MoE runs `experts x matrices` windows per chunk, and one
    /// rayon fork-join per window (none at all when a window is narrow) made
    /// the parallel regions themselves the cost. Here every `(window, 32 rows)`
    /// pair is one job in a single `par_iter_mut`, each row still decoded once
    /// and dotted against its window's activations by
    /// [`dot_row_q8_act_multi`] -- the same kernel, the same activation per
    /// output, so every value is bit-identical to the per-window calls.
    ///
    /// `out` is the concatenation of each group's `rows * order.len()` block,
    /// row-major (`row r` of `order.len()` dots at `r * order.len() ..`): the
    /// layout the per-window call transposes out of, kept as-is so the caller
    /// can consume rows contiguously. `acts[i]` is dotted against output `t`
    /// of a group whose `order[t] == i`.
    ///
    /// Returns `false` (leaving `out` untouched) when the type has no
    /// multi-activation kernel, so the caller keeps its per-window loop.
    pub fn matmul_groups_acts_rowmajor(
        &self,
        groups: &[ActGroup<'_>],
        acts: &[Q8Act],
        out: &mut [f32],
    ) -> bool {
        let ty = self.ty;
        if !multi_q8_act_supported(ty) {
            return false;
        }
        // Resolve once: every job below dots thousands of rows through it.
        let Some(kern) = multi_act_kernel(ty) else {
            return false;
        };
        let (block_elems, block_bytes) = ty.block();
        let blocks_per_row = self.cols / block_elems;
        let row_bytes = blocks_per_row * block_bytes;
        let data = self.data.as_slice();
        let width = acts.first().map_or(self.cols, Q8Act::len);
        assert_eq!(width, self.cols, "activations do not match the row width");
        let want: usize = groups.iter().map(|g| g.rows * g.order.len()).sum();
        assert_eq!(
            want,
            out.len(),
            "grouped matmul output has the wrong length"
        );
        // (first row, window order, this job's row-major output block)
        let mut jobs: Vec<(usize, &[usize], &mut [f32])> = Vec::new();
        let mut rest: &mut [f32] = out;
        for g in groups {
            let n = g.order.len();
            if n == 0 || g.rows == 0 {
                continue;
            }
            assert!(
                g.start + g.rows <= self.rows,
                "grouped matmul row window out of range"
            );
            let (mine, tail) = std::mem::take(&mut rest).split_at_mut(g.rows * n);
            rest = tail;
            let mut cur: &mut [f32] = mine;
            let mut a = 0;
            let step = Self::group_rows();
            while a < g.rows {
                let b = step.min(g.rows - a);
                let (blk, left) = std::mem::take(&mut cur).split_at_mut(b * n);
                cur = left;
                jobs.push((g.start + a, g.order, blk));
                a += b;
            }
        }
        debug_assert!(rest.is_empty(), "grouped matmul left output unused");
        jobs.par_iter_mut().with_min_len(1).for_each(|job| {
            let order = job.1;
            let n = order.len();
            // Rows within a job are consecutive, so they pair: one activation
            // load feeds two weight rows (see [`dot_rows_multi_k`]).
            dot_rows_multi_k(
                kern,
                data,
                job.0,
                job.2.len() / n,
                row_bytes,
                ActSel {
                    acts,
                    order: Some(order),
                },
                job.2,
                n,
            );
        });
        true
    }

    /// Batched matvec over the whole tensor ([`Qt::matmul_rows`] from row 0).
    pub fn matmul(&self, xs: &[f32], tokens: usize, out: &mut [f32]) {
        self.matmul_rows(0, self.rows, xs, tokens, out);
    }
}

/// Whether the row-pair kernels are armed. **Off by default**: measured on the
/// Zen4 bench box, pairing two rows per activation tile is 25% slower on
/// IQ3_XXS (`gate+up`, 16.4-17.4 vs 22-23 GMAC/s t1, 128-138 vs 182-185 t12)
/// and 1-4% slower on IQ4_XS -- halving the activation tile from eight tokens
/// to four costs more ILP than the shared activation load buys, so the per-row
/// kernel keeps the window. `SPILE_ROW_PAIR=1` arms it for an A/B on another
/// core (the pair kernels are bit-exact: `row_pair_kernels_match_single_row_bits`).
fn row_pair_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    // Off by default: the pair bodies are bit-exact (`row_pair_kernels_match_
    // single_row_bits`), but measured on the target box at 6 threads over the
    // attn projection shape (12288x2048x256, shared act set) they *lose* --
    // Q8_0 127.2 -> 113.1, Q6_K 124.0 -> 97.7, Q5_K 81.7 -> 74.3 GMAC/s -- so
    // the shape is not activation-traffic-bound there and the halved token
    // tile's doubled weight decode costs more than the saved activation loads
    // (see evidence.md, wave 49 lane B). `SPILE_ROW_PAIR=1` re-enables them.
    *ON.get_or_init(|| std::env::var("SPILE_ROW_PAIR").as_deref() == Ok("1"))
}

/// Dot `nrows` consecutive rows of `window` (`first` is the row the window
/// starts at) against the same activations, writing `tokens` floats per row
/// into `slots`.
///
/// Consecutive rows go through [`dot_row_pair_q8_act_multi_k`] when the kernel
/// has a two-row body -- each activation is then loaded once for two rows --
/// with an odd trailing row on the single-row kernel. Every value is the one
/// the single-row kernel writes, so the layout of the result is unchanged.
#[allow(clippy::too_many_arguments)]
fn dot_rows_multi_k(
    kern: MultiActKernel,
    data: &[u8],
    first: usize,
    nrows: usize,
    row_bytes: usize,
    sel: ActSel<'_>,
    slots: &mut [f32],
    tokens: usize,
) {
    let mut i = 0;
    if row_pair_on() && multi_act_rowpair_supported(kern) {
        while i + 1 < nrows {
            let r = first + i;
            let (head, _) = slots[i * tokens..].split_at_mut(2 * tokens);
            let (s0, s1) = head.split_at_mut(tokens);
            dot_row_pair_q8_act_multi_k(
                kern,
                &data[r * row_bytes..(r + 1) * row_bytes],
                &data[(r + 1) * row_bytes..(r + 2) * row_bytes],
                sel,
                s0,
                s1,
            );
            i += 2;
        }
    }
    while i < nrows {
        let r = first + i;
        dot_row_q8_act_multi_k(
            kern,
            &data[r * row_bytes..(r + 1) * row_bytes],
            sel,
            &mut slots[i * tokens..(i + 1) * tokens],
        );
        i += 1;
    }
}

/// Copy `rows x tokens` row-major scratch into the token-major layout callers read.
///
/// Pure copy, so it is bit-exact by construction; only the memory order
/// changes. A prefill projection is `rows * tokens` f32 (12288 x 256 is
/// 12.6 MB), and the naive column walk reads `tmp` with a stride of
/// `tokens * 4` bytes: every element of a column touches a different cache
/// line, so the 12.6 MB moves at main-memory latency and the output write of
/// each row evicts the lines the next row needs (~10 ms per projection).
///
/// The blocked version stages 32x32 tiles (4 KB) on the stack: the load walks
/// `tmp` contiguously row by row, the store walks `out` contiguously row by
/// row, and each byte of both buffers is touched once. Small windows (grouped
/// MoE hands over a few tokens per expert) fit in L1 anyway, so they keep the
/// direct loop and skip the tile overhead.
fn transpose_token_major(tmp: &[f32], tokens: usize, rows: usize, out: &mut [f32]) {
    debug_assert_eq!(tmp.len(), rows * tokens);
    debug_assert_eq!(out.len(), rows * tokens);
    const TILE: usize = 32;
    if rows * tokens <= TILE * TILE {
        for (t, row) in out.chunks_exact_mut(rows).enumerate() {
            for (r, o) in row.iter_mut().enumerate() {
                *o = tmp[r * tokens + t];
            }
        }
        return;
    }
    let mut tile = [[0.0f32; TILE]; TILE];
    let mut r0 = 0;
    while r0 < rows {
        let r1 = (r0 + TILE).min(rows);
        let mut t0 = 0;
        while t0 < tokens {
            let t1 = (t0 + TILE).min(tokens);
            // Contiguous loads of every `tmp` row in the tile.
            for r in r0..r1 {
                let src = &tmp[r * tokens + t0..r * tokens + t1];
                tile[r - r0][..t1 - t0].copy_from_slice(src);
            }
            // Contiguous stores along `out`'s row axis for every token.
            for t in t0..t1 {
                let dst = &mut out[t * rows + r0..t * rows + r1];
                for (o, tr) in dst.iter_mut().zip(&tile[..r1 - r0]) {
                    *o = tr[t - t0];
                }
            }
            t0 = t1;
        }
        r0 = r1;
    }
}

/// Dequantize-once batched projection kernels.
///
/// `dot_row` re-decodes a weight row's blocks for every token it dots. For a
/// chunk of `T` tokens that is `T` decodes of the same bytes. These kernels
/// decode a row ONCE into
///
/// * `vals` — the exact per-element lattice value `dot_row` multiplies `x` by
///   (an integer grid value times +/-1, both exact in `f32`), and
/// * `scales` — the one scale factor `dot_row` applies to a whole 32-value
///   group after summing that group's products,
///
/// then run the chunk's tokens against that buffer. Because `dot_row`'s AVX2
/// kernels accumulate per 32-value group in eight lanes, `hsum` the lanes with
/// `(a0+a4 + a1+a5) + (a2+a6 + a3+a7)`, multiply by the group scale and add
/// that to the running total, this reproduces the same rounding decisions in
/// the same order — so results are bit-identical to looping `dot_row`, not
/// merely close.
///
/// Types whose kernels fold a scale into each element (Q4_K, Q5_K, IQ4_XS) or
/// apply a block scale outside per-16 integer-scale accumulation (Q6_K) do not
/// share the `hsum(group) * scale` shape, so each gets its own reduction plan
/// below, mirroring its AVX2 kernel's lane assignment and combine tree.
/// Types that are not listed (`F32`/`F16`/`BF16`'s eight unrolled accumulators) keep
/// the `dot_row` loop in `matmul_rows`, which is exact by construction.
///
/// `quant::dot_row`'s portable path calls into here too (`quant::dot_row_scalar`),
/// so this module is the single decoder for these six types on every host.
pub(crate) mod lattice {
    use crate::quant::GgmlType;

    /// Values per group the scale is applied to for the `Q8_0`/`IQ3_XXS` shape.
    const GROUP: usize = 32;

    /// How `dot_chunk` reduces one decoded row.
    ///
    /// Each plan reproduces one `src/quant.rs` AVX2 kernel: the lane each
    /// product lands in, the order the slices accumulate, and how the lanes are
    /// combined before the running total is updated.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Kind {
        /// `dot_q8_0_avx2` / `dot_iq3_xxs_avx2`: one 8-lane acc over a 32-value
        /// group, `hsum8(acc) * scale` added per group.
        Group32,
        /// `dot_iq4_xs_avx2`: per-element `dl`, two accs (elements 0..16 and
        /// 16..32), `hsum8(acc0 + acc1)` added per 32-value group.
        Pair32,
        /// `dot_q4_k_avx2`: affine values already dequantized, acc_lo over the
        /// low-nibble plane and acc_hi over the high-nibble plane of a 64-value
        /// group, `hsum8(acc_lo + acc_hi)` added per group.
        Pair64Add,
        /// `dot_q5_k_avx2`: same planes but `hsum8(a0) + hsum8(a1)`.
        Split64,
        /// `dot_q6_k_avx2`: integer values, a 16-value group scale per group,
        /// and the block's `d` applied once after all 16 groups.
        Q6K,
    }

    /// Types with a `dot_row` path this module reproduces exactly.
    pub fn supported(ty: GgmlType) -> bool {
        matches!(
            ty,
            GgmlType::Q8_0
                | GgmlType::IQ3_XXS
                | GgmlType::IQ4_XS
                | GgmlType::Q4_K
                | GgmlType::Q5_K
                | GgmlType::Q6_K
        )
    }

    /// One decoded weight row.
    ///
    /// `vals` is the per-element value the kernel multiplies `x` by (exact in
    /// `f32` for every plan); `scales` holds the per-group scale the plan
    /// applies, and `block_scales` the 256-value block scale `Q6K` defers.
    pub struct Decoded {
        pub vals: Vec<f32>,
        pub scales: Vec<f32>,
        block_scales: Vec<f32>,
        kind: Kind,
    }

    /// `dot_row`'s eight-lane horizontal sum, in the same tree order:
    /// `hadd(hadd(add(lo,hi),..))` = `(a0+a4 + a1+a5) + (a2+a6 + a3+a7)`.
    #[inline]
    fn hsum8(a: &[f32; 8]) -> f32 {
        let s0 = a[0] + a[4];
        let s1 = a[1] + a[5];
        let s2 = a[2] + a[6];
        let s3 = a[3] + a[7];
        (s0 + s1) + (s2 + s3)
    }

    /// 6-bit scale/min unpacking of a Q4_K super-block, as in ggml (mirrors
    /// `quant::get_scale_min_k4`, which is private to that module).
    #[inline]
    fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
        if j < 4 {
            (q[j] & 63, q[j + 4] & 63)
        } else {
            (
                (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
                (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
            )
        }
    }

    /// Scalar group dot: eight lanes accumulated over the group's 8-value
    /// chunks, then `hsum8` — the exact per-group arithmetic `dot_row` runs.
    fn group_dot(v: &[f32], x: &[f32]) -> f32 {
        let mut acc = [0.0f32; 8];
        for c in 0..GROUP / 8 {
            for k in 0..8 {
                acc[k] += v[c * 8 + k] * x[c * 8 + k];
            }
        }
        hsum8(&acc)
    }

    /// AVX2 group dot: same lane assignment, same `hsum` tree, so bit-identical
    /// to [`group_dot`] — only wider.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn group_dot_avx2(v: &[f32], x: &[f32]) -> f32 {
        use std::arch::x86_64::*;
        let mut acc = _mm256_setzero_ps();
        for c in 0..GROUP / 8 {
            acc = _mm256_add_ps(
                acc,
                _mm256_mul_ps(
                    _mm256_loadu_ps(v.as_ptr().add(c * 8)),
                    _mm256_loadu_ps(x.as_ptr().add(c * 8)),
                ),
            );
        }
        let hi = _mm256_extractf128_ps(acc, 1);
        let lo = _mm256_castps256_ps128(acc);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_hadd_ps(s, s);
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    }

    #[cfg(target_arch = "x86_64")]
    fn avx2() -> bool {
        use std::sync::OnceLock;
        static HAS: OnceLock<bool> = OnceLock::new();
        *HAS.get_or_init(|| std::is_x86_feature_detected!("avx2"))
    }

    impl Decoded {
        pub fn new(cols: usize) -> Self {
            Self {
                vals: vec![0.0; cols],
                scales: Vec::new(),
                block_scales: Vec::new(),
                kind: Kind::Group32,
            }
        }

        /// Fill `vals`/`scales` from one quantized row.
        pub fn decode(&mut self, ty: GgmlType, row: &[u8]) {
            self.scales.clear();
            self.block_scales.clear();
            match ty {
                GgmlType::Q8_0 => {
                    let (blocks, _) = row.as_chunks::<34>();
                    for (b, block) in blocks.iter().enumerate() {
                        let d =
                            half::f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
                        for (i, &q) in block[2..34].iter().enumerate() {
                            self.vals[b * 32 + i] = (q as i8) as f32;
                        }
                        self.scales.push(d);
                    }
                    self.kind = Kind::Group32;
                }
                GgmlType::IQ3_XXS => {
                    use crate::iq_tables::{IQ3XXS_GRID, KSIGNS_IQ2XS};
                    let (blocks, _) = row.as_chunks::<98>();
                    for (b, block) in blocks.iter().enumerate() {
                        let d =
                            half::f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
                        let qs = &block[2..66];
                        let signs_all = &block[66..98];
                        for ib32 in 0..8usize {
                            let aux = u32::from_le_bytes(
                                signs_all[4 * ib32..4 * ib32 + 4].try_into().unwrap(),
                            );
                            let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                            for l in 0..4usize {
                                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize] as i32;
                                let g1 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l] as usize];
                                let g2 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l + 1] as usize];
                                let bytes = (g1 as u64) | ((g2 as u64) << 32);
                                let base = b * 256 + ib32 * 32 + l * 8;
                                for k in 0..8usize {
                                    let mag = ((bytes >> (8 * k)) & 0xFF) as f32;
                                    let sgn = if (signs >> k) & 1 != 0 { -1.0 } else { 1.0 };
                                    self.vals[base + k] = mag * sgn;
                                }
                            }
                            self.scales.push(db);
                        }
                    }
                    self.kind = Kind::Group32;
                }
                GgmlType::IQ4_XS => {
                    use crate::iq_tables::KVALUES_IQ4NL;
                    let (blocks, _) = row.as_chunks::<136>();
                    for (b, block) in blocks.iter().enumerate() {
                        let d =
                            half::f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
                        let scales_h = u16::from_le_bytes([block[2], block[3]]);
                        let scales_l = u32::from_le_bytes(block[4..8].try_into().unwrap());
                        let qs = &block[8..136];
                        for ib in 0..8usize {
                            // The kernel builds the f32 scale as
                            // `float(ls - 32) * d`; multiplication is exact in
                            // either operand order.
                            let ls = ((scales_l >> (8 * (ib / 2) + 4 * (ib % 2))) & 0xF) as i32
                                | (((scales_h >> (2 * ib)) & 3) as i32) << 4;
                            self.scales.push((ls - 32) as f32 * d);
                            let base = b * 256 + ib * 32;
                            for j in 0..16usize {
                                self.vals[base + j] =
                                    KVALUES_IQ4NL[(qs[ib * 16 + j] & 0xF) as usize] as f32;
                                self.vals[base + 16 + j] =
                                    KVALUES_IQ4NL[(qs[ib * 16 + j] >> 4) as usize] as f32;
                            }
                        }
                    }
                    self.kind = Kind::Pair32;
                }
                GgmlType::Q4_K => {
                    let (blocks, _) = row.as_chunks::<144>();
                    for (b, block) in blocks.iter().enumerate() {
                        let d =
                            half::f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
                        let dmin =
                            half::f16::from_bits(u16::from_le_bytes([block[2], block[3]])).to_f32();
                        let scales = &block[4..16];
                        let qs = &block[16..144];
                        let mut is = 0usize;
                        for (g, j) in (0..256).step_by(64).enumerate() {
                            let (sc0, m0) = get_scale_min_k4(is, scales);
                            let (sc1, m1) = get_scale_min_k4(is + 1, scales);
                            let d1 = d * sc0 as f32;
                            let n1 = dmin * m0 as f32;
                            let d2 = d * sc1 as f32;
                            let n2 = dmin * m1 as f32;
                            let q = &qs[g * 32..g * 32 + 32];
                            for l in 0..32usize {
                                self.vals[b * 256 + j + l] = d1 * (q[l] & 0xF) as f32 - n1;
                                self.vals[b * 256 + j + 32 + l] = d2 * (q[l] >> 4) as f32 - n2;
                            }
                            is += 2;
                        }
                    }
                    self.kind = Kind::Pair64Add;
                }
                GgmlType::Q5_K => {
                    let (blocks, _) = row.as_chunks::<176>();
                    for (b, block) in blocks.iter().enumerate() {
                        let d =
                            half::f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
                        let dmin =
                            half::f16::from_bits(u16::from_le_bytes([block[2], block[3]])).to_f32();
                        let scales = &block[4..16];
                        let qh = &block[16..48];
                        let qs = &block[48..176];
                        let mut is = 0usize;
                        let (mut u1, mut u2) = (1u8, 2u8);
                        for (g, j) in (0..256).step_by(64).enumerate() {
                            let (sc0, m0) = get_scale_min_k4(is, scales);
                            let (sc1, m1) = get_scale_min_k4(is + 1, scales);
                            let d1 = d * sc0 as f32;
                            let n1 = dmin * m0 as f32;
                            let d2 = d * sc1 as f32;
                            let n2 = dmin * m1 as f32;
                            let ql = &qs[g * 32..g * 32 + 32];
                            for l in 0..32usize {
                                let hi1 = if qh[l] & u1 != 0 { 16 } else { 0 };
                                let hi2 = if qh[l] & u2 != 0 { 16 } else { 0 };
                                self.vals[b * 256 + j + l] = d1 * ((ql[l] & 0xF) + hi1) as f32 - n1;
                                self.vals[b * 256 + j + 32 + l] =
                                    d2 * ((ql[l] >> 4) + hi2) as f32 - n2;
                            }
                            is += 2;
                            u1 <<= 2;
                            u2 <<= 2;
                        }
                    }
                    self.kind = Kind::Split64;
                }
                GgmlType::Q6_K => {
                    let (blocks, _) = row.as_chunks::<210>();
                    for (b, block) in blocks.iter().enumerate() {
                        let d = half::f16::from_bits(u16::from_le_bytes([block[208], block[209]]))
                            .to_f32();
                        self.block_scales.push(d);
                        let ql_all = &block[0..128];
                        let qh_all = &block[128..192];
                        let sc_all = &block[192..208];
                        for n in 0..2usize {
                            let ql = &ql_all[n * 64..(n + 1) * 64];
                            let qh = &qh_all[n * 32..(n + 1) * 32];
                            let sc = &sc_all[n * 8..(n + 1) * 8];
                            for l in 0..32usize {
                                let q1 = ((ql[l] & 0xF) as i32 | ((qh[l] & 3) as i32) << 4) - 32;
                                let q2 = ((ql[l + 32] & 0xF) as i32
                                    | (((qh[l] >> 2) & 3) as i32) << 4)
                                    - 32;
                                let q3 =
                                    ((ql[l] >> 4) as i32 | (((qh[l] >> 4) & 3) as i32) << 4) - 32;
                                let q4 = ((ql[l + 32] >> 4) as i32
                                    | (((qh[l] >> 6) & 3) as i32) << 4)
                                    - 32;
                                let base = b * 256 + n * 128;
                                self.vals[base + l] = q1 as f32;
                                self.vals[base + l + 32] = q2 as f32;
                                self.vals[base + l + 64] = q3 as f32;
                                self.vals[base + l + 96] = q4 as f32;
                            }
                            for &s in sc {
                                self.scales.push((s as i8) as f32);
                            }
                        }
                    }
                    self.kind = Kind::Q6K;
                }
                _ => unreachable!("lattice::Decoded::decode called for an unsupported type"),
            }
        }

        /// `slot[t] = dot(row, xs[t])` for every token, in `dot_row`'s order.
        pub fn dot_chunk(&self, xs: &[f32], cols: usize, slot: &mut [f32]) {
            match self.kind {
                Kind::Group32 => self.dot_group32(xs, cols, slot),
                Kind::Pair32 => self.dot_pair32(xs, cols, slot),
                Kind::Pair64Add => self.dot_pair64_add(xs, cols, slot),
                Kind::Split64 => self.dot_split64(xs, cols, slot),
                Kind::Q6K => self.dot_q6k(xs, cols, slot),
            }
        }

        /// `Q8_0`/`IQ3_XXS`: `hsum8` over a 32-value group, then the scale.
        fn dot_group32(&self, xs: &[f32], cols: usize, slot: &mut [f32]) {
            let groups = cols / GROUP;
            debug_assert_eq!(self.scales.len(), groups);
            #[cfg(target_arch = "x86_64")]
            let wide = avx2();
            #[cfg(not(target_arch = "x86_64"))]
            let wide = false;
            for (t, o) in slot.iter_mut().enumerate() {
                let x = &xs[t * cols..(t + 1) * cols];
                let mut total = 0.0f32;
                for g in 0..groups {
                    let v = &self.vals[g * GROUP..(g + 1) * GROUP];
                    let xg = &x[g * GROUP..(g + 1) * GROUP];
                    let sum = {
                        #[cfg(target_arch = "x86_64")]
                        {
                            if wide {
                                unsafe { group_dot_avx2(v, xg) }
                            } else {
                                group_dot(v, xg)
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            let _ = wide;
                            group_dot(v, xg)
                        }
                    };
                    total += sum * self.scales[g];
                }
                *o = total;
            }
        }

        /// `IQ4_XS`: per-element `dl`, acc0 over slices 0..2, acc1 over 2..4,
        /// accumulated over all eight groups of a 256-value block, then
        /// `hsum8(acc0 + acc1)` once per block.
        fn dot_pair32(&self, xs: &[f32], cols: usize, slot: &mut [f32]) {
            let blocks = cols / 256;
            debug_assert_eq!(self.scales.len(), blocks * 8);
            for (t, o) in slot.iter_mut().enumerate() {
                let x = &xs[t * cols..(t + 1) * cols];
                let mut total = 0.0f32;
                for b in 0..blocks {
                    let mut a0 = [0.0f32; 8];
                    let mut a1 = [0.0f32; 8];
                    for g in 0..8 {
                        let base = b * 256 + g * GROUP;
                        let v = &self.vals[base..base + GROUP];
                        let xg = &x[base..base + GROUP];
                        let s = self.scales[b * 8 + g];
                        for c in 0..2 {
                            for k in 0..8 {
                                a0[k] += (v[c * 8 + k] * s) * xg[c * 8 + k];
                            }
                        }
                        for c in 2..4 {
                            for k in 0..8 {
                                a1[k] += (v[c * 8 + k] * s) * xg[c * 8 + k];
                            }
                        }
                    }
                    let mut lanes = [0.0f32; 8];
                    for k in 0..8 {
                        lanes[k] = a0[k] + a1[k];
                    }
                    total += hsum8(&lanes);
                }
                *o = total;
            }
        }

        /// `Q4_K`: affine values already folded; acc_lo over the low-nibble
        /// plane, acc_hi over the high-nibble plane of a 64-value group, then
        /// `hsum8(acc_lo + acc_hi)`.
        fn dot_pair64_add(&self, xs: &[f32], cols: usize, slot: &mut [f32]) {
            let groups = cols / 64;
            for (t, o) in slot.iter_mut().enumerate() {
                let x = &xs[t * cols..(t + 1) * cols];
                let mut total = 0.0f32;
                for g in 0..groups {
                    let v = &self.vals[g * 64..(g + 1) * 64];
                    let xg = &x[g * 64..(g + 1) * 64];
                    let mut a_lo = [0.0f32; 8];
                    let mut a_hi = [0.0f32; 8];
                    for c in 0..4 {
                        for k in 0..8 {
                            a_lo[k] += v[c * 8 + k] * xg[c * 8 + k];
                            a_hi[k] += v[32 + c * 8 + k] * xg[32 + c * 8 + k];
                        }
                    }
                    let mut lanes = [0.0f32; 8];
                    for k in 0..8 {
                        lanes[k] = a_lo[k] + a_hi[k];
                    }
                    total += hsum8(&lanes);
                }
                *o = total;
            }
        }

        /// `Q5_K`: same values as Q4_K but `hsum8(a0) + hsum8(a1)` per group.
        fn dot_split64(&self, xs: &[f32], cols: usize, slot: &mut [f32]) {
            let groups = cols / 64;
            for (t, o) in slot.iter_mut().enumerate() {
                let x = &xs[t * cols..(t + 1) * cols];
                let mut total = 0.0f32;
                for g in 0..groups {
                    let v = &self.vals[g * 64..(g + 1) * 64];
                    let xg = &x[g * 64..(g + 1) * 64];
                    let mut a0 = [0.0f32; 8];
                    let mut a1 = [0.0f32; 8];
                    for c in 0..4 {
                        for k in 0..8 {
                            a0[k] += v[c * 8 + k] * xg[c * 8 + k];
                            a1[k] += v[32 + c * 8 + k] * xg[32 + c * 8 + k];
                        }
                    }
                    total += hsum8(&a0) + hsum8(&a1);
                }
                *o = total;
            }
        }

        /// `Q6_K`: 16-value integer groups, `sc * hsum8` accumulated over the
        /// block's 16 groups, then the block `d` applied once.
        fn dot_q6k(&self, xs: &[f32], cols: usize, slot: &mut [f32]) {
            let blocks = cols / 256;
            debug_assert_eq!(self.scales.len(), blocks * 16);
            debug_assert_eq!(self.block_scales.len(), blocks);
            for (t, o) in slot.iter_mut().enumerate() {
                let x = &xs[t * cols..(t + 1) * cols];
                let mut total = 0.0f32;
                for b in 0..blocks {
                    let mut acc = 0.0f32;
                    for j in 0..16 {
                        let base = b * 256 + j * 16;
                        let mut lanes = [0.0f32; 8];
                        for c in 0..2 {
                            for k in 0..8 {
                                lanes[k] += self.vals[base + c * 8 + k] * x[base + c * 8 + k];
                            }
                        }
                        acc += self.scales[b * 16 + j] * hsum8(&lanes);
                    }
                    total += self.block_scales[b] * acc;
                }
                *o = total;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::dot_row_q8_act_multi;
    use crate::quant::GgmlType;
    use half::f16;

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|f| f.to_le_bytes()).collect()
    }

    #[test]
    fn f32_matvec_matches_a_hand_product() {
        let w = Qt::from_parts(
            GgmlType::F32,
            2,
            3,
            f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        )
        .unwrap();
        let mut out = [0.0; 2];
        w.matvec(&[1.0, 1.0, 1.0], &mut out);
        assert_eq!(out, [6.0, 15.0]);
        w.matvec(&[1.0, 0.0, 0.0], &mut out);
        assert_eq!(out, [1.0, 4.0]);
    }

    #[test]
    fn f16_matvec_dequantizes_on_the_fly() {
        let data: Vec<u8> = [0.5f32, -1.0, 2.0]
            .iter()
            .flat_map(|f| f16::from_f32(*f).to_bits().to_le_bytes())
            .collect();
        let w = Qt::from_parts(GgmlType::F16, 1, 3, data).unwrap();
        let mut out = [0.0; 1];
        w.matvec(&[2.0, 2.0, 1.0], &mut out);
        assert_eq!(out, [1.0 - 2.0 + 2.0]);
    }

    #[test]
    fn q8_0_matvec_dots_each_block() {
        // one row of 32 values: d = 1.0, q = 1..=32
        let mut data = Vec::new();
        data.extend_from_slice(&f16::from_f32(1.0).to_bits().to_le_bytes());
        for i in 1..=32i8 {
            data.push(i as u8);
        }
        let w = Qt::from_parts(GgmlType::Q8_0, 1, 32, data).unwrap();
        let mut out = [0.0; 1];
        w.matvec(&[1.0; 32], &mut out);
        assert_eq!(out[0], (1..=32).map(|i| i as f32).sum::<f32>());
    }

    #[test]
    fn q4_k_matvec_reads_the_right_sub_block() {
        // same block as the q4_k dequant test: sub-block 0 values are
        // 1*3 - 0.5*2 = 2.0, sub-block 1 values are 1*2*5 = 10.0, rest 0.
        let mut block = vec![0u8; 144];
        block[0..2].copy_from_slice(&f16::from_f32(1.0).to_bits().to_le_bytes());
        block[2..4].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        block[4] = 1;
        block[5] = 2;
        block[8] = 2;
        for q in &mut block[16..48] {
            *q = 0x53;
        }
        let w = Qt::from_parts(GgmlType::Q4_K, 1, 256, block).unwrap();
        let mut out = [0.0; 1];
        w.matvec(&[1.0; 256], &mut out);
        assert_eq!(out[0], 32.0 * 2.0 + 32.0 * 10.0);
    }

    #[test]
    fn row_dequantizes_one_row_only() {
        let w = Qt::from_parts(
            GgmlType::F32,
            2,
            3,
            f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        )
        .unwrap();
        let mut out = [0.0; 3];
        w.row(1, &mut out);
        assert_eq!(out, [4.0, 5.0, 6.0]);
    }

    /// A narrow window must not pay for a quantized activation: with fewer
    /// rows than [`MIN_QUANT_ACT_ROWS`] `matvec_rows` has to produce exactly
    /// what the f32 `dot_row` loop produces, so `SPILE_QUANT_ACT=1` cannot
    /// regress (or drift) the hyper-connection inject again. The gate holds
    /// whether or not the flag is set in this process' environment.
    #[test]
    fn narrow_matvec_matches_the_f32_dot_row_loop() {
        // Two Q8_0 rows (d = 1.0, q = 1..=32) and an activation whose values
        // are not multiples of the block scale, so an int8 activation would
        // visibly drift if the quantized path ran.
        let mut data = Vec::new();
        for _ in 0..2 {
            data.extend_from_slice(&f16::from_f32(1.0).to_bits().to_le_bytes());
            for i in 1..=32i8 {
                data.push(i as u8);
            }
        }
        let w = Qt::from_parts(GgmlType::Q8_0, 2, 32, data.clone()).unwrap();
        let x: Vec<f32> = (0..32).map(|i| 0.1 + i as f32 * 0.037).collect();
        let mut out = [0.0f32; 2];
        w.matvec_rows(0, &x, &mut out);
        let want: Vec<f32> = (0..2)
            .map(|r| dot_row(GgmlType::Q8_0, &data[r * 34..(r + 1) * 34], &x))
            .collect();
        assert_eq!(out, want[..], "narrow matvec left the f32 dot_row path");
    }

    #[test]
    fn matvec_rows_reads_a_window_of_rows() {
        let w = Qt::from_parts(
            GgmlType::F32,
            3,
            2,
            f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        )
        .unwrap();
        let mut out = [0.0; 2];
        w.matvec_rows(1, &[1.0, 1.0], &mut out);
        assert_eq!(out, [7.0, 11.0]);
    }

    /// The batched projection must be the per-row matvec, row for row: chunked
    /// prefill relies on that being exact, not approximate.
    #[test]
    fn matmul_matches_a_loop_of_matvecs() {
        let w = Qt::from_parts(
            GgmlType::F32,
            3,
            2,
            f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        )
        .unwrap();
        let xs = [1.0f32, 1.0, 2.0, 0.0, 0.0, 3.0];
        let mut batched = [0.0f32; 9];
        w.matmul(&xs, 3, &mut batched);
        let mut one = [0.0f32; 3];
        for t in 0..3 {
            w.matvec(&xs[2 * t..2 * t + 2], &mut one);
            for r in 0..3 {
                assert_eq!(batched[t * 3 + r], one[r], "row {r} of token {t}");
            }
        }
    }

    /// A row window of the batched projection matches the same window of the
    /// per-row matvec (the expert-stacked layout reads through it).
    #[test]
    fn matmul_rows_window_matches_matvec_rows() {
        let w = Qt::from_parts(
            GgmlType::F32,
            3,
            2,
            f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        )
        .unwrap();
        let xs = [1.0f32, 1.0, 0.0, 2.0];
        let mut batched = [0.0f32; 4];
        w.matmul_rows(1, 2, &xs, 2, &mut batched);
        let mut one = [0.0f32; 2];
        for t in 0..2 {
            w.matvec_rows(1, &xs[2 * t..2 * t + 2], &mut one);
            assert_eq!(&batched[2 * t..2 * t + 2], &one[..]);
        }
    }

    #[test]
    fn rejects_data_of_the_wrong_size() {
        assert!(Qt::from_parts(GgmlType::Q8_0, 1, 32, vec![0; 33]).is_none());
    }

    /// Deterministic pseudo-random bytes: every value is a legal encoding for
    /// the block formats under test (all of them decode any byte pattern).
    fn noise(n: usize, seed: u32) -> Vec<u8> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 8) as u8
            })
            .collect()
    }

    /// Kernel-level equivalence gate for the dequantize-once batched kernel:
    /// `matmul_rows` must equal a loop of `matvec_rows` bit for bit, for every
    /// chunk size including ragged ones, over a row window.
    #[test]
    fn dequant_once_matmul_matches_a_loop_of_matvecs() {
        let cols = 256usize;
        let rows = 3usize;
        for (ty, seed) in [
            (GgmlType::IQ3_XXS, 7u32),
            (GgmlType::Q8_0, 11),
            (GgmlType::Q4_K, 12),
            (GgmlType::Q5_K, 13),
            (GgmlType::Q6_K, 17),
            (GgmlType::IQ4_XS, 19),
            (GgmlType::F32, 23),
        ] {
            let (be, bb) = ty.block();
            assert_eq!(cols % be, 0);
            let row_bytes = (cols / be) * bb;
            let w = Qt::from_parts(ty, rows, cols, noise(row_bytes * rows, seed)).unwrap();
            for tokens in 1..=5usize {
                let xs: Vec<f32> = (0..tokens * cols)
                    .map(|i| ((i * 37 + 11) % 29) as f32 * 0.0625 - 0.5)
                    .collect();
                let mut batched = vec![0.0f32; tokens * 2];
                w.matmul_rows(1, 2, &xs, tokens, &mut batched);
                let mut one = vec![0.0f32; 2];
                for t in 0..tokens {
                    w.matvec_rows(1, &xs[t * cols..(t + 1) * cols], &mut one);
                    for r in 0..2 {
                        assert_eq!(
                            batched[t * 2 + r].to_bits(),
                            one[r].to_bits(),
                            "{ty:?} row {r} of token {t} of {tokens}"
                        );
                    }
                }
            }
        }
    }

    /// The lattice fast path must actually be taken for the types it claims:
    /// decoding a row and dotting it from the buffer has to match `dot_row`
    /// exactly, including the group-scale boundary.
    #[test]
    fn lattice_matches_dot_row() {
        let cols = 512usize;
        for (ty, seed) in [
            (GgmlType::IQ3_XXS, 29u32),
            (GgmlType::Q8_0, 31),
            (GgmlType::IQ4_XS, 37),
            (GgmlType::Q4_K, 41),
            (GgmlType::Q5_K, 43),
            (GgmlType::Q6_K, 47),
        ] {
            assert!(lattice::supported(ty));
            let (be, bb) = ty.block();
            let row_bytes = (cols / be) * bb;
            let row = noise(row_bytes, seed);
            let mut deq = lattice::Decoded::new(cols);
            deq.decode(ty, &row);
            for tokens in [1usize, 3] {
                let xs: Vec<f32> = (0..tokens * cols)
                    .map(|i| ((i * 53 + 7) % 31) as f32 * 0.03125 - 0.25)
                    .collect();
                let mut got = vec![0.0f32; tokens];
                deq.dot_chunk(&xs, cols, &mut got);
                for t in 0..tokens {
                    let want = dot_row(ty, &row, &xs[t * cols..(t + 1) * cols]);
                    assert_eq!(
                        got[t].to_bits(),
                        want.to_bits(),
                        "{ty:?} token {t} of {tokens}"
                    );
                }
            }
        }
    }

    /// Kernel-level check that the batched projection really shares the weight
    /// row across the chunk: time one matvec per chunk row versus one matmul
    /// over the chunk, on the same tensor.
    ///
    /// ```text
    /// cargo test --release --lib matmul_bench -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "timing probe, not a correctness gate"]
    fn matmul_bench() {
        // 4096 x 4096 Q8_0: 16 MiB of weights, the size of a small projection.
        let rows = 4096;
        let cols = 4096;
        let blocks = cols / 32;
        let mut data = Vec::with_capacity(rows * blocks * 34);
        for r in 0..rows {
            for b in 0..blocks {
                let d = f16::from_f32(0.01 + (r % 7) as f32 * 0.001);
                data.extend_from_slice(&d.to_bits().to_le_bytes());
                for i in 0..32u8 {
                    data.push((i as i32 - 16 + (b % 5) as i32) as u8);
                }
            }
        }
        let w = Qt::from_parts(GgmlType::Q8_0, rows, cols, data).unwrap();
        let tokens = 64;
        let xs: Vec<f32> = (0..tokens * cols)
            .map(|i| ((i * 37) % 19) as f32 * 0.01)
            .collect();

        let mut out = vec![0.0f32; tokens * rows];
        let t0 = std::time::Instant::now();
        for t in 0..tokens {
            w.matvec_rows(
                0,
                &xs[t * cols..(t + 1) * cols],
                &mut out[t * rows..(t + 1) * rows],
            );
        }
        let looped = t0.elapsed().as_secs_f64();

        let mut batched = vec![0.0f32; tokens * rows];
        let t1 = std::time::Instant::now();
        w.matmul(&xs, tokens, &mut batched);
        let one = t1.elapsed().as_secs_f64();

        assert_eq!(out, batched, "the two paths must agree exactly");
        println!(
            "{tokens} rows x {rows}x{cols} Q8_0: {} matvecs {looped:.3}s ({:.1} MB/s), \
             one matmul {one:.3}s ({:.1} MB/s), speedup {:.2}x",
            tokens,
            tokens as f64 * 16.0 / looped,
            tokens as f64 * 16.0 / one,
            looped / one
        );
    }

    // ---- real-window bench -------------------------------------------------
    // The shapes the grouped MoE actually hands the kernels: a 512x2048 gate/up
    // window and a 2048x512 down window at ~8 tokens per expert, through each of
    // the three call shapes the engine uses. `multi_act_bench` in quant.rs
    // measures one L1-hot matrix with 2048 columns; these numbers are what the
    // e2e grouped prefill pays, so a gap can be attributed to shape, per-row
    // overhead, call site, or memory.

    /// Fill `data` with decodable, denormal-free blocks of `ty`.
    fn bench_fill(data: &mut [u8], ty: GgmlType, seed: u64) {
        let (_, bb) = ty.block();
        let mut s = seed | 1;
        let mut lcg = move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as u32
        };
        let d = half::f16::from_f32(0.02).to_bits().to_le_bytes();
        for b in data.chunks_exact_mut(bb) {
            b[0] = d[0];
            b[1] = d[1];
            for v in b[2..].iter_mut() {
                *v = (lcg() & 0xFF) as u8;
            }
        }
    }

    fn bench_acts(cols: usize, tokens: usize) -> (Vec<f32>, Vec<Q8Act>) {
        let mut s = 0x9E37_79B9_u64;
        let xs: Vec<f32> = (0..tokens * cols)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((s >> 40) as f32 / 512.0) - 512.0
            })
            .collect();
        let acts = (0..tokens)
            .map(|t| Q8Act::quantize(&xs[t * cols..(t + 1) * cols]))
            .collect();
        (xs, acts)
    }

    fn bench_pool<F: FnOnce() + Send>(threads: usize, f: F) {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(f);
    }

    /// The row-pair kernels against the single-row kernels they mirror: one
    /// value per (row, token) must be bit-identical, for both rows of the pair
    /// and for odd token counts that leave a sub-tile tail.
    #[test]
    fn row_pair_kernels_match_single_row_bits() {
        #[cfg(target_arch = "x86_64")]
        {
            if !std::arch::is_x86_feature_detected!("avx2") {
                eprintln!("skipping: no AVX2 on this host");
                return;
            }
            fn lcg(state: &mut u64) -> u64 {
                *state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *state >> 11
            }
            let mut seed = 0xfeed_face_1234_5678_u64;
            let mut checked = 0;
            for ty in [
                GgmlType::IQ3_XXS,
                GgmlType::IQ4_XS,
                GgmlType::Q8_0,
                GgmlType::Q6_K,
                GgmlType::Q5_K,
            ] {
                let (be, bb) = ty.block();
                for blocks in [1usize, 2, 5] {
                    let cols = blocks * be;
                    let rows: Vec<Vec<u8>> = (0..2)
                        .map(|_| {
                            let mut r = vec![0u8; blocks * bb];
                            for b in r.chunks_exact_mut(bb) {
                                b[1] = (0x20 + (lcg(&mut seed) % 0x10)) as u8;
                                for v in b[2..].iter_mut() {
                                    *v = (lcg(&mut seed) & 0xFF) as u8;
                                }
                            }
                            r
                        })
                        .collect();
                    // Token counts below, at, and above the pair tile (4), plus
                    // odd counts so the tail row and the tail tile both run.
                    for ntok in [1usize, 3, 4, 5, 8, 9] {
                        let xs: Vec<Vec<f32>> = (0..ntok)
                            .map(|_| {
                                (0..cols)
                                    .map(|_| ((lcg(&mut seed) % 2001) as f32 - 1000.0) / 500.0)
                                    .collect()
                            })
                            .collect();
                        let acts: Vec<Q8Act> = xs.iter().map(|x| Q8Act::quantize(x)).collect();
                        let order: Vec<usize> = (0..ntok).rev().collect();
                        for ord in [None, Some(&order[..])] {
                            let sel = ActSel {
                                acts: &acts,
                                order: ord,
                            };
                            let mut single0 = vec![0.0f32; ntok];
                            let mut single1 = vec![0.0f32; ntok];
                            assert!(crate::quant::dot_row_q8_act_multi(
                                ty,
                                &rows[0],
                                sel,
                                &mut single0
                            ));
                            assert!(crate::quant::dot_row_q8_act_multi(
                                ty,
                                &rows[1],
                                sel,
                                &mut single1
                            ));
                            let mut pair0 = vec![0.0f32; ntok];
                            let mut pair1 = vec![0.0f32; ntok];
                            let k = crate::quant::multi_act_kernel(ty).expect("kernel");
                            assert!(
                                crate::quant::multi_act_rowpair_supported(k),
                                "{ty:?} has no row-pair body"
                            );
                            crate::quant::dot_row_pair_q8_act_multi_k(
                                k, &rows[0], &rows[1], sel, &mut pair0, &mut pair1,
                            );
                            for t in 0..ntok {
                                assert_eq!(
                                    pair0[t].to_bits(),
                                    single0[t].to_bits(),
                                    "{ty:?} blocks={blocks} ntok={ntok} t={t}: row0 pair != single"
                                );
                                assert_eq!(
                                    pair1[t].to_bits(),
                                    single1[t].to_bits(),
                                    "{ty:?} blocks={blocks} ntok={ntok} t={t}: row1 pair != single"
                                );
                            }
                            checked += 1;
                        }
                    }
                }
            }
            assert!(checked > 0, "no row-pair kernel ran");
        }
    }

    #[test]
    #[ignore = "timing probe, not a correctness gate"]
    fn window_bench_real_shapes() {
        use std::time::Instant;
        let shapes = [
            ("gate IQ3 512x2048 ", GgmlType::IQ3_XXS, 512usize, 2048usize),
            ("down IQ4 2048x512 ", GgmlType::IQ4_XS, 2048, 512),
            ("qkv  Q8   260x8192", GgmlType::Q8_0, 260, 8192),
        ];
        const REPS: usize = 20;
        for (label, ty, rows, cols) in shapes {
            let (be, bb) = ty.block();
            let row_bytes = cols / be * bb;
            let mut data = vec![0u8; row_bytes * rows];
            bench_fill(&mut data, ty, 0x1234_5678);
            let w = Qt::from_parts(ty, rows, cols, data).unwrap();
            let data = w.data();
            for tokens in [8usize, 16] {
                let (xs, acts) = bench_acts(cols, tokens);
                let order: Vec<usize> = (0..tokens).collect();
                let groups = [ActGroup {
                    start: 0,
                    rows,
                    order: &order,
                }];
                let macs = (cols * rows * tokens) as f64;
                let mut out = vec![0.0f32; rows * tokens];
                let mut scratch: Vec<f32> = Vec::new();
                let mut ok = true;
                print!(
                    "{label} tok={tokens:>2} [{:>5.2} MB]:",
                    data.len() as f64 / 1e6
                );
                for threads in [1usize, 6] {
                    let mut line = String::new();
                    // (i) per-row multi dot in a plain loop.

                    let t = Instant::now();
                    bench_pool(threads, || {
                        for _ in 0..REPS {
                            for r in 0..rows {
                                let row = &data[r * row_bytes..(r + 1) * row_bytes];
                                ok &= dot_row_q8_act_multi(
                                    ty,
                                    row,
                                    ActSel {
                                        acts: &acts,
                                        order: None,
                                    },
                                    &mut out[r * tokens..(r + 1) * tokens],
                                );
                            }
                        }
                    });
                    let e = t.elapsed().as_secs_f64() / REPS as f64;
                    line.push_str(&format!(" row {:5.1}", macs / e / 1e9));
                    // (ii) the per-window `matmul_rows_scratch_acts_ord` path.
                    let t = Instant::now();
                    bench_pool(threads, || {
                        for _ in 0..REPS {
                            w.matmul_rows_scratch_acts_ord(
                                0,
                                rows,
                                &xs,
                                &order,
                                &mut out,
                                &mut scratch,
                                &acts,
                            );
                        }
                    });
                    let e = t.elapsed().as_secs_f64() / REPS as f64;
                    line.push_str(&format!(" ord {:5.1}", macs / e / 1e9));
                    // (iii) the flat grouped path over one window.
                    let mut ran = true;
                    let t = Instant::now();
                    bench_pool(threads, || {
                        for _ in 0..REPS {
                            ran &= w.matmul_groups_acts_rowmajor(&groups, &acts, &mut out);
                        }
                    });
                    let e = t.elapsed().as_secs_f64() / REPS as f64;
                    if ran {
                        line.push_str(&format!(" grp {:5.1}", macs / e / 1e9));
                    }
                    print!("  t{threads}:{line} |");
                }
                println!();
                let _ = ok;
            }
        }
    }

    /// One 256-token chunk's worth of routed windows: 256 experts, 8 members
    /// each, 512x2048 `gate`/`up` and 2048x512 `down` — the tensors therefore
    /// total ~244 MB, so every pass streams them from DRAM instead of sitting in
    /// L2 like the single-window probe. This is the shape the e2e grouped
    /// prefill actually pays, so its GMAC/s is directly comparable to the
    /// 13.1 GMAC/s single-thread figure measured on the 3050 box.
    ///
    /// ```text
    /// SPILE_QUANT_ACT=1 cargo test --release --lib grouped_stream_bench -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "timing probe, not a correctness gate"]
    fn grouped_stream_bench() {
        use std::time::Instant;
        const EXPERTS: usize = 256;
        const MEMBERS: usize = 8;
        const F: usize = 512;
        const HIDDEN: usize = 2048;
        const TOKENS: usize = EXPERTS * MEMBERS;
        const REPS: usize = 3;
        let (xs, acts) = bench_acts(HIDDEN, TOKENS);
        // `down` reads the activated expert rows: `F` wide, one per member.
        let down_acts: Vec<Q8Act> = (0..TOKENS)
            .map(|t| Q8Act::quantize(&xs[t * HIDDEN..t * HIDDEN + F]))
            .collect();
        // Every expert owns the same 8 member rows.
        let order: Vec<usize> = (0..MEMBERS).collect();
        let gate_groups: Vec<ActGroup<'_>> = (0..EXPERTS)
            .map(|e| ActGroup {
                start: e * F,
                rows: F,
                order: &order,
            })
            .collect();
        let down_groups: Vec<ActGroup<'_>> = (0..EXPERTS)
            .map(|e| ActGroup {
                start: e * HIDDEN,
                rows: HIDDEN,
                order: &order,
            })
            .collect();
        let build = |ty: GgmlType, rows: usize, cols: usize, seed: u64| {
            let (be, bb) = ty.block();
            let row_bytes = cols / be * bb;
            let mut data = vec![0u8; row_bytes * rows];
            bench_fill(&mut data, ty, seed);
            let q = Qt::from_parts(ty, rows, cols, data).unwrap();
            (q, row_bytes * rows)
        };
        let (gate, gate_bytes) = build(GgmlType::IQ3_XXS, EXPERTS * F, HIDDEN, 0xA5A5);
        let (down, down_bytes) = build(GgmlType::IQ4_XS, EXPERTS * HIDDEN, F, 0x5A5A);
        println!(
            "gate {:.0} MB (IQ3 {}x{}) + down {:.0} MB (IQ4 {}x{}) = {:.0} MB streamed per pass",
            gate_bytes as f64 / 1e6,
            EXPERTS * F,
            HIDDEN,
            down_bytes as f64 / 1e6,
            EXPERTS * HIDDEN,
            F,
            (gate_bytes + down_bytes) as f64 / 1e6
        );
        let macs_per_token = MEMBERS as f64 * (2.0 * (F * HIDDEN) as f64 + (HIDDEN * F) as f64);
        let mut out_gate = vec![0.0f32; F * TOKENS];
        let mut out_down = vec![0.0f32; HIDDEN * TOKENS];
        for threads in [1usize, 6, 12] {
            let (og, od) = (&mut out_gate, &mut out_down);
            bench_pool(threads, || {
                for (label, t, groups, ga, o) in [
                    ("gate+up", &gate, &gate_groups, &acts, &mut og[..]),
                    ("down", &down, &down_groups, &down_acts, &mut od[..]),
                ] {
                    let t0 = Instant::now();
                    for _ in 0..REPS {
                        assert!(t.matmul_groups_acts_rowmajor(groups, ga, o));
                    }
                    let e = t0.elapsed().as_secs_f64() / REPS as f64;
                    let macs = MEMBERS as f64 * (t.cols() * t.rows()) as f64;
                    println!(
                        "  t{threads:<2} {label:>7}: {:6.1} GMAC/s  ({:.2} ms/token)  {:.2} GB/s streamed",
                        macs / e / 1e9,
                        e * 1e3 / TOKENS as f64,
                        (t.data().len() as f64) / e / 1e9
                    );
                }
            });
        }
        println!(
            "  routed work per token = {:.3} GMAC/gate+up+down set",
            macs_per_token / 1e9
        );
    }

    /// The attention qkv/o projection shape exactly as `attention.rs` calls it:
    /// a checkpoint tensor (`Q6_K`/`Q5_K`/`Q8_0` in the real file) of `rows x
    /// 2048` dotted against a 256-token prefill chunk through
    /// [`Qt::matmul_rows_scratch_acts`]. That call is 89% of `attn.full`, so its
    /// GMAC/s is the number the e2e prefill pays.
    ///
    /// Reports the same work three ways, so a gap is attributable:
    ///
    /// * `_acts` -- the caller's path (row-major scratch + token-major
    ///   transpose),
    /// * `rowmajor` -- the flat grouped kernel over one 12288-row group, which
    ///   writes the scratch layout and skips the transpose,
    /// * `transpose` -- the transpose alone, plus `bits` (a per-element
    ///   comparison of the first rows against `dot_row_q8_act`, which is the
    ///   single-token kernel both paths must reproduce).
    ///
    /// ```text
    /// SPILE_QUANT_ACT=1 cargo test --release --lib attn_proj_bench -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "timing probe, not a correctness gate"]
    fn attn_proj_bench() {
        use std::time::Instant;
        const ROWS: usize = 12288;
        const COLS: usize = 2048;
        const TOKENS: usize = 256;
        const REPEAT: usize = 2;
        let (xs, acts) = bench_acts(COLS, TOKENS);
        let order: Vec<usize> = (0..TOKENS).collect();
        for ty in [GgmlType::Q6_K, GgmlType::Q5_K, GgmlType::Q8_0] {
            let (be, bb) = ty.block();
            let (row_bytes, bytes) = (COLS / be * bb, COLS / be * bb * ROWS);
            let mut data = vec![0u8; bytes];
            bench_fill(&mut data, ty, 0x1234_5678);
            let t = Qt::from_parts(ty, ROWS, COLS, data).unwrap();
            let mut out = vec![0.0f32; TOKENS * ROWS];
            let mut scratch: Vec<f32> = Vec::new();
            let macs = (ROWS * COLS * TOKENS) as f64;
            // Bit gate: the path under test must equal the single-token kernel.
            t.matmul_rows_scratch_acts(0, ROWS, &xs, TOKENS, &mut out, &mut scratch, &acts);
            for r in 0..3usize {
                let row = &t.data()[r * row_bytes..(r + 1) * row_bytes];
                for (tk, act) in acts.iter().enumerate().take(9) {
                    let want = crate::quant::dot_row_q8_act(ty, row, act)
                        .unwrap_or_else(|| dot_row(ty, row, &xs[tk * COLS..(tk + 1) * COLS]));
                    assert_eq!(
                        out[tk * ROWS + r].to_bits(),
                        want.to_bits(),
                        "{ty:?} row {r} token {tk}: acts path != single-token kernel"
                    );
                }
            }
            let mut best = (f64::MAX, f64::MAX, f64::MAX, f64::MAX, f64::MAX);
            bench_pool(6, || {
                use rayon::prelude::*;
                for _ in 0..REPEAT {
                    let t0 = Instant::now();
                    t.matmul_rows_scratch_acts(0, ROWS, &xs, TOKENS, &mut out, &mut scratch, &acts);
                    let acts_s = t0.elapsed().as_secs_f64();
                    let t0 = Instant::now();
                    assert!(t.matmul_groups_acts_rowmajor(
                        &[ActGroup {
                            start: 0,
                            rows: ROWS,
                            order: &order
                        }],
                        &acts,
                        &mut scratch[..ROWS * TOKENS]
                    ));
                    let flat_s = t0.elapsed().as_secs_f64();
                    let t0 = Instant::now();
                    transpose_token_major(&scratch[..ROWS * TOKENS], TOKENS, ROWS, &mut out);
                    let tr_s = t0.elapsed().as_secs_f64();
                    // The pre-fix call shape: one `dot_row_q8_act` per
                    // (row, token), which re-decodes the row for every token.
                    let t0 = Instant::now();
                    scratch
                        .par_chunks_mut(TOKENS)
                        .enumerate()
                        .for_each(|(r, slot)| {
                            let row = &t.data()[r * row_bytes..(r + 1) * row_bytes];
                            for (tk, o) in slot.iter_mut().enumerate() {
                                *o = crate::quant::dot_row_q8_act(ty, row, &acts[tk])
                                    .expect("integer kernel");
                            }
                        });
                    let per_token_s = t0.elapsed().as_secs_f64();
                    let t0 = Instant::now();
                    t.matmul_rows_scratch_acts(0, ROWS, &xs, TOKENS, &mut out, &mut scratch, &acts);
                    transpose_token_major(&scratch[..ROWS * TOKENS], TOKENS, ROWS, &mut out);
                    let acts2_s = t0.elapsed().as_secs_f64();
                    best = (
                        best.0.min(acts_s),
                        best.1.min(flat_s),
                        best.2.min(tr_s),
                        best.3.min(acts2_s),
                        best.4.min(per_token_s),
                    );
                }
            });
            let g = |s: f64| macs / s / 1e9;
            println!(
                "{ty:?} {ROWS}x{COLS}x{TOKENS} t6: pertoken {:6.1} GMAC/s ({:6.1} ms) | \
                 acts {:6.1} GMAC/s ({:5.1} ms) | rowmajor {:6.1} GMAC/s | \
                 transpose {:5.2} ms | acts+memset2 {:6.1} GMAC/s | x{:.2}",
                g(best.4),
                best.4 * 1e3,
                g(best.0),
                best.0 * 1e3,
                g(best.1),
                best.2 * 1e3,
                g(best.3),
                best.4 / best.0
            );
        }
    }
}
