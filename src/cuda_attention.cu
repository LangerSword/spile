// Full-attention block for one Qwen4 full-attention layer, resident on the
// device: the KV cache never leaves VRAM and only the block input and the
// block output cross the bus per token.
//
// Kernels, matching src/cuda_attention.rs one for one:
//   1. spile_attn_matvec - q/k/v/o projections over packed GGML weights.
//      Byte addressing, so unaligned GGML blocks stay legal. KIND follows
//      cuda.rs / head.wgsl: 0=F32 1=F16 2=Q4_0 3=Q8_0 4=Q6_K 5=Q5_K.
//   2. spile_attn_prep   - per-head centred RMS norm then partial rotary.
//      One block per head, one thread per head: the arithmetic reproduces
//      qwen4/attention.rs's `rmsnorm_centered` + `apply_rope` in the same
//      order, so the reference and the device agree to ~1 ulp.
//   3. spile_attn_append - the new key and value rows into the resident KV.
//   4. spile_attn_core   - GQA softmax attention over the visible rows plus
//      the sigmoid gate. One block per query head, scores in shared memory.
//   5. spile_attn_idx_add / spile_attn_idx_pool - the sparse indexer's pooled
//      block keys: sum the raw indexer key rows of one block, mean, centred
//      RMS norm, partial rotary at the block-start position.
//   6. spile_attn_idx_score - per-block indexer score: the sum over indexer
//      heads of relu(dot(q_idx_head, pooled_block)) / sqrt(indexer_key_dim).
//   7. spile_attn_idx_select - top-`budget` blocks by score (ties keep the
//      lowest block index) plus the incomplete tail block, expanded into the
//      ascending list of visible token positions.
//   8. spile_attn_core_sel - `spile_attn_core` over that token list instead of
//      the contiguous prefix `0..len`.

// Scores kept in static shared memory before the host hands over a global
// scratch row instead: 8192 floats plus the 256-slot reduction tree is 33 KiB,
// inside the 48 KiB static limit on every architecture this runs on.
#define SPILE_ATTN_SH_LEN 8192

__device__ __forceinline__ float spile_h2f(unsigned short h) {
    unsigned int s = (unsigned int)(h & 0x8000u) << 16;
    unsigned int e = (unsigned int)((h >> 10) & 0x1fu);
    unsigned int m = (unsigned int)(h & 0x3ffu);
    unsigned int f;
    if (e == 0u) {
        if (m == 0u) {
            f = s;
        } else {
            int sh = 0;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                ++sh;
            }
            m &= 0x3ffu;
            f = s | ((unsigned int)(113 - sh) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        f = s | 0x7f800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    return __uint_as_float(f);
}

__device__ __forceinline__ float spile_half_at(const unsigned char* p, int i) {
    unsigned int h = (unsigned int)p[i] | ((unsigned int)p[(long long)i + 1] << 8);
    return spile_h2f((unsigned short)h);
}

__device__ __forceinline__ float spile_weight(const unsigned char* p, int i, int kind) {
    if (kind == 0) {  // F32
        unsigned int u = (unsigned int)p[(long long)i * 4] |
                         ((unsigned int)p[(long long)i * 4 + 1] << 8) |
                         ((unsigned int)p[(long long)i * 4 + 2] << 16) |
                         ((unsigned int)p[(long long)i * 4 + 3] << 24);
        return __uint_as_float(u);
    }
    if (kind == 1) {  // F16
        return spile_half_at(p, i * 2);
    }
    if (kind == 2) {  // Q4_0: 18-byte blocks, low nibbles then high nibbles
        long long b = (long long)(i / 32) * 18;
        int q = (p[b + 2 + (i % 16)] >> (((i / 16) % 2) * 4)) & 15;
        return spile_half_at(p, (int)b) * (float)(q - 8);
    }
    if (kind == 3) {  // Q8_0: 34-byte blocks, one fp16 scale then 32 signed bytes
        long long b = (long long)(i / 32) * 34;
        int q = (int)(signed char)p[b + 2 + (i % 32)];
        return spile_half_at(p, (int)b) * (float)q;
    }
    if (kind == 5) {  // Q5_K: 176-byte superblocks, 8 sub-blocks of 32
        long long base = (long long)(i / 256) * 176;
        int j = (i / 32) % 8;
        int l = i % 32;
        int a = p[base + 4 + (j % 4)];
        int mn = p[base + 8 + (j % 4)];
        int ps = p[base + 12 + (j % 4)];
        int sc = (j >= 4) ? ((ps & 15) | ((a >> 6) << 4)) : (a & 63);
        int m = (j >= 4) ? ((ps >> 4) | ((mn >> 6) << 4)) : (mn & 63);
        int low = (p[base + 48 + (j / 2) * 32 + l] >> ((j % 2) * 4)) & 15;
        int high = (p[base + 16 + l] >> j) & 1;
        return spile_half_at(p, (int)base) * (float)sc * (float)(low + 16 * high) -
               spile_half_at(p, (int)base + 2) * (float)m;
    }
    // Q6_K: 210-byte superblocks
    long long b = (long long)(i / 256) * 210;
    int h = (i / 128) % 2;
    int g = (i / 32) % 4;
    int lo = (p[b + h * 64 + (g % 2) * 32 + (i % 32)] >> ((g / 2) * 4));
    int hi = (p[b + 128 + h * 32 + (i % 32)] >> (g * 2));
    int q = (lo & 15) | ((hi & 3) << 4);
    int sc = (int)(signed char)p[b + 192 + ((i / 16) % 16)];
    return spile_half_at(p, (int)b + 208) * (float)sc * (float)(q - 32);
}

// y[r] = dot(row r, x). One block per row, warp-reduction tree over strided
// lanes, grid strided so a row count past the block limit still runs.
extern "C" __global__ void spile_attn_matvec(const unsigned char* __restrict__ w,
                                             const float* __restrict__ x,
                                             float* __restrict__ y, int cols,
                                             long long row_bytes, int kind, int rows) {
    __shared__ float warp_sums[8];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int lanes = blockDim.x >> 5;
    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        const unsigned char* rowp = w + (long long)row * row_bytes;
        float sum = 0.0f;
        for (int j = threadIdx.x; j < cols; j += blockDim.x) {
            sum += spile_weight(rowp, j, kind) * x[j];
        }
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0) warp_sums[wid] = sum;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < lanes) ? warp_sums[lane] : 0.0f;
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) y[row] = v;
        }
        __syncthreads();
    }
}

// One head: centred RMS norm then partial rotary. The head is staged in
// shared memory first, so src and dst may alias (the key row is prepped in
// place). cos[i]/sin[i] come from the host, which owns the theta table.
extern "C" __global__ void spile_attn_prep(const float* __restrict__ src, int src_stride,
                                           const float* __restrict__ w,
                                           const float* __restrict__ cos,
                                           const float* __restrict__ sin,
                                           float* __restrict__ dst, int dst_stride,
                                           int hd, int rope_half, float eps) {
    __shared__ float s[4096];
    if (threadIdx.x != 0) return;
    const int h = blockIdx.x;
    const float* sp = src + (long long)h * src_stride;
    float sum = 0.0f;
    for (int i = 0; i < hd; ++i) sum += sp[i] * sp[i];
    const float inv = 1.0f / sqrtf(sum / (float)hd + eps);
    for (int i = 0; i < hd; ++i) s[i] = sp[i] * inv * (1.0f + w[i]);
    // rotate_half layout: value i pairs with i + rope_half.
    for (int i = 0; i < rope_half; ++i) {
        const float a = s[i];
        const float b = s[i + rope_half];
        s[i] = a * cos[i] - b * sin[i];
        s[i + rope_half] = b * cos[i] + a * sin[i];
    }
    float* dp = dst + (long long)h * dst_stride;
    for (int i = 0; i < hd; ++i) dp[i] = s[i];
}

// The new key and value rows into the resident cache at row `pos`.
extern "C" __global__ void spile_attn_append(const float* __restrict__ krow,
                                             const float* __restrict__ vrow,
                                             float* __restrict__ kc,
                                             float* __restrict__ vc, long long pos,
                                             int kv_row) {
    for (int i = threadIdx.x; i < kv_row; i += blockDim.x) {
        kc[pos * kv_row + i] = krow[i];
        vc[pos * kv_row + i] = vrow[i];
    }
}

// GQA softmax attention over `len` visible rows, then the sigmoid gate. One
// block per query head; every thread walks the keys for its own output
// dimensions, scores live in shared memory. `idx == 0` means the visible rows
// are the contiguous prefix `0..len`; otherwise `idx[j]` names the cache row of
// the j-th visible token (the sparse indexer's selection, ascending).
// `gate_off` < 0 means the q projection has no gate rows.
//
// The score row is `SPILE_ATTN_SH_LEN` floats of shared memory while `len` fits
// it, and the host's per-head `srow` (one `ctx`-long global row per head)
// beyond that, so a `ctx` past 8192 costs bandwidth, not scratch space. Only
// where the scores live changes: the arithmetic below is the same either way.
__device__ __forceinline__ void spile_attn_core_body(
    const float* __restrict__ q, const float* __restrict__ kc,
    const float* __restrict__ vc, const float* __restrict__ gate, int gate_off,
    int gate_stride, float* __restrict__ out, int n_heads, int n_kv, int hd,
    int kv_row, int len, float scale, const int* __restrict__ idx,
    float* __restrict__ srow) {
    __shared__ float sh[SPILE_ATTN_SH_LEN + 256];  // len scores, then the tree
    const int tid = threadIdx.x;
    const int h = blockIdx.x;
    // Past the shared array the row is the host's `n_heads * ctx` scratch, one
    // `len`-long slot per head: the heads run concurrently and must not share.
    float* sc = (srow != 0 && len > SPILE_ATTN_SH_LEN) ? (srow + (long long)h * len) : sh;
    float* red = sh + SPILE_ATTN_SH_LEN;
    const int group = n_heads / n_kv;
    const int kb = (h / group) * hd;
    const float* qh = q + (long long)h * hd;

    float lmax = -3.0e38f;
    for (int j = tid; j < len; j += blockDim.x) {
        const int row = (idx != 0) ? idx[j] : j;
        const float* kp = kc + (long long)row * kv_row + kb;
        float acc = 0.0f;
        for (int d = 0; d < hd; ++d) acc += qh[d] * kp[d];
        acc *= scale;
        sc[j] = acc;
        lmax = fmaxf(lmax, acc);
    }
    red[tid] = lmax;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
        __syncthreads();
    }
    const float mx = red[0];
    __syncthreads();

    float lsum = 0.0f;
    for (int j = tid; j < len; j += blockDim.x) {
        const float e = expf(sc[j] - mx);
        sc[j] = e;
        lsum += e;
    }
    red[tid] = lsum;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float inv = 1.0f / red[0];
    __syncthreads();
    for (int j = tid; j < len; j += blockDim.x) sc[j] *= inv;
    __syncthreads();

    const float* gp = (gate_off >= 0) ? (gate + gate_off) : 0;
    for (int d = tid; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        const float* vp = vc + kb + d;
        for (int j = 0; j < len; ++j) {
            const int row = (idx != 0) ? idx[j] : j;
            acc += sc[j] * vp[(long long)row * kv_row];
        }
        if (gp != 0) acc *= 1.0f / (1.0f + expf(-gp[(long long)h * gate_stride + d]));
        out[(long long)h * hd + d] = acc;
    }
}

extern "C" __global__ void spile_attn_core(const float* __restrict__ q,
                                           const float* __restrict__ kc,
                                           const float* __restrict__ vc,
                                           const float* __restrict__ gate,
                                           int gate_off, int gate_stride,
                                           float* __restrict__ out, int n_heads,
                                           int n_kv, int hd, int kv_row, int len,
                                           float scale, float* srow) {
    spile_attn_core_body(q, kc, vc, gate, gate_off, gate_stride, out, n_heads, n_kv, hd,
                         kv_row, len, scale, 0, srow);
}

extern "C" __global__ void spile_attn_core_sel(const float* __restrict__ q,
                                               const float* __restrict__ kc,
                                               const float* __restrict__ vc,
                                               const float* __restrict__ gate,
                                               int gate_off, int gate_stride,
                                               float* __restrict__ out, int n_heads,
                                               int n_kv, int hd, int kv_row, int len,
                                               float scale, const int* __restrict__ idx,
                                               float* srow) {
    spile_attn_core_body(q, kc, vc, gate, gate_off, gate_stride, out, n_heads, n_kv, hd,
                         kv_row, len, scale, idx, srow);
}

// pending += the raw indexer key of one token.
extern "C" __global__ void spile_attn_idx_add(float* __restrict__ pending,
                                              const float* __restrict__ key, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) pending[i] += key[i];
}

// Finish one pooled block key: mean of the `ratio` raw keys, centred RMS norm,
// partial rotary at the block-start position, store at `pooled[block]`, and
// clear the partial sum. Sequential arithmetic in qwen4/attention.rs's order
// (mul then add, no FMA contraction) so the pooled rows agree to the last bit
// the norm allows.
extern "C" __global__ void spile_attn_idx_pool(float* __restrict__ pending,
                                               const float* __restrict__ w,
                                               const float* __restrict__ cos,
                                               const float* __restrict__ sin,
                                               float* __restrict__ pooled, long long block,
                                               int n, int rope_half, float ratio,
                                               float eps) {
    __shared__ float s[4096];
    if (threadIdx.x != 0) return;
    for (int i = 0; i < n; ++i) s[i] = __fdiv_rn(pending[i], ratio);
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum = __fadd_rn(sum, __fmul_rn(s[i], s[i]));
    const float inv = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(sum, (float)n), eps)));
    for (int i = 0; i < n; ++i) {
        s[i] = __fmul_rn(__fmul_rn(s[i], inv), __fadd_rn(1.0f, w[i]));
    }
    for (int i = 0; i < rope_half; ++i) {
        const float a = s[i];
        const float b = s[i + rope_half];
        s[i] = __fsub_rn(__fmul_rn(a, cos[i]), __fmul_rn(b, sin[i]));
        s[i + rope_half] = __fadd_rn(__fmul_rn(b, cos[i]), __fmul_rn(a, sin[i]));
    }
    float* dp = pooled + block * n;
    for (int i = 0; i < n; ++i) {
        dp[i] = s[i];
        pending[i] = 0.0f;
    }
}

// One block per pooled block key: score = sum_h relu(dot(q_idx_h, pooled)) /
// sqrt(indexer_key_dim). One thread per block walks the dot products in the
// reference's order with mul-then-add rounding, so the score ranking matches
// the CPU indexer's as closely as float allows.
extern "C" __global__ void spile_attn_idx_score(const float* __restrict__ qidx,
                                                const float* __restrict__ pooled,
                                                float* __restrict__ scores, int nblocks,
                                                int n, int heads) {
    const int b = blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (b >= nblocks) return;
    const float* p = pooled + (long long)b * n;
    float s = 0.0f;
    for (int h = 0; h < heads; ++h) {
        const float* qh = qidx + (long long)h * n;
        float acc = 0.0f;
        for (int d = 0; d < n; ++d) acc = __fadd_rn(acc, __fmul_rn(qh[d], p[d]));
        s = __fadd_rn(s, fmaxf(acc, 0.0f));
    }
    scores[b] = __fdiv_rn(s, sqrtf((float)n));
}

// Top-`budget` blocks by score, lowest block index on a tie (torch.topk), then
// the ascending token list: every kept block's `ratio` tokens followed by the
// incomplete tail block's tokens.
//
// Phase 1 (`idx_rank`): one thread per block computes that block's rank - how
// many blocks beat it under the reference comparator (higher score wins, and on
// an equal score the lower index wins). A block is kept exactly when its rank
// is below the budget, which is the same set the sequential scan keeps, but the
// scan is `nblocks`-wide instead of one thread walking `budget * nblocks`. NaN
// never wins in the reference scan, so a NaN block is never kept and consumes
// no budget.
extern "C" __global__ void spile_attn_idx_rank(const float* __restrict__ scores,
                                               int* __restrict__ mark, int nblocks,
                                               int budget) {
    const int b = blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (b >= nblocks) return;
    const float si = scores[b];
    if (!(si == si)) {
        mark[b] = 0;
        return;
    }
    int rank = 0;
    for (int j = 0; j < nblocks; ++j) {
        const float sj = scores[j];
        if (sj > si || (sj == si && j < b)) ++rank;
    }
    mark[b] = rank < budget ? 1 : 0;
}

// Phase 2 (`idx_emit`): the ascending token list from the marks. O(nblocks +
// kept * ratio), one thread, run after `idx_rank` has filled `mark`.
extern "C" __global__ void spile_attn_idx_emit(const int* __restrict__ mark,
                                               int* __restrict__ tokens, int nblocks,
                                               int ratio, int visible) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int n = 0;
    for (int b = 0; b < nblocks; ++b) {
        if (mark[b]) {
            for (int t = b * ratio; t < (b + 1) * ratio; ++t) tokens[n++] = t;
        }
    }
    for (int t = nblocks * ratio; t < visible; ++t) tokens[n++] = t;
}

// The original single-threaded selection, kept as the fallback when the module
// has no `idx_rank`/`idx_emit` pair, and as the reference the parallel path is
// checked against.
extern "C" __global__ void spile_attn_idx_select(float* __restrict__ scores,
                                                 int* __restrict__ mark,
                                                 int* __restrict__ tokens, int nblocks,
                                                 int budget, int ratio, int visible) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (int b = 0; b < nblocks; ++b) mark[b] = 0;
    for (int k = 0; k < budget; ++k) {
        float best = -3.0e38f;
        int bidx = -1;
        for (int b = 0; b < nblocks; ++b) {
            const float s = scores[b];
            // Strict `>` keeps the lowest block index on a tie.
            if (s > best) {
                best = s;
                bidx = b;
            }
        }
        if (bidx < 0) return;
        mark[bidx] = 1;
        scores[bidx] = -3.0e38f;
    }
    int n = 0;
    for (int b = 0; b < nblocks; ++b) {
        if (mark[b]) {
            for (int t = b * ratio; t < (b + 1) * ratio; ++t) tokens[n++] = t;
        }
    }
    for (int t = nblocks * ratio; t < visible; ++t) tokens[n++] = t;
}