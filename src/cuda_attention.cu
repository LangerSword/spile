// Full-attention block for one Qwen4 full-attention layer, resident on the
// device: the KV cache never leaves VRAM and only the block input and the
// block output cross the bus per token.
//
// Four kernels, matching src/cuda_attention.rs one for one:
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

// GQA softmax attention over the visible rows `0..len` of the resident KV,
// then the sigmoid gate. One block per query head; every thread walks the
// keys for its own output dimensions, scores live in dynamic shared memory.
// `gate_off` < 0 means the q projection has no gate rows.
extern "C" __global__ void spile_attn_core(const float* __restrict__ q,
                                           const float* __restrict__ kc,
                                           const float* __restrict__ vc,
                                           const float* __restrict__ gate,
                                           int gate_off, int gate_stride,
                                           float* __restrict__ out, int n_heads,
                                           int n_kv, int hd, int kv_row, int len,
                                           float scale) {
    __shared__ float sh[8448];  // len scores, then the reduction tree
    float* red = sh + len;
    const int tid = threadIdx.x;
    const int h = blockIdx.x;
    const int group = n_heads / n_kv;
    const int kb = (h / group) * hd;
    const float* qh = q + (long long)h * hd;

    float lmax = -3.0e38f;
    for (int j = tid; j < len; j += blockDim.x) {
        const float* kp = kc + (long long)j * kv_row + kb;
        float acc = 0.0f;
        for (int d = 0; d < hd; ++d) acc += qh[d] * kp[d];
        acc *= scale;
        sh[j] = acc;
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
        const float e = expf(sh[j] - mx);
        sh[j] = e;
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
    for (int j = tid; j < len; j += blockDim.x) sh[j] *= inv;
    __syncthreads();

    const float* gp = (gate_off >= 0) ? (gate + gate_off) : 0;
    for (int d = tid; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        const float* vp = vc + kb + d;
        for (int j = 0; j < len; ++j) acc += sh[j] * vp[(long long)j * kv_row];
        if (gp != 0) acc *= 1.0f / (1.0f + expf(-gp[(long long)h * gate_stride + d]));
        out[(long long)h * hd + d] = acc;
    }
}