// CUDA DeltaNet: one recurrent Qwen4 block resident on the device. The kernels
// are a kernel-for-kernel port of src/delta.wgsl (conv -> update -> gate) with
// the same index math, so the two backends agree term by term, and the two
// projections reuse the row-warfare dequant-dot decode from cuda_matvec.cu.
// KIND follows gpu.rs: 0=F32 1=F16 2=Q4_0 3=Q8_0 4=Q6_K 5=Q5_K.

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

// Same projection kernel as cuda_matvec.cu, one warp per output row: a warp
// walks its row in 32-element strides so every lane load is coalesced, keeps
// four independent accumulators so the dequant FMA chain is not serial, and
// finishes with shuffles instead of a shared-memory tree (no __syncthreads in
// the row loop at all). Blocks carry eight rows and stride over the grid.
extern "C" __global__ void spile_delta_matvec(const unsigned char* __restrict__ w,
                                             const float* __restrict__ x,
                                             float* __restrict__ y, int cols,
                                             long long row_bytes, int kind, int rows) {
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    for (int row = blockIdx.x * warps + (threadIdx.x >> 5); row < rows;
         row += gridDim.x * warps) {
        const unsigned char* rowp = w + (long long)row * row_bytes;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int j = lane;
        for (; j + 96 < cols; j += 128) {
            s0 += spile_weight(rowp, j, kind) * x[j];
            s1 += spile_weight(rowp, j + 32, kind) * x[j + 32];
            s2 += spile_weight(rowp, j + 64, kind) * x[j + 64];
            s3 += spile_weight(rowp, j + 96, kind) * x[j + 96];
        }
        for (; j < cols; j += 32) s0 += spile_weight(rowp, j, kind) * x[j];
        float sum = (s0 + s1) + (s2 + s3);
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0) y[row] = sum;
    }
}

// The block-wide sum from delta.wgsl's `reduce`, but as a warp shuffle plus one
// shared hand-off per warp: two barriers instead of the log-tree's eight, and
// every thread leaves with the total (no broadcast). Widths at or below one
// warp keep the exact shared tree the Vulkan backend uses.
__device__ __forceinline__ float spile_sum(float* tmp, int i, float val, int D) {
    if (D <= 32) {
        tmp[i] = val;
        for (int n = D / 2; n > 0; n >>= 1) {
            __syncthreads();
            if (i < n) tmp[i] += tmp[i + n];
        }
        __syncthreads();
        const float total = tmp[0];
        __syncthreads();
        return total;
    }
    const int lane = threadIdx.x & 31;
    const int nw = (D + 31) >> 5;
    for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffffu, val, off);
    __syncthreads();
    if (lane == 0) tmp[threadIdx.x >> 5] = val;
    __syncthreads();
    float total = (lane < nw) ? tmp[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) total += __shfl_down_sync(0xffffffffu, total, off);
    // shfl_down leaves the full sum only in lane 0; every other lane is missing
    // a term, so hand lane 0's answer to the warp (each warp sums the same
    // per-warp partials, so no cross-warp traffic is needed).
    return __shfl_sync(0xffffffffu, total, 0);
}

// beta/alpha per value head, on the device: the 2V x hidden matvec used to run
// on the CPU every token and cost more than every kernel below combined. Rows
// are [beta logits | alpha logits]; one block per head computes both dots and
// writes the sigmoid/softplus pair straight into `factors`.
extern "C" __global__ void spile_delta_beta(const unsigned char* __restrict__ w,
                                            const float* __restrict__ x,
                                            const float* __restrict__ params,
                                            float* __restrict__ factors, int cols,
                                            long long row_bytes, int kind, int v) {
    __shared__ float tmp[8];
    const int h = blockIdx.x;
    const int i = threadIdx.x;
    const unsigned char* rb = w + (long long)h * row_bytes;
    const unsigned char* ra = w + (long long)(v + h) * row_bytes;
    float b = 0.0f, g = 0.0f;
    for (int j = i; j < cols; j += blockDim.x) {
        b += spile_weight(rb, j, kind) * x[j];
        g += spile_weight(ra, j, kind) * x[j];
    }
    b = spile_sum(tmp, i, b, blockDim.x);
    g = spile_sum(tmp, i, g, blockDim.x);
    if (i == 0) {
        // softplus exactly as the CPU reads it: z above 20 is the identity.
        const float z = g + params[v + h];
        const float sp = (z > 20.0f) ? z : log1pf(expf(z));
        factors[h] = 1.0f / (1.0f + expf(-b));
        factors[v + h] = expf(params[h] * sp);
    }
}

// Causal depthwise conv + SiLU. One block per D-wide slice of [q|k|v]; the
// history for a channel only ever moves inside its own lane.
extern "C" __global__ void spile_delta_conv(const float* __restrict__ proj,
                                            const float* __restrict__ params,
                                            float* __restrict__ history,
                                            float* __restrict__ qkv,
                                            int D, int K, int T, int C, float eps) {
    __shared__ float tmp[256];
    const int i = threadIdx.x;
    const int g = blockIdx.x;
    const int c = g * D + i;
    const int b = c * (T - 1);
    float a = 0.0f;
    for (int t = 0; t < T - 1; ++t) {
        a += params[c * T + t] * history[b + t];
        if (t > 0) history[b + t - 1] = history[b + t];
    }
    a += proj[c] * params[c * T + T - 1];
    history[b + T - 2] = proj[c];
    float val = a / (1.0f + expf(-a));
    const float norm = spile_sum(tmp, i, val * val, D);
    if (g < 2 * K) val *= rsqrtf(norm + eps);
    if (g < K) val *= rsqrtf((float)D);
    qkv[c] = val;
}

// The delta rule, one block per value-dimension element: decay the row it owns,
// write the error the state does not already predict, read the result back.
extern "C" __global__ void spile_delta_update(const float* __restrict__ qkv,
                                              float* __restrict__ state,
                                              const float* __restrict__ factors,
                                              float* __restrict__ out,
                                              int D, int K, int V) {
    __shared__ float tmp[256];
    const int i = threadIdx.x;
    const int g = blockIdx.x;
    const int h = g / D;
    const int j = (h % K) * D + i;
    const int idx = g * D + i;
    const float key = qkv[K * D + j];
    const float old = state[idx] * factors[V + h];
    const float prediction = spile_sum(tmp, i, old * key, D);
    const float next = old + (qkv[2 * K * D + g] - prediction) * factors[h] * key;
    state[idx] = next;
    const float value = spile_sum(tmp, i, next * qkv[j], D);
    if (i == 0) out[g] = value;
}

// Gated RMS norm per value head, in place. The gate is a sigmoid, not a silu.
extern "C" __global__ void spile_delta_gate(float* __restrict__ out,
                                            const float* __restrict__ proj,
                                            const float* __restrict__ params,
                                            int D, int C, int T, float eps) {
    __shared__ float tmp[256];
    const int i = threadIdx.x;
    const int g = blockIdx.x;
    const int j = g * D + i;
    const float a = out[j];
    const float inv = rsqrtf(spile_sum(tmp, i, a * a, D) / (float)D + eps);
    out[j] = a * inv * params[C * T + i] / (1.0f + expf(-proj[C + j]));
}