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

// Same projection kernel as cuda_matvec.cu: one block per output row, striding
// over rows so a row count past the block limit still runs.
extern "C" __global__ void spile_delta_matvec(const unsigned char* __restrict__ w,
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

// The workgroup tree from delta.wgsl's `reduce`, barrier for barrier, so the
// summation order matches the Vulkan backend instead of drifting by a few ulp.
__device__ __forceinline__ float spile_reduce(float* tmp, int i, float val, int D) {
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
    const float norm = spile_reduce(tmp, i, val * val, D);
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
    const float prediction = spile_reduce(tmp, i, old * key, D);
    const float next = old + (qkv[2 * K * D + g] - prediction) * factors[h] * key;
    state[idx] = next;
    const float value = spile_reduce(tmp, i, next * qkv[j], D);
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
    const float inv = rsqrtf(spile_reduce(tmp, i, a * a, D) / (float)D + eps);
    out[j] = a * inv * params[C * T + i] / (1.0f + expf(-proj[C + j]));
}