// Row-warfare output projection: one block per vocabulary row, byte addressing
// so unaligned GGML blocks stay legal. Mirrors src/head.wgsl's decode exactly.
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

extern "C" __global__ void spile_matvec(const unsigned char* __restrict__ w,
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

// Q8_0 fast path. Same reduction tree and same per-thread accumulation order as
// `spile_matvec` (256 threads per row, j = tid + 256k, then an 8-warp shared
// reduce), so the float sum is bit-identical; only the per-element decode is
// specialized. Because j = tid + 256k, the block index of every element a thread
// touches advances by exactly 8 per step, and the byte inside the 34-byte block
// is the constant tid%32, so both offsets hoist out of the loop. Scale loads are
// byte-wise via spile_half_at: 34-byte blocks are only 2-byte aligned, and a
// `__ldg` on `unsigned short*` faults on device (measured ILLEGAL_ADDRESS) —
// never cast block pointers to wider types here.
// Host only selects this when kind==Q8_0 and cols % 256 == 0.
// Q8_0 row-staged path: identical arithmetic to `spile_matvec_q8` (256 threads
// per row, j = tid + 256k, same 8-warp shared reduce) but the row is first
// streamed into shared memory with one 16-byte vector load per thread instead
// of four single-byte global loads per element. ROWS_PER_BLOCK rows are staged
// behind one barrier so a block keeps 8 * row_bytes bytes of loads in flight,
// which is what the byte-at-a-time kernel lacks at the 248320x2048 head shape.
//
// Alignment: the staged copy addresses every row at `rr * row_bytes` inside a
// 16-byte aligned `__shared__` array, and the global source at
// `row * row_bytes`; the host only selects this kernel when row_bytes % 16 == 0
// (the 248320x2048 head has a 2176-byte stride, a multiple of 16). Every load is
// a uint4 from a whole number of 16-byte groups, so no uchar4/uchar2 cast and no
// `__ldg` on a narrow type is used anywhere: the 2-byte block scale is still
// read byte-wise via spile_half_at (wave 11: `__ldg ushort*` faults on device).
#define SPILE_Q8_ROWS 8

extern "C" __global__ void spile_matvec_q8_rows(const unsigned char* __restrict__ w,
                                              const float* __restrict__ x,
                                              float* __restrict__ y, int cols,
                                              long long row_bytes, int rows) {
    __shared__ float warp_sums[8];
    extern __shared__ __align__(16) unsigned char sbuf[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int lanes = blockDim.x >> 5;
    const int inblk = tid & 31;                     // fixed byte inside a block
    const int first = wid * 34 + 2 + inblk;         // first quant byte
    const int nk = cols >> 8;                        // 256-wide steps
    const int per_row = (int)(row_bytes >> 4);      // uint4 groups per row
    const uint4* __restrict__ src = (const uint4*)w;
    uint4* __restrict__ dst = (uint4*)sbuf;
    for (int r0 = blockIdx.x * SPILE_Q8_ROWS; r0 < rows; r0 += gridDim.x * SPILE_Q8_ROWS) {
        const int n = min(SPILE_Q8_ROWS, rows - r0);
        __syncthreads();                            // prior iteration's reads done
        const int total = n * per_row;
        const uint4* s = src + (long long)r0 * per_row;
        #pragma unroll 4
        for (int i = tid; i < total; i += blockDim.x) dst[i] = s[i];
        __syncthreads();
        for (int rr = 0; rr < n; ++rr) {
            const unsigned char* rowp = sbuf + rr * row_bytes;
            float sum = 0.0f;
            for (int k = 0; k < nk; ++k) {
                const int off = first + k * 272;   // 8 blocks * 34 bytes per step
                float sc = spile_half_at(rowp, wid * 34 + k * 272);
                int q = (int)(signed char)rowp[off];
                float xa = x[tid + (k << 8)];
                sum += sc * (float)q * xa;
            }
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
            if (lane == 0) warp_sums[wid] = sum;
            __syncthreads();
            if (wid == 0) {
                float v = (lane < lanes) ? warp_sums[lane] : 0.0f;
                for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
                if (lane == 0) y[r0 + rr] = v;
            }
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// Warp-per-row Q8_0 path (wave 55).
//
// Same arithmetic as spile_matvec_q8_rows, different thread layout: the 256
// element partials of one row are tid = 32v + lane (v = 0..7) and
// j = tid + 256k accumulated in ascending k, reduced by the same 8-warp lane
// tree. Here ONE warp owns a row and keeps all 8 warp-partials in registers,
// so the cross-warp step is ((w0+w4)+(w2+w6)) + ((w1+w5)+(w3+w7)) - exactly
// the 8-value lane tree of the block kernel - and no __syncthreads on the hot
// path. Element (v,k) lives in Q8_0 block b = 8k+v at byte 2+lane, so a warp
// reads one 32-byte quant run per step; the scale and the quant byte are
// extracted from an aligned 32-bit word instead of two byte loads, which is
// what the 43 GB/s version was spending its memory pipeline on.
//
// Bit-exactness: the per-accumulator operation (`sum += sc * (float)q * xa`)
// and the per-accumulator iteration order are the block kernel's, and the
// reduction tree is the block kernel's. Only loads and lane placement change.
#define SPILE_Q8_WARPS 8

__device__ __forceinline__ float spile_q8_warp_sum(float* acc, int lane) {
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        float s = acc[v];
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
        // Broadcast so every lane holds the same warp partial; lane 0 writes.
        acc[v] = __shfl_sync(0xffffffffu, s, 0);
    }
    // The block kernel's 8-warp lane tree, closed form.
    return ((acc[0] + acc[4]) + (acc[2] + acc[6])) + ((acc[1] + acc[5]) + (acc[3] + acc[7]));
}

// Global-only variant: no shared memory, no barriers at all.
extern "C" __global__ void spile_matvec_q8_warp(const unsigned char* __restrict__ w,
                                               const float* __restrict__ x,
                                               float* __restrict__ y, int cols,
                                               long long row_bytes, int rows) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nk = cols >> 8;
    const int boff = 2 + lane;                      // byte inside a 34-byte block
    for (int row = blockIdx.x * SPILE_Q8_WARPS + wid; row < rows;
         row += gridDim.x * SPILE_Q8_WARPS) {
        const unsigned int* __restrict__ rp =
            (const unsigned int*)(w + (long long)row * row_bytes);
        float acc[8];
        #pragma unroll
        for (int v = 0; v < 8; ++v) acc[v] = 0.0f;
        #pragma unroll 1
        for (int k = 0; k < nk; ++k) {
            const int kb = k << 8;
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int soff = ((k << 3) + v) * 34;
                const int off = soff + boff;
                unsigned int qw = __ldg(rp + (off >> 2));
                int q = (int)(signed char)((qw >> ((off & 3) << 3)) & 0xffu);
                unsigned int sw = __ldg(rp + (soff >> 2));
                float sc = spile_h2f((unsigned short)((sw >> ((soff & 3) << 3)) & 0xffffu));
                float xa = __ldg(x + (((v << 5) + lane) + kb));
                acc[v] += sc * (float)q * xa;
            }
        }
        float s = spile_q8_warp_sum(acc, lane);
        if (lane == 0) y[row] = s;
    }
}

// Staged variant: the block stages x once (8 KiB) and each warp stages its own
// row with 16-byte loads before its compute, so every byte of the row leaves
// DRAM exactly once and the compute reads shared memory. Only __syncwarp
// separates the copy from the use (the copy is warp-local).
extern "C" __global__ void spile_matvec_q8_warp_staged(const unsigned char* __restrict__ w,
                                                       const float* __restrict__ x,
                                                       float* __restrict__ y, int cols,
                                                       long long row_bytes, int rows) {
    extern __shared__ __align__(16) unsigned char sbuf[];
    float* sx = (float*)sbuf;                        // cols floats
    unsigned char* rows_buf = sbuf + (cols << 2);     // SPILE_Q8_WARPS rows
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nk = cols >> 8;
    const int boff = 2 + lane;
    for (int i = tid; i < (cols >> 2); i += blockDim.x) {
        ((float4*)sx)[i] = ((const float4*)x)[i];
    }
    const int per_row = (int)(row_bytes >> 4);
    __syncthreads();
    const int groups = rows_buf ? per_row : 0;
    for (int row = blockIdx.x * SPILE_Q8_WARPS + wid; row < rows;
         row += gridDim.x * SPILE_Q8_WARPS) {
        unsigned char* mine = rows_buf + (long long)wid * row_bytes;
        const uint4* __restrict__ src = (const uint4*)(w + (long long)row * row_bytes);
        uint4* __restrict__ dst = (uint4*)mine;
        for (int i = lane; i < groups; i += 32) dst[i] = __ldg(src + i);
        __syncwarp();
        const unsigned int* __restrict__ rp = (const unsigned int*)mine;
        float acc[8];
        #pragma unroll
        for (int v = 0; v < 8; ++v) acc[v] = 0.0f;
        #pragma unroll 1
        for (int k = 0; k < nk; ++k) {
            const int kb = k << 8;
            // One scale decode per block for the whole warp: lane v reads and
            // converts block (8k+v)'s scale, then the accumulation broadcasts
            // it. The 34-byte stride makes the 16-bit scale word-aligned but
            // never 4-byte aligned, so it is cut out of a 32-bit word exactly
            // as before - same halves in, same spile_h2f, same floats out.
            float scK = 0.0f;
            if (lane < 8) {
                const int sb = ((k << 3) + lane) * 34;
                unsigned int sw = rp[sb >> 2];
                scK = spile_h2f((unsigned short)((sw >> ((sb & 3) << 3)) & 0xffffu));
            }
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int off = ((k << 3) + v) * 34 + boff;
                unsigned int qw = rp[off >> 2];
                int q = (int)(signed char)((qw >> ((off & 3) << 3)) & 0xffu);
                float sc = __shfl_sync(0xffffffffu, scK, v);
                float xa = sx[(v << 5) + lane + kb];
                acc[v] += sc * (float)q * xa;
            }
        }
        float s = spile_q8_warp_sum(acc, lane);
        if (lane == 0) y[row] = s;
        __syncwarp();                                 // staging reuse barrier
    }
}

extern "C" __global__ void spile_matvec_q8(const unsigned char* __restrict__ w,
                                          const float* __restrict__ x,
                                          float* __restrict__ y, int cols,
                                          long long row_bytes, int rows) {
    __shared__ float warp_sums[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int lanes = blockDim.x >> 5;
    const int inblk = tid & 31;                     // fixed byte inside a block
    const int first = (tid >> 5) * 34 + 2 + inblk;   // first quant byte
    const int nk = cols >> 8;                        // 256-wide steps
    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        const unsigned char* rowp = w + (long long)row * row_bytes;
        float sum = 0.0f;
        for (int k = 0; k < nk; ++k) {
            const int off = first + k * 272;   // 8 blocks * 34 bytes per step
            float sc = spile_half_at(rowp, (tid >> 5) * 34 + k * 272);
            int q = (int)(signed char)__ldg(rowp + off);
            float xa = __ldg(&x[tid + (k << 8)]);
            sum += sc * (float)q * xa;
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

