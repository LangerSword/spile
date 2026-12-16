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

// The quant kind as a compile-time constant. `spile_weight` is forceinline, so
// with KIND a literal every `kind == n` test folds away and each element's
// decode becomes straight-line code: no per-element branch, no kind operand
// kept live across the FMA chain. Numerically identical to the generic kernel
// (same expressions), which is why the two can be compared head to head.
template <int KIND>
__device__ __forceinline__ float spile_w(const unsigned char* p, int i) {
    return spile_weight(p, i, KIND);
}

// Same projection kernel as cuda_matvec.cu, one warp per output row: a warp
// walks its row in 32-element strides so every lane load is coalesced, keeps
// four independent accumulators so the dequant FMA chain is not serial, and
// finishes with shuffles instead of a shared-memory tree (no __syncthreads in
// the row loop at all). Blocks carry eight rows and stride over the grid.
template <int KIND>
__device__ __forceinline__ void matvec_body(const unsigned char* __restrict__ w,
                                           const float* __restrict__ x,
                                           float* __restrict__ y, int cols,
                                           long long row_bytes, int rows) {
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    for (int row = blockIdx.x * warps + (threadIdx.x >> 5); row < rows;
         row += gridDim.x * warps) {
        const unsigned char* rowp = w + (long long)row * row_bytes;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int j = lane;
        for (; j + 96 < cols; j += 128) {
            s0 += spile_w<KIND>(rowp, j) * x[j];
            s1 += spile_w<KIND>(rowp, j + 32) * x[j + 32];
            s2 += spile_w<KIND>(rowp, j + 64) * x[j + 64];
            s3 += spile_w<KIND>(rowp, j + 96) * x[j + 96];
        }
        for (; j < cols; j += 32) s0 += spile_w<KIND>(rowp, j) * x[j];
        float sum = (s0 + s1) + (s2 + s3);
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0) y[row] = sum;
    }
}

// Q6_K specialization of the same warp-per-row walk. `spile_w<4>` decodes one
// element at a time, which means: two 64-bit superblock divisions, four byte
// loads for q, one for the scale, two for the f16 d (through the subnormal
// loop) -- per element, even though a whole 128-element chunk of a lane's
// stride falls inside ONE 256-element superblock. Here the lane decodes its
// four elements of the chunk (g = 0..3, l = lane) from two ql bytes, one qh
// byte and four scale bytes, with the superblock's d decoded once:
//
//   ql[h*64 + (g%2)*32 + lane]  -> g = 0 (low nibble), g = 2 (high nibble)
//   ql[h*64 + 32 + lane]        -> g = 1, g = 3
//   qh[h*32 + lane] >> 2g       -> the 2 high bits of every g
//   scale[(i/16)%16]            -> 8h + (lane>>4) + 2g, all < 16
//
// The accumulation is untouched: same four accumulators, same j/j+32/j+64/j+96
// slots, same (d*sc)*(q-32) expression, same shuffle tree -- so the result is
// bit-identical to `matvec_body<4>` (checked by the delta tests), and every
// load stays a single scalar byte at a proven-good offset (no wider cast).
__device__ __forceinline__ void matvec_body_q6(const unsigned char* __restrict__ w,
                                               const float* __restrict__ x,
                                               float* __restrict__ y, int cols,
                                               long long row_bytes, int rows) {
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    for (int row = blockIdx.x * warps + (threadIdx.x >> 5); row < rows;
         row += gridDim.x * warps) {
        const unsigned char* rowp = w + (long long)row * row_bytes;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int j = lane;
        for (int chunk = 0; j + 96 < cols; j += 128, ++chunk) {
            const int b = (chunk >> 1) * 210;  // superblock of this chunk
            const int h = chunk & 1;           // first or second 128 half
            const unsigned char* ql = rowp + b + h * 64;
            const unsigned char* qh = rowp + b + 128 + h * 32;
            const unsigned char* sc = rowp + b + 192;
            const int lo0 = (int)ql[lane];
            const int lo1 = (int)ql[lane + 32];
            const int hi = (int)qh[lane];
            const int si = (h << 3) + (lane >> 4);
            const float d = spile_half_at(rowp, b + 208);
            const float ca = d * (float)(int)(signed char)sc[si];
            const float cb = d * (float)(int)(signed char)sc[si + 2];
            const float cc = d * (float)(int)(signed char)sc[si + 4];
            const float cd = d * (float)(int)(signed char)sc[si + 6];
            s0 += (ca * (float)(((lo0 & 15) | ((hi & 3) << 4)) - 32)) * __ldg(x + j);
            s1 += (cb * (float)(((lo1 & 15) | (((hi >> 2) & 3) << 4)) - 32)) *
                  __ldg(x + j + 32);
            s2 += (cc * (float)(((lo0 >> 4) | (((hi >> 4) & 3) << 4)) - 32)) *
                  __ldg(x + j + 64);
            s3 += (cd * (float)(((lo1 >> 4) | (((hi >> 6) & 3) << 4)) - 32)) *
                  __ldg(x + j + 96);
        }
        for (; j < cols; j += 32) s0 += spile_w<4>(rowp, j) * x[j];
        float sum = (s0 + s1) + (s2 + s3);
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0) y[row] = sum;
    }
}

// Q8_0 specialization: one 32-element block per 34 bytes, so a 128-element
// chunk is four consecutive blocks and the lane reads four d's and four signed
// bytes instead of re-deriving (i/32)*34 per element. Same accumulator slots
// and the same d*q product as `matvec_body<3>`.
__device__ __forceinline__ void matvec_body_q8(const unsigned char* __restrict__ w,
                                               const float* __restrict__ x,
                                               float* __restrict__ y, int cols,
                                               long long row_bytes, int rows) {
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    for (int row = blockIdx.x * warps + (threadIdx.x >> 5); row < rows;
         row += gridDim.x * warps) {
        const unsigned char* rowp = w + (long long)row * row_bytes;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int j = lane;
        for (int blk = 0; j + 96 < cols; j += 128, blk += 4) {
            const unsigned char* p0 = rowp + blk * 34;
            s0 += (spile_half_at(p0, 0) * (float)(int)(signed char)p0[2 + lane]) *
                  __ldg(x + j);
            s1 += (spile_half_at(p0, 34) * (float)(int)(signed char)p0[36 + lane]) *
                  __ldg(x + j + 32);
            s2 += (spile_half_at(p0, 68) * (float)(int)(signed char)p0[70 + lane]) *
                  __ldg(x + j + 64);
            s3 += (spile_half_at(p0, 102) * (float)(int)(signed char)p0[104 + lane]) *
                  __ldg(x + j + 96);
        }
        for (; j < cols; j += 32) s0 += spile_w<3>(rowp, j) * x[j];
        float sum = (s0 + s1) + (s2 + s3);
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0) y[row] = sum;
    }
}

__device__ __forceinline__ float spile_h2f_hw(unsigned int h) {
    // cvt.f32.f16 is exact for every fp16 input (subnormals widen to normal
    // fp32, no FTZ without the .ftz modifier), so it reproduces `spile_h2f`
    // bit for bit while costing one instruction instead of a bit-twiddle.
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((unsigned short)h));
    return f;
}

// Q8_0 with a placement-time repack: the host stores each 128-element group as
// one 136-byte quad record -- four f16 scales (bytes 0..7, same 16 bits as the
// packed block, in block order) then 128 quant bytes transposed so that byte
// `8 + 4*element + k` is block k's quant for that element. Every value is
// unchanged; only the address arithmetic differs. 136 bytes per four blocks is
// 34 per block, so the buffer is exactly the packed size, and both real row
// strides (16 quad records for 2048 cols, 32 for 4096) are multiples of 16.
//
// The element->thread map, the four accumulator slots, the `(d*q)*x` product
// and the shuffle tree are the ones in `matvec_body_q8`. What changes is that
// lane L's four block bytes are now one aligned 32-bit load at `8 + 4*L`, and
// the four scales one aligned 64-bit load, instead of four byte loads and four
// two-byte loads scattered 34 bytes apart. The adds land in the same order, so
// the row sum is bit-identical.
__device__ __forceinline__ void matvec_body_q8rp(const unsigned char* __restrict__ w,
                                                 const float* __restrict__ x,
                                                 float* __restrict__ y, int cols,
                                                 long long row_bytes, int rows) {
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    for (int row = blockIdx.x * warps + (threadIdx.x >> 5); row < rows;
         row += gridDim.x * warps) {
        const unsigned char* rowp = w + (long long)row * row_bytes;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int j = lane;
        for (int q = 0; j + 96 < cols; j += 128, q += 136) {
            const unsigned char* p0 = rowp + q;
            const unsigned int qb = __ldg((const unsigned int*)(p0 + 8) + lane);
            const uint2 scb = __ldg((const uint2*)p0);
            s0 += (spile_h2f_hw(scb.x & 0xffffu) * (float)(int)(signed char)(qb & 0xffu)) *
                  __ldg(x + j);
            s1 += (spile_h2f_hw(scb.x >> 16) *
                   (float)(int)(signed char)((qb >> 8) & 0xffu)) *
                  __ldg(x + j + 32);
            s2 += (spile_h2f_hw(scb.y & 0xffffu) *
                   (float)(int)(signed char)((qb >> 16) & 0xffu)) *
                  __ldg(x + j + 64);
            s3 += (spile_h2f_hw(scb.y >> 16) *
                   (float)(int)(signed char)((qb >> 24) & 0xffu)) *
                  __ldg(x + j + 96);
        }
        // Tail: same element map on the repacked offsets. Unreached at the real
        // shapes (cols is a multiple of 128) but kept so the row is complete.
        for (; j < cols; j += 32) {
            const int b = j >> 5, qi = b >> 2, k = b & 3;
            const unsigned char* p0 = rowp + qi * 136;
            s0 += (spile_half_at(p0, 2 * k) *
                   (float)(int)(signed char)p0[8 + 4 * (j & 31) + k]);
        }
        float sum = (s0 + s1) + (s2 + s3);
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0) y[row] = sum;
    }
}

extern "C" __global__ void spile_delta_matvec_q8rp(const unsigned char* __restrict__ w,
                                                   const float* __restrict__ x,
                                                   float* __restrict__ y, int cols,
                                                   long long row_bytes, int kind, int rows) {
    matvec_body_q8rp(w, x, y, cols, row_bytes, rows);
}

extern "C" __global__ void spile_delta_matvec_q6(const unsigned char* __restrict__ w,
                                                 const float* __restrict__ x,
                                                 float* __restrict__ y, int cols,
                                                 long long row_bytes, int kind, int rows) {
    matvec_body_q6(w, x, y, cols, row_bytes, rows);
}

// ---- Q6_K and Q5_K with a placement-time repack -------------------------
//
// Both K-quant superblocks are 256 values in a lane-major layout that no lane
// ever reads contiguously: a lane's four values per 128-element chunk sit in
// bytes 32 or 64 apart, so `spile_w<4>`/`spile_w<5>` issue 7-9 scalar byte
// loads per four values and two 64-bit superblock divisions per element. The
// repack moves those same bytes so a lane's set for a chunk is one aligned
// load (see `q6_repack`/`q5_repack` in cuda_delta.rs); the arithmetic -- four
// accumulator slots, the j/j+32/j+64/j+96 element map, the same `(d*sc)*(q)`
// product, the same `(s0+s1)+(s2+s3)` fold and shuffle tree -- is copied
// verbatim, so every output stays bit-identical to the packed kernels.
//
// Both rows are walked one 256-value superblock per iteration again (two
// 128-element chunks), which is what lets the superblock's d be decoded once
// and the eight per-sub-block scale factors be straight-line code instead of a
// dynamically indexed table.
//
// Q6_K repacked row: [nsb * 208 body][nsb * 2 f16 d], nsb = cols/256.
//   A lane's whole superblock is three loads:
//     0..128    uint at 4*L: byte 0 ql[L], 1 ql[32+L], 2 ql[64+L], 3 ql[96+L]
//               (both halves' two quant bytes, so one 4-byte load)
//     128..192  ushort at 128 + 2*L: byte 0 qh[L], 1 qh[32+L] (both halves)
//     192..208  uint2 at 192 + 8*I, I = lane>>4: the four scales of half 0 then
//               half 1, i.e. sc[8h + I + 2k] as byte 4h + k
//   208 = 16*13 and the scales sit at 192, so with row_bytes a multiple of 16
//   every one of those three loads is naturally aligned. The packed 210-byte
//   superblock stride is not (210 = 4*52 + 2), which is why the d's live at the
//   row tail instead of inside each superblock.
__device__ __forceinline__ void matvec_body_q6rp(const unsigned char* __restrict__ w,
                                                 const float* __restrict__ x,
                                                 float* __restrict__ y, int cols,
                                                 long long row_bytes, int rows) {
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    const int nsb = cols >> 8;
    const int hi_i = lane >> 4;
    for (int row = blockIdx.x * warps + (threadIdx.x >> 5); row < rows;
         row += gridDim.x * warps) {
        const unsigned char* rowp = w + (long long)row * row_bytes;
        const unsigned char* dtab = rowp + 208 * nsb;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int j = lane;
        for (int sb = 0; j + 224 < cols; j += 256, ++sb) {
            const unsigned char* bp = rowp + sb * 208;
            const float d = spile_h2f_hw((unsigned int)__ldg((const unsigned short*)dtab +
                                                             sb));
            const unsigned int qw = __ldg((const unsigned int*)(bp + 4 * lane));
            const unsigned int hw = __ldg((const unsigned short*)(bp + 128) + lane);
            const uint2 sw = __ldg((const uint2*)(bp + 192) + hi_i);
            // Half 0 = elements j..j+127, half 1 = j+128..j+255.
            const int a0 = (int)(qw & 0xffu), a1 = (int)((qw >> 8) & 0xffu);
            const int a2 = (int)((qw >> 16) & 0xffu), a3 = (int)(qw >> 24);
            const int hi0 = (int)(hw & 0xffu), hi1 = (int)(hw >> 8);
            const float ca = d * (float)(int)(signed char)(sw.x & 0xffu);
            const float cb = d * (float)(int)(signed char)((sw.x >> 8) & 0xffu);
            const float cc = d * (float)(int)(signed char)((sw.x >> 16) & 0xffu);
            const float cd = d * (float)(int)(signed char)((sw.x >> 24) & 0xffu);
            const float ce = d * (float)(int)(signed char)(sw.y & 0xffu);
            const float cf = d * (float)(int)(signed char)((sw.y >> 8) & 0xffu);
            const float cg = d * (float)(int)(signed char)((sw.y >> 16) & 0xffu);
            const float ch = d * (float)(int)(signed char)((sw.y >> 24) & 0xffu);
            s0 += (ca * (float)(((a0 & 15) | ((hi0 & 3) << 4)) - 32)) * __ldg(x + j);
            s1 += (cb * (float)(((a1 & 15) | (((hi0 >> 2) & 3) << 4)) - 32)) *
                  __ldg(x + j + 32);
            s2 += (cc * (float)(((a0 >> 4) | (((hi0 >> 4) & 3) << 4)) - 32)) *
                  __ldg(x + j + 64);
            s3 += (cd * (float)(((a1 >> 4) | (((hi0 >> 6) & 3) << 4)) - 32)) *
                  __ldg(x + j + 96);
            s0 += (ce * (float)(((a2 & 15) | ((hi1 & 3) << 4)) - 32)) *
                  __ldg(x + j + 128);
            s1 += (cf * (float)(((a3 & 15) | (((hi1 >> 2) & 3) << 4)) - 32)) *
                  __ldg(x + j + 160);
            s2 += (cg * (float)(((a2 >> 4) | (((hi1 >> 4) & 3) << 4)) - 32)) *
                  __ldg(x + j + 192);
            s3 += (ch * (float)(((a3 >> 4) | (((hi1 >> 6) & 3) << 4)) - 32)) *
                  __ldg(x + j + 224);
        }
        float sum = (s0 + s1) + (s2 + s3);
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0) y[row] = sum;
    }
}

extern "C" __global__ void spile_delta_matvec_q6rp(const unsigned char* __restrict__ w,
                                                   const float* __restrict__ x,
                                                   float* __restrict__ y, int cols,
                                                   long long row_bytes, int kind, int rows) {
    matvec_body_q6rp(w, x, y, cols, row_bytes, rows);
}

// ---- Q6_K repack with the `d*sc` product precomputed (wave 26) ------------
//
// `matvec_body_q6rp` spends 8 int->float converts, 8 `d * (float)sc` multiplies
// and one `cvt.f32.f16` per superblock on a product that depends only on the
// tensor, not on the activation: `sc` is a per-sub-block int8 and `d` is the
// superblock's fp16. Both operands are exact in fp32, so `d * (float)sc` is a
// single IEEE fp32 multiply with one rounding -- computing it at repack time on
// the host (`f16::from_bits(..).to_f32() * (sc as f32)`, both exact widenings,
// and NVRTC is invoked without `--use_fast_math`/`-ftz=true`, so no denormal
// flushing differs) stores the *same* fp32 bits the device would compute. The
// kernel then loads them as two float4s and the per-element arithmetic is
// unchanged: `(p * (float)q) * x` with p == the old `ca`.
//
// Q6_K product row: [nsb * 256 body][nsb * 2 f16 d], nsb = cols/256 (+23% over
// the 210-byte packed stride; the fp16 d is kept so the record self-describes).
//   body 0..128    ql, byte 4*L + k = ql[32k + L]  (unchanged from q6rp)
//   body 128..192  qh, ushort at 128 + 2*L        (unchanged from q6rp)
//   body 192..256  16 fp32 products, float4 at 192 + 16*bi, bi = 2*h + i,
//                  component k = d * sc[8h + i + 2k] -- i.e. exactly the four
//                  sub-block scales a lane with hi_i == i multiplies in half h.
// 256 is a multiple of 16, so every body load stays naturally aligned.
__device__ __forceinline__ void matvec_body_q6rp2(const unsigned char* __restrict__ w,
                                                  const float* __restrict__ x,
                                                  float* __restrict__ y, int cols,
                                                  long long row_bytes, int rows) {
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    const int nsb = cols >> 8;
    const int hi_i = lane >> 4;
    for (int row = blockIdx.x * warps + (threadIdx.x >> 5); row < rows;
         row += gridDim.x * warps) {
        const unsigned char* rowp = w + (long long)row * row_bytes;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int j = lane;
        for (int sb = 0; j + 224 < cols; j += 256, ++sb) {
            const unsigned char* bp = rowp + sb * 256;
            const unsigned int qw = __ldg((const unsigned int*)(bp + 4 * lane));
            const unsigned int hw = __ldg((const unsigned short*)(bp + 128) + lane);
            // Half 0's four products, then half 1's: two 16-byte loads.
            const float4 p0 = __ldg((const float4*)(bp + 192) + hi_i);
            const float4 p1 = __ldg((const float4*)(bp + 192) + 2 + hi_i);
            const int a0 = (int)(qw & 0xffu), a1 = (int)((qw >> 8) & 0xffu);
            const int a2 = (int)((qw >> 16) & 0xffu), a3 = (int)(qw >> 24);
            const int hi0 = (int)(hw & 0xffu), hi1 = (int)(hw >> 8);
            s0 += (p0.x * (float)(((a0 & 15) | ((hi0 & 3) << 4)) - 32)) * __ldg(x + j);
            s1 += (p0.y * (float)(((a1 & 15) | (((hi0 >> 2) & 3) << 4)) - 32)) *
                  __ldg(x + j + 32);
            s2 += (p0.z * (float)(((a0 >> 4) | (((hi0 >> 4) & 3) << 4)) - 32)) *
                  __ldg(x + j + 64);
            s3 += (p0.w * (float)(((a1 >> 4) | (((hi0 >> 6) & 3) << 4)) - 32)) *
                  __ldg(x + j + 96);
            s0 += (p1.x * (float)(((a2 & 15) | ((hi1 & 3) << 4)) - 32)) *
                  __ldg(x + j + 128);
            s1 += (p1.y * (float)(((a3 & 15) | (((hi1 >> 2) & 3) << 4)) - 32)) *
                  __ldg(x + j + 160);
            s2 += (p1.z * (float)(((a2 >> 4) | (((hi1 >> 4) & 3) << 4)) - 32)) *
                  __ldg(x + j + 192);
            s3 += (p1.w * (float)(((a3 >> 4) | (((hi1 >> 6) & 3) << 4)) - 32)) *
                  __ldg(x + j + 224);
        }
        float sum = (s0 + s1) + (s2 + s3);
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0) y[row] = sum;
    }
}

extern "C" __global__ void spile_delta_matvec_q6rp2(const unsigned char* __restrict__ w,
                                                    const float* __restrict__ x,
                                                    float* __restrict__ y, int cols,
                                                    long long row_bytes, int kind, int rows) {
    matvec_body_q6rp2(w, x, y, cols, row_bytes, rows);
}

// Q5_K repacked row: 176 bytes per superblock, in place.
//   0..4    d, dmin (the packed fp16 pair)
//   4..16   the 12 packed scale/min bytes, unchanged
//   16..48  qh, byte 16+L = qh[L]
//   48..112 chunk 0 pairs: byte 48 + 2*L = qs[L], 49 + 2*L = qs[32 + L]
//   112..176 chunk 1 pairs: byte 112 + 2*L = qs[64 + L], 113 + 2*L = qs[96 + L]
// Sub-block j's low nibble lives in group j/2's byte at lane L and its high bit
// in bit j of qh[L], so a chunk's two group bytes are one 2-byte load here.
// `sc`/`m` depend only on j (never on the lane), so both halves' eight pairs are
// derived per superblock as straight-line ints from three uniform 4-byte loads.
__device__ __forceinline__ void matvec_body_q5rp(const unsigned char* __restrict__ w,
                                                 const float* __restrict__ x,
                                                 float* __restrict__ y, int cols,
                                                 long long row_bytes, int rows) {
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    for (int row = blockIdx.x * warps + (threadIdx.x >> 5); row < rows;
         row += gridDim.x * warps) {
        const unsigned char* rowp = w + (long long)row * row_bytes;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int j = lane;
        for (int sb = 0; j + 224 < cols; j += 256, ++sb) {
            const unsigned char* bp = rowp + sb * 176;
            const unsigned char* sc = bp + 4;
            // d and dmin are the packed fp16 pair, so one 4-byte load.
            const unsigned int dd = __ldg((const unsigned int*)bp);
            const float d = spile_h2f_hw(dd & 0xffffu);
            const float dmin = spile_h2f_hw(dd >> 16);
            // The 12 scale/min bytes, as three uniform 4-byte loads.
            const unsigned int w0 = __ldg((const unsigned int*)(sc));
            const unsigned int w1 = __ldg((const unsigned int*)(sc + 4));
            const unsigned int w2 = __ldg((const unsigned int*)(sc + 8));
            const int a0 = (int)(w0 & 0xffu), a1 = (int)((w0 >> 8) & 0xffu);
            const int a2 = (int)((w0 >> 16) & 0xffu), a3 = (int)(w0 >> 24);
            const int b0 = (int)(w1 & 0xffu), b1 = (int)((w1 >> 8) & 0xffu);
            const int b2 = (int)((w1 >> 16) & 0xffu), b3 = (int)(w1 >> 24);
            const int c0 = (int)(w2 & 0xffu), c1 = (int)((w2 >> 8) & 0xffu);
            const int c2 = (int)((w2 >> 16) & 0xffu), c3 = (int)(w2 >> 24);
            const int sc00 = a0 & 63, sc01 = a1 & 63, sc02 = a2 & 63, sc03 = a3 & 63;
            const int mn00 = b0 & 63, mn01 = b1 & 63, mn02 = b2 & 63, mn03 = b3 & 63;
            // j = 4..7: the 6-bit scale spans sc[j-4]'s top two bits and the low
            // nibble of sc[8 + (j-4)]; the minimum mirrors that in sc[j] and the
            // high nibble.
            const int sc10 = (c0 & 15) | ((a0 >> 6) << 4), mn10 = (c0 >> 4) | ((b0 >> 6) << 4);
            const int sc11 = (c1 & 15) | ((a1 >> 6) << 4), mn11 = (c1 >> 4) | ((b1 >> 6) << 4);
            const int sc12 = (c2 & 15) | ((a2 >> 6) << 4), mn12 = (c2 >> 4) | ((b2 >> 6) << 4);
            const int sc13 = (c3 & 15) | ((a3 >> 6) << 4), mn13 = (c3 >> 4) | ((b3 >> 6) << 4);
            const int qhb = (int)__ldg(bp + 16 + lane);
            const int scv[8] = {sc00, sc01, sc02, sc03, sc10, sc11, sc12, sc13};
            const int mnv[8] = {mn00, mn01, mn02, mn03, mn10, mn11, mn12, mn13};
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned int pr =
                    __ldg((const unsigned short*)(bp + 48 + 64 * h) + lane);
                const int qb0 = (int)(pr & 0xffu), qb1 = (int)(pr >> 8);
                const int j0 = 4 * h;
                const int q0 = (qb0 & 15) + 16 * ((qhb >> j0) & 1);
                const int q1 = (qb0 >> 4) + 16 * ((qhb >> (j0 + 1)) & 1);
                const int q2 = (qb1 & 15) + 16 * ((qhb >> (j0 + 2)) & 1);
                const int q3 = (qb1 >> 4) + 16 * ((qhb >> (j0 + 3)) & 1);
                const int e0 = h * 128;
                s0 += (d * (float)scv[4 * h] * (float)q0 - dmin * (float)mnv[4 * h]) *
                      __ldg(x + j + e0);
                s1 += (d * (float)scv[4 * h + 1] * (float)q1 - dmin * (float)mnv[4 * h + 1]) *
                      __ldg(x + j + e0 + 32);
                s2 += (d * (float)scv[4 * h + 2] * (float)q2 - dmin * (float)mnv[4 * h + 2]) *
                      __ldg(x + j + e0 + 64);
                s3 += (d * (float)scv[4 * h + 3] * (float)q3 - dmin * (float)mnv[4 * h + 3]) *
                      __ldg(x + j + e0 + 96);
            }
        }
        float sum = (s0 + s1) + (s2 + s3);
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0) y[row] = sum;
    }
}

extern "C" __global__ void spile_delta_matvec_q5rp(const unsigned char* __restrict__ w,
                                                   const float* __restrict__ x,
                                                   float* __restrict__ y, int cols,
                                                   long long row_bytes, int kind, int rows) {
    matvec_body_q5rp(w, x, y, cols, row_bytes, rows);
}

// Q8_0 row-staged projection. Same element->thread map, same four accumulator
// slots, same `(d*q)*x` product and the same shuffle tree as
// `matvec_body_q8`, so the float sum is bit-identical; only where the bytes
// come from changed. Each block streams ROWS rows of the packed weights into
// shared memory as uint4 (one 16-byte load per thread per step, i.e. four
// 32-element blocks per instruction instead of four byte loads per four
// elements), then the warps decode out of shared. This mirrors the wave-15
// head kernel `spile_matvec_q8_rows` in src/cuda_matvec.cu, which measured
// 1.85x bit-exact at 248320x2048; the difference here is only the row walk,
// which has to stay the delta one (warp per row, j = lane + 32 step) for the
// accumulation order to be untouched.
//
// Alignment: the copy reads uint4 from `w + r0 * row_bytes`, and r0*row_bytes
// is a multiple of 16 exactly when row_bytes % 16 == 0 (the host only selects
// this kernel then: qkv_gate 2176 and ssm_out 4352 both qualify). The shared
// destination is a 16-byte aligned array addressed at rr*row_bytes, the same
// multiple of 16. No narrower pointer cast is used anywhere: the 34-byte
// blocks are only 2-byte aligned inside a row, so every quant byte and every
// f16 scale is still read byte-wise (`__ldg ushort*` faulted on device in
// wave 11) -- here from shared, at the same offsets as the byte kernel.
// `PAD` widens the shared row stride without touching any load offset inside a
// row: both real strides (2176, 4352) are multiples of 512 B, so every row of a
// block starts on the same 128-byte phase and all warps decoding a block hit the
// same banks with the same byte offsets. A 16-byte pad moves each row four banks
// over, which is why the pad variant can win while the bytes it reads -- and so
// the sum -- stay bit-identical. PAD must be a multiple of 16 to keep the uint4
// addressing aligned.
template <int ROWS, int PAD>
__device__ __forceinline__ void matvec_body_q8_rows(const unsigned char* __restrict__ w,
                                                    const float* __restrict__ x,
                                                    float* __restrict__ y, int cols,
                                                    long long row_bytes, int rows) {
    extern __shared__ __align__(16) unsigned char sbuf[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int warps = blockDim.x >> 5;
    const int per_row = (int)(row_bytes >> 4);      // uint4 groups per row
    const int stride = (int)row_bytes + PAD;        // shared row stride
    const uint4* __restrict__ src = (const uint4*)w;
    uint4* __restrict__ dst = (uint4*)sbuf;
    for (int r0 = blockIdx.x * ROWS; r0 < rows; r0 += gridDim.x * ROWS) {
        const int n = min(ROWS, rows - r0);
        __syncthreads();                            // prior iteration's reads done
        for (int rr = 0; rr < n; ++rr) {
            const uint4* s = src + (long long)(r0 + rr) * per_row;
            uint4* d = dst + (long long)rr * (stride >> 4);
            #pragma unroll 4
            for (int i = tid; i < per_row; i += blockDim.x) d[i] = s[i];
        }
        __syncthreads();
        for (int rr = wid; rr < n; rr += warps) {
            const unsigned char* rowp = sbuf + (int)((long long)rr * stride);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            int j = lane;
            for (int blk = 0; j + 96 < cols; j += 128, blk += 4) {
                const unsigned char* p0 = rowp + blk * 34;
                s0 += (spile_half_at(p0, 0) * (float)(int)(signed char)p0[2 + lane]) *
                      x[j];
                s1 += (spile_half_at(p0, 34) * (float)(int)(signed char)p0[36 + lane]) *
                      x[j + 32];
                s2 += (spile_half_at(p0, 68) * (float)(int)(signed char)p0[70 + lane]) *
                      x[j + 64];
                s3 += (spile_half_at(p0, 102) * (float)(int)(signed char)p0[104 + lane]) *
                      x[j + 96];
            }
            for (; j < cols; j += 32) s0 += spile_w<3>(rowp, j) * x[j];
            float sum = (s0 + s1) + (s2 + s3);
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
            if (lane == 0) y[r0 + rr] = sum;
        }
    }
}

#define SPILE_DELTA_Q8_ROWS_SYM(name, r, p)                                      \
    extern "C" __global__ void name(                                             \
        const unsigned char* __restrict__ w, const float* __restrict__ x,        \
        float* __restrict__ y, int cols, long long row_bytes, int kind, int rows) { \
        matvec_body_q8_rows<r, p>(w, x, y, cols, row_bytes, rows);               \
    }
SPILE_DELTA_Q8_ROWS_SYM(spile_delta_matvec_q8s4, 4, 0)
SPILE_DELTA_Q8_ROWS_SYM(spile_delta_matvec_q8s8, 8, 0)
SPILE_DELTA_Q8_ROWS_SYM(spile_delta_matvec_q8s16, 16, 0)
// The bank-padded depths: 8 rows is the staged depth that wins on the real qkv
// shape, 4 the fallback when 8 rows do not fit the shared window. Opt-in until
// a solo A/B says otherwise.
SPILE_DELTA_Q8_ROWS_SYM(spile_delta_matvec_q8s8p16, 8, 16)
SPILE_DELTA_Q8_ROWS_SYM(spile_delta_matvec_q8s4p16, 4, 16)

extern "C" __global__ void spile_delta_matvec_q8(const unsigned char* __restrict__ w,
                                                 const float* __restrict__ x,
                                                 float* __restrict__ y, int cols,
                                                 long long row_bytes, int kind, int rows) {
    matvec_body_q8(w, x, y, cols, row_bytes, rows);
}

// Occupancy probes for the Q8_0 byte kernel. The body is the byte kernel's,
// unchanged; only the second `__launch_bounds__` operand moves, which caps
// registers per thread at 65536/(threads*minBlocks). That is the one knob that
// changes how many blocks stay resident without touching a single float
// operation, so every arm here must be bit-identical to `spile_delta_matvec_q8`
// (checked by `proj_occ_bits_match_byte`).
#define SPILE_DELTA_Q8_LB(name, mb)                                             \
    extern "C" __global__ void __launch_bounds__(256, mb) name(                 \
        const unsigned char* __restrict__ w, const float* __restrict__ x,       \
        float* __restrict__ y, int cols, long long row_bytes, int kind, int rows) { \
        matvec_body_q8(w, x, y, cols, row_bytes, rows);                         \
    }
SPILE_DELTA_Q8_LB(spile_delta_matvec_q8mb2, 2)
SPILE_DELTA_Q8_LB(spile_delta_matvec_q8mb3, 3)
SPILE_DELTA_Q8_LB(spile_delta_matvec_q8mb4, 4)
SPILE_DELTA_Q8_LB(spile_delta_matvec_q8mb6, 6)
SPILE_DELTA_Q8_LB(spile_delta_matvec_q8mb8, 8)

// Two rows per warp. Each row is still walked by all 32 lanes in the byte
// kernel's exact order (j = lane + 32 step, four accumulator slots, same
// (d*q)*x product, same shuffle tree), so every output stays bit-identical; the
// change is that one warp owns a row pair, which halves the grid at a fixed
// block size. That is the mapping probe: row-level parallelism per block vs
// launch/dispatch overhead.
__device__ __forceinline__ void matvec_body_q8_r2(const unsigned char* __restrict__ w,
                                                  const float* __restrict__ x,
                                                  float* __restrict__ y, int cols,
                                                  long long row_bytes, int rows) {
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    for (int pair = blockIdx.x * warps + (threadIdx.x >> 5); pair * 2 < rows;
         pair += gridDim.x * warps) {
        for (int k = 0; k < 2; ++k) {
            const int row = pair * 2 + k;
            if (row >= rows) break;
            const unsigned char* rowp = w + (long long)row * row_bytes;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            int j = lane;
            for (int blk = 0; j + 96 < cols; j += 128, blk += 4) {
                const unsigned char* p0 = rowp + blk * 34;
                s0 += (spile_half_at(p0, 0) * (float)(int)(signed char)p0[2 + lane]) *
                      __ldg(x + j);
                s1 += (spile_half_at(p0, 34) * (float)(int)(signed char)p0[36 + lane]) *
                      __ldg(x + j + 32);
                s2 += (spile_half_at(p0, 68) * (float)(int)(signed char)p0[70 + lane]) *
                      __ldg(x + j + 64);
                s3 += (spile_half_at(p0, 102) * (float)(int)(signed char)p0[104 + lane]) *
                      __ldg(x + j + 96);
            }
            for (; j < cols; j += 32) s0 += spile_w<3>(rowp, j) * x[j];
            float sum = (s0 + s1) + (s2 + s3);
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
            if (lane == 0) y[row] = sum;
        }
    }
}

extern "C" __global__ void spile_delta_matvec_q8r2(const unsigned char* __restrict__ w,
                                                   const float* __restrict__ x,
                                                   float* __restrict__ y, int cols,
                                                   long long row_bytes, int kind, int rows) {
    matvec_body_q8_r2(w, x, y, cols, row_bytes, rows);
}

// fp16-weight projection (`SPILE_DELTA_TRANSCODE=f16`). The Q8_0 blocks are
// decoded once at placement into one fp16 per element, so the per-element
// work collapses from (int8 load + int->float + d*q multiply) to a single fp16
// load and one multiply into the accumulator. The walk is the packed kernel's,
// bit for bit: same warp-per-row grid, same four accumulator slots, same
// j/j+32/j+64/j+96 element map, same `(s0+s1)+(s2+s3)` fold and shuffle tree.
// Only the operand's provenance changes. What is stored is round_f16(d*q) --
// that rounding is the drift this arm exists to measure, not a bug: the exact
// product needs up to 19 significand bits and fp16 keeps 11.
__device__ __forceinline__ void matvec_body_f16(const unsigned char* __restrict__ w,
                                                const float* __restrict__ x,
                                                float* __restrict__ y, int cols,
                                                long long row_bytes, int rows) {
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    for (int row = blockIdx.x * warps + (threadIdx.x >> 5); row < rows;
         row += gridDim.x * warps) {
        const unsigned char* rowp = w + (long long)row * row_bytes;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int j = lane;
        for (; j + 96 < cols; j += 128) {
            s0 += spile_half_at(rowp, j * 2) * __ldg(x + j);
            s1 += spile_half_at(rowp, j * 2 + 64) * __ldg(x + j + 32);
            s2 += spile_half_at(rowp, j * 2 + 128) * __ldg(x + j + 64);
            s3 += spile_half_at(rowp, j * 2 + 192) * __ldg(x + j + 96);
        }
        for (; j < cols; j += 32) s0 += spile_half_at(rowp, j * 2) * x[j];
        float sum = (s0 + s1) + (s2 + s3);
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0) y[row] = sum;
    }
}

extern "C" __global__ void spile_delta_matvec_f16(const unsigned char* __restrict__ w,
                                                  const float* __restrict__ x,
                                                  float* __restrict__ y, int cols,
                                                  long long row_bytes, int kind, int rows) {
    matvec_body_f16(w, x, y, cols, row_bytes, rows);
}

// The runtime-kind kernel stays as the fallback and as the bench's "before".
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

// One instantiation per decode type, named by KIND, so the host picks the
// specialization once at module load instead of branching per element.
#define SPILE_MATVEC_VARIANT(k)                                                 \
    extern "C" __global__ void spile_delta_matvec_k##k(                         \
        const unsigned char* __restrict__ w, const float* __restrict__ x,       \
        float* __restrict__ y, int cols, long long row_bytes, int kind, int rows) { \
        matvec_body<k>(w, x, y, cols, row_bytes, rows);                         \
    }
SPILE_MATVEC_VARIANT(0)
SPILE_MATVEC_VARIANT(1)
SPILE_MATVEC_VARIANT(2)
SPILE_MATVEC_VARIANT(3)
SPILE_MATVEC_VARIANT(4)
SPILE_MATVEC_VARIANT(5)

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
template <int KIND>
__device__ __forceinline__ void beta_body(const unsigned char* __restrict__ w,
                                          const float* __restrict__ x,
                                          const float* __restrict__ params,
                                          float* __restrict__ factors, int cols,
                                          long long row_bytes, int v) {
    __shared__ float tmp[8];
    const int h = blockIdx.x;
    const int i = threadIdx.x;
    const unsigned char* rb = w + (long long)h * row_bytes;
    const unsigned char* ra = w + (long long)(v + h) * row_bytes;
    float b = 0.0f, g = 0.0f;
    for (int j = i; j < cols; j += blockDim.x) {
        b += spile_w<KIND>(rb, j) * x[j];
        g += spile_w<KIND>(ra, j) * x[j];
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

// The beta/alpha head kernel over fp16-transcoded weights: same per-head dot,
// same `spile_sum` reduction and the same sigmoid/softplus as `beta_body`.
__device__ __forceinline__ void beta_body_f16(const unsigned char* __restrict__ w,
                                              const float* __restrict__ x,
                                              const float* __restrict__ params,
                                              float* __restrict__ factors, int cols,
                                              long long row_bytes, int v) {
    __shared__ float tmp[8];
    const int h = blockIdx.x;
    const int i = threadIdx.x;
    const unsigned char* rb = w + (long long)h * row_bytes;
    const unsigned char* ra = w + (long long)(v + h) * row_bytes;
    float b = 0.0f, g = 0.0f;
    for (int j = i; j < cols; j += blockDim.x) {
        b += spile_half_at(rb, j * 2) * x[j];
        g += spile_half_at(ra, j * 2) * x[j];
    }
    b = spile_sum(tmp, i, b, blockDim.x);
    g = spile_sum(tmp, i, g, blockDim.x);
    if (i == 0) {
        const float z = g + params[v + h];
        const float sp = (z > 20.0f) ? z : log1pf(expf(z));
        factors[h] = 1.0f / (1.0f + expf(-b));
        factors[v + h] = expf(params[h] * sp);
    }
}

extern "C" __global__ void spile_delta_beta_f16(const unsigned char* __restrict__ w,
                                                const float* __restrict__ x,
                                                const float* __restrict__ params,
                                                float* __restrict__ factors, int cols,
                                                long long row_bytes, int kind, int v) {
    beta_body_f16(w, x, params, factors, cols, row_bytes, v);
}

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
        const float z = g + params[v + h];
        const float sp = (z > 20.0f) ? z : log1pf(expf(z));
        factors[h] = 1.0f / (1.0f + expf(-b));
        factors[v + h] = expf(params[h] * sp);
    }
}

#define SPILE_BETA_VARIANT(k)                                                   \
    extern "C" __global__ void spile_delta_beta_k##k(                           \
        const unsigned char* __restrict__ w, const float* __restrict__ x,       \
        const float* __restrict__ params, float* __restrict__ factors, int cols, \
        long long row_bytes, int kind, int v) {                                 \
        beta_body<k>(w, x, params, factors, cols, row_bytes, v);                \
    }
SPILE_BETA_VARIANT(0)
SPILE_BETA_VARIANT(1)
SPILE_BETA_VARIANT(2)
SPILE_BETA_VARIANT(3)
SPILE_BETA_VARIANT(4)
SPILE_BETA_VARIANT(5)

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

// The delta rule and the gated norm in one launch, one block per value head.
//
// Legality: the old grid was one block per (value head, state row) because a
// state row is D wide and the block reduction walks it; the gate then needed
// every one of those D rows, i.e. D distinct blocks, so fusing it there needed
// a grid-wide sync. Here the block *is* the head: warp w owns state rows
// r = w, w + nwarp, ..., which is the same D-wide walk (each row still needs a
// reduction, now a warp shuffle instead of a block tree), and all D readouts
// land in `row[]`, so the head-wide RMS is one block reduction and the gate is
// applied in the same launch. What the block needs is per-head data only --
// key/q of key-head h%K, v of head h, decay/beta of head h -- so there is no
// cross-block dependency and no ordering assumption beyond the conv kernel's.
// Side effects: `out` is written once instead of value-then-value, and the
// launch count drops by one.
extern "C" __global__ void spile_delta_update_gate(const float* __restrict__ qkv,
                                                   float* __restrict__ state,
                                                   const float* __restrict__ factors,
                                                   const float* __restrict__ proj,
                                                   const float* __restrict__ params,
                                                   float* __restrict__ out,
                                                   int D, int K, int V, int C, int T,
                                                   float eps) {
    __shared__ float row[256];
    __shared__ float tmp[256];
    const int h = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarp = blockDim.x >> 5;
    const float decay = factors[V + h];
    const float beta = factors[h];
    const float* key = qkv + K * D + (h % K) * D;
    const float* qv = qkv + (h % K) * D;
    const float* vv = qkv + 2 * K * D + h * D;
    float* st = state + (long long)h * D * D;
    for (int r = warp; r < D; r += nwarp) {
        float* rowp = st + (long long)r * D;
        const float v = vv[r];
        // Pass 1: decayed row against the key head, to get the prediction the
        // state already makes.
        float p = 0.0f;
        for (int i = lane; i < D; i += 32) p += (rowp[i] * decay) * key[i];
        for (int off = 16; off > 0; off >>= 1) p += __shfl_down_sync(0xffffffffu, p, off);
        p = __shfl_sync(0xffffffffu, p, 0);
        // Pass 2: write the corrected row and read it against the q head. The
        // decayed value is recomputed from the untouched row rather than kept
        // in a variable-length local array; the row is in cache by now.
        const float e = (v - p) * beta;
        float acc = 0.0f;
        for (int i = lane; i < D; i += 32) {
            const float old = rowp[i] * decay;
            const float next = old + e * key[i];
            rowp[i] = next;
            acc += next * qv[i];
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        // Every lane needs to run the shuffle (a masked-off __shfl_sync is
        // undefined), so broadcast to the warp before the lane-0 store.
        const float total = __shfl_sync(0xffffffffu, acc, 0);
        if (lane == 0) row[r] = total;
    }
    __syncthreads();
    const int i = threadIdx.x;
    const float a = (i < D) ? row[i] : 0.0f;
    const float inv = rsqrtf(spile_sum(tmp, i, a * a, (int)blockDim.x) / (float)D + eps);
    if (i < D) {
        const int j = h * D + i;
        out[j] = a * inv * params[C * T + i] / (1.0f + expf(-proj[C + j]));
    }
}

// ---- the same rule split over state-row tiles (occupancy) ----------------
//
// `spile_delta_update_gate` above runs one block per value head, so the grid is
// `V` blocks wide and every block walks all `D` state rows with `nwarp` warps:
// at the real shape that is 32 blocks over a 2 MiB state, i.e. ~one block per
// SM with a serial row loop inside it, and it measured 72 us where the state's
// traffic is ~22 us.
//
// The split is legal because a state row's arithmetic depends only on that row:
// `p` and the readout both reduce over the (key) columns of row `r`, never over
// rows. So `grid.y = V` (head) x `grid.x = G` (row tile) hands each block
// `ceil(D/G)` rows and leaves every per-row expression untouched -- same
// `(row[i]*decay)*key[i]` accumulation with `i = lane, lane+32, ...`, same
// five-step shuffle tree, same `(v - p) * beta` and `next = old + e*key[i]`
// with `acc += next * qv[i]`. The row's readout lands in `out[h*D + r]` instead
// of a shared `row[]`.
//
// What could NOT move is the gated RMS: it reduces over ALL D rows of the head,
// i.e. across the tiles, so it is the second kernel below. Its body is copied
// from the fused tail verbatim (including `spile_sum` over `blockDim.x` with
// the `i >= D` lanes contributing 0), which is what keeps the whole step
// bit-identical to the fused launch -- the tolerance tests are not asked to
// absorb a different summation order.
//
// The key and q rows are the same D floats for every row of the head, so they
// are staged in shared once per block: same values, one load per element
// instead of one per row.
extern "C" __global__ void spile_delta_update_split(const float* __restrict__ qkv,
                                                    float* __restrict__ state,
                                                    const float* __restrict__ factors,
                                                    float* __restrict__ out,
                                                    int D, int K, int V, int G) {
    __shared__ float skey[256];
    __shared__ float sqv[256];
    const int h = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarp = blockDim.x >> 5;
    const float decay = factors[V + h];
    const float beta = factors[h];
    const float* key = qkv + K * D + (h % K) * D;
    const float* qv = qkv + (h % K) * D;
    const float* vv = qkv + 2 * K * D + h * D;
    float* st = state + (long long)h * D * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        skey[i] = key[i];
        sqv[i] = qv[i];
    }
    __syncthreads();
    const int tile = (D + G - 1) / G;
    const int r0 = blockIdx.x * tile;
    const int r1 = min(D, r0 + tile);
    for (int r = r0 + warp; r < r1; r += nwarp) {
        float* rowp = st + (long long)r * D;
        const float v = vv[r];
        float p = 0.0f;
        for (int i = lane; i < D; i += 32) p += (rowp[i] * decay) * skey[i];
        for (int off = 16; off > 0; off >>= 1) p += __shfl_down_sync(0xffffffffu, p, off);
        p = __shfl_sync(0xffffffffu, p, 0);
        const float e = (v - p) * beta;
        float acc = 0.0f;
        for (int i = lane; i < D; i += 32) {
            const float old = rowp[i] * decay;
            const float next = old + e * skey[i];
            rowp[i] = next;
            acc += next * sqv[i];
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        const float total = __shfl_sync(0xffffffffu, acc, 0);
        if (lane == 0) out[h * D + r] = total;
    }
}

// The tail of `spile_delta_update_gate`, unchanged and over the same
// `blockDim.x` lanes (the launches use FUSED_BLOCK threads, so the ones past
// `D` still add a 0 to the reduction exactly as they did when the rows were in
// shared memory). One block per value head; the reads are 8 KiB, so this is a
// launch-sized kernel, not a bandwidth one.
extern "C" __global__ void spile_delta_gate2(float* __restrict__ out,
                                             const float* __restrict__ proj,
                                             const float* __restrict__ params,
                                             int D, int C, int T, float eps) {
    __shared__ float tmp[256];
    const int i = threadIdx.x;
    const int h = blockIdx.x;
    const int j = h * D + i;
    const float a = (i < D) ? out[j] : 0.0f;
    const float inv = rsqrtf(spile_sum(tmp, i, a * a, (int)blockDim.x) / (float)D + eps);
    if (i < D) out[j] = a * inv * params[C * T + i] / (1.0f + expf(-proj[C + j]));
}
// ---- chunked prefill: the same kernels over a token block ------------------
//
// A prefill chunk used to run the single-token chain once per token, which on
// the 3050 measured 357 us of wall for 165 us of device work: the graph
// replay, the copies and the readback are all per token, and none of the
// projections depends on the recurrent state. The kernels below are the
// single-token kernels over a token block: `grid.y` is the token for the two
// projections and the beta/alpha kernel (nothing crosses tokens there), and a
// loop over the sub-batch's tokens for the conv and the delta rule (whose
// state does carry across tokens, in exactly the order the per-token launches
// ran them).
//
// Each body is the single-token body: same index math, same four accumulator
// slots and j/j+32/j+64/j+96 element map, same shuffle tree, same
// `(d*sc)*(q-32)` products. A sub-batch therefore produces bit-identical rows
// to the same tokens run one at a time, which is what lets prefill keep its
// token ids -- the arithmetic is not re-associated, only re-launched.

// `grid.y` = token: every projection body walks `blockIdx.x` only, so shifting
// the activation and the output row by the token index leaves the row walk,
// its stride over the grid and its sum order untouched.
#define SPILE_DELTA_NT_MV(name, body)                                          \
    extern "C" __global__ void name(const unsigned char* __restrict__ w,       \
                                    const float* __restrict__ x,               \
                                    float* __restrict__ y, int cols,           \
                                    long long row_bytes, int kind, int rows) {  \
        body(w, x + (long long)blockIdx.y * cols,                              \
             y + (long long)blockIdx.y * rows, cols, row_bytes, rows);          \
    }

// The packed kinds, at the same per-chunk specialization the per-token path
// picks (`q8`/`q6` are bit-identical to `matvec_body<3>/<4>`).
SPILE_DELTA_NT_MV(spile_delta_matvec_nt0, matvec_body<0>)
SPILE_DELTA_NT_MV(spile_delta_matvec_nt1, matvec_body<1>)
SPILE_DELTA_NT_MV(spile_delta_matvec_nt2, matvec_body<2>)
SPILE_DELTA_NT_MV(spile_delta_matvec_nt3, matvec_body_q8)
SPILE_DELTA_NT_MV(spile_delta_matvec_nt4, matvec_body_q6)
SPILE_DELTA_NT_MV(spile_delta_matvec_nt5, matvec_body<5>)
// The repacked layouts and the fp16 transcode, over the same record strides
// the per-token path passes.
SPILE_DELTA_NT_MV(spile_delta_matvec_q8rp_nt, matvec_body_q8rp)
SPILE_DELTA_NT_MV(spile_delta_matvec_q6rp_nt, matvec_body_q6rp)
SPILE_DELTA_NT_MV(spile_delta_matvec_q6rp2_nt, matvec_body_q6rp2)
SPILE_DELTA_NT_MV(spile_delta_matvec_q5rp_nt, matvec_body_q5rp)
SPILE_DELTA_NT_MV(spile_delta_matvec_f16_nt, matvec_body_f16)

// `grid.y` = token for the beta/alpha pair as well; `factors` holds `2 * v`
// floats per token, so the shift is the token's own pair.
#define SPILE_DELTA_BETA_NT(name, body)                                        \
    extern "C" __global__ void name(const unsigned char* __restrict__ w,       \
                                    const float* __restrict__ x,               \
                                    const float* __restrict__ params,          \
                                    float* __restrict__ factors, int cols,      \
                                    long long row_bytes, int kind, int v) {     \
        body(w, x + (long long)blockIdx.y * cols, params,                      \
             factors + (long long)blockIdx.y * 2 * v, cols, row_bytes, v);      \
    }
SPILE_DELTA_BETA_NT(spile_delta_beta_nt0, beta_body<0>)
SPILE_DELTA_BETA_NT(spile_delta_beta_nt1, beta_body<1>)
SPILE_DELTA_BETA_NT(spile_delta_beta_nt2, beta_body<2>)
SPILE_DELTA_BETA_NT(spile_delta_beta_nt3, beta_body<3>)
SPILE_DELTA_BETA_NT(spile_delta_beta_nt4, beta_body<4>)
SPILE_DELTA_BETA_NT(spile_delta_beta_nt5, beta_body<5>)
SPILE_DELTA_BETA_NT(spile_delta_beta_f16_nt, beta_body_f16)

// The short conv over `n` tokens in order. The history is the same per-channel
// window the per-token kernel left behind between launches, now carried in the
// registers and the same global slots across the loop body, so the sequence of
// window states is identical.
extern "C" __global__ void spile_delta_conv_nt(const float* __restrict__ proj,
                                               const float* __restrict__ params,
                                               float* __restrict__ history,
                                               float* __restrict__ qkv,
                                               int D, int K, int T, int C, float eps,
                                               int n, int pstride, int qstride) {
    __shared__ float tmp[256];
    const int i = threadIdx.x;
    const int g = blockIdx.x;
    const int c = g * D + i;
    const int b = c * (T - 1);
    for (int tok = 0; tok < n; ++tok) {
        const float* prow = proj + (long long)tok * pstride;
        float a = 0.0f;
        for (int t = 0; t < T - 1; ++t) {
            a += params[c * T + t] * history[b + t];
            if (t > 0) history[b + t - 1] = history[b + t];
        }
        a += prow[c] * params[c * T + T - 1];
        history[b + T - 2] = prow[c];
        float val = a / (1.0f + expf(-a));
        const float norm = spile_sum(tmp, i, val * val, D);
        if (g < 2 * K) val *= rsqrtf(norm + eps);
        if (g < K) val *= rsqrtf((float)D);
        qkv[(long long)tok * qstride + c] = val;
    }
}

// The delta rule + the gated norm over `n` tokens in order: the state is the
// one the per-token launches left resident, and each token's row walk, `p`/`e`
// and readout are the fused kernel's, so the state after the loop is the state
// after the same tokens one at a time.
extern "C" __global__ void spile_delta_update_gate_nt(const float* __restrict__ qkv,
                                                      float* __restrict__ state,
                                                      const float* __restrict__ factors,
                                                      const float* __restrict__ proj,
                                                      const float* __restrict__ params,
                                                      float* __restrict__ out,
                                                      int D, int K, int V, int C, int T,
                                                      float eps, int n, int qstride,
                                                      int pstride, int ostride,
                                                      int fstride) {
    __shared__ float row[256];
    __shared__ float tmp[256];
    const int h = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarp = blockDim.x >> 5;
    float* st = state + (long long)h * D * D;
    const int i = threadIdx.x;
    for (int tok = 0; tok < n; ++tok) {
        // The gate below reads all of `row`; nothing in it may be overwritten
        // by the next token's warps before every thread has read it.
        __syncthreads();
        const float* qt = qkv + (long long)tok * qstride;
        const float* pt = proj + (long long)tok * pstride;
        const float* ft = factors + (long long)tok * fstride;
        const float decay = ft[V + h];
        const float beta = ft[h];
        const float* key = qt + K * D + (h % K) * D;
        const float* qv = qt + (h % K) * D;
        const float* vv = qt + 2 * K * D + h * D;
        for (int r = warp; r < D; r += nwarp) {
            float* rowp = st + (long long)r * D;
            const float v = vv[r];
            float p = 0.0f;
            for (int c = lane; c < D; c += 32) p += (rowp[c] * decay) * key[c];
            for (int off = 16; off > 0; off >>= 1) p += __shfl_down_sync(0xffffffffu, p, off);
            p = __shfl_sync(0xffffffffu, p, 0);
            const float e = (v - p) * beta;
            float acc = 0.0f;
            for (int c = lane; c < D; c += 32) {
                const float old = rowp[c] * decay;
                const float next = old + e * key[c];
                rowp[c] = next;
                acc += next * qv[c];
            }
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
            const float total = __shfl_sync(0xffffffffu, acc, 0);
            if (lane == 0) row[r] = total;
        }
        __syncthreads();
        const float a = (i < D) ? row[i] : 0.0f;
        const float inv = rsqrtf(spile_sum(tmp, i, a * a, (int)blockDim.x) / (float)D + eps);
        if (i < D) {
            const int j = h * D + i;
            out[(long long)tok * ostride + j] =
                a * inv * params[C * T + i] / (1.0f + expf(-pt[C + j]));
        }
    }
}

// ---- four tokens per weight row: the projection's real wall -----------------
//
// On the 3050 the chunked chain spends 254 of its 353 us/layer-token in the
// input projection (and 61 in the output one): the record is 26 MB, the 3050's
// L2 cannot hold it, so re-reading it per token is bandwidth and nothing else.
// The dots of four tokens share one decode of the row -- the record is read
// once, its four products per lane stay in registers, and each token's dot is
// accumulated from them.
//
// Every per-(row, token) expression, its four accumulator slots and its
// shuffle tree are the ones above, so a grouped launch is bit-identical to four
// one-token launches (the `q6rp2` record only).
template <int NT>
__device__ __forceinline__ void matvec_body_q6rp2_t(const unsigned char* __restrict__ w,
                                                    const float* __restrict__ x,
                                                    float* __restrict__ y, int cols,
                                                    long long row_bytes, int rows) {
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    const int hi_i = lane >> 4;
    const float* xt = x + (long long)blockIdx.y * NT * cols;
    float* yt = y + (long long)blockIdx.y * NT * rows;
    for (int row = blockIdx.x * warps + (threadIdx.x >> 5); row < rows;
         row += gridDim.x * warps) {
        const unsigned char* rowp = w + (long long)row * row_bytes;
        float s0[NT], s1[NT], s2[NT], s3[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            s0[t] = 0.0f;
            s1[t] = 0.0f;
            s2[t] = 0.0f;
            s3[t] = 0.0f;
        }
        int j = lane;
        for (int sb = 0; j + 224 < cols; j += 256, ++sb) {
            const unsigned char* bp = rowp + sb * 256;
            const unsigned int qw = __ldg((const unsigned int*)(bp + 4 * lane));
            const unsigned int hw = __ldg((const unsigned short*)(bp + 128) + lane);
            const float4 p0 = __ldg((const float4*)(bp + 192) + hi_i);
            const float4 p1 = __ldg((const float4*)(bp + 192) + 2 + hi_i);
            const int a0 = (int)(qw & 0xffu), a1 = (int)((qw >> 8) & 0xffu);
            const int a2 = (int)((qw >> 16) & 0xffu), a3 = (int)(qw >> 24);
            const int hi0 = (int)(hw & 0xffu), hi1 = (int)(hw >> 8);
            const float c0 = p0.x * (float)(((a0 & 15) | ((hi0 & 3) << 4)) - 32);
            const float c1 = p0.y * (float)(((a1 & 15) | (((hi0 >> 2) & 3) << 4)) - 32);
            const float c2 = p0.z * (float)(((a0 >> 4) | (((hi0 >> 4) & 3) << 4)) - 32);
            const float c3 = p0.w * (float)(((a1 >> 4) | (((hi0 >> 6) & 3) << 4)) - 32);
            const float c4 = p1.x * (float)(((a2 & 15) | ((hi1 & 3) << 4)) - 32);
            const float c5 = p1.y * (float)(((a3 & 15) | (((hi1 >> 2) & 3) << 4)) - 32);
            const float c6 = p1.z * (float)(((a2 >> 4) | (((hi1 >> 4) & 3) << 4)) - 32);
            const float c7 = p1.w * (float)(((a3 >> 4) | (((hi1 >> 6) & 3) << 4)) - 32);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float* xj = xt + (long long)t * cols + j;
                s0[t] += c0 * __ldg(xj);
                s1[t] += c1 * __ldg(xj + 32);
                s2[t] += c2 * __ldg(xj + 64);
                s3[t] += c3 * __ldg(xj + 96);
                s0[t] += c4 * __ldg(xj + 128);
                s1[t] += c5 * __ldg(xj + 160);
                s2[t] += c6 * __ldg(xj + 192);
                s3[t] += c7 * __ldg(xj + 224);
            }
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            float sum = (s0[t] + s1[t]) + (s2[t] + s3[t]);
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
            if (lane == 0) yt[(long long)t * rows + row] = sum;
        }
    }
}

// `grid.y` = group of NT tokens (the caller passes `n / NT` such groups).
#define SPILE_DELTA_T4_SYM(name, body, nt)                                     \
    extern "C" __global__ void name(const unsigned char* __restrict__ w,       \
                                    const float* __restrict__ x,               \
                                    float* __restrict__ y, int cols,           \
                                    long long row_bytes, int kind, int rows) {  \
        body<nt>(w, x, y, cols, row_bytes, rows);                              \
    }
SPILE_DELTA_T4_SYM(spile_delta_matvec_q6rp2_t4, matvec_body_q6rp2_t, 4)

// The same four-tokens-per-row walk over the plain Q6_K repack (`q6rp`), whose
// decode reads the row-tail `d` table and two 64-bit scale loads per
// superblock. The eight products and their element map are copied from
// `matvec_body_q6rp` verbatim, so a grouped launch is bit-identical to four
// one-token launches of it.
template <int NT>
__device__ __forceinline__ void matvec_body_q6rp_t(const unsigned char* __restrict__ w,
                                                   const float* __restrict__ x,
                                                   float* __restrict__ y, int cols,
                                                   long long row_bytes, int rows) {
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    const int nsb = cols >> 8;
    const int hi_i = lane >> 4;
    const float* xt = x + (long long)blockIdx.y * NT * cols;
    float* yt = y + (long long)blockIdx.y * NT * rows;
    for (int row = blockIdx.x * warps + (threadIdx.x >> 5); row < rows;
         row += gridDim.x * warps) {
        const unsigned char* rowp = w + (long long)row * row_bytes;
        const unsigned char* dtab = rowp + 208 * nsb;
        float s0[NT], s1[NT], s2[NT], s3[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            s0[t] = 0.0f;
            s1[t] = 0.0f;
            s2[t] = 0.0f;
            s3[t] = 0.0f;
        }
        int j = lane;
        for (int sb = 0; j + 224 < cols; j += 256, ++sb) {
            const unsigned char* bp = rowp + sb * 208;
            const float d =
                spile_h2f_hw((unsigned int)__ldg((const unsigned short*)dtab + sb));
            const unsigned int qw = __ldg((const unsigned int*)(bp + 4 * lane));
            const unsigned int hw = __ldg((const unsigned short*)(bp + 128) + lane);
            const uint2 sw = __ldg((const uint2*)(bp + 192) + hi_i);
            const int a0 = (int)(qw & 0xffu), a1 = (int)((qw >> 8) & 0xffu);
            const int a2 = (int)((qw >> 16) & 0xffu), a3 = (int)(qw >> 24);
            const int hi0 = (int)(hw & 0xffu), hi1 = (int)(hw >> 8);
            const float ca = d * (float)(int)(signed char)(sw.x & 0xffu);
            const float cb = d * (float)(int)(signed char)((sw.x >> 8) & 0xffu);
            const float cc = d * (float)(int)(signed char)((sw.x >> 16) & 0xffu);
            const float cd = d * (float)(int)(signed char)((sw.x >> 24) & 0xffu);
            const float ce = d * (float)(int)(signed char)(sw.y & 0xffu);
            const float cf = d * (float)(int)(signed char)((sw.y >> 8) & 0xffu);
            const float cg = d * (float)(int)(signed char)((sw.y >> 16) & 0xffu);
            const float ch = d * (float)(int)(signed char)((sw.y >> 24) & 0xffu);
            const float c0 = ca * (float)(((a0 & 15) | ((hi0 & 3) << 4)) - 32);
            const float c1 = cb * (float)(((a1 & 15) | (((hi0 >> 2) & 3) << 4)) - 32);
            const float c2 = cc * (float)(((a0 >> 4) | (((hi0 >> 4) & 3) << 4)) - 32);
            const float c3 = cd * (float)(((a1 >> 4) | (((hi0 >> 6) & 3) << 4)) - 32);
            const float c4 = ce * (float)(((a2 & 15) | ((hi1 & 3) << 4)) - 32);
            const float c5 = cf * (float)(((a3 & 15) | (((hi1 >> 2) & 3) << 4)) - 32);
            const float c6 = cg * (float)(((a2 >> 4) | (((hi1 >> 4) & 3) << 4)) - 32);
            const float c7 = ch * (float)(((a3 >> 4) | (((hi1 >> 6) & 3) << 4)) - 32);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float* xj = xt + (long long)t * cols + j;
                s0[t] += c0 * __ldg(xj);
                s1[t] += c1 * __ldg(xj + 32);
                s2[t] += c2 * __ldg(xj + 64);
                s3[t] += c3 * __ldg(xj + 96);
                s0[t] += c4 * __ldg(xj + 128);
                s1[t] += c5 * __ldg(xj + 160);
                s2[t] += c6 * __ldg(xj + 192);
                s3[t] += c7 * __ldg(xj + 224);
            }
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            float sum = (s0[t] + s1[t]) + (s2[t] + s3[t]);
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
            if (lane == 0) yt[(long long)t * rows + row] = sum;
        }
    }
}
SPILE_DELTA_T4_SYM(spile_delta_matvec_q6rp_t4, matvec_body_q6rp_t, 4)

// And over the Q8_0 repack: four products per chunk, one 4-byte quant load and
// one 8-byte scale load per lane, as `matvec_body_q8rp` has them.
template <int NT>
__device__ __forceinline__ void matvec_body_q8rp_t(const unsigned char* __restrict__ w,
                                                   const float* __restrict__ x,
                                                   float* __restrict__ y, int cols,
                                                   long long row_bytes, int rows) {
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    const float* xt = x + (long long)blockIdx.y * NT * cols;
    float* yt = y + (long long)blockIdx.y * NT * rows;
    for (int row = blockIdx.x * warps + (threadIdx.x >> 5); row < rows;
         row += gridDim.x * warps) {
        const unsigned char* rowp = w + (long long)row * row_bytes;
        float s0[NT], s1[NT], s2[NT], s3[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            s0[t] = 0.0f;
            s1[t] = 0.0f;
            s2[t] = 0.0f;
            s3[t] = 0.0f;
        }
        int j = lane;
        for (int q = 0; j + 96 < cols; j += 128, q += 136) {
            const unsigned char* p0 = rowp + q;
            const unsigned int qb = __ldg((const unsigned int*)(p0 + 8) + lane);
            const uint2 scb = __ldg((const uint2*)p0);
            const float c0 = spile_h2f_hw(scb.x & 0xffffu) *
                             (float)(int)(signed char)(qb & 0xffu);
            const float c1 = spile_h2f_hw(scb.x >> 16) *
                             (float)(int)(signed char)((qb >> 8) & 0xffu);
            const float c2 = spile_h2f_hw(scb.y & 0xffffu) *
                             (float)(int)(signed char)((qb >> 16) & 0xffu);
            const float c3 = spile_h2f_hw(scb.y >> 16) *
                             (float)(int)(signed char)((qb >> 24) & 0xffu);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float* xj = xt + (long long)t * cols + j;
                s0[t] += c0 * __ldg(xj);
                s1[t] += c1 * __ldg(xj + 32);
                s2[t] += c2 * __ldg(xj + 64);
                s3[t] += c3 * __ldg(xj + 96);
            }
        }
        for (; j < cols; j += 32) {
            const int b = j >> 5, qi = b >> 2, k = b & 3;
            const unsigned char* p0 = rowp + qi * 136;
            const float c0 =
                spile_half_at(p0, 2 * k) * (float)(int)(signed char)p0[8 + 4 * (j & 31) + k];
            // The packed kernel's tail adds the product without the activation;
            // copied as-is so the two stay identical on that (unreached) path.
            #pragma unroll
            for (int t = 0; t < NT; ++t) s0[t] += c0;
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            float sum = (s0[t] + s1[t]) + (s2[t] + s3[t]);
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
            if (lane == 0) yt[(long long)t * rows + row] = sum;
        }
    }
}
SPILE_DELTA_T4_SYM(spile_delta_matvec_q8rp_t4, matvec_body_q8rp_t, 4)

// ---- the input projection: ROWS weight rows against NT tokens ---------------
//
// The projection is 26.7 MB of Q8_0 records re-read for every token, which at
// 105 GB/s is 254 us of DRAM per layer-token -- and that is what the chunked
// chain measured before this. Grouping tokens per record divides that traffic
// (four tokens per record, `_t4`, gave 254 -> 240 us) but the grouped kernels
// then ran at 28 GB/s effective, so something else was in the way, and a
// sixteen-token version that keeps the record to ONE read per sub-batch
// (`_g16`, 1.7 MB/layer-token) measured *slower* than `_t4`: 182.7 vs 107.7
// us/layer-token at the real shape on an RTX 5060. What is in the way is the
// activation side, not the weights: every product needs its own x load, so a
// warp running one row issues one 32-lane load per FMA and saturates the LSU
// long before it saturates DRAM. Adding tokens adds loads; it does not remove
// any.
//
// This body fixes that side: a warp owns ROWS weight rows at once and folds
// each of its activation values against all ROWS of them, so one x load feeds
// ROWS FMAs. Two rows and eight tokens per launch keeps the same 4 * ROWS * NT
// = 64 accumulator registers the sixteen-token version used, halves the loads
// per product against `_t4`, and still reads a record twice per sub-batch, not
// sixteen times.
//
// Bit-exactness: per (row, token) the element map, the four accumulator slots
// `s0..s3` and the shuffle tree are `matvec_body_q8rp`'s, and this body walks
// the same 128-value chunks in the same increasing order (two-chunk stride,
// `cols % 256 == 0` required, which the caller checks). Interleaving rows only
// reorders work that touches disjoint accumulators -- no slot sees its elements
// in a different order -- and the products are the same `h2f(sc) * (float)q`
// and `c * x` expressions.
template <int NT, int ROWS>
__device__ __forceinline__ void matvec_body_q8rp_gr(const unsigned char* __restrict__ w,
                                                    const float* __restrict__ x,
                                                    float* __restrict__ y, int cols,
                                                    long long row_bytes, int rows) {
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    const int span = warps * ROWS;
    const float* xt = x + (long long)blockIdx.y * NT * cols;
    float* yt = y + (long long)blockIdx.y * NT * rows;
    for (int r0 = (blockIdx.x * warps + (threadIdx.x >> 5)) * ROWS; r0 + ROWS <= rows;
         r0 += gridDim.x * span) {
        const unsigned char* rowp[ROWS];
        float s0[ROWS][NT], s1[ROWS][NT], s2[ROWS][NT], s3[ROWS][NT];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            rowp[r] = w + (long long)(r0 + r) * row_bytes;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                s0[r][t] = 0.0f;
                s1[r][t] = 0.0f;
                s2[r][t] = 0.0f;
                s3[r][t] = 0.0f;
            }
        }
        int j = lane;
        for (int q = 0; j + 224 < cols; j += 256, q += 272) {
            // Every row's two chunks decoded first: 4 * ROWS independent loads
            // are in flight before the first of them is multiplied.
            float c[ROWS][8];
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const unsigned char* pa = rowp[r] + q;
                const unsigned char* pb = pa + 136;
                const unsigned int qa = __ldg((const unsigned int*)(pa + 8) + lane);
                const unsigned int qb = __ldg((const unsigned int*)(pb + 8) + lane);
                const uint2 sa = __ldg((const uint2*)pa);
                const uint2 sb = __ldg((const uint2*)pb);
                c[r][0] = spile_h2f_hw(sa.x & 0xffffu) *
                          (float)(int)(signed char)(qa & 0xffu);
                c[r][1] = spile_h2f_hw(sa.x >> 16) *
                          (float)(int)(signed char)((qa >> 8) & 0xffu);
                c[r][2] = spile_h2f_hw(sa.y & 0xffffu) *
                          (float)(int)(signed char)((qa >> 16) & 0xffu);
                c[r][3] = spile_h2f_hw(sa.y >> 16) *
                          (float)(int)(signed char)((qa >> 24) & 0xffu);
                c[r][4] = spile_h2f_hw(sb.x & 0xffffu) *
                          (float)(int)(signed char)(qb & 0xffu);
                c[r][5] = spile_h2f_hw(sb.x >> 16) *
                          (float)(int)(signed char)((qb >> 8) & 0xffu);
                c[r][6] = spile_h2f_hw(sb.y & 0xffffu) *
                          (float)(int)(signed char)((qb >> 16) & 0xffu);
                c[r][7] = spile_h2f_hw(sb.y >> 16) *
                          (float)(int)(signed char)((qb >> 24) & 0xffu);
            }
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float* xj = xt + (long long)t * cols + j;
                const float x0 = __ldg(xj);
                const float x1 = __ldg(xj + 32);
                const float x2 = __ldg(xj + 64);
                const float x3 = __ldg(xj + 96);
                const float x4 = __ldg(xj + 128);
                const float x5 = __ldg(xj + 160);
                const float x6 = __ldg(xj + 192);
                const float x7 = __ldg(xj + 224);
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    s0[r][t] += c[r][0] * x0;
                    s1[r][t] += c[r][1] * x1;
                    s2[r][t] += c[r][2] * x2;
                    s3[r][t] += c[r][3] * x3;
                    s0[r][t] += c[r][4] * x4;
                    s1[r][t] += c[r][5] * x5;
                    s2[r][t] += c[r][6] * x6;
                    s3[r][t] += c[r][7] * x7;
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                float sum = (s0[r][t] + s1[r][t]) + (s2[r][t] + s3[r][t]);
                for (int off = 16; off > 0; off >>= 1)
                    sum += __shfl_down_sync(0xffffffffu, sum, off);
                if (lane == 0) yt[(long long)t * rows + (r0 + r)] = sum;
            }
        }
    }
}

// `grid.y` = group of `nt` tokens; a warp owns `rows` weight rows of that
// group. Only whole groups run -- the caller picks `nt` so it divides the
// sub-batch and `rows` so it divides the projection's row count.
#define SPILE_DELTA_GEMM_SYM(name, body, nt, rws)                              \
    extern "C" __global__ void name(const unsigned char* __restrict__ w,       \
                                    const float* __restrict__ x,               \
                                    float* __restrict__ y, int cols,           \
                                    long long row_bytes, int kind, int rows) {  \
        body<nt, rws>(w, x, y, cols, row_bytes, rows);                         \
    }
SPILE_DELTA_GEMM_SYM(spile_delta_matvec_q8rp_g8r2, matvec_body_q8rp_gr, 8, 2)

// The same weight-stationary walk over the plain Q6_K repack (`q6rp`), which is
// what the checkpoint actually stores the delta qkv projection in
// (blk.N.attn_qkv_gate, 12288x2048 Q6_K): eight tokens against one decode of
// each 208-byte superblock, two rows per warp. The decode, the element map and
// the per-slot add order are `matvec_body_q6rp_t`'s copied verbatim -- the
// `d * (float)sc` product is one fp32 multiply per sub-block as there, and each
// of `s0..s3` sees its elements in the same increasing order for every token
// and every row -- so a grouped launch is bit-identical to eight one-token
// launches of `matvec_body_q6rp`.
template <int NT, int ROWS>
__device__ __forceinline__ void matvec_body_q6rp_gr(const unsigned char* __restrict__ w,
                                                    const float* __restrict__ x,
                                                    float* __restrict__ y, int cols,
                                                    long long row_bytes, int rows) {
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    const int span = warps * ROWS;
    const int nsb = cols >> 8;
    const int hi_i = lane >> 4;
    const float* xt = x + (long long)blockIdx.y * NT * cols;
    float* yt = y + (long long)blockIdx.y * NT * rows;
    for (int r0 = (blockIdx.x * warps + (threadIdx.x >> 5)) * ROWS; r0 + ROWS <= rows;
         r0 += gridDim.x * span) {
        const unsigned char* rowp[ROWS];
        const unsigned char* dtab[ROWS];
        float s0[ROWS][NT], s1[ROWS][NT], s2[ROWS][NT], s3[ROWS][NT];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            rowp[r] = w + (long long)(r0 + r) * row_bytes;
            dtab[r] = rowp[r] + 208 * nsb;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                s0[r][t] = 0.0f;
                s1[r][t] = 0.0f;
                s2[r][t] = 0.0f;
                s3[r][t] = 0.0f;
            }
        }
        int j = lane;
        for (int sb = 0; j + 224 < cols; j += 256, ++sb) {
            // Both rows' superblocks decoded before the first product: three
            // independent loads a row, all in flight at once.
            float c[ROWS][8];
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const unsigned char* bp = rowp[r] + sb * 208;
                const float d =
                    spile_h2f_hw((unsigned int)__ldg((const unsigned short*)dtab[r] + sb));
                const unsigned int qw = __ldg((const unsigned int*)(bp + 4 * lane));
                const unsigned int hw = __ldg((const unsigned short*)(bp + 128) + lane);
                const uint2 sw = __ldg((const uint2*)(bp + 192) + hi_i);
                const int a0 = (int)(qw & 0xffu), a1 = (int)((qw >> 8) & 0xffu);
                const int a2 = (int)((qw >> 16) & 0xffu), a3 = (int)(qw >> 24);
                const int hi0 = (int)(hw & 0xffu), hi1 = (int)(hw >> 8);
                const float ca = d * (float)(int)(signed char)(sw.x & 0xffu);
                const float cb = d * (float)(int)(signed char)((sw.x >> 8) & 0xffu);
                const float cc = d * (float)(int)(signed char)((sw.x >> 16) & 0xffu);
                const float cd = d * (float)(int)(signed char)((sw.x >> 24) & 0xffu);
                const float ce = d * (float)(int)(signed char)(sw.y & 0xffu);
                const float cf = d * (float)(int)(signed char)((sw.y >> 8) & 0xffu);
                const float cg = d * (float)(int)(signed char)((sw.y >> 16) & 0xffu);
                const float ch = d * (float)(int)(signed char)((sw.y >> 24) & 0xffu);
                c[r][0] = ca * (float)(((a0 & 15) | ((hi0 & 3) << 4)) - 32);
                c[r][1] = cb * (float)(((a1 & 15) | (((hi0 >> 2) & 3) << 4)) - 32);
                c[r][2] = cc * (float)(((a0 >> 4) | (((hi0 >> 4) & 3) << 4)) - 32);
                c[r][3] = cd * (float)(((a1 >> 4) | (((hi0 >> 6) & 3) << 4)) - 32);
                c[r][4] = ce * (float)(((a2 & 15) | ((hi1 & 3) << 4)) - 32);
                c[r][5] = cf * (float)(((a3 & 15) | (((hi1 >> 2) & 3) << 4)) - 32);
                c[r][6] = cg * (float)(((a2 >> 4) | (((hi1 >> 4) & 3) << 4)) - 32);
                c[r][7] = ch * (float)(((a3 >> 4) | (((hi1 >> 6) & 3) << 4)) - 32);
            }
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float* xj = xt + (long long)t * cols + j;
                const float x0 = __ldg(xj);
                const float x1 = __ldg(xj + 32);
                const float x2 = __ldg(xj + 64);
                const float x3 = __ldg(xj + 96);
                const float x4 = __ldg(xj + 128);
                const float x5 = __ldg(xj + 160);
                const float x6 = __ldg(xj + 192);
                const float x7 = __ldg(xj + 224);
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    s0[r][t] += c[r][0] * x0;
                    s1[r][t] += c[r][1] * x1;
                    s2[r][t] += c[r][2] * x2;
                    s3[r][t] += c[r][3] * x3;
                    s0[r][t] += c[r][4] * x4;
                    s1[r][t] += c[r][5] * x5;
                    s2[r][t] += c[r][6] * x6;
                    s3[r][t] += c[r][7] * x7;
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                float sum = (s0[r][t] + s1[r][t]) + (s2[r][t] + s3[r][t]);
                for (int off = 16; off > 0; off >>= 1)
                    sum += __shfl_down_sync(0xffffffffu, sum, off);
                if (lane == 0) yt[(long long)t * rows + (r0 + r)] = sum;
            }
        }
    }
}
SPILE_DELTA_GEMM_SYM(spile_delta_matvec_q6rp_g8r2, matvec_body_q6rp_gr, 8, 2)

// And over the Q5_K repack, which is the kind 26 of the 30 delta qkv
// projections are stored in (blk.N.attn_qkv_gate, 12288x2048 Q5_K): eight
// tokens against one decode of each 176-byte superblock, two rows per warp. The
// decode -- three uniform scale loads, the `qhb` high-bit table, the two
// paired-byte chunk loads -- and the `(d*sc*q - dmin*mn) * x` product are
// `matvec_body_q5rp`'s copied verbatim, in the same per-slot order, so a
// grouped launch is bit-identical to eight one-token launches of it.
template <int NT, int ROWS>
__device__ __forceinline__ void matvec_body_q5rp_gr(const unsigned char* __restrict__ w,
                                                    const float* __restrict__ x,
                                                    float* __restrict__ y, int cols,
                                                    long long row_bytes, int rows) {
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    const int span = warps * ROWS;
    const float* xt = x + (long long)blockIdx.y * NT * cols;
    float* yt = y + (long long)blockIdx.y * NT * rows;
    for (int r0 = (blockIdx.x * warps + (threadIdx.x >> 5)) * ROWS; r0 + ROWS <= rows;
         r0 += gridDim.x * span) {
        const unsigned char* rowp[ROWS];
        float s0[ROWS][NT], s1[ROWS][NT], s2[ROWS][NT], s3[ROWS][NT];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            rowp[r] = w + (long long)(r0 + r) * row_bytes;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                s0[r][t] = 0.0f;
                s1[r][t] = 0.0f;
                s2[r][t] = 0.0f;
                s3[r][t] = 0.0f;
            }
        }
        int j = lane;
        for (int sb = 0; j + 224 < cols; j += 256, ++sb) {
            float c[ROWS][8];
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const unsigned char* bp = rowp[r] + sb * 176;
                const unsigned char* sc = bp + 4;
                const unsigned int dd = __ldg((const unsigned int*)bp);
                const float d = spile_h2f_hw(dd & 0xffffu);
                const float dmin = spile_h2f_hw(dd >> 16);
                const unsigned int w0 = __ldg((const unsigned int*)(sc));
                const unsigned int w1 = __ldg((const unsigned int*)(sc + 4));
                const unsigned int w2 = __ldg((const unsigned int*)(sc + 8));
                const int a0 = (int)(w0 & 0xffu), a1 = (int)((w0 >> 8) & 0xffu);
                const int a2 = (int)((w0 >> 16) & 0xffu), a3 = (int)(w0 >> 24);
                const int b0 = (int)(w1 & 0xffu), b1 = (int)((w1 >> 8) & 0xffu);
                const int b2 = (int)((w1 >> 16) & 0xffu), b3 = (int)(w1 >> 24);
                const int c0 = (int)(w2 & 0xffu), c1 = (int)((w2 >> 8) & 0xffu);
                const int c2 = (int)((w2 >> 16) & 0xffu), c3 = (int)(w2 >> 24);
                const int sc00 = a0 & 63, sc01 = a1 & 63, sc02 = a2 & 63, sc03 = a3 & 63;
                const int mn00 = b0 & 63, mn01 = b1 & 63, mn02 = b2 & 63, mn03 = b3 & 63;
                const int sc10 = (c0 & 15) | ((a0 >> 6) << 4);
                const int mn10 = (c0 >> 4) | ((b0 >> 6) << 4);
                const int sc11 = (c1 & 15) | ((a1 >> 6) << 4);
                const int mn11 = (c1 >> 4) | ((b1 >> 6) << 4);
                const int sc12 = (c2 & 15) | ((a2 >> 6) << 4);
                const int mn12 = (c2 >> 4) | ((b2 >> 6) << 4);
                const int sc13 = (c3 & 15) | ((a3 >> 6) << 4);
                const int mn13 = (c3 >> 4) | ((b3 >> 6) << 4);
                const int qhb = (int)__ldg(bp + 16 + lane);
                const int scv[8] = {sc00, sc01, sc02, sc03, sc10, sc11, sc12, sc13};
                const int mnv[8] = {mn00, mn01, mn02, mn03, mn10, mn11, mn12, mn13};
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const unsigned int pr =
                        __ldg((const unsigned short*)(bp + 48 + 64 * h) + lane);
                    const int qb0 = (int)(pr & 0xffu), qb1 = (int)(pr >> 8);
                    const int j0 = 4 * h;
                    const int q0 = (qb0 & 15) + 16 * ((qhb >> j0) & 1);
                    const int q1 = (qb0 >> 4) + 16 * ((qhb >> (j0 + 1)) & 1);
                    const int q2 = (qb1 & 15) + 16 * ((qhb >> (j0 + 2)) & 1);
                    const int q3 = (qb1 >> 4) + 16 * ((qhb >> (j0 + 3)) & 1);
                    c[r][4 * h] =
                        d * (float)scv[4 * h] * (float)q0 - dmin * (float)mnv[4 * h];
                    c[r][4 * h + 1] =
                        d * (float)scv[4 * h + 1] * (float)q1 - dmin * (float)mnv[4 * h + 1];
                    c[r][4 * h + 2] =
                        d * (float)scv[4 * h + 2] * (float)q2 - dmin * (float)mnv[4 * h + 2];
                    c[r][4 * h + 3] =
                        d * (float)scv[4 * h + 3] * (float)q3 - dmin * (float)mnv[4 * h + 3];
                }
            }
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float* xj = xt + (long long)t * cols + j;
                const float x0 = __ldg(xj);
                const float x1 = __ldg(xj + 32);
                const float x2 = __ldg(xj + 64);
                const float x3 = __ldg(xj + 96);
                const float x4 = __ldg(xj + 128);
                const float x5 = __ldg(xj + 160);
                const float x6 = __ldg(xj + 192);
                const float x7 = __ldg(xj + 224);
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    s0[r][t] += c[r][0] * x0;
                    s1[r][t] += c[r][1] * x1;
                    s2[r][t] += c[r][2] * x2;
                    s3[r][t] += c[r][3] * x3;
                    s0[r][t] += c[r][4] * x4;
                    s1[r][t] += c[r][5] * x5;
                    s2[r][t] += c[r][6] * x6;
                    s3[r][t] += c[r][7] * x7;
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                float sum = (s0[r][t] + s1[r][t]) + (s2[r][t] + s3[r][t]);
                for (int off = 16; off > 0; off >>= 1)
                    sum += __shfl_down_sync(0xffffffffu, sum, off);
                if (lane == 0) yt[(long long)t * rows + (r0 + r)] = sum;
            }
        }
    }
}
SPILE_DELTA_GEMM_SYM(spile_delta_matvec_q5rp_g8r2, matvec_body_q5rp_gr, 8, 2)
// One weight row per warp instead of two: the same per-slot add order and the
// same record traffic (a row is decoded once per token group either way), half
// the live accumulators (4*NT*ROWS falls 64 -> 32), so twice as many blocks fit
// an SM. The projection measures ~8x above its instruction count, i.e. it is
// stalling on record latency, and stalls are what occupancy buys.
SPILE_DELTA_GEMM_SYM(spile_delta_matvec_q8rp_g8r1, matvec_body_q8rp_gr, 8, 1)

// Test-only ceiling probe: the same record bytes the projection reads (every
// row of `w`, `row_bytes` each) with 16-byte loads, no decode and no activation
// read. A launch of this at the projection's own geometry measures what the
// traffic alone can reach, which is the floor any projection of this shape has
// to fit in. Writes only for the first token group so the number is one pass.
extern "C" __global__ void spile_delta_read_probe(const unsigned char* __restrict__ w,
                                                  const float* __restrict__ x,
                                                  float* __restrict__ y, int cols,
                                                  long long row_bytes, int kind, int rows) {
    (void)x;
    (void)cols;
    (void)kind;
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    const long long groups = row_bytes >> 4;
    for (int row = blockIdx.x * warps + (threadIdx.x >> 5); row < rows;
         row += gridDim.x * warps) {
        const uint4* __restrict__ base = (const uint4*)(w + (long long)row * row_bytes);
        float acc = 0.0f;
        for (long long g = lane; g < groups; g += 32) {
            const uint4 v = __ldg(base + g);
            acc += (float)v.x + (float)v.y + (float)v.z + (float)v.w;
        }
        if (blockIdx.y == 0) {
            float sum = acc;
            for (int off = 16; off > 0; off >>= 1)
                sum += __shfl_down_sync(0xffffffffu, sum, off);
            if (lane == 0) y[row] = sum;
        }
    }
}
