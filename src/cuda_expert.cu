// Resident batched SwiGLU on CUDA. One launch decodes gate+up for every picked
// expert of a layer (grid.y selects the expert), `silu(g)*u` stays on the
// device, a second launch does the down projection for every expert, and a
// third weights and sums the per-expert rows into one hidden vector. Only the
// activation in and one hidden row out cross the bus, once per call.
//
// Weights live in ONE packed slab; per-expert byte offsets arrive as a device
// array, so a batch of experts needs no per-expert context, module or stream.
// Arithmetic and block layout mirror the proven `examples/cuda_expert_probe.rs`
// kernels; the lookup tables are emitted from `spile::iq_tables` at compile
// time by `cuda_expert::source()`.
//
// KIND: 0 = IQ3_XXS (98 B / 256 values), 1 = IQ4_XS (136 B / 256 values).
// Every width is a whole number of 256-value super-blocks, and one row is
// `groups` 32-value sub-groups with `groups / 8` super-blocks.

// Exact IEEE f16 -> f32, no cuda_fp16.h so NVRTC needs no include path.
// Subnormals take the exact 2^-24 multiply; a hand-rolled exponent shift here
// once shipped an off-by-one and mis-decoded every real block scale.
__device__ __forceinline__ float h2f(unsigned int h) {
    unsigned int sg = (h >> 15) & 1u;
    unsigned int ex = (h >> 10) & 0x1Fu;
    unsigned int mn = h & 0x3FFu;
    float v;
    if (ex == 0u) v = (float)mn * 5.960464477539063e-8f;     // 2^-24, exact
    else if (ex == 31u) v = mn ? __int_as_float(0x7fc00000) : __int_as_float(0x7f800000);
    else v = __int_as_float(((ex + 112u) << 23) | (mn << 13));
    return sg ? -v : v;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// ---------------------------------------------------------------------------
// Lookup tables, generated from `spile::iq_tables` before NVRTC sees this file.
// ---------------------------------------------------------------------------
// __TABLES__

// The 32 activation values one sub-group consumes, as eight 16-byte loads.
//
// WHY THIS IS SAFE where the reverted round-6 decoder was not: the *weight*
// stream is a 98-byte-stride byte stream, so a super-block base is only 2-byte
// aligned and a vector load there faults (CUDA_ERROR_MISALIGNED_ADDRESS). The
// activation stream is different: `x` comes from `cudaMalloc` (256 B aligned),
// every caller passes `base = group * 32` floats and the decoders only ever
// touch `base + 0 .. base + 31`, so `x + base` is always 128-byte aligned and
// each float4 inside it 16-byte aligned *by construction* -- no runtime
// alignment branch and no assumption about the packing.
__device__ __forceinline__ void load_x32(const float * __restrict__ x, int base, float4 * v)
{
    const float4 * p = reinterpret_cast<const float4 *>(x + base);
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = __ldg(p + i);
}

// Weight loads, templated on where the bytes live. `SM == false` is the
// original path: the bytes come from the packed global slab and `__ldg` is a
// read-only-cache hint. `SM == true` reads the same bytes out of the staged
// copy in shared memory -- `__ldg` is only defined for global addresses, so
// that arm must be a plain load. Values are identical either way; only the
// address space changes.
template <bool SM>
__device__ __forceinline__ unsigned int ld8(const unsigned char * p)
{
    return SM ? (unsigned int)*p : (unsigned int)__ldg(p);
}

// A block base is 2-byte aligned in the slab (98-byte IQ3 stride) and 2-byte
// aligned in the staged row, so a u16 load is legal in both arms.
template <bool SM>
__device__ __forceinline__ unsigned int ld16(const unsigned char * p)
{
    return SM ? (unsigned int)*(const unsigned short *)p
              : (unsigned int)__ldg((const unsigned short *)p);
}

// One 32-value sub-group of an IQ3_XXS block: 8 grid bytes at b+2+grp*8, and
// the 4-bit scale plus four 7-bit sign masks in the 4-byte aux at b+66+grp*4.
// `b` is the block base (98*blk into the row), not the row base: the staged
// and the global path differ only in which pointer that is, so the decoder is
// written once and instantiated per address space.
template <bool SM>
__device__ __forceinline__ float iq3_group_t(
    const unsigned char * __restrict__ b, int grp,
    const float * __restrict__ x, int base)
{
    float4 xv[8];
    load_x32(x, base, xv);
    const float d = h2f(ld16<SM>(b));
    const unsigned char * ap = b + 66 + 4 * grp;
    const unsigned int aux = ld8<SM>(ap) | (ld8<SM>(ap + 1) << 8)
        | (ld8<SM>(ap + 2) << 16) | (ld8<SM>(ap + 3) << 24);
    const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    const unsigned char * qs = b + 2 + grp * 8;

    float a0 = 0.f, a1 = 0.f;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned int signs = (unsigned int)__ldg(IQ3_SIGNS + ((aux >> (7 * l)) & 127u));
        const unsigned int g1 = __ldg(IQ3_GRID + ld8<SM>(qs + 2 * l));
        const unsigned int g2 = __ldg(IQ3_GRID + ld8<SM>(qs + 2 * l + 1));
        // Values `l*8 .. l*8+3` and `l*8+4 .. l*8+7` of the sub-group, which are
        // float4 slots 2l and 2l+1 of the window.
        const float4 va = xv[2 * l], vb = xv[2 * l + 1];
        const float xa[4] = {va.x, va.y, va.z, va.w};
        const float xb[4] = {vb.x, vb.y, vb.z, vb.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float s1 = (signs & (1u << j)) ? -1.f : 1.f;
            const float s2 = (signs & (1u << (j + 4))) ? -1.f : 1.f;
            a0 += db * (float)((g1 >> (8 * j)) & 0xFFu) * s1 * xa[j];
            a1 += db * (float)((g2 >> (8 * j)) & 0xFFu) * s2 * xb[j];
        }
    }
    return a0 + a1;
}

// One 32-value sub-group of an IQ4_XS block: f16 d | u16 scales_h | 4 B
// scales_l | 128 B nibbles; the 6-bit scale is a scales_l nibble plus 2 high
// bits. The activation window is eight float4 loads; accumulation order per
// chain is unchanged (j = 0..15 for `a0`, then the same for `a1`), so the row
// stays bit-identical to the scalar version.
template <bool SM>
__device__ __forceinline__ float iq4_group_t(
    const unsigned char * __restrict__ b, int grp,
    const float * __restrict__ x, int base)
{
    float4 xv[8];
    load_x32(x, base, xv);
    const float d = h2f(ld16<SM>(b));
    const unsigned int sh = ld16<SM>(b + 2);
    const int ls = (int)((ld8<SM>(b + 4 + (grp >> 1)) >> (4 * (grp & 1))) & 0xFu)
        | (int)(((sh >> (2 * grp)) & 3u) << 4);
    const float dl = d * (float)(ls - 32);
    const unsigned char * q = b + 8 + grp * 16;

    float a0 = 0.f, a1 = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v = xv[i];
        const float xa[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int oj = 4 * i + j;
            a0 += dl * __ldg(KV_IQ4 + (ld8<SM>(q + oj) & 0xF)) * xa[j];
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v = xv[4 + i];
        const float xa[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int oj = 4 * i + j;
            a1 += dl * __ldg(KV_IQ4 + (ld8<SM>(q + oj) >> 4)) * xa[j];
        }
    }
    return a0 + a1;
}

// Gate and up for every picked expert in one launch. `blockIdx.y` is the
// expert, `blockIdx.x * 4` its first row; all experts of a layer share the
// activation `x`, so it is uploaded once per call. `act` is expert-major:
// act[e * rows + row]. `rows` must be a multiple of 4 (callers enforce
// 256-value blocks).
// Rows per 256-thread block: 16 half-warps, one row each. Overridable from the
// host (`-D ROWS_PER_BLOCK=n`) so the rows-per-block sweep recompiles the same
// source; `STAGE_THREADS` follows it, because one half-warp decodes one row and
// a block must not hold more rows than it has half-warps to decode them.
#ifndef ROWS_PER_BLOCK
#define ROWS_PER_BLOCK 16
#endif
#define STAGE_THREADS (ROWS_PER_BLOCK * 16)
// 0 = the whole block bulk-copies its window, then one __syncthreads (the
// original shape). 1 = each warp stages *its own* row and only needs
// __syncwarp, so no block-wide barrier waits on the slowest copy.
#ifndef STAGE_SYNC
#define STAGE_SYNC 0
#endif

extern "C" __global__ void __launch_bounds__(STAGE_THREADS) expert_gu_batch(
    const unsigned char * __restrict__ w,
    const float * __restrict__ x,
    float * __restrict__ act,
    const long long * __restrict__ meta,
    int rows, int groups)
{
    const int e = (int)blockIdx.y;
    const int lane = (int)threadIdx.x & 15;
    const int slot = (int)threadIdx.x >> 4;
    const int row = (int)blockIdx.x * ROWS_PER_BLOCK + slot;
    const bool live = row < rows;
    const int r = live ? row : 0;
    const int blocks = groups >> 3;
    const long long rbase = (long long)r * blocks;

    // Per expert: gate offset, up offset, down offset, packed kinds.
    const long long * m = meta + (long long)e * 4;
    const unsigned char * gw = w + m[0];
    const unsigned char * uw = w + m[1];
    const int kg = (int)(m[3] & 0xFF);
    const int ku = (int)((m[3] >> 16) & 0xFF);

    float wg = 0.f, wu = 0.f;
    for (int g = lane; g < groups; g += 16) {
        const long long bi = rbase + (g >> 3);
        const int grp = g & 7;
        const int base = g * 32;
        wg += (kg == 0) ? iq3_group_t<false>(gw + bi * 98, grp, x, base)
                        : iq4_group_t<false>(gw + bi * 136, grp, x, base);
        wu += (ku == 0) ? iq3_group_t<false>(uw + bi * 98, grp, x, base)
                        : iq4_group_t<false>(uw + bi * 136, grp, x, base);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        wg += __shfl_down_sync(0xffffffffu, wg, off, 16);
        wu += __shfl_down_sync(0xffffffffu, wu, off, 16);
    }
    if (live && lane == 0) act[(long long)e * rows + row] = wg / (1.f + expf(-wg)) * wu;
}

// Down projection for every picked expert. One 16-lane half-warp per (row,
// expert), 16 rows per 256-thread block; the activation window is that
// expert's `groups * 32` floats. The reduction is the same tree the old
// 64-thread block ran -- its upper 16 lanes always held 0.0 and adding 0.0 is
// exact -- so the fixture stays bit-identical, but a block now finishes 16
// rows instead of 1 and no lane sits idle.
extern "C" __global__ void __launch_bounds__(STAGE_THREADS) expert_down_batch(
    const unsigned char * __restrict__ w,
    const float * __restrict__ act,
    float * __restrict__ y,
    const long long * __restrict__ meta,
    int rows, int groups)
{
    const int e = (int)blockIdx.y;
    const int lane = (int)threadIdx.x & 15;
    const int slot = (int)threadIdx.x >> 4;
    const int row = (int)blockIdx.x * ROWS_PER_BLOCK + slot;
    const bool live = row < rows;
    const int r = live ? row : 0;
    const int blocks = groups >> 3;
    const long long rbase = (long long)r * blocks;

    const long long * m = meta + (long long)e * 4;
    const unsigned char * dw = w + m[2];
    const float * ax = act + (long long)e * (long long)(groups * 32);
    const int k = (int)((m[3] >> 32) & 0xFF);

    float acc = 0.f;
    for (int g = lane; g < groups; g += 16) {
        const long long bi = rbase + (g >> 3);
        const int grp = g & 7;
        const int base = g * 32;
        acc += (k == 0) ? iq3_group_t<false>(dw + bi * 98, grp, ax, base)
                        : iq4_group_t<false>(dw + bi * 136, grp, ax, base);
    }

    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off, 16);
    if (live && lane == 0) y[(long long)e * rows + row] = acc;
}

// Router weights applied on the device: out = sum_e wts[e] * y[e].
extern "C" __global__ void __launch_bounds__(256) expert_wsum(
    const float * __restrict__ y,
    const float * __restrict__ wts,
    float * __restrict__ out,
    long long hidden, int experts)
{
    const long long j = (long long)blockIdx.x * 256 + (long long)threadIdx.x;
    if (j >= hidden) return;
    float acc = 0.f;
    for (int e = 0; e < experts; ++e) acc += wts[e] * y[(long long)e * hidden + j];
    out[j] = acc;
}

// ---------------------------------------------------------------------------
// Shared-memory row staging.
//
// The global arm issues *byte* loads: the 16 lanes of a half-warp walk 16
// different 98/136-byte blocks, so one warp load instruction touches dozens of
// distinct 32-byte sectors and every weight byte costs its own LSU slot. Here
// each block first bulk-copies its 16 rows -- contiguous in the slab, because
// the rows of one projection are adjacent -- into shared memory with `uint4`,
// which is one coalesced stream, and then decodes out of shared. The bytes are
// identical, so rows are bit-identical to the global arm; only the address
// space and the load width change.
//
// Alignment contract, all enforced on the host before this kernel is chosen:
//   * the row stride `blocks * {98,136}` is a multiple of 16 (IQ3 needs
//     blocks % 8 == 0, IQ4 needs blocks even), so every row base in a 16-row
//     window is 16-byte aligned if the projection base is;
//   * the projection's slab offset is a multiple of 16 (registry pads to 16);
//   * the staged window fits in 48 KiB.
// A ragged tail block stages only its live rows and the dead half-warps read
// row 0 with their store skipped, the same guard the global kernels use.
// Shared stores of one staged 16-byte chunk. The shared row stride is
// `rowbytes + pad`, and `pad` is what the sweep varies: shared banks repeat
// every 128 B, so a row stride of 784 B (16 lanes 196 banks apart = 4 banks
// apart = 8-way reach over 16 lanes) conflicts, while +4 B (197 banks, odd)
// spreads 16 lanes over 16 distinct banks. A non-zero pad leaves row bases only
// 4-byte aligned, so the store is four words instead of one `uint4`; the global
// load stays a `uint4` because the *slab* stride is still a multiple of 16.
__device__ __forceinline__ void st16(unsigned char * d, uint4 v, int pad)
{
    if (pad == 0) {
        *reinterpret_cast<uint4 *>(d) = v;
    } else {
        unsigned int * q = reinterpret_cast<unsigned int *>(d);
        q[0] = v.x; q[1] = v.y; q[2] = v.z; q[3] = v.w;
    }
}

// Bulk-copy `nrows` rows of a projection into shared, `pad` bytes of slack per
// row. `src` is the global window base of row 0, `dst` the shared window base;
// both rows and slack are addressed here, never by the decoder.
__device__ __forceinline__ void stage_window(
    unsigned char * dst, const unsigned char * src, int nrows, int rowb, int pad)
{
    const int chunks = rowb >> 4;
    for (int i = (int)threadIdx.x; i < nrows * chunks; i += (int)blockDim.x) {
        const int r = i / chunks;
        const int c = i - r * chunks;
        st16(dst + r * (rowb + pad) + c * 16,
             __ldg(reinterpret_cast<const uint4 *>(src) + r * chunks + c), pad);
    }
}

// `STAGE_SYNC == 1`: one warp copies the one row it will decode, so the only
// barrier is `__syncwarp`. Dead warps copy nothing and their decode reads row 0
// (the pre-existing dead-lane guard) -- garbage in, discarded out, never stored.
__device__ __forceinline__ void stage_own_row(
    unsigned char * dst, const unsigned char * src, int rowb, int pad)
{
    const int lane = (int)threadIdx.x & 15;
    const int chunks = rowb >> 4;
    for (int c = lane; c < chunks; c += 16)
        st16(dst + c * 16, __ldg(reinterpret_cast<const uint4 *>(src) + c), pad);
}

extern "C" __global__ void __launch_bounds__(STAGE_THREADS) expert_gu_staged(
    const unsigned char * __restrict__ w,
    const float * __restrict__ x,
    float * __restrict__ act,
    const long long * __restrict__ meta,
    int rows, int groups, int rowb_g, int rowb_u, int pad)
{
    extern __shared__ unsigned char smem[];
    unsigned char * sg = smem;
    unsigned char * su = smem + (long long)ROWS_PER_BLOCK * (rowb_g + pad);

    const int e = (int)blockIdx.y;
    const int lane = (int)threadIdx.x & 15;
    const int slot = (int)threadIdx.x >> 4;
    const int row0 = (int)blockIdx.x * ROWS_PER_BLOCK;
    const int row = row0 + slot;
    const bool live = row < rows;
    const int sslot = live ? slot : 0;

    const long long * m = meta + (long long)e * 4;
    const unsigned char * gw = w + m[0] + (long long)row0 * rowb_g;
    const unsigned char * uw = w + m[1] + (long long)row0 * rowb_u;
    const int kg = (int)(m[3] & 0xFF);
    const int ku = (int)((m[3] >> 16) & 0xFF);

    int nlive = rows - row0;
    if (nlive > ROWS_PER_BLOCK) nlive = ROWS_PER_BLOCK;
    if (STAGE_SYNC == 0) {
        stage_window(sg, gw, nlive, rowb_g, pad);
        stage_window(su, uw, nlive, rowb_u, pad);
        __syncthreads();
    } else {
        if (live) {
            stage_own_row(sg + slot * (rowb_g + pad), gw + slot * rowb_g, rowb_g, pad);
            stage_own_row(su + slot * (rowb_u + pad), uw + slot * rowb_u, rowb_u, pad);
        }
        __syncwarp();
    }

    const unsigned char * sgr = sg + sslot * (rowb_g + pad);
    const unsigned char * sur = su + sslot * (rowb_u + pad);

    float wg = 0.f, wu = 0.f;
    for (int g = lane; g < groups; g += 16) {
        const int bi = g >> 3;
        const int grp = g & 7;
        const int base = g * 32;
        wg += (kg == 0) ? iq3_group_t<true>(sgr + bi * 98, grp, x, base)
                        : iq4_group_t<true>(sgr + bi * 136, grp, x, base);
        wu += (ku == 0) ? iq3_group_t<true>(sur + bi * 98, grp, x, base)
                        : iq4_group_t<true>(sur + bi * 136, grp, x, base);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        wg += __shfl_down_sync(0xffffffffu, wg, off, 16);
        wu += __shfl_down_sync(0xffffffffu, wu, off, 16);
    }
    if (live && lane == 0) act[(long long)e * rows + row] = wg / (1.f + expf(-wg)) * wu;
}

// Down projection, staged: identical shape and reduction to `expert_down_batch`
// with the 16 weight rows of the block bulk-loaded into shared first.
extern "C" __global__ void __launch_bounds__(STAGE_THREADS) expert_down_staged(
    const unsigned char * __restrict__ w,
    const float * __restrict__ act,
    float * __restrict__ y,
    const long long * __restrict__ meta,
    int rows, int groups, int rowb_d, int pad)
{
    extern __shared__ unsigned char smem[];
    unsigned char * sd = smem;

    const int e = (int)blockIdx.y;
    const int lane = (int)threadIdx.x & 15;
    const int slot = (int)threadIdx.x >> 4;
    const int row0 = (int)blockIdx.x * ROWS_PER_BLOCK;
    const int row = row0 + slot;
    const bool live = row < rows;
    const int sslot = live ? slot : 0;

    const long long * m = meta + (long long)e * 4;
    const unsigned char * dw = w + m[2] + (long long)row0 * rowb_d;
    const float * ax = act + (long long)e * (long long)(groups * 32);
    const int k = (int)((m[3] >> 32) & 0xFF);

    int nlive = rows - row0;
    if (nlive > ROWS_PER_BLOCK) nlive = ROWS_PER_BLOCK;
    if (STAGE_SYNC == 0) {
        stage_window(sd, dw, nlive, rowb_d, pad);
        __syncthreads();
    } else {
        if (live) stage_own_row(sd + slot * (rowb_d + pad), dw + slot * rowb_d, rowb_d, pad);
        __syncwarp();
    }

    const unsigned char * sdr = sd + sslot * (rowb_d + pad);

    float acc = 0.f;
    for (int g = lane; g < groups; g += 16) {
        const int bi = g >> 3;
        const int grp = g & 7;
        const int base = g * 32;
        acc += (k == 0) ? iq3_group_t<true>(sdr + bi * 98, grp, ax, base)
                        : iq4_group_t<true>(sdr + bi * 136, grp, ax, base);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off, 16);
    if (live && lane == 0) y[(long long)e * rows + row] = acc;
}