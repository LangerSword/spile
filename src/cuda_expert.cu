// Resident single-expert SwiGLU: one fused gate+up launch, silu*mul left on the
// device, one down launch, and only the activation in / output row out cross
// the bus. Arithmetic and block layout mirror the proven
// `examples/cuda_expert_probe.rs` kernels; the lookup tables are emitted from
// `spile::iq_tables` at compile time by `cuda_expert::source()`.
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

// One 32-value sub-group of an IQ3_XXS row: 8 grid bytes at b+2+grp*8, and the
// 4-bit scale plus four 7-bit sign masks in the 4-byte aux at b+66+grp*4.
__device__ __forceinline__ float iq3_group(
    const unsigned char * __restrict__ w, long long blk, int grp,
    const float * __restrict__ x, int base)
{
    const unsigned char * b = w + blk * 98;
    const float d = h2f((unsigned int)b[0] | ((unsigned int)b[1] << 8));
    const unsigned char * ap = b + 66 + 4 * grp;
    const unsigned int aux = (unsigned int)ap[0] | ((unsigned int)ap[1] << 8)
        | ((unsigned int)ap[2] << 16) | ((unsigned int)ap[3] << 24);
    const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    const unsigned char * qs = b + 2 + grp * 8;

    float a0 = 0.f, a1 = 0.f;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned int signs = (unsigned int)IQ3_SIGNS[(aux >> (7 * l)) & 127u];
        const unsigned int g1 = IQ3_GRID[qs[2 * l]];
        const unsigned int g2 = IQ3_GRID[qs[2 * l + 1]];
        const int o = base + l * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float s1 = (signs & (1u << j)) ? -1.f : 1.f;
            const float s2 = (signs & (1u << (j + 4))) ? -1.f : 1.f;
            a0 += db * (float)((g1 >> (8 * j)) & 0xFFu) * s1 * x[o + j];
            a1 += db * (float)((g2 >> (8 * j)) & 0xFFu) * s2 * x[o + 4 + j];
        }
    }
    return a0 + a1;
}

// One 32-value sub-group of an IQ4_XS row: f16 d | u16 scales_h | 4 B scales_l |
// 128 B nibbles; the 6-bit scale is a scales_l nibble plus 2 high bits.
__device__ __forceinline__ float iq4_group(
    const unsigned char * __restrict__ w, long long blk, int grp,
    const float * __restrict__ x, int base)
{
    const unsigned char * b = w + blk * 136;
    const float d = h2f((unsigned int)b[0] | ((unsigned int)b[1] << 8));
    const unsigned int sh = (unsigned int)b[2] | ((unsigned int)b[3] << 8);
    const int ls = (int)(((unsigned int)b[4 + (grp >> 1)] >> (4 * (grp & 1))) & 0xFu)
        | (int)(((sh >> (2 * grp)) & 3u) << 4);
    const float dl = d * (float)(ls - 32);
    const unsigned char * q = b + 8 + grp * 16;

    float a0 = 0.f, a1 = 0.f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        a0 += dl * (float)KV_IQ4[q[j] & 0xF] * x[base + j];
        a1 += dl * (float)KV_IQ4[q[j] >> 4] * x[base + 16 + j];
    }
    return a0 + a1;
}

// Gate and up dotted in the same pass, reduced over 16 lanes, and
// silu(gate) * up written straight to the activation buffer. Four rows per
// 64-thread block: 16 lanes per row, each lane one sub-group at a time.
// `rows` must be a multiple of 4 (callers enforce 256-value blocks).
extern "C" __global__ void __launch_bounds__(64) expert_gu(
    const unsigned char * __restrict__ gw,
    const unsigned char * __restrict__ uw,
    const float * __restrict__ x,
    float * __restrict__ act,
    int rows, int groups, int g_kind, int u_kind)
{
    const int lane = (int)threadIdx.x & 15;
    const int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 4);
    const int blocks = groups >> 3;
    const long long rbase = (long long)row * blocks;

    float wg = 0.f, wu = 0.f;
    for (int g = lane; g < groups; g += 16) {
        const long long bi = rbase + (g >> 3);
        const int grp = g & 7;
        const int base = g * 32;
        wg += (g_kind == 0) ? iq3_group(gw, bi, grp, x, base)
                            : iq4_group(gw, bi, grp, x, base);
        wu += (u_kind == 0) ? iq3_group(uw, bi, grp, x, base)
                            : iq4_group(uw, bi, grp, x, base);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        wg += __shfl_down_sync(0xffffffffu, wg, off, 16);
        wu += __shfl_down_sync(0xffffffffu, wu, off, 16);
    }
    if (lane == 0) act[row] = wg / (1.f + expf(-wg)) * wu;
}

// Down projection: one 64-thread block per output row, two warps reduced
// through shared memory. Each thread takes one sub-group per pass over
// `groups` (64 for a 2048-wide activation).
extern "C" __global__ void __launch_bounds__(64) expert_down(
    const unsigned char * __restrict__ w,
    const float * __restrict__ x,
    float * __restrict__ out,
    int rows, int groups, int kind)
{
    const int row = (int)blockIdx.x;
    const int t = (int)threadIdx.x;
    const int blocks = groups >> 3;
    const long long rbase = (long long)row * blocks;

    float acc = 0.f;
    for (int g = t; g < groups; g += 64) {
        const long long bi = rbase + (g >> 3);
        const int grp = g & 7;
        const int base = g * 32;
        acc += (kind == 0) ? iq3_group(w, bi, grp, x, base)
                           : iq4_group(w, bi, grp, x, base);
    }

    __shared__ float rd[2];
    const float wsum = warp_sum(acc);
    if ((t & 31) == 0) rd[t >> 5] = wsum;
    __syncthreads();
    if (t == 0) out[row] = rd[0] + rd[1];
}