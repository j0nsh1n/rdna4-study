#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));

// Per-modulus INT8 GEMM for the Ozaki/CRT path: D[z][i][j] = (A*B) mod m_z,
// stored as a balanced residue in int8. Operand packing and the reduction
// are fixed by SPEC.md ("Packed operand layout", "Residues of the product").

namespace emu_gemm_detail {

// Lane L's fragment is one 8-byte load at tile byte offset 8*L; tiles start on
// a 256-byte boundary, so the load is naturally aligned.
__device__ __forceinline__ v2i load_frag(const int8_t* p) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    v2i v;
    v.x = static_cast<int>(raw.x);
    v.y = static_cast<int>(raw.y);
    return v;
}

// 4 row tiles x 2 column tiles of 16x16 int8 -> int32, wave32.
__device__ __forceinline__ void issue_wmma8(v8i acc[4][2], const v2i a[4], const v2i b[2]) {
#pragma unroll
    for (int rt = 0; rt < 4; ++rt) {
#pragma unroll
        for (int ct = 0; ct < 2; ++ct) {
            acc[rt][ct] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                true, a[rt], true, b[ct], acc[rt][ct], false);
        }
    }
}

// Balanced residue of s modulo m without integer division. Valid while
// |s| <= K*2^14 <= 2^30 (K <= 2^16, SPEC.md): then hi*(2^16 mod m) + lo stays
// below 2^23 in magnitude, so the integer sum is exact and so is its float
// image; q = rint(t/m) is within 0.5 + 2/m of t/m, so |t - q*m| <= m and one
// conditional step per direction lands in [-half, m - half - 1].
__device__ __forceinline__ int reduce_balanced(int s, int m, int p16, float inv_m, int half) {
    const int hi = s >> 16;
    const int lo = s & 0xFFFF;
    const int t = hi * p16 + lo;
    const int q = static_cast<int>(rintf(static_cast<float>(t) * inv_m));
    int r = t - q * m;
    if (r < -half) r += m;
    if (r >= m - half) r -= m;
    return r;
}

}  // namespace emu_gemm_detail

// Requires M and N multiples of 128 and K a multiple of 16 (host's job).
// grid: (N/128, M/128, n_moduli); block: 256 threads = 8 wave32.
__global__ __launch_bounds__(256) void emu_gemm_res(
    const int8_t* __restrict__ Apack,
    const int8_t* __restrict__ Bpack,
    int8_t* __restrict__ Cres,
    int M,
    int N,
    int K,
    const int* __restrict__ moduli,
    const int* __restrict__ pow16,
    const float* __restrict__ inv_m) {
    using emu_gemm_detail::issue_wmma8;
    using emu_gemm_detail::load_frag;
    using emu_gemm_detail::reduce_balanced;

    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;

    const int z = blockIdx.z;
    const int m = moduli[z];
    const int p16 = pow16[z];
    const float invm = inv_m[z];
    const int half = m >> 1;

    const int MT = M >> 4;
    const int NT = N >> 4;
    const int KT = K >> 4;

    // Each wave owns a 64x32 block: wave bit 0 selects the 64-row half, bits
    // 1..2 select the 32-column quarter of the 128x128 CTA tile.
    const int mt0 = (blockIdx.y << 3) + 4 * (wave & 1);
    const int nt0 = (blockIdx.x << 3) + 2 * (wave >> 1);

    const long tile_step = static_cast<long>(KT) * 256;  // one A row tile / B column tile in bytes

    const int8_t* pa[4];
    pa[0] = Apack + ((static_cast<long>(z) * MT + mt0) * KT) * 256 + 8 * lane;
#pragma unroll
    for (int rt = 1; rt < 4; ++rt) pa[rt] = pa[rt - 1] + tile_step;

    const int8_t* pb[2];
    pb[0] = Bpack + ((static_cast<long>(z) * NT + nt0) * KT) * 256 + 8 * lane;
    pb[1] = pb[0] + tile_step;

    v8i acc[4][2];
#pragma unroll
    for (int rt = 0; rt < 4; ++rt) {
#pragma unroll
        for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[rt][ct][e] = 0;
        }
    }

    // Software pipeline, two k tiles per step so the two fragment buffers
    // alternate statically (no register copies): each tile's six fragments are
    // loaded before the previous tile's eight WMMAs, overlapping the loads
    // with the matrix work.
    v2i a0[4], b0[2], a1[4], b1[2];
#pragma unroll
    for (int rt = 0; rt < 4; ++rt) a0[rt] = load_frag(pa[rt]);
#pragma unroll
    for (int ct = 0; ct < 2; ++ct) b0[ct] = load_frag(pb[ct]);

    // Nested conditions keep both loads in the body unconditional.
    int kt = 0;
    for (; kt + 2 < KT; kt += 2) {
#pragma unroll
        for (int rt = 0; rt < 4; ++rt) pa[rt] += 256;
#pragma unroll
        for (int ct = 0; ct < 2; ++ct) pb[ct] += 256;
#pragma unroll
        for (int rt = 0; rt < 4; ++rt) a1[rt] = load_frag(pa[rt]);
#pragma unroll
        for (int ct = 0; ct < 2; ++ct) b1[ct] = load_frag(pb[ct]);
        issue_wmma8(acc, a0, b0);

#pragma unroll
        for (int rt = 0; rt < 4; ++rt) pa[rt] += 256;
#pragma unroll
        for (int ct = 0; ct < 2; ++ct) pb[ct] += 256;
#pragma unroll
        for (int rt = 0; rt < 4; ++rt) a0[rt] = load_frag(pa[rt]);
#pragma unroll
        for (int ct = 0; ct < 2; ++ct) b0[ct] = load_frag(pb[ct]);
        issue_wmma8(acc, a1, b1);
    }

    // One or two tiles left: a0 holds tile kt, a1 holds a tile already issued.
    if (kt < KT) {
        issue_wmma8(acc, a0, b0);
        if (kt + 1 < KT) {
#pragma unroll
            for (int rt = 0; rt < 4; ++rt) pa[rt] += 256;
#pragma unroll
            for (int ct = 0; ct < 2; ++ct) pb[ct] += 256;
#pragma unroll
            for (int rt = 0; rt < 4; ++rt) a1[rt] = load_frag(pa[rt]);
#pragma unroll
            for (int ct = 0; ct < 2; ++ct) b1[ct] = load_frag(pb[ct]);
            issue_wmma8(acc, a1, b1);
        }
    }

    // D layout: element (r, c) of a tile lives in lane 16*(r >> 3) + c as
    // vector element r & 7; so this lane holds column (lane & 15) of rows
    // 8*(lane >> 4) + 0..7.
    const int row0 = (blockIdx.y << 7) + 64 * (wave & 1) + 8 * (lane >> 4);
    const int col0 = (blockIdx.x << 7) + 32 * (wave >> 1) + (lane & 15);

    int8_t* cbase = Cres + static_cast<size_t>(z) * static_cast<size_t>(M) * static_cast<size_t>(N);
    const long cn = N;

#pragma unroll
    for (int rt = 0; rt < 4; ++rt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            int8_t* out = cbase + static_cast<long>(row0 + 16 * rt + e) * cn + col0;
            out[0] = static_cast<int8_t>(reduce_balanced(acc[rt][0][e], m, p16, invm, half));
            out[16] = static_cast<int8_t>(reduce_balanced(acc[rt][1][e], m, p16, invm, half));
        }
    }
}

inline void emu_gemm_res_launch(const int8_t* Apack,
                                const int8_t* Bpack,
                                int8_t* Cres,
                                int M,
                                int N,
                                int K,
                                int n_moduli,
                                const int* d_moduli,
                                const int* d_pow16,
                                const float* d_inv_m,
                                hipStream_t stream) {
    const dim3 grid(N / 128, M / 128, n_moduli);
    emu_gemm_res<<<grid, 256, 0, stream>>>(
        Apack, Bpack, Cres, M, N, K, d_moduli, d_pow16, d_inv_m);
}
