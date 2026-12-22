// CRT recombination of the per-modulus residues into the exact integer product,
// then into FP64. See SPEC.md, "Moduli and bit budget" and "Recombination".
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

// The spec's modulus list has 20 entries. Every per-thread array is sized to it
// so that the loops below unroll to constant indices and the digits stay in
// registers instead of spilling to scratch.
constexpr int EMU_MAX_MODULI = 20;

// Reduce x modulo m and return the balanced representative
// (-m/2 <= r < m/2, floor semantics of SPEC.md).
// The float reciprocal gives the quotient to within one for |x| < 2^17, which
// is the largest value the digit correction produces (255 * 255 < 2^17).
__device__ __forceinline__ int emu_mod_balanced(int x, int m, float invm) {
    int r = x - static_cast<int>(rintf(static_cast<float>(x) * invm)) * m;
    r += m * (r < 0);
    r -= m * (r >= m);
    r -= m * (r > ((m - 1) >> 1));
    return r;
}

// Signed 128-bit value, hi * 2^64 + lo, in two's-complement form.
// No __int128: the host side of the project does not want its conversion helpers
// and the limbs are cheap to maintain by hand.
struct emu_i128 {
    int64_t hi;
    uint64_t lo;
};

// x = x * m + v with 0 < m < 2^9 and |v| < 2^8, exact while the result stays
// inside a signed 128-bit range (guaranteed by |X| < P/2 of the spec).
__device__ __forceinline__ void emu_i128_mul_add(emu_i128& x, int m, int v) {
    const uint64_t p0 = (x.lo & 0xFFFFFFFFull) * static_cast<uint64_t>(m);
    const uint64_t p1 = (x.lo >> 32) * static_cast<uint64_t>(m);
    const uint64_t mid = (p0 >> 32) + (p1 & 0xFFFFFFFFull);  // < 2^32 + 2^8
    const uint64_t carry = (p1 >> 32) + (mid >> 32);         // < 2^8 + 1
    const uint64_t lo_mul = (p0 & 0xFFFFFFFFull) | (mid << 32);

    int64_t hi = x.hi * static_cast<int64_t>(m) + static_cast<int64_t>(carry);
    const uint64_t lo = lo_mul + static_cast<uint64_t>(static_cast<int64_t>(v));
    // Sign-extended add: v < 0 borrows from the high limb.
    hi += (v >= 0) ? static_cast<int64_t>(lo < lo_mul) : -static_cast<int64_t>(lo > lo_mul);
    x.hi = hi;
    x.lo = lo;
}

// (double) of the signed 128-bit value. A plain hi*2^64 + lo loses every bit
// when X is small and negative (hi = -1, lo near 2^64), so the low limb is split
// into 32-bit halves: the cancellation then happens in exact small integers and
// only the final fma rounds.
__device__ __forceinline__ double emu_i128_to_double(emu_i128 x) {
    const double hi = static_cast<double>(x.hi);
    const double lo_hi = static_cast<double>(static_cast<uint32_t>(x.lo >> 32));
    const double lo_lo = static_cast<double>(static_cast<uint32_t>(x.lo));
    return fma(fma(hi, 0x1p32, lo_hi), 0x1p32, lo_lo);
}

// One thread per output element (i, j). INT128 selects the integer Horner
// variant, false the double one.
// INT128 is exact only while the CRT result fits a signed 128-bit value, i.e.
// log2(P) < 127: the first 16 moduli give 125.4 bits, the 17th pushes P past
// 2^132. For n > 16 the integer variant wraps; the double variant still runs.
template <bool INT128>
__global__ void emu_recombine(const int8_t* __restrict__ Cres, int M, int N, int n_moduli,
                              const int* __restrict__ moduli, const int* __restrict__ inv,
                              const float* __restrict__ inv_m, const int* __restrict__ shiftA,
                              const int* __restrict__ shiftB, double* __restrict__ C) {
    __shared__ int s_mod[EMU_MAX_MODULI];
    __shared__ float s_invm[EMU_MAX_MODULI];
    __shared__ int s_inv[EMU_MAX_MODULI * EMU_MAX_MODULI];

    // The tables are read at the same address by the whole wave, so shared
    // memory turns the inner-loop lookups into broadcasts.
    const int n = n_moduli;
    if (n < 1 || n > EMU_MAX_MODULI) return;  // uniform, so every thread skips the barrier

    for (int t = threadIdx.x; t < n; t += blockDim.x) {
        s_mod[t] = moduli[t];
        s_invm[t] = inv_m[t];
    }
    for (int t = threadIdx.x; t < n * n; t += blockDim.x) s_inv[t] = inv[t];
    __syncthreads();

    // Caller guarantees M * N < 2^31 so the row/column split can stay in 32 bits.
    const int stride = M * N;
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= stride) return;

    const int i = idx / N;
    const int j = idx - i * N;
    const size_t base = static_cast<size_t>(idx);  // row-major inside one modulus plane
    const size_t plane = static_cast<size_t>(stride);

    int v[EMU_MAX_MODULI];
    v[0] = Cres[base];
    #pragma unroll
    for (int k = 1; k < EMU_MAX_MODULI; ++k) {
        if (k < n) {
            int t = static_cast<int>(Cres[static_cast<size_t>(k) * plane + base]);
            const int m = s_mod[k];
            const float invm = s_invm[k];
            const int* inv_col = s_inv + k;  // inv[j][k] = inv[j * n + k]
            #pragma unroll
            for (int jj = 0; jj < EMU_MAX_MODULI; ++jj) {
                if (jj < k) t = emu_mod_balanced((t - v[jj]) * inv_col[jj * n], m, invm);
            }
            v[k] = t;
        }
    }

    // v[] only stays in registers while every index is a compile-time constant,
    // so the runtime index n-1 is resolved with a select chain.
    int v_top = v[0];
    #pragma unroll
    for (int k = 1; k < EMU_MAX_MODULI; ++k) {
        if (k == n - 1) v_top = v[k];
    }

    double d;
    if constexpr (INT128) {
        emu_i128 x;
        x.hi = (v_top < 0) ? -1 : 0;
        x.lo = static_cast<uint64_t>(static_cast<int64_t>(v_top));
        #pragma unroll
        for (int k = EMU_MAX_MODULI - 2; k >= 0; --k) {
            if (k < n - 1) emu_i128_mul_add(x, s_mod[k], v[k]);
        }
        d = emu_i128_to_double(x);
    } else {
        double x = static_cast<double>(v_top);
        #pragma unroll
        for (int k = EMU_MAX_MODULI - 2; k >= 0; --k) {
            if (k < n - 1) x = fma(x, static_cast<double>(s_mod[k]), static_cast<double>(v[k]));
        }
        d = x;
    }

    C[base] = ldexp(d, -(shiftA[i] + shiftB[j]));
}

template <bool INT128>
inline void emu_recombine_launch(const int8_t* Cres, int M, int N, int n_moduli,
                                 const int* moduli, const int* inv, const float* inv_m,
                                 const int* shiftA, const int* shiftB, double* C,
                                 hipStream_t stream) {
    const int total = M * N;
    if (total <= 0) return;
    const int block = 256;
    const int grid = (total + block - 1) / block;
    emu_recombine<INT128><<<grid, block, 0, stream>>>(Cres, M, N, n_moduli, moduli, inv, inv_m,
                                                      shiftA, shiftB, C);
}
