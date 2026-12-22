#pragma once
// Splitting and packing for the Ozaki-scheme / CRT FP64 emulation on gfx1201.
//
// This header only covers the split phase: row/column exponents, and packing
// the truncated 62-bit integers into balanced int8 residues in the layout the
// gfx12 WMMA instruction expects (SPEC.md, "Packed operand layout").
//
// Residues of |a| < 2^62 are computed without any 64-bit division: |a| is cut
// into three 21-bit limbs, each limb is reduced modulo m with one float
// multiply, and the pieces are recombined. Bounds that make this exact:
//   - a 21-bit limb is exact in a float (24-bit mantissa);
//   - rintf(x * (1.0f/m)) is the nearest integer to x/m: the float error is at
//     most (x/m)*2^-23 <= (2^21/m)*2^-23 = 0.25/m, less than the 1/(2m) gap
//     between x/m and any half-integer;
//   - after multiplying by (2^21 mod m) and (2^42 mod m) the sum is below
//     3*2^16, still exact in a float, with the same gap argument.
// The single correction after each rintf absorbs an off-by-one. The balanced
// representative then fits int8 for every modulus.

#include <hip/hip_runtime.h>
#include <cstdint>

// Reduce an integer to [0, m). x must be small enough to be exact in a float
// (|x| < 2^24); m is in [173, 256] and inv_m = 1.0f/m.
__device__ __forceinline__ int emu_mod_i32(int x, int m, float inv_m) {
    int q = (int)rintf((float)x * inv_m);
    int r = x - q * m;
    if (r < 0) r += m;
    if (r >= m) r -= m;
    return r;
}

// Balanced residue of a in [-(m>>1), m - (m>>1) - 1], i.e. [-m/2, m/2) with
// integer floor(m/2). m21 = 2^21 mod m, m42 = 2^42 mod m, both in [0, m).
// Requires |a| < 2^62.
__device__ __forceinline__ int emu_residue_i64(long long a, int m, float inv_m,
                                               int m21, int m42) {
    const bool neg = a < 0;
    const unsigned long long u =
        neg ? (unsigned long long)(-a) : (unsigned long long)a;
    const int r0 = emu_mod_i32((int)(u & 0x1FFFFFull), m, inv_m);
    const int r1 = emu_mod_i32((int)((u >> 21) & 0x1FFFFFull), m, inv_m);
    const int r2 = emu_mod_i32((int)(u >> 42), m, inv_m);  // < 2^20
    int r = emu_mod_i32(r2 * m42 + r1 * m21 + r0, m, inv_m);
    if (neg && r != 0) r = m - r;
    if (r >= m - (m >> 1)) r -= m;
    return r;
}

// One 8-byte store; the destination is 8-byte aligned by construction (tile
// offset is a multiple of 256 and the lane offset is 8*lane).
__device__ __forceinline__ void emu_store8(int8_t* dst, unsigned long long v) {
    __builtin_memcpy(dst, &v, 8);
}

// Row exponents: e_i such that max_k |A[i][k]| < 2^e_i, shift = b - e.
// One block of 256 threads per row.
__global__ void __launch_bounds__(256)
emu_row_exp(const double* A, int rows, int cols, int b, int* shift) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const double* a = A + (long long)row * cols;

    double m = 0.0;
    for (int k = threadIdx.x; k < cols; k += blockDim.x) {
        const double v = fabs(a[k]);
        if (v > m) m = v;
    }
#pragma unroll
    for (int off = warpSize >> 1; off > 0; off >>= 1)
        m = fmax(m, __shfl_down(m, off));

    __shared__ double wmax[8];  // one slot per warp of a 256-thread block
    const int warp = threadIdx.x / warpSize;
    if ((threadIdx.x & (warpSize - 1)) == 0) wmax[warp] = m;
    __syncthreads();

    if (threadIdx.x == 0) {
        double r = wmax[0];
        const int nw = (int)(blockDim.x / warpSize);
        for (int w = 1; w < nw; ++w) r = fmax(r, wmax[w]);
        int e = 0;
        if (r > 0.0) frexp(r, &e);
        shift[row] = b - e;
    }
}

// Column exponents of B: one thread per column, looping over rows so the
// loads of a warp stay within one row (coalesced).
__global__ void emu_col_exp(const double* B, int rows, int cols, int b,
                            int* shift) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= cols) return;

    double m = 0.0;
    for (int i = 0; i < rows; ++i) {
        const double v = fabs(B[(long long)i * cols + j]);
        if (v > m) m = v;
    }
    int e = 0;
    if (m > 0.0) frexp(m, &e);
    shift[j] = b - e;
}

// A pack: one thread per (row i, 8 consecutive k of one 16-wide tile half),
// i.e. per (tile, lane). It computes the eight int64 values once, then writes
// one 8-byte word per modulus at byte offset tile*256 + 8*lane with
// lane = (i & 15) + 16*((k_in_tile) >> 3).
//
// pow16 is the host's 65536 mod m table used by the product-reduction kernel.
// It is not needed here: 2^21 mod m and 2^42 mod m are derived from moduli[]
// (two 32-bit remainders per modulus per thread, outside the 8-element loop).
__global__ void emu_pack_A(const double* A, int M, int K, const int* shiftA,
                           int n_moduli, const int* moduli, const int* pow16,
                           const float* inv_m, int8_t* Apack) {
    (void)pow16;
    const int mt_count = M >> 4;
    const int kt_count = K >> 4;
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (long long)mt_count * kt_count * 32) return;

    const int lane = (int)(tid & 31);
    const long long tile = tid >> 5;
    const int kt = (int)(tile % kt_count);
    const int mt = (int)(tile / kt_count);
    const int i = (mt << 4) + (lane & 15);
    const int k0 = (kt << 4) + ((lane >> 4) << 3);

    const double* row = A + (long long)i * K;
    const int s = shiftA[i];
    long long a[8];
#pragma unroll
    for (int x = 0; x < 8; ++x) a[x] = (long long)ldexp(row[k0 + x], s);

    for (int km = 0; km < n_moduli; ++km) {
        const int m = moduli[km];
        const float inv = inv_m[km];
        const int m21 = (int)(2097152u % (unsigned)m);  // 2^21 mod m
        const int m42 = (int)(((unsigned)m21 * (unsigned)m21) % (unsigned)m);

        unsigned long long bytes = 0;
#pragma unroll
        for (int x = 0; x < 8; ++x) {
            const int r = emu_residue_i64(a[x], m, inv, m21, m42);
            bytes |= (unsigned long long)(unsigned char)(int8_t)r << (8 * x);
        }
        const long long off =
            (((long long)km * mt_count + mt) * kt_count + kt) * 256 + 8 * lane;
        emu_store8(Apack + off, bytes);
    }
}

// B pack: B is K x N row-major, lanes are columns, so the eight reads of one
// thread are strided by N (acceptable, and consecutive threads of a warp read
// consecutive columns).
__global__ void emu_pack_B(const double* B, int K, int N, const int* shiftB,
                           int n_moduli, const int* moduli, const int* pow16,
                           const float* inv_m, int8_t* Bpack) {
    (void)pow16;
    const int nt_count = N >> 4;
    const int kt_count = K >> 4;
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (long long)nt_count * kt_count * 32) return;

    const int lane = (int)(tid & 31);
    const long long tile = tid >> 5;
    const int kt = (int)(tile % kt_count);
    const int nt = (int)(tile / kt_count);
    const int j = (nt << 4) + (lane & 15);
    const int k0 = (kt << 4) + ((lane >> 4) << 3);

    const int s = shiftB[j];
    long long b[8];
#pragma unroll
    for (int x = 0; x < 8; ++x)
        b[x] = (long long)ldexp(B[(long long)(k0 + x) * N + j], s);

    for (int km = 0; km < n_moduli; ++km) {
        const int m = moduli[km];
        const float inv = inv_m[km];
        const int m21 = (int)(2097152u % (unsigned)m);
        const int m42 = (int)(((unsigned)m21 * (unsigned)m21) % (unsigned)m);

        unsigned long long bytes = 0;
#pragma unroll
        for (int x = 0; x < 8; ++x) {
            const int r = emu_residue_i64(b[x], m, inv, m21, m42);
            bytes |= (unsigned long long)(unsigned char)(int8_t)r << (8 * x);
        }
        const long long off =
            (((long long)km * nt_count + nt) * kt_count + kt) * 256 + 8 * lane;
        emu_store8(Bpack + off, bytes);
    }
}

// Host launchers. shiftA (M ints) and shiftB (N ints) are device buffers
// owned by the caller; M and N must already be multiples of 16 (K too).
// Each launcher runs the exponent kernel, then the pack kernel, on the stream.
inline hipError_t emu_split_A_launch(const double* A, int M, int K, int b,
                                     int n_moduli, const int* moduli,
                                     const int* pow16, const float* inv_m,
                                     int* shiftA, int8_t* Apack,
                                     hipStream_t stream = nullptr) {
    if (M <= 0 || K <= 0) return hipSuccess;
    if ((M & 15) || (K & 15)) return hipErrorInvalidValue;
    const int block = 256;

    emu_row_exp<<<M, block, 0, stream>>>(A, M, K, b, shiftA);

    const long long lanes = (long long)(M >> 4) * (K >> 4) * 32;
    const unsigned grid = (unsigned)((lanes + block - 1) / block);
    emu_pack_A<<<grid, block, 0, stream>>>(A, M, K, shiftA, n_moduli, moduli,
                                           pow16, inv_m, Apack);
    return hipPeekAtLastError();
}

inline hipError_t emu_split_B_launch(const double* B, int K, int N, int b,
                                     int n_moduli, const int* moduli,
                                     const int* pow16, const float* inv_m,
                                     int* shiftB, int8_t* Bpack,
                                     hipStream_t stream = nullptr) {
    if (K <= 0 || N <= 0) return hipSuccess;
    if ((K & 15) || (N & 15)) return hipErrorInvalidValue;
    const int block = 256;

    emu_col_exp<<<(N + block - 1) / block, block, 0, stream>>>(B, K, N, b,
                                                               shiftB);

    const long long lanes = (long long)(N >> 4) * (K >> 4) * 32;
    const unsigned grid = (unsigned)((lanes + block - 1) / block);
    emu_pack_B<<<grid, block, 0, stream>>>(B, K, N, shiftB, n_moduli, moduli,
                                           pow16, inv_m, Bpack);
    return hipPeekAtLastError();
}
