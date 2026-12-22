#pragma once

#include "emu_gemm.h"

// GEMM, version 2 (SPEC.md, "GEMM, version 2"): the same per-modulus INT8 GEMM
// and balanced-residue epilogue as emu_gemm_res, with a k loop that contains no
// VALU instruction: fragments come in through buffer loads whose address is a
// per-lane constant voffset plus a uniform byte soffset, and G k tiles are
// prefetched per burst into a second register buffer.
//
// Everything that decides results (tiling, wave-to-tile mapping, D layout, the
// balanced reduction) is taken from emu_gemm.h, so the two kernels agree bit for
// bit.

namespace emu_gemm2_detail {

// dword 3 of the buffer resource descriptor for a raw, byte-addressed gfx12
// buffer: DST_SEL_* = 0, stride 0 (linear), no ADD_TID. Bits 29:28 are OOB_SELECT
// (RDNA 4 ISA guide, tables 56 and 57, V# bits 125:124); 0x31016000 sets it to 3,
// the raw-buffer bounds check: a load is out of range when
// offset + payload > num_records - soffset, and it then returns zero. The format
// field (bits 18:12 here) is only used by FORMAT instructions, not by b64 loads.
// 0x31016000 is the gfx12 value given for this purpose. A descriptor value for
// other generations is not checked here; override with -DEMU_GEMM2_BUF_FLAGS=...
// if a card returns zeros for every fragment (a mis-set descriptor shows up as
// zeros, never as wrong residues).
#ifndef EMU_GEMM2_BUF_FLAGS
#define EMU_GEMM2_BUF_FLAGS 0x31016000u
#endif

typedef __amdgpu_buffer_rsrc_t rsrc_t;
typedef unsigned int v2u __attribute__((ext_vector_type(2)));

// stride 0 = linear buffer, so num_records counts bytes. The 32-bit field is
// clamped instead of wrapped for packed arrays over 4 GiB.
__device__ __forceinline__ rsrc_t make_rsrc(const int8_t* base, unsigned long long bytes) {
    const unsigned records =
        bytes > 0xFFFFFFF0ull ? 0xFFFFFFF0u : static_cast<unsigned>(bytes);
    return __builtin_amdgcn_make_buffer_rsrc(
        const_cast<int8_t*>(base), static_cast<short>(0), static_cast<int>(records),
        EMU_GEMM2_BUF_FLAGS);
}

// Lane L holds its 8 bytes at tile byte offset 8*L (SPEC.md, "Packed operand
// layout"), which is the voffset; the tile itself is chosen by the soffset.
__device__ __forceinline__ v2i load_frag(rsrc_t rsrc, unsigned voffset, unsigned soffset) {
    const v2u raw = __builtin_amdgcn_raw_buffer_load_b64(rsrc, voffset, soffset, 0);
    return __builtin_bit_cast(v2i, raw);
}

// One k tile: four A row fragments and two B column fragments.
__device__ __forceinline__ void load_tile(const rsrc_t (&ra)[4],
                                          const rsrc_t (&rb)[2],
                                          unsigned voffset,
                                          unsigned soffset,
                                          v2i (&a)[4],
                                          v2i (&b)[2]) {
#pragma unroll
    for (int rt = 0; rt < 4; ++rt) a[rt] = load_frag(ra[rt], voffset, soffset);
#pragma unroll
    for (int ct = 0; ct < 2; ++ct) b[ct] = load_frag(rb[ct], voffset, soffset);
}

template <int G>
__device__ __forceinline__ void load_burst(const rsrc_t (&ra)[4],
                                           const rsrc_t (&rb)[2],
                                           unsigned voffset,
                                           const unsigned (&soffset)[G],
                                           v2i (&a)[G][4],
                                           v2i (&b)[G][2]) {
#pragma unroll
    for (int t = 0; t < G; ++t) load_tile(ra, rb, voffset, soffset[t], a[t], b[t]);
}

__device__ __forceinline__ void wmma_tile(v8i (&acc)[4][2], const v2i (&a)[4], const v2i (&b)[2]) {
#pragma unroll
    for (int rt = 0; rt < 4; ++rt) {
#pragma unroll
        for (int ct = 0; ct < 2; ++ct) {
            acc[rt][ct] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                true, a[rt], true, b[ct], acc[rt][ct], false);
        }
    }
}

template <int G>
__device__ __forceinline__ void wmma_burst(v8i (&acc)[4][2],
                                           const v2i (&a)[G][4],
                                           const v2i (&b)[G][2]) {
#pragma unroll
    for (int t = 0; t < G; ++t) wmma_tile(acc, a[t], b[t]);
}

}  // namespace emu_gemm2_detail

// Requires M and N multiples of 128 and K a multiple of 16 (host's job).
// grid: (N/128, M/128, n_moduli); block: 256 threads = 8 wave32.
template <int G>
__global__ __launch_bounds__(256) void emu_gemm_res2(
    const int8_t* __restrict__ Apack,
    const int8_t* __restrict__ Bpack,
    int8_t* __restrict__ Cres,
    int M,
    int N,
    int K,
    const int* __restrict__ moduli,
    const int* __restrict__ pow16,
    const float* __restrict__ inv_m) {
    using emu_gemm2_detail::load_burst;
    using emu_gemm2_detail::load_tile;
    using emu_gemm2_detail::make_rsrc;
    using emu_gemm2_detail::rsrc_t;
    using emu_gemm2_detail::wmma_burst;
    using emu_gemm2_detail::wmma_tile;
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
    // 1..2 select the 32-column quarter of the 128x128 CTA tile. These are the
    // same for every lane of a wave, and readfirstlane says so: without it the
    // descriptor bases count as divergent and every load becomes a VGPR-to-SGPR
    // fixup loop.
    const int mt0 = __builtin_amdgcn_readfirstlane((blockIdx.y << 3) + 4 * (wave & 1));
    const int nt0 = __builtin_amdgcn_readfirstlane((blockIdx.x << 3) + 2 * (wave >> 1));

    const unsigned tile_step = static_cast<unsigned>(KT) * 256u;  // one A row tile / B column tile

    // Six descriptors, one per fragment stream, each based at that stream's first
    // k tile of this modulus slice. Then a fragment address is just this lane's
    // constant byte offset plus the tile's uniform soffset, and the tile offsets
    // of the G tiles in a burst are the only per-iteration variables.
    const int8_t* aslice = Apack + static_cast<long>(z) * MT * tile_step;
    const int8_t* bslice = Bpack + static_cast<long>(z) * NT * tile_step;

    // num_records is one row/column tile (tile_step bytes): a load past the tile's last k tile
    // returns zero (OOB_SELECT = 3) instead of reading the next tile.
    rsrc_t ra[4], rb[2];
#pragma unroll
    for (int rt = 0; rt < 4; ++rt) {
        const unsigned long long off = static_cast<unsigned long long>(mt0 + rt) * tile_step;
        ra[rt] = make_rsrc(aslice + off, tile_step);
    }
#pragma unroll
    for (int ct = 0; ct < 2; ++ct) {
        const unsigned long long off = static_cast<unsigned long long>(nt0 + ct) * tile_step;
        rb[ct] = make_rsrc(bslice + off, tile_step);
    }

    const unsigned vofs = static_cast<unsigned>(8 * lane);

    v8i acc[4][2];
#pragma unroll
    for (int rt = 0; rt < 4; ++rt) {
#pragma unroll
        for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[rt][ct][e] = 0;
        }
    }

    // Complete bursts of G k tiles in the main loop, the < G leftover tiles after
    // it, so a burst never reads past the packed array.
    const int bursts = KT / G;
    const int tail0 = bursts * G;

    // sA/sB are the G uniform byte offsets of the tiles in each register buffer;
    // they advance by 2G tiles per loop iteration (2-way unrolled loop, so the two
    // buffers alternate statically and no fragment is ever copied).
    unsigned sA[G], sB[G];
#pragma unroll
    for (int i = 0; i < G; ++i) {
        sA[i] = 256u * static_cast<unsigned>(i);
        sB[i] = 256u * static_cast<unsigned>(i + G);
    }

    v2i aA[G][4], bA[G][2], aB[G][4], bB[G][2];

    // Last valid tile offset. A prefetch that would run past the last complete
    // burst is clamped to it: the load still lands inside the packed array, and
    // the fragment is dropped when the loop ends, so no branch is needed in the
    // loop body (a branch here splits the block and the scheduler then hoists
    // every WMMA above the loads).
    const unsigned last = 256u * static_cast<unsigned>(KT > 0 ? KT - 1 : 0);

    if (bursts > 0) load_burst<G>(ra, rb, vofs, sA, aA, bA);

    // Invariant at the top: buffer A holds burst b, buffer B's offsets are burst
    // b+1. The loads for the next burst are issued before the WMMAs that drain the
    // current one. The counters stay in SGPRs, so the loop body has no VALU.
    for (int b = 0; b + 2 <= bursts; b += 2) {
        load_burst<G>(ra, rb, vofs, sB, aB, bB);
        // Empty asm with a memory clobber: it emits nothing, but it stops the
        // scheduler from hoisting the second load burst above the WMMAs that read
        // the same registers (which would turn the double buffer into 12 copies
        // per iteration). llvm's own sched_barrier does not hold here.
        __asm__ __volatile__("" ::: "memory");
        wmma_burst<G>(acc, aA, bA);
        __asm__ __volatile__("" ::: "memory");
#pragma unroll
        for (int i = 0; i < G; ++i) {
            const unsigned next = sA[i] + 512u * static_cast<unsigned>(G);
            sA[i] = next > last ? last : next;
        }
        load_burst<G>(ra, rb, vofs, sA, aA, bA);
        __asm__ __volatile__("" ::: "memory");
        wmma_burst<G>(acc, aB, bB);
        __asm__ __volatile__("" ::: "memory");
#pragma unroll
        for (int i = 0; i < G; ++i) sB[i] += 512u * static_cast<unsigned>(G);
    }

    // Odd burst count: buffer A still holds the last complete burst.
    if (bursts & 1) wmma_burst<G>(acc, aA, bA);

    if (tail0 < KT) {
        v2i aT[4], bT[2];
        unsigned soff = 256u * static_cast<unsigned>(tail0);
        for (int kt = tail0; kt < KT; ++kt) {
            load_tile(ra, rb, vofs, soff, aT, bT);
            wmma_tile(acc, aT, bT);
            soff += 256u;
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

// Bring-up aid, not part of the GEMM interface: copies 8 bytes per lane through
// the same descriptor encoding the kernel uses, so the flag word can be proved
// on a card (src must hold at least byte_offset + 8*32 bytes). dst gets the 256
// bytes back; identical bytes mean the descriptor is right.
__global__ void emu_gemm2_rsrc_check(const int8_t* __restrict__ src,
                                     int8_t* __restrict__ dst,
                                     unsigned long long bytes,
                                     unsigned byte_offset) {
    const unsigned lane = threadIdx.x & 31;
    const emu_gemm2_detail::rsrc_t rsrc = emu_gemm2_detail::make_rsrc(src, bytes);
    const v2i v = emu_gemm2_detail::load_frag(rsrc, 8u * lane, byte_offset);
    *reinterpret_cast<emu_gemm2_detail::v2u*>(dst + 8u * lane) =
        __builtin_bit_cast(emu_gemm2_detail::v2u, v);
}

template <int G>
inline void emu_gemm_res2_launch(const int8_t* Apack,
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
    emu_gemm_res2<G><<<grid, 256, 0, stream>>>(
        Apack, Bpack, Cres, M, N, K, d_moduli, d_pow16, d_inv_m);
}

inline bool emu_gemm_res2_dispatch(int G,
                                   const int8_t* Apack,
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
    if (G == 2) {
        emu_gemm_res2_launch<2>(
            Apack, Bpack, Cres, M, N, K, n_moduli, d_moduli, d_pow16, d_inv_m, stream);
        return true;
    }
    if (G == 4) {
        emu_gemm_res2_launch<4>(
            Apack, Bpack, Cres, M, N, K, n_moduli, d_moduli, d_pow16, d_inv_m, stream);
        return true;
    }
    return false;
}
