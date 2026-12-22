
// ---- host and kernel driver ----
// R: 0 f16 WMMA reader, 1 fp8 WMMA reader, 2 VALU reader. FILL: 0 none (NT test waves), 1 WMMA stream wave on the same SIMD (NT filler waves; wave w and w+2 share a SIMD, see src/study/simd_map.hip), 1 WMMA stream wave on the same SIMD, 2 FMA stream wave.
template <int R, int LD, int MODE, int FILL>
__global__ __launch_bounds__(256) void wk(uint32_t * cnt, uint32_t * info, const uint32_t * gtab, int cs, int reps, int fill_iters, int salt, int nt, uint32_t old, uint32_t bb, uint32_t expect_old, uint32_t expect_new) {
    __shared__ uint32_t ltab[128];
    const int tid = threadIdx.x, w = tid / 32, lane = tid % 32;
    uint32_t hw;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID1)" : "=s"(hw));
    if (blockIdx.x == 0 && lane == 0) info[w] = hw;
    const uint32_t newv = expect_new >> 0;  // placeholder to keep the signature stable
    (void) newv;
    for (int i = tid; i < 128; i += blockDim.x) ltab[i] = (R == 0) ? 0x40004000u : (R == 1) ? 0x40404040u : 0x40000000u;
    __syncthreads();
    if (w >= nt) {
        if (FILL == 1) {
            v8f a0 = {}, a1 = {}, a2 = {}, a3 = {}; v8h x = {}, y = {};
            for (int i = 0; i < fill_iters; ++i) {
                a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(x, y, a0);
                a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(x, y, a1);
                a2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(x, y, a2);
                a3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(x, y, a3);
            }
            if (a0[0] + a1[0] + a2[0] + a3[0] == 12345.f) cnt[7] = 1;
        } else if (FILL == 2) {
            float f0 = tid, f1 = tid + 1, f2 = tid + 2, f3 = tid + 3, f4 = tid + 4, f5 = tid + 5, f6 = tid + 6, f7 = tid + 7;
            for (int i = 0; i < fill_iters * 4; ++i) {
                f0 = __builtin_fmaf(f0, 1.0001f, 0.5f); f1 = __builtin_fmaf(f1, 1.0001f, 0.5f); f2 = __builtin_fmaf(f2, 1.0001f, 0.5f); f3 = __builtin_fmaf(f3, 1.0001f, 0.5f);
                f4 = __builtin_fmaf(f4, 1.0001f, 0.5f); f5 = __builtin_fmaf(f5, 1.0001f, 0.5f); f6 = __builtin_fmaf(f6, 1.0001f, 0.5f); f7 = __builtin_fmaf(f7, 1.0001f, 0.5f);
            }
            if (f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 == 12345.f) cnt[7] = 1;
        }
        return;
    }
    const uint32_t go0 = 16u * lane, la = (uint32_t) (uintptr_t) &ltab[0] + 16u * lane;
    uint32_t bad0 = 0, bad1 = 0;
    for (int r = 0; r < reps; ++r) {
        uint32_t r0 = 0, r1 = 0;
        const uint32_t go = go0 + (LD == 2 ? ((((uint32_t) blockIdx.x * 977u + (uint32_t) r * 131u + (uint32_t) salt * 7919u) & 65535u) << 12) : 0u);
        if (R == 0) tc_F16<LD, MODE>(cs, old, bb, go, la, gtab, r0, r1);
        if (R == 1) tc_FP8<LD, MODE>(cs, old, bb, go, la, gtab, r0, r1);
        if (R == 2) tc_VALU<LD, MODE>(cs, old, bb, go, la, gtab, r0, r1);
        bad0 += (r0 != expect_old);
        bad1 += (r1 != expect_new);
    }
    atomicAdd(&cnt[0], bad0); atomicAdd(&cnt[1], bad1); atomicAdd(&cnt[2], (uint32_t) reps);
}

int main(int argc, char ** argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 300, launches = argc > 2 ? atoi(argv[2]) : 4, blocks = argc > 3 ? atoi(argv[3]) : 64;
    int only_r = argc > 4 ? atoi(argv[4]) : -1, ld0 = argc > 5 ? atoi(argv[5]) : 0, nld = argc > 6 ? atoi(argv[6]) : 2, nt = argc > 7 ? atoi(argv[7]) : 2;  // nt test waves per block: 2 = one per SIMD (default), 4 = two per SIMD (what N11 sweep1-3 used)
    std::vector<uint32_t> h((size_t) 64 * 1024 * 1024);
    uint32_t *g, *cnt, *info;
    CHECK(hipMalloc(&g, h.size() * 4)); CHECK(hipMalloc(&cnt, 64)); CHECK(hipMalloc(&info, 256));
    struct RT { const char * name; uint32_t old, nw, bb, eo, en; } rt[3] = {{"f16 WMMA", 0x3c003c00u, 0x40004000u, 0x3c003c00u, 0x41800000u, 0x42000000u},
                                                                          {"fp8 WMMA", 0x38383838u, 0x40404040u, 0x38383838u, 0x41800000u, 0x42000000u},
                                                                          {"VALU fma", 0x3f800000u, 0x40000000u, 0x00000000u, 0x3f800000u, 0x40000000u}};
    const char * fname[3] = {nt == 2 ? "alone (1 test wave/SIMD)" : "alone (2 test waves/SIMD)", nt == 2 ? "+ 1 WMMA-stream wave on the same SIMD" : "+ 2 WMMA-stream waves on the same SIMD", nt == 2 ? "+ 1 FMA-stream wave on the same SIMD" : "+ 2 FMA-stream waves on the same SIMD"};
    for (int R = 0; R < 3; ++R) {
        if (only_r >= 0 && R != only_r) continue;
        for (size_t i = 0; i < h.size(); ++i) h[i] = rt[R].nw;
        CHECK(hipMemcpy(g, h.data(), h.size() * 4, hipMemcpyHostToDevice));
        for (int LD = ld0; LD < ld0 + nld; ++LD)
            for (int FILL = 0; FILL < 3; ++FILL)
                for (int MODE = 0; MODE <= 2; MODE += 2) {
                    std::printf("\nREADER %s, load %s, %s, mode %d\n  D\\P/guard: fraction of reps where the reader saw the NEW value (or wrong), control wrong\n", rt[R].name, LD == 1 ? "ds_load_b128" : LD == 2 ? "global_load_b128 (cold, far pages)" : "global_load_b128", fname[FILL], MODE);
                    for (int cs = 0; cs < NCELLS; ++cs) {
                        unsigned long long b0 = 0, b1 = 0, tot = 0;
                        for (int l = 0; l < launches; ++l) {
                            CHECK(hipMemset(cnt, 0, 64));
                            dim3 gr(blocks), bl(FILL ? 64 * nt : 32 * nt);
                            const int fi = 40000;
#define LAUNCH(RR, LL, MM, FF) hipLaunchKernelGGL((wk<RR, LL, MM, FF>), gr, bl, 0, 0, cnt, info, g, cs, reps, fi, l, nt, rt[R].old, rt[R].bb, rt[R].eo, rt[R].en)
#define BYF(RR, LL, MM) do { if (FILL == 0) LAUNCH(RR, LL, MM, 0); else if (FILL == 1) LAUNCH(RR, LL, MM, 1); else LAUNCH(RR, LL, MM, 2); } while (0)
#define BYM(RR, LL) do { if (MODE == 0) BYF(RR, LL, 0); else BYF(RR, LL, 2); } while (0)
#define BYL(RR) do { if (LD == 0) BYM(RR, 0); else if (LD == 1) BYM(RR, 1); else BYM(RR, 2); } while (0)
                            if (R == 0) BYL(0); else if (R == 1) BYL(1); else BYL(2);
                            CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize());
                            uint32_t c[16]; CHECK(hipMemcpy(c, cnt, 64, hipMemcpyDeviceToHost));
                            b0 += c[0]; b1 += c[1]; tot += c[2];
                        }
                        // tot counts reps per lane summed over lanes (each lane adds reps): c[2] = reps * lanes * waves
                        std::printf("  D=%2d P=%d guard=%-24s : reader %8.4f %%   control %8.4f %%   (n=%llu)\n", CELLS[cs].d, CELLS[cs].p, CELLS[cs].g, 100.0 * b0 / (double) tot, 100.0 * b1 / (double) tot, tot);
                    }
                    std::fflush(stdout);
                }
    }
    unsigned hwid[8]; CHECK(hipMemcpy(hwid, info, 32, hipMemcpyDeviceToHost));
    return 0;
}
