// Why-no-coissue step 3: while one wave's WMMA chain runs on a SIMD, which kinds of work from a second wave on the
// same SIMD still make progress? matrix-timing.md item 9 showed that a younger FMA wave makes almost none. If the
// SIMD's arbiter simply picks no other wave while a WMMA occupies the vector pipe, every kind of work stalls; if it
// keeps picking other waves and only the vector-ALU path is busy, scalar, LDS and memory work from the other wave
// proceed, and only VALU-class work waits.
//
// Placement as in left_prio.hip: one 1024-thread group built with -mcumode sits on one CU, 16 waves on each SIMD;
// each wave takes a rank on its SIMD with an LDS atomic; ranks below nact run, the rest end after one barrier. The
// wave that takes rank 0 is INFERRED to be the older one (left_prio verified the age rule with s_setprio).
// Roles (4 bits each): r_simd0 / r_simd1 hold one nibble per rank, rank 0 in the low nibble.
//
// Every role's timed loop is one asm statement: SHADER_CYCLES_LO of the wave's SIMD, n iterations of its body, the
// counter again. Both waves of a pair sit on one SIMD and read the same counter, so their regions compare directly.
// Per pair: cycles per op of each wave, overlap (intersection / shorter region) and "share": the other wave's work
// done inside the matrix wave's region, in units of what it would do alone in that time (1 = runs as if alone, 0 = no
// progress). share assumes the other wave runs at its alone rate outside the matrix region.
//
// Usage: coissue_pair [--break]
//        coissue_pair --one <role of rank 0> <role of rank 1> [iterations]   (for a thread trace: one launch with two groups
//        per CU, so the traced CU holds one; every SIMD runs the pair; role names as printed, e.g. wmma_f16 v_fma_f32; default 4 iterations)
// Known answers judged (exit 1 if the VERDICT fails): each judged role alone (FP16 WMMA 16.0, FP8 WMMA 8.0, FMA 1.0
// plus loop, v_exp_f32 4.0); FP16 WMMA older + FMA younger: share below 0.15 (item 9); FMA on the other SIMD of the
// CU beside a matrix wave: share above 0.85 (positive control: two SIMDs are independent). --break expects share
// above 0.85 for the same-SIMD FMA pair, so the verdict must FAIL. The other roles are reported, not judged.
#include "../harness.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#define R4(x) x x x x
#define R16(x) R4(R4(x))
#define MM_F16 "v_wmma_f32_16x16x16_f16 v[16:23], v[48:51], v[52:55], v[16:23]\n"
#define MM_FP8 "v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]\n"
#define FMA8                                                                                                       \
    "v_fma_f32 v56, v56, v64, v65\nv_fma_f32 v57, v57, v64, v65\nv_fma_f32 v58, v58, v64, v65\n"                   \
    "v_fma_f32 v59, v59, v64, v65\nv_fma_f32 v60, v60, v64, v65\nv_fma_f32 v61, v61, v64, v65\n"                   \
    "v_fma_f32 v62, v62, v64, v65\nv_fma_f32 v63, v63, v64, v65\n"
#define VMOV8                                                                                                      \
    "v_mov_b32 v56, v64\nv_mov_b32 v57, v64\nv_mov_b32 v58, v64\nv_mov_b32 v59, v64\n"                             \
    "v_mov_b32 v60, v64\nv_mov_b32 v61, v64\nv_mov_b32 v62, v64\nv_mov_b32 v63, v64\n"
#define EXP8                                                                                                       \
    "v_exp_f32 v56, v56\nv_exp_f32 v57, v57\nv_exp_f32 v58, v58\nv_exp_f32 v59, v59\n"                             \
    "v_exp_f32 v60, v60\nv_exp_f32 v61, v61\nv_exp_f32 v62, v62\nv_exp_f32 v63, v63\n"
// two FMAs per instruction: X even destination, Y odd; src0 banks 0 and 2, src1 banks 1 and 3
#define DUAL4                                                                                                      \
    "v_dual_fmac_f32 v56, v64, v65 :: v_dual_fmac_f32 v57, v66, v67\n"                                             \
    "v_dual_fmac_f32 v58, v64, v65 :: v_dual_fmac_f32 v59, v66, v67\n"                                             \
    "v_dual_fmac_f32 v60, v64, v65 :: v_dual_fmac_f32 v61, v66, v67\n"                                             \
    "v_dual_fmac_f32 v62, v64, v65 :: v_dual_fmac_f32 v63, v66, v67\n"
#define VCMP8 R4("v_cmp_gt_f32 vcc_lo, v56, v64\nv_cmp_gt_f32 vcc_lo, v57, v64\n")
#define SALU8                                                                                                      \
    "s_add_co_u32 s40, s40, 1\ns_add_co_u32 s41, s41, 1\ns_add_co_u32 s42, s42, 1\ns_add_co_u32 s43, s43, 1\n"     \
    "s_add_co_u32 s44, s44, 1\ns_add_co_u32 s45, s45, 1\ns_add_co_u32 s46, s46, 1\ns_add_co_u32 s47, s47, 1\n"
#define LDS16                                                                                                      \
    "ds_load_b32 v56, %[la]\nds_load_b32 v57, %[la] offset:128\nds_load_b32 v58, %[la] offset:256\n"               \
    "ds_load_b32 v59, %[la] offset:384\nds_load_b32 v60, %[la]\nds_load_b32 v61, %[la] offset:128\n"               \
    "ds_load_b32 v62, %[la] offset:256\nds_load_b32 v63, %[la] offset:384\n"                                       \
    "ds_load_b32 v68, %[la]\nds_load_b32 v69, %[la] offset:128\nds_load_b32 v70, %[la] offset:256\n"               \
    "ds_load_b32 v71, %[la] offset:384\nds_load_b32 v72, %[la]\nds_load_b32 v73, %[la] offset:128\n"               \
    "ds_load_b32 v74, %[la] offset:256\nds_load_b32 v75, %[la] offset:384\ns_wait_dscnt 0\n"
#define VMEM16                                                                                                     \
    "global_load_b32 v56, %[vo], %[gp]\nglobal_load_b32 v57, %[vo], %[gp] offset:128\n"                            \
    "global_load_b32 v58, %[vo], %[gp] offset:256\nglobal_load_b32 v59, %[vo], %[gp] offset:384\n"                 \
    "global_load_b32 v60, %[vo], %[gp]\nglobal_load_b32 v61, %[vo], %[gp] offset:128\n"                            \
    "global_load_b32 v62, %[vo], %[gp] offset:256\nglobal_load_b32 v63, %[vo], %[gp] offset:384\n"                 \
    "global_load_b32 v68, %[vo], %[gp]\nglobal_load_b32 v69, %[vo], %[gp] offset:128\n"                            \
    "global_load_b32 v70, %[vo], %[gp] offset:256\nglobal_load_b32 v71, %[vo], %[gp] offset:384\n"                 \
    "global_load_b32 v72, %[vo], %[gp]\nglobal_load_b32 v73, %[vo], %[gp] offset:128\n"                            \
    "global_load_b32 v74, %[vo], %[gp] offset:256\nglobal_load_b32 v75, %[vo], %[gp] offset:384\n"                 \
    "s_wait_loadcnt 0\n"

// Operands every role carries: the matrix registers, the LDS and global addresses; v56..v75 and s40..s47 are scratch.
#define INIT                                                                                                       \
    "v_mov_b32 v56, 1.0\nv_mov_b32 v57, 1.0\nv_mov_b32 v58, 1.0\nv_mov_b32 v59, 1.0\n"                             \
    "v_mov_b32 v60, 1.0\nv_mov_b32 v61, 1.0\nv_mov_b32 v62, 1.0\nv_mov_b32 v63, 1.0\n"                             \
    "v_mov_b32 v64, 0.999\nv_mov_b32 v65, 0.001\nv_mov_b32 v66, 0.998\nv_mov_b32 v67, 0.002\n"                     \
    "s_mov_b32 s40, 0\ns_mov_b32 s41, 0\ns_mov_b32 s42, 0\ns_mov_b32 s43, 0\n"                                     \
    "s_mov_b32 s44, 0\ns_mov_b32 s45, 0\ns_mov_b32 s46, 0\ns_mov_b32 s47, 0\n"
#define TIMED(BODY)                                                                                                \
    asm volatile(INIT "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES_LO)\n"                                       \
                      "s_mov_b32 %[cnt], %[n]\n"                                                                   \
                      "2:\n" BODY "s_add_co_i32 %[cnt], %[cnt], -1\n"                                              \
                      "s_cmp_lg_u32 %[cnt], 0\n"                                                                   \
                      "s_cbranch_scc1 2b\n"                                                                        \
                      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES_LO)\n"                                       \
                 : [t0] "=&s"(t0), [t1] "=&s"(t1), [cnt] "=&s"(cnt), "+{v[16:23]}"(d)                              \
                 : [n] "s"(n), "{v[48:51]}"(a), "{v[52:55]}"(b), [la] "v"(la), [vo] "v"(vo), [gp] "s"(gp)          \
                 : "scc", "vcc", "memory", "v56", "v57", "v58", "v59", "v60", "v61", "v62", "v63", "v64", "v65",   \
                   "v66", "v67", "v68", "v69", "v70", "v71", "v72", "v73", "v74", "v75", "s40", "s41", "s42",      \
                   "s43", "s44", "s45", "s46", "s47")

enum Role { MMF16, MMFP8, FMA, VNOP, VMOV, EXP, DUAL, VCMP, SALU, LDS, VMEM, NROLES };
static const char * const ROLE_NAME[NROLES] = {"wmma_f16", "wmma_fp8", "v_fma_f32", "v_nop", "v_mov_b32", "v_exp_f32",
                                               "v_dual_fmac", "v_cmp_f32", "s_add_co_u32", "ds_load_b32", "global_load_b32"};
// instructions per loop iteration (a dual instruction counts once; LDS and VMEM bodies count their loads)
static const int ROLE_OPS[NROLES] = {64, 64, 256, 256, 256, 256, 128, 256, 256, 64, 64};

typedef float v8f __attribute__((ext_vector_type(8)));
typedef int v4i __attribute__((ext_vector_type(4)));

// out per wave (8 words): HW_ID1, rank, running, role, t0, t1
extern "C" __global__ __launch_bounds__(1024) void pair_k(uint32_t * out, const uint32_t * gbuf, uint32_t r_simd0, uint32_t r_simd1,
                                                          int nact, const int * n_role) {
    __shared__ int slots[2];
    __shared__ uint32_t lbuf[256];
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (threadIdx.x < 2) {
        slots[threadIdx.x] = 0;
    }
    if (threadIdx.x < 256) {
        lbuf[threadIdx.x] = threadIdx.x;
    }
    __syncthreads();
    uint32_t hw;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID1)" : "=s"(hw));
    const int simd = (hw >> 9) & 1;
    int rank = 0;
    if (lane == 0) {
        rank = atomicAdd(&slots[simd], 1);
    }
    rank = __builtin_amdgcn_readfirstlane(rank);
    __syncthreads();
    const bool on = rank < nact;
    const int role = (int) (((simd ? r_simd1 : r_simd0) >> (4 * rank)) & 15);
    if (lane == 0) {
        out[w * 8 + 0] = hw;
        out[w * 8 + 1] = rank;
        out[w * 8 + 2] = on && role < NROLES;
        out[w * 8 + 3] = role;
    }
    if (!on || role >= NROLES) {
        return;
    }
    v8f d = {};
    v4i a = {0x3c003c00 + lane, 0x3c003c00, 0x3c003c00, 0x3c003c00}, b = {0x38003800, 0x38003800 - lane, 0x38003800, 0x38003800};
    const uint32_t la = (uint32_t) (uintptr_t) &lbuf[lane];
    const uint32_t vo = 4u * lane;
    const uint32_t * gp = gbuf;
    const int n = __builtin_amdgcn_readfirstlane(n_role[role]);
    uint32_t t0, t1, cnt;
    switch (role) {
        case MMF16: TIMED(R16(MM_F16) R16(MM_F16) R16(MM_F16) R16(MM_F16)); break;
        case MMFP8: TIMED(R16(MM_FP8) R16(MM_FP8) R16(MM_FP8) R16(MM_FP8)); break;
        case FMA: TIMED(R16(FMA8) R16(FMA8)); break;
        case VNOP: TIMED(R16(R16("v_nop\n"))); break;
        case VMOV: TIMED(R16(VMOV8) R16(VMOV8)); break;
        case EXP: TIMED(R16(EXP8) R16(EXP8)); break;
        case DUAL: TIMED(R16(DUAL4) R16(DUAL4)); break;
        case VCMP: TIMED(R16(VCMP8) R16(VCMP8)); break;
        case SALU: TIMED(R16(SALU8) R16(SALU8)); break;
        case LDS: TIMED(LDS16 LDS16 LDS16 LDS16); break;
        case VMEM: TIMED(VMEM16 VMEM16 VMEM16 VMEM16); break;
    }
    if (lane == 0) {
        out[w * 8 + 4] = t0;
        out[w * 8 + 5] = t1;
    }
    float s = 0;
    for (int i = 0; i < 8; ++i) {
        s += d[i];
    }
    if (s == 1.2345f) {
        out[1023] = 1;
    }
}

struct Wave {
    int simd, rank, role;
    uint32_t t0, t1;
};

struct Ctx {
    uint32_t *dout, *gbuf;
    int * dn;
    int n[NROLES];
    double alone[NROLES];  // cycles per op alone
};

static std::vector<Wave> launch(Ctx & c, uint32_t r0, uint32_t r1, int nact, int groups = 1) {
    CHECK(hipMemset(c.dout, 0, 1024 * 4));
    CHECK(hipMemcpy(c.dn, c.n, sizeof c.n, hipMemcpyHostToDevice));
    hipLaunchKernelGGL(pair_k, dim3(groups), dim3(1024), 0, 0, c.dout, c.gbuf, r0, r1, nact, c.dn);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    std::vector<uint32_t> o(1024);
    CHECK(hipMemcpy(o.data(), c.dout, 1024 * 4, hipMemcpyDeviceToHost));
    std::vector<Wave> ws;
    for (int w = 0; w < 32; ++w) {
        if (o[w * 8 + 2]) {
            ws.push_back({(int) ((o[w * 8] >> 9) & 1), (int) o[w * 8 + 1], (int) o[w * 8 + 3], o[w * 8 + 4], o[w * 8 + 5]});
        }
    }
    return ws;
}

static double med(std::vector<double> v) {
    if (v.empty()) {
        return NAN;
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static double cpo(const Ctx & c, const Wave & w) {
    return (double) (uint32_t) (w.t1 - w.t0) / ((double) c.n[w.role] * ROLE_OPS[w.role]);
}

// alone: one wave of the role on each SIMD
static double calibrate(Ctx & c, int role, int launches) {
    std::vector<double> v;
    for (int l = 0; l < launches; ++l) {
        for (const Wave & w : launch(c, (uint32_t) role, (uint32_t) role, 1)) {
            v.push_back(cpo(c, w));
        }
    }
    return med(v);
}

struct PairRes {
    double cpo0, cpo1, ovl, s1in0, s0in1;  // rank 0 and rank 1 waves; share of one wave's work inside the other's region
    int pairs;
};

// share of wave x's work done inside region [y0, y1], in units of what x does alone in that time (x runs at its alone
// rate outside the region; x0, x1 relative to the same origin)
static double share_in(const Ctx & c, int role_x, double x0, double x1, double y0, double y1) {
    const double inter = std::max(0.0, std::min(x1, y1) - std::max(x0, y0));
    const double t_alone = c.alone[role_x] * c.n[role_x] * ROLE_OPS[role_x];
    const double outside = std::max(0.0, x1 - y1) + std::max(0.0, y0 - x0);
    return inter > 0 ? std::clamp((t_alone - outside) / inter, -1.0, 2.0) : NAN;
}

// Two waves on each SIMD: rank 0 (older) runs role r0, rank 1 runs role r1.
static PairRes run_pair(Ctx & c, int r0, int r1, int launches) {
    const uint32_t r = (uint32_t) (r0 | r1 << 4);
    std::vector<double> v0, v1, vov, vs10, vs01;
    int pairs = 0;
    for (int l = 0; l < launches; ++l) {
        const std::vector<Wave> ws = launch(c, r, r, 2);
        for (int s = 0; s < 2; ++s) {
            const Wave *w0 = nullptr, *w1 = nullptr;
            for (const Wave & w : ws) {
                if (w.simd == s) {
                    (w.rank == 0 ? w0 : w1) = &w;
                }
            }
            if (!w0 || !w1) {
                continue;
            }
            // regions relative to the rank 0 wave's start (one SIMD counter, wrap-safe)
            const double a0 = 0, a1 = (uint32_t) (w0->t1 - w0->t0);
            const double b0 = (double) (int32_t) (w1->t0 - w0->t0), b1 = (double) (int32_t) (w1->t1 - w0->t0);
            const double inter = std::max(0.0, std::min(a1, b1) - std::max(a0, b0));
            v0.push_back(cpo(c, *w0));
            v1.push_back(cpo(c, *w1));
            vov.push_back(inter / std::min(a1 - a0, b1 - b0));
            vs10.push_back(share_in(c, r1, b0, b1, a0, a1));
            vs01.push_back(share_in(c, r0, a0, a1, b0, b1));
            ++pairs;
        }
    }
    return {med(v0), med(v1), med(vov), med(vs10), med(vs01), pairs};
}

// Positive control: the matrix role alone on SIMD 0, the other role alone on SIMD 1 of the same CU.
static PairRes run_split(Ctx & c, int mm, int oth, int launches) {
    std::vector<double> vm, vo;
    int pairs = 0;
    for (int l = 0; l < launches; ++l) {
        const std::vector<Wave> ws = launch(c, (uint32_t) mm, (uint32_t) oth, 1);
        const Wave *wm = nullptr, *wo = nullptr;
        for (const Wave & w : ws) {
            (w.simd == 0 ? wm : wo) = &w;
        }
        if (!wm || !wo) {
            continue;
        }
        vm.push_back(cpo(c, *wm));
        vo.push_back(cpo(c, *wo));
        ++pairs;
    }
    // the SIMDs' counters are not comparable, so share is the alone rate over the measured rate
    const double o = med(vo);
    return {med(vm), o, NAN, c.alone[oth] / o, NAN, pairs};
}

int main(int argc, char ** argv) {
    bool brk = false;
    for (int i = 1; i < argc; ++i) {
        brk = brk || std::string(argv[i]) == "--break";
    }
    const hipDeviceProp_t prop = require_arch();
    std::printf("device %s (%s)%s\n", prop.name, prop.gcnArchName, brk ? ", BREAK" : "");
    Ctx c{};
    CHECK(hipMalloc(&c.dout, 1024 * 4));
    CHECK(hipMalloc(&c.gbuf, 4096));
    CHECK(hipMemset(c.gbuf, 0, 4096));
    CHECK(hipMalloc(&c.dn, sizeof c.n));
    for (int i = 1; i + 2 < argc; ++i) {
        if (std::string(argv[i]) == "--one") {
            auto find = [](const char * name) {
                for (int r = 0; r < NROLES; ++r) {
                    if (std::string(name) == ROLE_NAME[r]) {
                        return r;
                    }
                }
                std::fprintf(stderr, "unknown role %s\n", name);
                std::exit(2);
            };
            const int r0 = find(argv[i + 1]), r1 = find(argv[i + 2]);
            std::fill(c.n, c.n + NROLES, i + 3 < argc ? std::atoi(argv[i + 3]) : 4);
            const std::vector<Wave> ws = launch(c, (uint32_t) (r0 | r1 << 4), (uint32_t) (r0 | r1 << 4), 2, 2 * prop.multiProcessorCount);
            std::printf("RESULT one %s + %s: %zu waves ran in group 0\n", ROLE_NAME[r0], ROLE_NAME[r1], ws.size());
            return 0;
        }
    }
    const int launches = 15;
    // 1. alone: first with 4 iterations to learn the rate, then sized to about 16,000 cycles per region
    bool ok = true;
    std::string text;
    int sized[NROLES];
    std::fill(c.n, c.n + NROLES, 4);
    for (int r = 0; r < NROLES; ++r) {
        const double first = calibrate(c, r, 3);
        sized[r] = std::max(4, (int) std::lround(16000.0 / (first * ROLE_OPS[r])));
    }
    std::copy(sized, sized + NROLES, c.n);
    for (int r = 0; r < NROLES; ++r) {
        c.alone[r] = calibrate(c, r, launches);
        std::printf("RESULT alone %-16s n %4d cycles/op %.3f region %.0f cycles\n", ROLE_NAME[r], c.n[r], c.alone[r],
                    c.alone[r] * c.n[r] * ROLE_OPS[r]);
    }
    auto near = [](double v, double want, double tol) { return std::abs(v - want) < tol; };
    const bool cal = near(c.alone[MMF16], 16.0, 0.6) && near(c.alone[MMFP8], 8.0, 0.4) && near(c.alone[FMA], 1.0, 0.15) &&
                     near(c.alone[EXP], 4.0, 0.3);
    ok = ok && cal;
    if (!cal) {
        text += "calibration off; ";
    }
    // 2. same SIMD, both orders, every other role beside FP16 and FP8 matrix chains
    const int others[] = {FMA, VNOP, VMOV, EXP, DUAL, VCMP, SALU, LDS, VMEM};
    for (int mm : {MMF16, MMFP8}) {
        for (int oth : others) {
            for (bool mm_older : {true, false}) {
                const PairRes p = mm_older ? run_pair(c, mm, oth, launches) : run_pair(c, oth, mm, launches);
                const double mcpo = mm_older ? p.cpo0 : p.cpo1, ocpo = mm_older ? p.cpo1 : p.cpo0;
                const double share = mm_older ? p.s1in0 : p.s0in1;
                std::printf("RESULT pair %-8s + %-16s older %-6s pairs %2d | matrix cycles/op %7.3f (alone %.3f) | other "
                            "cycles/op %7.3f (alone %.3f) | overlap %.2f | other's share in matrix region %.2f\n",
                            ROLE_NAME[mm], ROLE_NAME[oth], mm_older ? "matrix" : "other", p.pairs, mcpo, c.alone[mm], ocpo,
                            c.alone[oth], p.ovl, share);
                if (mm == MMF16 && oth == FMA && mm_older) {
                    const bool good = brk ? share > 0.85 : share < 0.15;
                    ok = ok && good && p.pairs >= launches;
                    char buf[128];
                    std::snprintf(buf, sizeof buf, "same SIMD FP16+FMA share %.2f%s; ", share, good ? "" : " NOT as expected");
                    text += buf;
                }
            }
        }
    }
    // 2b. no matrix wave: how two waves of other kinds share one SIMD's issue (both orders)
    const int plain[][2] = {{FMA, FMA}, {SALU, SALU}, {SALU, FMA}, {FMA, SALU}, {EXP, FMA}, {FMA, EXP}, {LDS, FMA},
                            {FMA, LDS}, {VCMP, SALU}, {SALU, VCMP}, {DUAL, SALU}, {SALU, DUAL}};
    for (const auto & pr : plain) {
        const PairRes p = run_pair(c, pr[0], pr[1], launches);
        std::printf("RESULT plain older %-16s (cycles/op %.3f, alone %.3f) + younger %-16s (cycles/op %.3f, alone %.3f) pairs %2d "
                    "| overlap %.2f | younger's share in older region %.2f | older's share in younger region %.2f\n",
                    ROLE_NAME[pr[0]], p.cpo0, c.alone[pr[0]], ROLE_NAME[pr[1]], p.cpo1, c.alone[pr[1]], p.pairs, p.ovl, p.s1in0, p.s0in1);
    }
    // 3. positive control and the other roles on the other SIMD
    for (int oth : others) {
        const PairRes p = run_split(c, MMF16, oth, launches);
        std::printf("RESULT split wmma_f16 on SIMD 0 + %-16s on SIMD 1 launches %2d | matrix cycles/op %7.3f | other cycles/op "
                    "%7.3f (alone %.3f) | share %.2f\n",
                    ROLE_NAME[oth], p.pairs, p.cpo0, p.cpo1, c.alone[oth], p.s1in0);
        if (oth == FMA) {
            const bool good = p.s1in0 > 0.85 && p.pairs >= launches;
            ok = ok && good;
            char buf[128];
            std::snprintf(buf, sizeof buf, "other-SIMD FMA share %.2f%s", p.s1in0, good ? "" : " NOT as expected");
            text += buf;
        }
    }
    std::printf("VERDICT coissue_pair: %s %s%s\n", ok ? "PASS" : "FAIL", text.c_str(), brk ? " (broken on purpose)" : "");
    return ok ? 0 : 1;
}
