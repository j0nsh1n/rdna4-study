// N8: which dependencies does the hardware still check in WAVE_SCHED_MODE 2 ("expert scheduling")?
// Each test is one asm statement: [set mode 2] setup, 64+ cycles of s_nop (so the setup is complete), optional busy memory
// traffic, THEN the tested sequence with no wait between producer and consumer, then waits and an s_nop drain, [set mode 0].
// The same body runs with and without the mode change. The result is compared with the known answer on the host side of the
// statement (normal compiled code, outside the mode-2 region). "bad" = lanes with a wrong result out of all lanes x reps.
// Usage: hazard_mode2 [reps]
#include "../harness.h"

#include <cstring>
#include <string>
#include <vector>

#define MV8(A, B, C, D, E, F, G, H, SRC)                                                                          \
    "v_mov_b32 v" #A ", " SRC "\nv_mov_b32 v" #B ", " SRC "\nv_mov_b32 v" #C ", " SRC "\nv_mov_b32 v" #D ", " SRC "\n" \
    "v_mov_b32 v" #E ", " SRC "\nv_mov_b32 v" #F ", " SRC "\nv_mov_b32 v" #G ", " SRC "\nv_mov_b32 v" #H ", " SRC "\n"
#define DELAY "s_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\n"
#define SETUP_ADDR                                                                                                 \
    "v_mov_b32 v10, %[sd]\nv_mov_b32 v11, 0\nv_mov_b32 v12, 0\nv_mov_b32 v13, %[x]\nv_mov_b32 v14, %[ad]\n"      \
    "v_mov_b32 v15, %[gs]\n" MV8(16, 17, 18, 19, 20, 21, 22, 23, "%[ad]") MV8(24, 25, 26, 27, 28, 29, 30, 31, "%[sd]") \
        MV8(32, 33, 34, 35, 36, 37, 38, 39, "0")
#define SETUP_G2                                                                                                   \
    "v_mov_b32 v10, %[sd]\nv_mov_b32 v11, 0\nv_mov_b32 v12, 0\nv_mov_b32 v13, %[x]\nv_mov_b32 v14, %[ad]\n"      \
    "v_mov_b32 v15, %[go]\n" MV8(16, 17, 18, 19, 20, 21, 22, 23, "%[ad]") MV8(24, 25, 26, 27, 28, 29, 30, 31, "%[sd]") \
        MV8(32, 33, 34, 35, 36, 37, 38, 39, "0")
#define SETUP_GADDR                                                                                                \
    "v_mov_b32 v10, %[sd]\nv_mov_b32 v11, 0\nv_mov_b32 v12, 0\nv_mov_b32 v13, %[x]\nv_mov_b32 v14, %[ad]\n"      \
    "v_mov_b32 v15, %[gs]\n" MV8(16, 17, 18, 19, 20, 21, 22, 23, "%[go]") MV8(24, 25, 26, 27, 28, 29, 30, 31, "%[gs]") \
        MV8(32, 33, 34, 35, 36, 37, 38, 39, "0")
#define SETUP_DATA                                                                                                 \
    "v_mov_b32 v10, %[sd]\nv_mov_b32 v11, 0\nv_mov_b32 v12, 0\nv_mov_b32 v13, %[x]\nv_mov_b32 v14, %[ad]\n"      \
    "v_mov_b32 v15, %[gs]\n" MV8(16, 17, 18, 19, 20, 21, 22, 23, "0x40400000") MV8(24, 25, 26, 27, 28, 29, 30, 31, "0x40e00000") \
        MV8(32, 33, 34, 35, 36, 37, 38, 39, "0")
// SGPR / flag tests: v14 = per-lane address, v13 = lane id, s40.. stale values
#define SETUP_S                                                                                                    \
    "v_mov_b32 v10, %[sd]\nv_mov_b32 v11, 0\nv_mov_b32 v12, 0\nv_mov_b32 v13, %[lid]\nv_mov_b32 v14, %[ad]\n"    \
    "v_mov_b32 v15, %[go]\nv_mov_b32 v20, %[gl]\nv_mov_b32 v21, %[gh]\nv_mov_b32 v22, %[x]\n"                    \
    "s_mov_b32 s40, 0\ns_mov_b32 s41, 0\ns_mov_b32 s42, 0\ns_mov_b32 s43, 0\ns_mov_b32 s46, exec_lo\ns_mov_b32 vcc_lo, 0\n" \
    "s_mov_b32 s47, 1020\nv_readfirstlane_b32 s44, v20\ns_add_u32 s44, s44, 256\nv_readfirstlane_b32 s45, v21\n" \
    "v_readfirstlane_b32 s48, v20\ns_add_u32 s48, s48, 256\nv_readfirstlane_b32 s49, v21\n"
// WMMA operand tests: C v[16:23], D v[24:31], A v[32:35], B v[36:39]
#define SETUP_W(C0, A0)                                                                                            \
    "v_mov_b32 v10, %[sd]\nv_mov_b32 v11, 0\nv_mov_b32 v12, 0\nv_mov_b32 v13, %[lid]\nv_mov_b32 v14, %[ad]\n"    \
    "v_mov_b32 v15, %[go]\n" MV8(16, 17, 18, 19, 20, 21, 22, 23, C0) MV8(24, 25, 26, 27, 28, 29, 30, 31, "0x40e00000") \
        "v_mov_b32 v32, " A0 "\nv_mov_b32 v33, 0\nv_mov_b32 v34, 0\nv_mov_b32 v35, 0\n"                           \
        "v_mov_b32 v36, 0x3c003c00\nv_mov_b32 v37, 0x3c003c00\nv_mov_b32 v38, 0x3c003c00\nv_mov_b32 v39, 0x3c003c00\n"
#define BUSYMEM                                                                                                    \
    "global_load_b32 v40, %[go], %[gp]\nglobal_load_b32 v41, %[go], %[gp] offset:128\nglobal_load_b32 v42, %[go], %[gp] offset:256\n" \
    "global_load_b32 v43, %[go], %[gp] offset:384\nglobal_load_b32 v44, %[go], %[gp]\nglobal_load_b32 v45, %[go], %[gp] offset:128\n" \
    "ds_load_b32 v48, %[ad]\nds_load_b32 v49, %[ad]\nds_load_b32 v50, %[ad]\nds_load_b32 v51, %[ad]\n"
#define WMMA "v_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[16:23]\n"
#define SM2 "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2\n"
#define SM0 "s_nop 7\ns_nop 7\ns_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 0\n"
#define END "s_wait_loadcnt 0\ns_wait_dscnt 0\ns_wait_storecnt 0\n"
#define OUTS [res] "=&v"(res)
#define INS [ad] "v"(ad), [ad2] "v"(ad2), [sd] "v"(sd), [go] "v"(go), [gs] "v"(gsv), [so] "v"(so), [x] "v"(xv), [fad] "v"(fad), [gp] "s"(gp), [gp2] "s"(gp2), [lid] "v"(lid), [gl] "v"(glv), [gh] "v"(ghv)
#define CL "memory", "scc", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", \
           "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v48", "v49", "v50", "v51", "vcc", "s40", "s41", "s42", "s43", "s44", "s45", "s46", "s47", "s48", "s49", "s50", "s51"
#define RUN(SETUP, BODY)                                                                                           \
    do {                                                                                                           \
        if constexpr (MODE == 2) {                                                                                 \
            if constexpr (BUSY) {                                                                                  \
                asm volatile(SM2 SETUP DELAY BUSYMEM BODY END "v_mov_b32 %[res], v11\n" SM0 : OUTS : INS : CL);   \
            } else {                                                                                               \
                asm volatile(SM2 SETUP DELAY BODY END "v_mov_b32 %[res], v11\n" SM0 : OUTS : INS : CL);            \
            }                                                                                                      \
        } else {                                                                                                   \
            if constexpr (BUSY) {                                                                                  \
                asm volatile(SETUP DELAY BUSYMEM BODY END "v_mov_b32 %[res], v11\n" "s_nop 7\n" : OUTS : INS : CL); \
            } else {                                                                                               \
                asm volatile(SETUP DELAY BODY END "v_mov_b32 %[res], v11\n" "s_nop 7\n" : OUTS : INS : CL);        \
            }                                                                                                      \
        }                                                                                                          \
    } while (0)

#define RUN0(SETUP, BODY)                                                                                          \
    do { asm volatile(SETUP DELAY BODY END "v_mov_b32 %[res], v11\n" "s_nop 7\n" : OUTS : INS : CL); } while (0)
#define RUNG(SETUP, BODYG, BODYT)                                                                                  \
    do { RUN0(SETUP, BODYG); resg = res; RUN(SETUP, BODYT); } while (0)

enum Test { T_VALU_DS, T_VALU_GL, T_TRANS_DS, T_WMMA_DS, T_WMMA_GL, T_WMMA_STORE_DS, T_WMMA_STORE_GL, T_WAW_DS, T_WAW_GL, T_RAW_NOWAIT,
            T_RAW_WAIT, T_DSSTORE_DATA_WAR, T_GLSTORE_DATA_WAR, T_DSLOAD_ADDR_WAR, T_GLLOAD_ADDR_WAR, T_VALU_VALU, T_TRANS_VALU, T_WMMA_VALU, T_WMMA_WMMA,
            T_VCMP_SALU, T_RFL_SALU, T_RLANE_SALU, T_RFL_SLOAD, T_RFL_SBASE, T_RFL_BUFDESC, T_VCC_CNDMASK, T_VCC_BRANCH, T_CMPX_VALU,
            T_CMPX_STORE, T_DPP, T_EXP_WMMA_A, T_EXP_WMMA_C, T_WMMA_PERMLANE, T_WMMA_READLANE, T_LOAD_WMMA_WAIT, T_LOAD_WMMA_NOWAIT, T_GLOAD_WMMA_WAIT, T_NEG_EXP_A, T_NEG_EXP_C, T_NEG_PERMLANE, NTEST };
static const char * const TNAME[NTEST] = {"VALU writes v, ds_load uses v as address", "VALU writes v, global_load uses v as address",
    "v_exp+v_cvt write v, ds_load uses v as address", "WMMA writes D, ds_load uses D as address", "WMMA writes D, global_load uses D as address",
    "WMMA writes D, ds_store stores D", "WMMA writes D, global_store stores D", "WAW: ds_load writes v, VALU overwrites v (no wait)",
    "WAW: global_load writes v, VALU overwrites v (no wait)", "RAW: ds_load writes v, VALU reads v (no wait; expected wrong)",
    "RAW: same with s_wait_dscnt (expected right)", "WAR: ds_store reads v, VALU overwrites v", "WAR: global_store reads v, VALU overwrites v",
    "WAR: ds_load reads address v, VALU overwrites v", "WAR: global_load reads address v, VALU overwrites v",
    "RAW: VALU writes v, next VALU reads v (3 dependent v_add)", "RAW: v_exp writes v, v_cvt reads v", "RAW: WMMA writes D, v_mov reads D",
    "RAW: WMMA writes D, next WMMA reads D as C (then drain)",
    "VALU (v_cmp) writes SGPR, SALU reads it", "v_readfirstlane writes SGPR, SALU reads it", "v_readlane writes SGPR, SALU reads it",
    "v_readfirstlane writes SGPR, s_load uses it as offset", "v_readfirstlane writes SGPR pair, global_load uses it as base",
    "v_readfirstlane writes SGPR, buffer_load descriptor uses it", "v_cmp writes VCC, v_cndmask reads it", "v_cmp writes VCC, s_cbranch_vccz reads it",
    "v_cmpx writes EXEC, next VALU runs under it", "v_cmpx writes EXEC, global_store runs under it", "VALU writes v, DPP v_mov reads it (row_shr:1)",
    "v_exp writes v, WMMA reads it as A", "v_exp writes v, WMMA reads it as C", "WMMA writes D, v_permlane16 reads D", "WMMA writes D, v_readlane reads D",
    "ds_load writes A, s_wait_dscnt, WMMA reads A", "ds_load writes A, NO wait, WMMA reads A (expected wrong)", "global_load writes A, s_wait_loadcnt, WMMA reads A",
    "NEGATIVE CONTROL: no v_exp before WMMA (A), compared with the v_exp run (must be 100% wrong)", "NEGATIVE CONTROL: no v_exp (C)", "NEGATIVE CONTROL: no WMMA before v_permlane16"};

template <int T, int MODE, int BUSY>
__global__ __launch_bounds__(256) void hk(uint32_t * bad, const uint32_t * gbuf, uint32_t * gscr, int reps) {
    __shared__ uint32_t lbuf[256];
    __shared__ uint32_t lbuf2[256];
    const int tid = threadIdx.x;
    lbuf[tid] = 1000 + tid;
    lbuf2[tid] = 0;
    __syncthreads();
    uint32_t nbad = 0;
    const uint32_t * gp = gbuf;
    uint32_t * gp2 = gscr;
    for (int r = 0; r < reps; ++r) {
        const int idx = (tid * 7 + r) & 127;
        const uint32_t ad = (uint32_t) (uintptr_t) &lbuf[idx], sd = (uint32_t) (uintptr_t) &lbuf[255], ad2 = (uint32_t) (uintptr_t) &lbuf2[tid];
        const uint32_t go = 4u * idx, gsv = 4u * 255, so = 4u * (blockIdx.x * 256 + tid);
        const uint32_t xv = 0x1234567u + idx;
        const float fad = __log2f((float) (4 * idx) + 0.5f);
        (void) ad2; (void) so; (void) fad; (void) gp2; (void) go; (void) gsv;
        uint32_t res = 0, want = 0, resg = 0;
        const uint32_t lid = tid & 31, glv = (uint32_t) (uintptr_t) gbuf, ghv = (uint32_t) ((uintptr_t) gbuf >> 32);
        const uint32_t ad_prev = (uint32_t) (uintptr_t) &lbuf[(((tid - 1) * 7) + r) & 127];
        switch (T) {
            case T_VALU_DS: want = 1000 + idx;
                RUN(SETUP_ADDR, "v_add_nc_u32 v10, %[ad], 0\nds_load_b32 v11, v10\n"); break;
            case T_VALU_GL: want = 5000 + idx;
                RUN(SETUP_ADDR, "v_add_nc_u32 v15, %[go], 0\nglobal_load_b32 v11, v15, %[gp]\n"); break;
            case T_TRANS_DS: want = 1000 + idx;
                RUN(SETUP_ADDR, "v_exp_f32 v10, %[fad]\nv_cvt_u32_f32 v10, v10\nds_load_b32 v11, v10\n"); break;
            case T_WMMA_DS: want = 1000 + idx;
                RUN(SETUP_ADDR, WMMA "ds_load_b32 v11, v24\n"); break;
            case T_WMMA_GL: want = 5000 + idx;
                RUN(SETUP_GADDR, WMMA "global_load_b32 v11, v24, %[gp]\n"); break;
            case T_WMMA_STORE_DS: want = 0x40400000u;
                RUN(SETUP_DATA, WMMA "ds_store_b32 %[ad2], v24\ns_wait_dscnt 0\nds_load_b32 v11, %[ad2]\n"); break;
            case T_WMMA_STORE_GL: want = 0x40400000u;
                RUN(SETUP_DATA, WMMA "global_store_b32 %[so], v24, %[gp2]\ns_wait_storecnt 0\nglobal_load_b32 v11, %[so], %[gp2]\n"); break;
            case T_WAW_DS: want = 42;
                RUN(SETUP_ADDR, "ds_load_b32 v11, %[ad]\nv_mov_b32 v11, 42\n"); break;
            case T_WAW_GL: want = 42;
                RUN(SETUP_ADDR, "global_load_b32 v11, %[go], %[gp]\nv_mov_b32 v11, 42\n"); break;
            case T_RAW_NOWAIT: want = 1000 + idx + 1;
                RUN(SETUP_ADDR, "v_mov_b32 v11, 77\nds_load_b32 v11, %[ad]\nv_add_nc_u32 v12, v11, 1\ns_wait_dscnt 0\nv_mov_b32 v11, v12\n"); break;
            case T_RAW_WAIT: want = 1000 + idx + 1;
                RUN(SETUP_ADDR, "v_mov_b32 v11, 77\nds_load_b32 v11, %[ad]\ns_wait_dscnt 0\nv_add_nc_u32 v11, v11, 1\n"); break;
            case T_DSSTORE_DATA_WAR: want = xv;
                RUN(SETUP_ADDR, "ds_store_b32 %[ad2], v13\nv_mov_b32 v13, 0\ns_wait_dscnt 0\nds_load_b32 v11, %[ad2]\n"); break;
            case T_GLSTORE_DATA_WAR: want = xv;
                RUN(SETUP_ADDR, "global_store_b32 %[so], v13, %[gp2]\nv_mov_b32 v13, 0\ns_wait_storecnt 0\nglobal_load_b32 v11, %[so], %[gp2]\n"); break;
            case T_DSLOAD_ADDR_WAR: want = 1000 + idx;
                RUN(SETUP_ADDR, "ds_load_b32 v11, v14\nv_mov_b32 v14, %[sd]\n"); break;
            case T_GLLOAD_ADDR_WAR: want = 5000 + idx;
                RUN(SETUP_G2, "global_load_b32 v11, v15, %[gp]\nv_mov_b32 v15, %[gs]\n"); break;
            case T_VALU_VALU: want = ad + 3;
                RUN(SETUP_ADDR, "v_mov_b32 v11, %[ad]\nv_add_nc_u32 v11, v11, 1\nv_add_nc_u32 v11, v11, 1\nv_add_nc_u32 v11, v11, 1\n"); break;
            case T_TRANS_VALU: want = 4 * idx;
                RUN(SETUP_ADDR, "v_exp_f32 v12, %[fad]\nv_cvt_u32_f32 v11, v12\n"); break;
            case T_WMMA_VALU: want = 0x40400000u;
                RUN(SETUP_DATA, WMMA "v_mov_b32 v11, v24\n"); break;
            case T_WMMA_WMMA: want = 0x40400000u;
                RUN(SETUP_DATA, WMMA "v_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[24:31]\ns_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n"); break;
            case T_VCMP_SALU: want = 0xffffffffu;
                RUN(SETUP_S, "v_cmp_eq_u32_e64 s40, v14, v14\ns_mov_b32 s41, s40\nv_mov_b32 v11, s41\n"); break;
            case T_RFL_SALU: want = __builtin_amdgcn_readfirstlane(ad);
                RUN(SETUP_S, "v_readfirstlane_b32 s40, v14\ns_add_u32 s41, s40, 0\nv_mov_b32 v11, s41\n"); break;
            case T_RLANE_SALU: want = __builtin_amdgcn_readlane(ad, 5);
                RUN(SETUP_S, "v_readlane_b32 s40, v14, 5\ns_add_u32 s41, s40, 0\nv_mov_b32 v11, s41\n"); break;
            case T_RFL_SLOAD: want = 5000 + (__builtin_amdgcn_readfirstlane(go) >> 2);
                RUN(SETUP_S, "v_readfirstlane_b32 s47, v15\ns_load_b32 s42, %[gp], s47\ns_wait_kmcnt 0\nv_mov_b32 v11, s42\n"); break;
            case T_RFL_SBASE: want = 5000 + idx;
                RUN(SETUP_S, "v_readfirstlane_b32 s44, v20\nv_readfirstlane_b32 s45, v21\nglobal_load_b32 v11, v15, s[44:45]\n"); break;
            case T_RFL_BUFDESC: want = 5000 + idx;
                RUN(SETUP_S, "v_readfirstlane_b32 s48, v20\nv_readfirstlane_b32 s49, v21\ns_mov_b32 s50, 4096\ns_mov_b32 s51, 0x31016000\nbuffer_load_b32 v11, v15, s[48:51], null offen\n"); break;
            case T_VCC_CNDMASK: want = xv;
                RUN(SETUP_S, "v_cmp_eq_u32_e64 vcc_lo, v14, v14\nv_cndmask_b32 v11, v12, v22, vcc_lo\n"); break;
            case T_VCC_BRANCH: want = 1;
                RUN(SETUP_S, "v_cmp_eq_u32_e64 vcc_lo, v14, v14\ns_cbranch_vccz 7f\nv_mov_b32 v11, 1\ns_branch 8f\n7:\nv_mov_b32 v11, 2\n8:\n"); break;
            case T_CMPX_VALU: want = (lid < 16) ? 99u : 0u;
                RUN(SETUP_S, "v_cmpx_gt_u32_e32 16, v13\nv_mov_b32 v11, 99\ns_nop 15\ns_nop 15\ns_mov_b32 exec_lo, s46\ns_nop 7\n"); break;
            case T_CMPX_STORE: want = (lid < 16) ? xv : 0u;
                RUN(SETUP_S "v_mov_b32 v12, 0\nglobal_store_b32 %[so], v12, %[gp2]\ns_wait_storecnt 0\n",
                    "v_cmpx_gt_u32_e32 16, v13\nglobal_store_b32 %[so], v22, %[gp2]\ns_nop 15\ns_nop 15\ns_mov_b32 exec_lo, s46\ns_nop 7\ns_wait_storecnt 0\nglobal_load_b32 v11, %[so], %[gp2]\n"); break;
            case T_DPP: want = (lid & 15) ? (ad_prev) : 0u;
                RUN(SETUP_S, "v_mov_b32 v12, v14\nv_mov_b32_dpp v11, v12 row_shr:1 row_mask:0xf bank_mask:0xf\n"); break;
            case T_EXP_WMMA_A:
                RUNG(SETUP_W("0", "0"), "v_exp_f32 v32, %[fad]\ns_nop 15\ns_nop 15\n" WMMA "s_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n",
                     "v_exp_f32 v32, %[fad]\n" WMMA "s_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n"); want = resg; break;
            case T_EXP_WMMA_C:
                RUNG(SETUP_W("0", "0"), "v_exp_f32 v16, %[fad]\ns_nop 15\ns_nop 15\n" WMMA "s_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n",
                     "v_exp_f32 v16, %[fad]\n" WMMA "s_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n"); want = resg; break;
            case T_WMMA_PERMLANE:
                RUNG(SETUP_W("0x40400000", "0") "s_mov_b32 s40, 0x76543210\ns_mov_b32 s41, 0xfedcba98\n", WMMA "s_nop 15\ns_nop 15\nv_permlane16_b32 v11, v24, s40, s41\n",
                     WMMA "v_permlane16_b32 v11, v24, s40, s41\n"); want = resg; break;
            case T_WMMA_READLANE:
                RUNG(SETUP_W("0x40400000", "0"), WMMA "s_nop 15\ns_nop 15\nv_readlane_b32 s40, v24, 3\nv_mov_b32 v11, s40\n",
                     WMMA "v_readlane_b32 s40, v24, 3\nv_mov_b32 v11, s40\n"); want = 0x40400000u; (void) resg; break;
            case T_LOAD_WMMA_WAIT:
                RUNG(SETUP_W("0", "0"), "ds_load_b32 v32, %[ad]\ns_wait_dscnt 0\ns_nop 15\ns_nop 15\n" WMMA "s_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n",
                     "ds_load_b32 v32, %[ad]\ns_wait_dscnt 0\n" WMMA "s_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n"); want = resg; break;
            case T_LOAD_WMMA_NOWAIT:
                RUNG(SETUP_W("0", "0"), "ds_load_b32 v32, %[ad]\ns_wait_dscnt 0\ns_nop 15\ns_nop 15\n" WMMA "s_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n",
                     "ds_load_b32 v32, %[ad]\n" WMMA "s_wait_dscnt 0\ns_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n"); want = resg; break;
            case T_GLOAD_WMMA_WAIT:
                RUNG(SETUP_W("0", "0"), "global_load_b32 v32, %[go], %[gp]\ns_wait_loadcnt 0\ns_nop 15\ns_nop 15\n" WMMA "s_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n",
                     "global_load_b32 v32, %[go], %[gp]\ns_wait_loadcnt 0\n" WMMA "s_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n"); want = resg; break;
            case T_NEG_EXP_A:
                RUNG(SETUP_W("0", "0"), "v_exp_f32 v32, %[fad]\ns_nop 15\ns_nop 15\n" WMMA "s_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n",
                     WMMA "s_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n"); want = resg; break;
            case T_NEG_EXP_C:
                RUNG(SETUP_W("0", "0"), "v_exp_f32 v16, %[fad]\ns_nop 15\ns_nop 15\n" WMMA "s_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n",
                     WMMA "s_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n"); want = resg; break;
            case T_NEG_PERMLANE:
                RUNG(SETUP_W("0x40400000", "0") "s_mov_b32 s40, 0x76543210\ns_mov_b32 s41, 0xfedcba98\n", WMMA "s_nop 15\ns_nop 15\nv_permlane16_b32 v11, v24, s40, s41\n",
                     "v_permlane16_b32 v11, v24, s40, s41\n"); want = resg; break;
        }
        nbad += (res != want);
    }
    atomicAdd(bad, nbad);
}

template <int T, int MODE, int BUSY>
static uint32_t run1(uint32_t * dbad, const uint32_t * gbuf, uint32_t * gscr, int reps) {
    CHECK(hipMemset(dbad, 0, 4));
    hipLaunchKernelGGL((hk<T, MODE, BUSY>), dim3(60), dim3(256), 0, 0, dbad, gbuf, gscr, reps);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    uint32_t b;
    CHECK(hipMemcpy(&b, dbad, 4, hipMemcpyDeviceToHost));
    return b;
}

template <int T>
static void row(uint32_t * dbad, const uint32_t * gbuf, uint32_t * gscr, int reps) {
    const double tot = 60.0 * 256 * reps;
    const uint32_t a = run1<T, 0, 0>(dbad, gbuf, gscr, reps), b = run1<T, 0, 1>(dbad, gbuf, gscr, reps);
    const uint32_t c = run1<T, 2, 0>(dbad, gbuf, gscr, reps), d = run1<T, 2, 1>(dbad, gbuf, gscr, reps);
    std::printf("RESULT hazard %-62s | mode0 %9u / %9u busy | mode2 %9u / %9u busy | of %.0f\n", TNAME[T], a, b, c, d, tot);
}

template <int... Ts>
static void rows(std::integer_sequence<int, Ts...>, uint32_t * dbad, const uint32_t * gbuf, uint32_t * gscr, int reps) {
    (row<Ts>(dbad, gbuf, gscr, reps), ...);
}

int main(int argc, char ** argv) {
    const hipDeviceProp_t prop = require_arch();
    std::printf("device %s (%s)\n", prop.name, prop.gcnArchName);
    const int reps = argc > 1 ? std::atoi(argv[1]) : 100;
    std::vector<uint32_t> h(1024);
    for (int i = 0; i < 1024; ++i) {
        h[i] = 5000 + i;
    }
    uint32_t *gbuf, *gscr, *dbad;
    CHECK(hipMalloc(&gbuf, 4096));
    CHECK(hipMemcpy(gbuf, h.data(), 4096, hipMemcpyHostToDevice));
    CHECK(hipMalloc(&gscr, 4 * 60 * 256));
    CHECK(hipMalloc(&dbad, 4));
    rows(std::make_integer_sequence<int, NTEST>{}, dbad, gbuf, gscr, reps);
    return 0;
}
