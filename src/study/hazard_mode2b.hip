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
#define CL_OLD "memory", "scc", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", \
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

#define CL "memory", "scc", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v48", "v49", "v50", "v51", "v52", "v53", "v54", "v55", "v56", "v57", "v58", "v59", "v60", "v61", "v62", "v63", "v64", "v65", "v66", "v67", "v68", "v69", "v70", "v71", "v72", "v73", "v74", "v75", "v76", "v77", "v78", "v79", "v80", "v81", "v82", "v83", "v84", "v85", "v86", "v87", "v88", "v89", "v90", "v91", "v92", "v93", "v94", "v95", "v96", "v97", "v98", "v99", "v100", "v101", "v102", "v103", "v104", "v105", "v106", "v107", "v108", "v109", "v110", "v111", "v112", "v113", "v114", "v115", "v116", "v117", "v118", "v119", "v120", "v121", "v122", "v123", "v124", "v125", "v126", "v127", "s40", "s41", "s42", "s43", "s44", "s45", "s46", "s47", "s48", "s49", "s50", "s51", "vcc"
#define INS2 INS, [ninf] "v"(ninf)
#define SETUP_B0 SETUP_W("0", "0")
#define SETUP_B(A0) "v_mov_b32 v10, %[sd]\nv_mov_b32 v11, 0\nv_mov_b32 v12, 0\nv_mov_b32 v13, %[lid]\nv_mov_b32 v14, %[ad]\nv_mov_b32 v15, %[go]\n" \
    MV8(16, 17, 18, 19, 20, 21, 22, 23, "0") MV8(24, 25, 26, 27, 28, 29, 30, 31, "0") \
    "v_mov_b32 v32, " A0 "\nv_mov_b32 v33, " A0 "\nv_mov_b32 v34, " A0 "\nv_mov_b32 v35, " A0 "\n" \
    "v_mov_b32 v36, 0x3c003c00\nv_mov_b32 v37, 0x3c003c00\nv_mov_b32 v38, 0x3c003c00\nv_mov_b32 v39, 0x3c003c00\n" \
    "v_mov_b32 v112, 0x3c003c00\nv_mov_b32 v113, 0x3c003c00\nv_mov_b32 v114, 0x3c003c00\nv_mov_b32 v115, 0x3c003c00\n"
// buffer: base register v20/v21 hold the right base, s48 starts with a wrong base (+256 bytes); descriptor words 2,3 preset
#define SETUP_BUF SETUP_S "s_mov_b32 s50, 4096\ns_mov_b32 s51, 0x31016000\n"
#define SETUP_BASE SETUP_S
#define RUN2(SETUP, BODY)                                                                                           \
    do {                                                                                                            \
        if constexpr (MODE == 2) { if constexpr (BUSY) { asm volatile(SM2 SETUP DELAY BUSYMEM BODY END "v_mov_b32 %[res], v11\n" SM0 : OUTS : INS2 : CL); } else { asm volatile(SM2 SETUP DELAY BODY END "v_mov_b32 %[res], v11\n" SM0 : OUTS : INS2 : CL); } } \
        else { if constexpr (BUSY) { asm volatile(SETUP DELAY BUSYMEM BODY END "v_mov_b32 %[res], v11\n" "s_nop 7\n" : OUTS : INS2 : CL); } else { asm volatile(SETUP DELAY BODY END "v_mov_b32 %[res], v11\n" "s_nop 7\n" : OUTS : INS2 : CL); } } \
    } while (0)
#define RUN02(SETUP, BODY) do { asm volatile(SETUP DELAY BODY END "v_mov_b32 %[res], v11\n" "s_nop 7\n" : OUTS : INS2 : CL); } while (0)
#define RUNG2(SETUP, BODYG, BODYT) do { RUN02(SETUP, BODYG); resg = res; RUN2(SETUP, BODYT); } while (0)
enum Test { B_WMMA_A_P0, B_WMMA_A_P8, B_NEG_WMMA_A, B_WMMA_C_P0, B_WMMA_C_P8, B_NEG_WMMA_C, B_EXP_C_P0, B_EXP_C_P8, B_NEG_EXP_C, B_EXP_A_P8, B_TRANS_DS_P0, B_TRANS_DS_P8, B_NEG_TRANS_DS, B_RFL_BUF, B_NEG_RFL_BUF, B_RFL_BASE, B_NEG_RFL_BASE, NTEST };
static const char * const TNAME[NTEST] = {"WMMA writes D, next WMMA reads D as its A operand (0 older WMMAs queued)", "WMMA writes D, next WMMA reads D as its A operand (8 older WMMAs queued)", "NEGATIVE CONTROL: first WMMA left out (must be wrong)", "WMMA writes D, next WMMA reads D as C (0 older WMMAs queued)", "WMMA writes D, next WMMA reads D as C (8 older WMMAs queued)", "NEGATIVE CONTROL: first WMMA left out (must be wrong)", "v_exp writes C, WMMA reads it right after (0 older v_exp queued)", "v_exp writes C, WMMA reads it right after (8 older v_exp queued)", "NEGATIVE CONTROL: v_exp left out (must be wrong)", "v_exp writes A, WMMA reads it right after (8 older v_exp queued)", "v_exp writes the ds_load ADDRESS directly (exp(-inf)=0; no v_cvt), ds_load right after (0 older v_exp queued)", "v_exp writes the ds_load ADDRESS directly (exp(-inf)=0; no v_cvt), ds_load right after (8 older v_exp queued)", "NEGATIVE CONTROL: v_exp left out (must be wrong)", "v_readfirstlane (only SGPR that changes) right before buffer_load that uses it as descriptor base", "NEGATIVE CONTROL: v_readfirstlane left out (must be wrong)", "v_readfirstlane (only SGPR that changes) right before global_load with saddr", "NEGATIVE CONTROL: v_readfirstlane left out (must be wrong)"};
template <int T, int MODE, int BUSY>
__global__ __launch_bounds__(256) void hk(uint32_t * bad, const uint32_t * gbuf, uint32_t * gscr, int reps) {
    __shared__ uint32_t lbuf[256];
    __shared__ uint32_t lbuf2[256];
    const int tid = threadIdx.x;
    lbuf[tid] = 1000 + tid; lbuf2[tid] = 0;
    __syncthreads();
    uint32_t nbad = 0;
    const uint32_t * gp = gbuf; uint32_t * gp2 = gscr;
    for (int r = 0; r < reps; ++r) {
        const int idx = (tid * 7 + r) & 127;
        const uint32_t ad = (uint32_t) (uintptr_t) &lbuf[idx], sd = (uint32_t) (uintptr_t) &lbuf[255], ad2 = (uint32_t) (uintptr_t) &lbuf2[tid];
        const uint32_t go = 4u * idx, gsv = 4u * 255, so = 4u * (blockIdx.x * 256 + tid);
        const uint32_t xv = 0x1234567u + idx, ninf = 0xff800000u;
        const float fad = __log2f((float) (4 * idx) + 0.5f);
        (void) ad2; (void) so; (void) fad; (void) gp2; (void) go; (void) gsv; (void) xv;
        uint32_t res = 0, resg = 0;
        const uint32_t lid = tid & 31, glv = (uint32_t) (uintptr_t) gbuf, ghv = (uint32_t) ((uintptr_t) gbuf >> 32);
        switch (T) {
            case B_WMMA_A_P0: RUNG2(SETUP_B("0x3c003c00"), "v_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[16:23]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_wmma_f32_16x16x16_f16 v[40:47], v[24:27], v[36:39], v[16:23]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_mov_b32 v11, v40\n", "v_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[16:23]\nv_wmma_f32_16x16x16_f16 v[40:47], v[24:27], v[36:39], v[16:23]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_mov_b32 v11, v40\n"); break;
            case B_WMMA_A_P8: RUNG2(SETUP_B("0x3c003c00"), "v_wmma_f32_16x16x16_f16 v[48:55], v[112:115], v[36:39], v[48:55]\nv_wmma_f32_16x16x16_f16 v[56:63], v[112:115], v[36:39], v[56:63]\nv_wmma_f32_16x16x16_f16 v[64:71], v[112:115], v[36:39], v[64:71]\nv_wmma_f32_16x16x16_f16 v[72:79], v[112:115], v[36:39], v[72:79]\nv_wmma_f32_16x16x16_f16 v[80:87], v[112:115], v[36:39], v[80:87]\nv_wmma_f32_16x16x16_f16 v[88:95], v[112:115], v[36:39], v[88:95]\nv_wmma_f32_16x16x16_f16 v[96:103], v[112:115], v[36:39], v[96:103]\nv_wmma_f32_16x16x16_f16 v[104:111], v[112:115], v[36:39], v[104:111]\nv_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[16:23]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_wmma_f32_16x16x16_f16 v[40:47], v[24:27], v[36:39], v[16:23]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_mov_b32 v11, v40\n", "v_wmma_f32_16x16x16_f16 v[48:55], v[112:115], v[36:39], v[48:55]\nv_wmma_f32_16x16x16_f16 v[56:63], v[112:115], v[36:39], v[56:63]\nv_wmma_f32_16x16x16_f16 v[64:71], v[112:115], v[36:39], v[64:71]\nv_wmma_f32_16x16x16_f16 v[72:79], v[112:115], v[36:39], v[72:79]\nv_wmma_f32_16x16x16_f16 v[80:87], v[112:115], v[36:39], v[80:87]\nv_wmma_f32_16x16x16_f16 v[88:95], v[112:115], v[36:39], v[88:95]\nv_wmma_f32_16x16x16_f16 v[96:103], v[112:115], v[36:39], v[96:103]\nv_wmma_f32_16x16x16_f16 v[104:111], v[112:115], v[36:39], v[104:111]\nv_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[16:23]\nv_wmma_f32_16x16x16_f16 v[40:47], v[24:27], v[36:39], v[16:23]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_mov_b32 v11, v40\n"); break;
            case B_NEG_WMMA_A: RUNG2(SETUP_B("0x3c003c00"), "v_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[16:23]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_wmma_f32_16x16x16_f16 v[40:47], v[24:27], v[36:39], v[16:23]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_mov_b32 v11, v40\n", "v_wmma_f32_16x16x16_f16 v[40:47], v[24:27], v[36:39], v[16:23]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_mov_b32 v11, v40\n"); break;
            case B_WMMA_C_P0: RUNG2(SETUP_B("0x3c003c00"), "v_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[16:23]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[24:31]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n", "v_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[24:31]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n"); break;
            case B_WMMA_C_P8: RUNG2(SETUP_B("0x3c003c00"), "v_wmma_f32_16x16x16_f16 v[48:55], v[112:115], v[36:39], v[48:55]\nv_wmma_f32_16x16x16_f16 v[56:63], v[112:115], v[36:39], v[56:63]\nv_wmma_f32_16x16x16_f16 v[64:71], v[112:115], v[36:39], v[64:71]\nv_wmma_f32_16x16x16_f16 v[72:79], v[112:115], v[36:39], v[72:79]\nv_wmma_f32_16x16x16_f16 v[80:87], v[112:115], v[36:39], v[80:87]\nv_wmma_f32_16x16x16_f16 v[88:95], v[112:115], v[36:39], v[88:95]\nv_wmma_f32_16x16x16_f16 v[96:103], v[112:115], v[36:39], v[96:103]\nv_wmma_f32_16x16x16_f16 v[104:111], v[112:115], v[36:39], v[104:111]\nv_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[16:23]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[24:31]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n", "v_wmma_f32_16x16x16_f16 v[48:55], v[112:115], v[36:39], v[48:55]\nv_wmma_f32_16x16x16_f16 v[56:63], v[112:115], v[36:39], v[56:63]\nv_wmma_f32_16x16x16_f16 v[64:71], v[112:115], v[36:39], v[64:71]\nv_wmma_f32_16x16x16_f16 v[72:79], v[112:115], v[36:39], v[72:79]\nv_wmma_f32_16x16x16_f16 v[80:87], v[112:115], v[36:39], v[80:87]\nv_wmma_f32_16x16x16_f16 v[88:95], v[112:115], v[36:39], v[88:95]\nv_wmma_f32_16x16x16_f16 v[96:103], v[112:115], v[36:39], v[96:103]\nv_wmma_f32_16x16x16_f16 v[104:111], v[112:115], v[36:39], v[104:111]\nv_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[24:31]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n"); break;
            case B_NEG_WMMA_C: RUNG2(SETUP_B("0x3c003c00"), "v_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[16:23]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[24:31]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n", "v_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[24:31]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n"); break;
            case B_EXP_C_P0: RUNG2(SETUP_B0, "v_exp_f32 v16, %[fad]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[16:23]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n", "v_exp_f32 v16, %[fad]\nv_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[16:23]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n"); break;
            case B_EXP_C_P8: RUNG2(SETUP_B0, "v_exp_f32 v120, %[fad]\nv_exp_f32 v121, %[fad]\nv_exp_f32 v122, %[fad]\nv_exp_f32 v123, %[fad]\nv_exp_f32 v124, %[fad]\nv_exp_f32 v125, %[fad]\nv_exp_f32 v126, %[fad]\nv_exp_f32 v127, %[fad]\nv_exp_f32 v16, %[fad]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[16:23]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n", "v_exp_f32 v120, %[fad]\nv_exp_f32 v121, %[fad]\nv_exp_f32 v122, %[fad]\nv_exp_f32 v123, %[fad]\nv_exp_f32 v124, %[fad]\nv_exp_f32 v125, %[fad]\nv_exp_f32 v126, %[fad]\nv_exp_f32 v127, %[fad]\nv_exp_f32 v16, %[fad]\nv_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[16:23]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n"); break;
            case B_NEG_EXP_C: RUNG2(SETUP_B0, "v_exp_f32 v16, %[fad]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[16:23]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n", "v_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[16:23]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n"); break;
            case B_EXP_A_P8: RUNG2(SETUP_B0, "v_exp_f32 v120, %[fad]\nv_exp_f32 v121, %[fad]\nv_exp_f32 v122, %[fad]\nv_exp_f32 v123, %[fad]\nv_exp_f32 v124, %[fad]\nv_exp_f32 v125, %[fad]\nv_exp_f32 v126, %[fad]\nv_exp_f32 v127, %[fad]\nv_exp_f32 v32, %[fad]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[16:23]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n", "v_exp_f32 v120, %[fad]\nv_exp_f32 v121, %[fad]\nv_exp_f32 v122, %[fad]\nv_exp_f32 v123, %[fad]\nv_exp_f32 v124, %[fad]\nv_exp_f32 v125, %[fad]\nv_exp_f32 v126, %[fad]\nv_exp_f32 v127, %[fad]\nv_exp_f32 v32, %[fad]\nv_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[16:23]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nv_mov_b32 v11, v24\n"); break;
            case B_TRANS_DS_P0: RUNG2(SETUP_ADDR, "v_exp_f32 v10, %[ninf]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nds_load_b32 v11, v10\n", "v_exp_f32 v10, %[ninf]\nds_load_b32 v11, v10\n"); break;
            case B_TRANS_DS_P8: RUNG2(SETUP_ADDR, "v_exp_f32 v120, %[fad]\nv_exp_f32 v121, %[fad]\nv_exp_f32 v122, %[fad]\nv_exp_f32 v123, %[fad]\nv_exp_f32 v124, %[fad]\nv_exp_f32 v125, %[fad]\nv_exp_f32 v126, %[fad]\nv_exp_f32 v127, %[fad]\nv_exp_f32 v10, %[ninf]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nds_load_b32 v11, v10\n", "v_exp_f32 v120, %[fad]\nv_exp_f32 v121, %[fad]\nv_exp_f32 v122, %[fad]\nv_exp_f32 v123, %[fad]\nv_exp_f32 v124, %[fad]\nv_exp_f32 v125, %[fad]\nv_exp_f32 v126, %[fad]\nv_exp_f32 v127, %[fad]\nv_exp_f32 v10, %[ninf]\nds_load_b32 v11, v10\n"); break;
            case B_NEG_TRANS_DS: RUNG2(SETUP_ADDR, "v_exp_f32 v10, %[ninf]\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nds_load_b32 v11, v10\n", "ds_load_b32 v11, v10\n"); break;
            case B_RFL_BUF: RUNG2(SETUP_BUF, "v_readfirstlane_b32 s48, v20\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nbuffer_load_b32 v11, v15, s[48:51], null offen\n", "v_readfirstlane_b32 s48, v20\nbuffer_load_b32 v11, v15, s[48:51], null offen\n"); break;
            case B_NEG_RFL_BUF: RUNG2(SETUP_BUF, "v_readfirstlane_b32 s48, v20\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nbuffer_load_b32 v11, v15, s[48:51], null offen\n", "buffer_load_b32 v11, v15, s[48:51], null offen\n"); break;
            case B_RFL_BASE: RUNG2(SETUP_BASE, "v_readfirstlane_b32 s44, v20\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nglobal_load_b32 v11, v15, s[44:45]\n", "v_readfirstlane_b32 s44, v20\nglobal_load_b32 v11, v15, s[44:45]\n"); break;
            case B_NEG_RFL_BASE: RUNG2(SETUP_BASE, "v_readfirstlane_b32 s44, v20\ns_nop 15\ns_nop 15\ns_nop 15\ns_nop 15\nglobal_load_b32 v11, v15, s[44:45]\n", "global_load_b32 v11, v15, s[44:45]\n"); break;
        }
        nbad += (res != resg);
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
