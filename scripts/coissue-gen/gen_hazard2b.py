# Generates src/study/hazard_mode2b.hip (N13): the hazard_mode2.hip tests that the Neon review said cannot tell "checked by hardware" from timing luck,
# rebuilt so that an unchecked dependency would show: the consumer is issued right after the producer (nothing in between), and the producer
# is made slow by P older instructions of its own unit queued ahead of it. Expected values come from the same sequence run in mode 0 with
# s_nop padding (golden), as in N9. Each test has a negative control (producer left out) that must be wrong.
# Usage: python3 scripts/coissue-gen/gen_hazard2b.py src/study/hazard_mode2b.hip
import sys, re
src = open('src/study/hazard_mode2.hip').read()
head = src[:src.index('enum Test {')]
tail = src[src.index('template <int T, int MODE, int BUSY>\nstatic uint32_t run1'):]
head = head.replace('#define CL "memory", "scc", "v10"', '#define CL_OLD "memory", "scc", "v10"')
NOPS = 's_nop 15\\n' * 4
def pre_wmma(p): return ''.join('v_wmma_f32_16x16x16_f16 v[%d:%d], v[112:115], v[36:39], v[%d:%d]\\n' % (48 + 8 * k, 55 + 8 * k, 48 + 8 * k, 55 + 8 * k) for k in range(p))
def pre_exp(p): return ''.join('v_exp_f32 v%d, %%[fad]\\n' % (120 + k) for k in range(p))
SETB = 'SETUP_B'
cases = []  # (enum name, description, code)
def add(name, desc, code): cases.append((name, desc, code))
W1 = 'v_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[16:23]\\n'
W2A = 'v_wmma_f32_16x16x16_f16 v[40:47], v[24:27], v[36:39], v[16:23]\\n'
W2C = 'v_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[24:31]\\n'
WC = 'v_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[16:23]\\n'
for p in (0, 8):
    g = pre_wmma(p) + W1 + NOPS + W2A + NOPS + 'v_mov_b32 v11, v40\\n'
    t = pre_wmma(p) + W1 + W2A + NOPS + 'v_mov_b32 v11, v40\\n'
    add('B_WMMA_A_P%d' % p, 'WMMA writes D, next WMMA reads D as its A operand (%d older WMMAs queued)' % p, ('SETUP_B("0x3c003c00")', g, t))
add('B_NEG_WMMA_A', 'NEGATIVE CONTROL: first WMMA left out (must be wrong)', ('SETUP_B("0x3c003c00")', W1 + NOPS + W2A + NOPS + 'v_mov_b32 v11, v40\\n', W2A + NOPS + 'v_mov_b32 v11, v40\\n'))
for p in (0, 8):
    add('B_WMMA_C_P%d' % p, 'WMMA writes D, next WMMA reads D as C (%d older WMMAs queued)' % p, ('SETUP_B("0x3c003c00")', pre_wmma(p) + W1 + NOPS + W2C + NOPS + 'v_mov_b32 v11, v24\\n', pre_wmma(p) + W1 + W2C + NOPS + 'v_mov_b32 v11, v24\\n'))
add('B_NEG_WMMA_C', 'NEGATIVE CONTROL: first WMMA left out (must be wrong)', ('SETUP_B("0x3c003c00")', W1 + NOPS + W2C + NOPS + 'v_mov_b32 v11, v24\\n', W2C + NOPS + 'v_mov_b32 v11, v24\\n'))
for p in (0, 8):
    add('B_EXP_C_P%d' % p, 'v_exp writes C, WMMA reads it right after (%d older v_exp queued)' % p, ('SETUP_B0', pre_exp(p) + 'v_exp_f32 v16, %[fad]\\n' + NOPS + WC + NOPS + 'v_mov_b32 v11, v24\\n', pre_exp(p) + 'v_exp_f32 v16, %[fad]\\n' + WC + NOPS + 'v_mov_b32 v11, v24\\n'))
add('B_NEG_EXP_C', 'NEGATIVE CONTROL: v_exp left out (must be wrong)', ('SETUP_B0', 'v_exp_f32 v16, %[fad]\\n' + NOPS + WC + NOPS + 'v_mov_b32 v11, v24\\n', WC + NOPS + 'v_mov_b32 v11, v24\\n'))
WA = 'v_wmma_f32_16x16x16_f16 v[24:31], v[32:35], v[36:39], v[16:23]\\n'
add('B_EXP_A_P8', 'v_exp writes A, WMMA reads it right after (8 older v_exp queued)', ('SETUP_B0', pre_exp(8) + 'v_exp_f32 v32, %[fad]\\n' + NOPS + WA + NOPS + 'v_mov_b32 v11, v24\\n', pre_exp(8) + 'v_exp_f32 v32, %[fad]\\n' + WA + NOPS + 'v_mov_b32 v11, v24\\n'))
for p in (0, 8):
    add('B_TRANS_DS_P%d' % p, 'v_exp writes the ds_load ADDRESS directly (exp(-inf)=0; no v_cvt), ds_load right after (%d older v_exp queued)' % p, ('SETUP_ADDR', pre_exp(p) + 'v_exp_f32 v10, %[ninf]\\n' + NOPS + 'ds_load_b32 v11, v10\\n', pre_exp(p) + 'v_exp_f32 v10, %[ninf]\\nds_load_b32 v11, v10\\n'))
add('B_NEG_TRANS_DS', 'NEGATIVE CONTROL: v_exp left out (must be wrong)', ('SETUP_ADDR', 'v_exp_f32 v10, %[ninf]\\n' + NOPS + 'ds_load_b32 v11, v10\\n', 'ds_load_b32 v11, v10\\n'))
add('B_RFL_BUF', 'v_readfirstlane (only SGPR that changes) right before buffer_load that uses it as descriptor base', ('SETUP_BUF', 'v_readfirstlane_b32 s48, v20\\n' + NOPS + 'buffer_load_b32 v11, v15, s[48:51], null offen\\n', 'v_readfirstlane_b32 s48, v20\\nbuffer_load_b32 v11, v15, s[48:51], null offen\\n'))
add('B_NEG_RFL_BUF', 'NEGATIVE CONTROL: v_readfirstlane left out (must be wrong)', ('SETUP_BUF', 'v_readfirstlane_b32 s48, v20\\n' + NOPS + 'buffer_load_b32 v11, v15, s[48:51], null offen\\n', 'buffer_load_b32 v11, v15, s[48:51], null offen\\n'))
add('B_RFL_BASE', 'v_readfirstlane (only SGPR that changes) right before global_load with saddr', ('SETUP_BASE', 'v_readfirstlane_b32 s44, v20\\n' + NOPS + 'global_load_b32 v11, v15, s[44:45]\\n', 'v_readfirstlane_b32 s44, v20\\nglobal_load_b32 v11, v15, s[44:45]\\n'))
add('B_NEG_RFL_BASE', 'NEGATIVE CONTROL: v_readfirstlane left out (must be wrong)', ('SETUP_BASE', 'v_readfirstlane_b32 s44, v20\\n' + NOPS + 'global_load_b32 v11, v15, s[44:45]\\n', 'global_load_b32 v11, v15, s[44:45]\\n'))
clob = ['memory', 'scc'] + ['v%d' % i for i in range(10, 128)] + ['s%d' % i for i in range(40, 52)] + ['vcc']
o = [head.rstrip() + '\n']
o.append('#define CL ' + ', '.join('"%s"' % c for c in clob))
o.append('#define INS2 INS, [ninf] "v"(ninf)')
o.append('''#define SETUP_B0 SETUP_W("0", "0")
#define SETUP_B(A0) "v_mov_b32 v10, %[sd]\\nv_mov_b32 v11, 0\\nv_mov_b32 v12, 0\\nv_mov_b32 v13, %[lid]\\nv_mov_b32 v14, %[ad]\\nv_mov_b32 v15, %[go]\\n" \\
    MV8(16, 17, 18, 19, 20, 21, 22, 23, "0") MV8(24, 25, 26, 27, 28, 29, 30, 31, "0") \\
    "v_mov_b32 v32, " A0 "\\nv_mov_b32 v33, " A0 "\\nv_mov_b32 v34, " A0 "\\nv_mov_b32 v35, " A0 "\\n" \\
    "v_mov_b32 v36, 0x3c003c00\\nv_mov_b32 v37, 0x3c003c00\\nv_mov_b32 v38, 0x3c003c00\\nv_mov_b32 v39, 0x3c003c00\\n" \\
    "v_mov_b32 v112, 0x3c003c00\\nv_mov_b32 v113, 0x3c003c00\\nv_mov_b32 v114, 0x3c003c00\\nv_mov_b32 v115, 0x3c003c00\\n"
// buffer: base register v20/v21 hold the right base, s48 starts with a wrong base (+256 bytes); descriptor words 2,3 preset
#define SETUP_BUF SETUP_S "s_mov_b32 s50, 4096\\ns_mov_b32 s51, 0x31016000\\n"
#define SETUP_BASE SETUP_S''')
o.append('#define RUN2(SETUP, BODY)                                                                                           \\\n    do {                                                                                                            \\\n        if constexpr (MODE == 2) { if constexpr (BUSY) { asm volatile(SM2 SETUP DELAY BUSYMEM BODY END "v_mov_b32 %[res], v11\\n" SM0 : OUTS : INS2 : CL); } else { asm volatile(SM2 SETUP DELAY BODY END "v_mov_b32 %[res], v11\\n" SM0 : OUTS : INS2 : CL); } } \\\n        else { if constexpr (BUSY) { asm volatile(SETUP DELAY BUSYMEM BODY END "v_mov_b32 %[res], v11\\n" "s_nop 7\\n" : OUTS : INS2 : CL); } else { asm volatile(SETUP DELAY BODY END "v_mov_b32 %[res], v11\\n" "s_nop 7\\n" : OUTS : INS2 : CL); } } \\\n    } while (0)')
o.append('#define RUN02(SETUP, BODY) do { asm volatile(SETUP DELAY BODY END "v_mov_b32 %[res], v11\\n" "s_nop 7\\n" : OUTS : INS2 : CL); } while (0)')
o.append('#define RUNG2(SETUP, BODYG, BODYT) do { RUN02(SETUP, BODYG); resg = res; RUN2(SETUP, BODYT); } while (0)')
o.append('enum Test { ' + ', '.join(c[0] for c in cases) + ', NTEST };')
o.append('static const char * const TNAME[NTEST] = {' + ', '.join('"%s"' % c[1] for c in cases) + '};')
o.append('''template <int T, int MODE, int BUSY>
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
        switch (T) {''')
for name, desc, (setup, g, t) in cases:
    o.append('            case %s: RUNG2(%s, "%s", "%s"); break;' % (name, setup, g, t))
o.append('        }\n        nbad += (res != resg);\n    }\n    atomicAdd(bad, nbad);\n}\n')
o.append(tail)
open(sys.argv[1], 'w').write('\n'.join(o))
