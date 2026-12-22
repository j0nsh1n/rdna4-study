// N17c: execute, on gfx1201 under ROCm, the FP16_OVFL mode writes, clamps and FP8 conversions that RGA 2.15's offline
// LLPC emits for the fp8sat shaders (-O builds, build/fp8sat/rga/gfx1201_<name>_O_comp.isa). Each block keeps LLPC's
// instruction order and control flow; only registers are renamed, and LLPC's wave64 exec/vcc operations become their
// wave32 forms. LLPC writes the low half of each conversion (`.l`) and masks the byte before its store; here the
// destination is a full VGPR, masked the same way. Blocks start with FP16_OVFL = 0 (the LLPC ELF's register metadata
// does not set it, so its kernels should start at 0) and restore 0 at the end.
// Patterns: the five LLPC places wrongly (branch_sat_in, branch_plain_in, loop_both, loop_alt, branch_div), two it
// places correctly (straight_ps, straight_sp), and branch_sat_in_fixed: branch_sat_in with its two mode writes moved
// to wrap the saturating conversion, the control that this harness reports a correct placement as correct.
// Usage: llpc_replay <pattern> <input.bin> [flag=1] [n=4]. Output lines match fp8sat_run, so scripts/fp8sat_check.py
// reads them (check branch_sat_in_fixed as branch_sat_in).
// Build: hipcc -O2 -std=c++17 --offload-arch=gfx1201 src/study/fp8sat/llpc_replay.hip -o build/fp8sat/llpc_replay
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

enum Pattern { BRANCH_SAT_IN, BRANCH_PLAIN_IN, LOOP_BOTH, LOOP_ALT, BRANCH_DIV, STRAIGHT_PS, STRAIGHT_SP,
               BRANCH_SAT_IN_FIXED, NPATTERNS };
static const char *kNames[NPATTERNS] = {"branch_sat_in", "branch_plain_in", "loop_both", "loop_alt", "branch_div",
                                        "straight_ps", "straight_sp", "branch_sat_in_fixed"};

#define OVFL(v) "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 23, 1), " #v "\n"
#define ENTRY "s_wait_alu depctr_sa_sdst(0)\n" OVFL(0)
// clamp to +-480 only when x is +-inf (LLPC's saturating lowering; finite values rely on FP16_OVFL)
#define INF_CLAMP(dst, src, tmp)                       \
  "s_mov_b32 %[ts], 0xc3f00000\n"                      \
  "v_cmp_class_f32_e64 vcc_lo, " src ", 0x204\n"       \
  "s_wait_alu depctr_sa_sdst(0)\n"                     \
  "v_maxmin_num_f32 " tmp ", " src ", %[ts], 0x43f00000\n" \
  "v_cndmask_b32_e32 " dst ", " src ", " tmp ", vcc_lo\n"

#define BRANCH_SAT_IN_BODY(PRE, POST)                 \
  ENTRY                                               \
  "v_mov_b32 %[r1], 0xaa\n"                           \
  "s_cmp_eq_u32 %[flag], 0\n"                         \
  "s_cbranch_scc1 L0_%=\n"                            \
  INF_CLAMP("%[r1]", "%[x]", "%[r1]")                 \
  PRE                                                 \
  "v_cvt_pk_fp8_f32 %[r1], %[r1], %[ts]\n"            \
  "v_and_b32 %[r1], 0xff, %[r1]\n"                    \
  POST                                                \
  "L0_%=:\n"                                          \
  "v_cvt_pk_fp8_f32 %[r0], %[x], %[ts]\n"             \
  "v_and_b32 %[r0], 0xff, %[r0]\n"                    \
  OVFL(0)

template <int P>
__global__ void replay(const float *in, uint32_t *out, uint32_t flag, uint32_t n, float one, uint32_t count) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float x = in[i];
  uint32_t r0 = 0, r1 = 0, t = 0, u = 0, a = 0, b = 0, ts = 0, k = 0, c = 0, c2 = 0, sv = 0;
  if constexpr (P == BRANCH_SAT_IN) {
    // LLPC: OVFL=0 before the branch; the saturating conversion inside runs under 0, OVFL=1 is written after it,
    // and the plain conversion after the join runs under whatever the branch left.
    asm volatile(BRANCH_SAT_IN_BODY("", OVFL(1))
        : [r0] "=&v"(r0), [r1] "=&v"(r1), [ts] "=&s"(ts) : [x] "v"(x), [flag] "s"(flag) : "vcc", "scc");
  } else if constexpr (P == BRANCH_SAT_IN_FIXED) {
    asm volatile(BRANCH_SAT_IN_BODY(OVFL(1), OVFL(0))
        : [r0] "=&v"(r0), [r1] "=&v"(r1), [ts] "=&s"(ts) : [x] "v"(x), [flag] "s"(flag) : "vcc", "scc");
  } else if constexpr (P == BRANCH_PLAIN_IN) {
    asm volatile(ENTRY
        OVFL(1)
        "v_mov_b32 %[r0], 0xaa\n"
        "s_cmp_eq_u32 %[flag], 0\n"
        "s_cbranch_scc1 L0_%=\n"
        "v_cvt_pk_fp8_f32 %[r0], %[x], %[ts]\n"
        "v_and_b32 %[r0], 0xff, %[r0]\n"
        OVFL(0)
        "L0_%=:\n"
        INF_CLAMP("%[r1]", "%[x]", "%[t]")
        "v_cvt_pk_fp8_f32 %[r1], %[r1], %[ts]\n"
        "v_and_b32 %[r1], 0xff, %[r1]\n"
        OVFL(0)
        : [r0] "=&v"(r0), [r1] "=&v"(r1), [t] "=&v"(t), [ts] "=&s"(ts) : [x] "v"(x), [flag] "s"(flag)
        : "vcc", "scc");
  } else if constexpr (P == LOOP_BOTH) {
    // LLPC keeps only the two mode writes in the loop and sinks both conversions after it.
    asm volatile(ENTRY
        "s_mov_b32 %[k], %[n]\n"
        "s_cmp_eq_u32 %[k], 0\n"
        "s_cbranch_scc1 L1_%=\n"
        "L0_%=:\n"
        OVFL(0)
        OVFL(1)
        "s_add_co_i32 %[k], %[k], -1\n"
        "s_cmp_lg_u32 %[k], 0\n"
        "s_cbranch_scc1 L0_%=\n"
        "s_mov_b32 %[ts], 0xc3f00000\n"
        "s_wait_alu depctr_sa_sdst(0)\n"
        "v_mul_f32_e32 %[u], %[one], %[x]\n"
        "v_maxmin_num_f32 %[r1], %[u], %[ts], 0x43f00000\n"
        "v_cmp_eq_f32_e64 vcc_lo, 0x7f800000, |%[u]|\n"
        "v_cndmask_b32_e32 %[r1], %[u], %[r1], vcc_lo\n"
        "v_cvt_pk_fp8_f32 %[r0], %[u], %[ts]\n"
        "v_cvt_pk_fp8_f32 %[r1], %[r1], %[ts]\n"
        "v_and_b32 %[r0], 0xff, %[r0]\n"
        "v_and_b32 %[r1], 0xff, %[r1]\n"
        "s_branch L2_%=\n"
        "L1_%=:\n"
        "v_mov_b32 %[r0], 0\n"
        "v_mov_b32 %[r1], 0\n"
        "L2_%=:\n"
        OVFL(0)
        : [r0] "=&v"(r0), [r1] "=&v"(r1), [u] "=&v"(u), [ts] "=&s"(ts), [k] "=&s"(k)
        : [x] "v"(x), [n] "s"(n), [one] "s"(one)
        : "vcc", "scc");
  } else if constexpr (P == LOOP_ALT) {
    // LLPC converts w both ways before the loop (under OVFL=1); the loop only toggles the mode and picks results.
    // a = A (v4), b = B (v5), r0 = P (v0), r1 = S (v1), t = v2, u = w.
    asm volatile(ENTRY
        "s_mov_b32 %[k], 0\n"
        OVFL(0)
        "v_cvt_pk_fp8_f32 %[r0], 0, %[ts]\n"
        OVFL(1)
        "v_mov_b32 %[a], %[r0]\n"
        "s_cmp_eq_u32 %[n], 0\n"
        "v_mov_b32 %[b], %[a]\n"
        "s_cbranch_scc1 L3_%=\n"
        "s_mov_b32 %[ts], 0xc3f00000\n"
        "v_mov_b32 %[a], %[r0]\n"
        "s_wait_alu depctr_sa_sdst(0)\n"
        "v_mul_f32_e32 %[u], %[one], %[x]\n"
        "v_maxmin_num_f32 %[t], %[u], %[ts], 0x43f00000\n"
        "v_cmp_eq_f32_e64 vcc_lo, 0x7f800000, |%[u]|\n"
        "v_cvt_pk_fp8_f32 %[r0], %[u], %[ts]\n"
        "v_cndmask_b32_e32 %[t], %[u], %[t], vcc_lo\n"
        "v_cvt_pk_fp8_f32 %[r1], %[t], %[ts]\n"
        "v_mov_b32 %[t], %[a]\n"
        "s_branch L1_%=\n"
        "L0_%=:\n"
        "v_mov_b32 %[t], %[b]\n"
        "s_add_co_i32 %[k], %[k], 1\n"
        "s_cmp_lg_u32 %[n], %[k]\n"
        "s_cbranch_scc0 L3_%=\n"
        "L1_%=:\n"
        "s_bitcmp1_b32 %[k], 0\n"
        "s_cselect_b32 %[c], -1, 0\n"
        "s_wait_alu depctr_sa_sdst(0)\n"
        "s_and_b32 vcc_lo, exec_lo, %[c]\n"
        "s_mov_b32 %[c2], -1\n"
        "s_wait_alu depctr_sa_sdst(0)\n"
        "s_cbranch_vccz L2_%=\n"
        OVFL(1)
        "s_mov_b32 %[c2], 0\n"
        "L2_%=:\n"
        "v_mov_b32 %[b], %[r1]\n"
        "s_wait_alu depctr_sa_sdst(0)\n"
        "s_and_not1_b32 vcc_lo, exec_lo, %[c2]\n"
        "s_wait_alu depctr_sa_sdst(0)\n"
        "s_cbranch_vccnz L0_%=\n"
        OVFL(0)
        "v_mov_b32 %[b], %[t]\n"
        "v_mov_b32 %[a], %[r0]\n"
        "s_branch L0_%=\n"
        "L3_%=:\n"
        "v_and_b32 %[r0], 0xff, %[a]\n"
        "v_and_b32 %[r1], 0xff, %[b]\n"
        OVFL(0)
        : [r0] "=&v"(r0), [r1] "=&v"(r1), [t] "=&v"(t), [u] "=&v"(u), [a] "=&v"(a), [b] "=&v"(b),
          [ts] "=&s"(ts), [k] "=&s"(k), [c] "=&s"(c), [c2] "=&s"(c2)
        : [x] "v"(x), [n] "s"(n), [one] "s"(one)
        : "vcc", "scc");
  } else if constexpr (P == BRANCH_DIV) {
    // Odd lanes take the first side (LLPC: v_cmp_eq_u32 vcc, 1, tid & 1). The conversion common to both sides is
    // sunk after the join and runs once for all lanes under the last mode written. t = v2 (x, clamped on the
    // even side), u = v3.
    asm volatile(ENTRY
        "v_mov_b32 %[t], %[x]\n"
        "v_and_b32 %[u], 1, %[tid]\n"
        "v_cmp_eq_u32_e32 vcc_lo, 1, %[u]\n"
        "s_and_saveexec_b32 %[sv], vcc_lo\n"
        "s_wait_alu depctr_sa_sdst(0)\n"
        "s_xor_b32 %[sv], exec_lo, %[sv]\n"
        "s_cbranch_execz L0_%=\n"
        INF_CLAMP("%[r0]", "%[t]", "%[r0]")
        OVFL(1)
        "v_cvt_pk_fp8_f32 %[r0], %[r0], %[ts]\n"
        OVFL(0)
        "L0_%=:\n"
        "s_wait_alu depctr_sa_sdst(0)\n"
        "s_and_not1_saveexec_b32 %[sv], %[sv]\n"
        "s_cbranch_execz L1_%=\n"
        OVFL(0)
        "s_mov_b32 %[ts], 0xc3f00000\n"
        "v_cmp_class_f32_e64 vcc_lo, %[t], 0x204\n"
        "s_wait_alu depctr_sa_sdst(0)\n"
        "v_maxmin_num_f32 %[u], %[t], %[ts], 0x43f00000\n"
        "v_cvt_pk_fp8_f32 %[r0], %[t], %[ts]\n"
        "s_wait_alu depctr_va_vcc(0)\n"
        "v_cndmask_b32_e32 %[t], %[t], %[u], vcc_lo\n"
        OVFL(1)
        "L1_%=:\n"
        "s_wait_alu depctr_sa_sdst(0)\n"
        "s_or_b32 exec_lo, exec_lo, %[sv]\n"
        "v_cvt_pk_fp8_f32 %[u], %[t], %[ts]\n"
        "v_and_b32 %[r0], 0xff, %[r0]\n"
        "v_and_b32 %[r1], 0xff, %[u]\n"
        OVFL(0)
        : [r0] "=&v"(r0), [r1] "=&v"(r1), [t] "=&v"(t), [u] "=&v"(u), [ts] "=&s"(ts), [sv] "=&s"(sv)
        : [x] "v"(x), [tid] "v"(threadIdx.x)
        : "vcc", "scc");
  } else if constexpr (P == STRAIGHT_PS) {
    asm volatile(ENTRY
        OVFL(0)
        "s_mov_b32 %[ts], 0xc3f00000\n"
        "v_cmp_class_f32_e64 vcc_lo, %[x], 0x204\n"
        "s_wait_alu depctr_sa_sdst(0)\n"
        "v_maxmin_num_f32 %[t], %[x], %[ts], 0x43f00000\n"
        "v_cvt_pk_fp8_f32 %[r0], %[x], %[ts]\n"
        "v_cndmask_b32_e32 %[t], %[x], %[t], vcc_lo\n"
        OVFL(1)
        "v_cvt_pk_fp8_f32 %[r1], %[t], %[ts]\n"
        "v_and_b32 %[r0], 0xff, %[r0]\n"
        "v_and_b32 %[r1], 0xff, %[r1]\n"
        OVFL(0)
        : [r0] "=&v"(r0), [r1] "=&v"(r1), [t] "=&v"(t), [ts] "=&s"(ts) : [x] "v"(x) : "vcc", "scc");
  } else if constexpr (P == STRAIGHT_SP) {
    asm volatile(ENTRY
        "s_mov_b32 %[ts], 0xc3f00000\n"
        "s_wait_alu depctr_sa_sdst(0)\n"
        "v_maxmin_num_f32 %[t], %[x], %[ts], 0x43f00000\n"
        "v_cmp_class_f32_e64 vcc_lo, %[x], 0x204\n"
        "v_cndmask_b32_e32 %[t], %[x], %[t], vcc_lo\n"
        OVFL(1)
        "v_cvt_pk_fp8_f32 %[t], %[t], %[ts]\n"
        OVFL(0)
        "v_cvt_pk_fp8_f32 %[r0], %[x], %[ts]\n"
        "v_and_b32 %[r0], 0xff, %[r0]\n"
        "v_and_b32 %[r1], 0xff, %[t]\n"
        OVFL(0)
        : [r0] "=&v"(r0), [r1] "=&v"(r1), [t] "=&v"(t), [ts] "=&s"(ts) : [x] "v"(x) : "vcc", "scc");
  }
  out[2 * i] = r0;
  out[2 * i + 1] = r1;
}

typedef void (*Kernel)(const float *, uint32_t *, uint32_t, uint32_t, float, uint32_t);
static const Kernel kKernels[NPATTERNS] = {replay<0>, replay<1>, replay<2>, replay<3>,
                                           replay<4>, replay<5>, replay<6>, replay<7>};

#define HC(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); return 2; } } while (0)

int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: llpc_replay <pattern> <input.bin> [flag=1] [n=4]\n"); return 1; }
  int p = -1;
  for (int j = 0; j < NPATTERNS; j++) if (!strcmp(argv[1], kNames[j])) p = j;
  if (p < 0) { fprintf(stderr, "unknown pattern %s\n", argv[1]); return 1; }
  const uint32_t flag = argc > 3 ? (uint32_t)atoi(argv[3]) : 1u, n = argc > 4 ? (uint32_t)atoi(argv[4]) : 4u;

  FILE *f = fopen(argv[2], "rb");
  if (!f) { perror(argv[2]); return 1; }
  std::vector<float> xs;
  float v;
  while (fread(&v, 4, 1, f) == 1) xs.push_back(v);
  fclose(f);
  const uint32_t count = (uint32_t)xs.size();

  hipDeviceProp_t prop;
  HC(hipGetDeviceProperties(&prop, 0));
  if (!strstr(prop.gcnArchName, "gfx1201")) { fprintf(stderr, "device is %s, not gfx1201\n", prop.gcnArchName); return 3; }
  printf("DEVICE %s (%s)\n", prop.name, prop.gcnArchName);
  printf("DRIVER ROCm HIP replay of RGA 2.15 LLPC -O ISA, pattern %s, flag %u, n %u\n", kNames[p], flag, n);

  float *din; uint32_t *dout;
  HC(hipMalloc(&din, count * 4));
  HC(hipMalloc(&dout, count * 8));
  HC(hipMemcpy(din, xs.data(), count * 4, hipMemcpyHostToDevice));
  HC(hipMemset(dout, 0xee, count * 8));
  hipLaunchKernelGGL(kKernels[p], dim3((count + 63) / 64), dim3(64), 0, 0, din, dout, flag, n, 1.0f, count);
  HC(hipGetLastError());
  HC(hipDeviceSynchronize());
  std::vector<uint32_t> o(count * 2);
  HC(hipMemcpy(o.data(), dout, count * 8, hipMemcpyDeviceToHost));
  for (uint32_t j = 0; j < count; j++) {
    uint32_t xb;
    memcpy(&xb, &xs[j], 4);
    printf("%u %08x %02x %02x\n", j, xb, o[2 * j], o[2 * j + 1]);
  }
  return 0;
}
