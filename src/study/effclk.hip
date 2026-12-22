// effclk: effective shader-core clock under a sustained matrix-instruction load.
// Compares each wave's SHADER_CYCLES counter with the 100 MHz REALTIME counter.
// Build: hipcc -O3 -std=c++17 --offload-arch=gfx1201 src/study/effclk.hip -o effclk
// Usage: effclk <0 = INT8 WMMA | 1 = FP32 FMA | 2 = s_sleep> [seconds] [--break]
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

#define GRID  256  /* 64 CUs * 4 resident blocks */
#define BLOCK 256  /* 8 waves of 32 */
#define NOUT  (GRID * 5)

typedef int __attribute__((ext_vector_type(2))) v2i;
typedef int __attribute__((ext_vector_type(8))) v8i;

__device__ inline unsigned cyc_lo() { unsigned r; asm volatile("s_getreg_b32 %0, hwreg(HW_REG_SHADER_CYCLES_LO)" : "=s"(r)); return r; }
__device__ inline unsigned cyc_hi() { unsigned r; asm volatile("s_getreg_b32 %0, hwreg(HW_REG_SHADER_CYCLES_HI)" : "=s"(r)); return r; }
__device__ inline unsigned long long realtime() { unsigned long long r; asm volatile("s_sendmsg_rtn_b64 %0, sendmsg(MSG_RTN_GET_REALTIME)\n\ts_wait_kmcnt 0" : "=s"(r)); return r; }

// SHADER_CYCLES is a free-running 64-bit counter; the halves can tear across reads.
__device__ inline unsigned long long cyc64() {
  unsigned h1 = cyc_hi(), lo = cyc_lo(), h2 = cyc_hi();
  if (h1 != h2) lo = cyc_lo();
  return ((unsigned long long)h2 << 32) | lo;
}

__global__ void load_kernel(int iters, unsigned long long *out, int mode) {
  const int b = blockIdx.x;
  unsigned long long rt0 = 0, rt1 = 0, cyc0 = 0, cyc1 = 0;
  unsigned hwid = 0;
  v2i a, vb;
  v8i acc[4];
  float x[8];

  for (int k = 0; k < 2; k++) {
    a[k] = (int)threadIdx.x * 3 + k + 1;
    vb[k] = b * 5 + k + 7;
  }
  for (int k = 0; k < 4; k++)
    for (int j = 0; j < 8; j++) acc[k][j] = 0;
  for (int k = 0; k < 8; k++) x[k] = (float)threadIdx.x * 1e-3f + (float)k;

  __syncthreads();
  if (threadIdx.x == 0) {  /* lane 0 of wave 0 */
    rt0 = realtime();
    cyc0 = cyc64();
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID1)" : "=s"(hwid));
  }

  if (mode == 0) {
    for (int it = 0; it < iters; it++) {
      #pragma unroll
      for (int k = 0; k < 4; k++)
        acc[k] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, vb, acc[k], false);
    }
  } else if (mode == 1) {
    const float m = 1.0000001f, c = 1e-7f;
    for (int it = 0; it < iters; it++) {
      #pragma unroll
      for (int k = 0; k < 8; k++) { x[k] = fmaf(x[k], m, c); x[k] = fmaf(x[k], m, c); }
    }
  } else {
    for (int it = 0; it < iters; it++) __builtin_amdgcn_s_sleep(1);
  }

  // Consume the loop results before the closing barrier so the work sits inside the timed region.
  unsigned long long sig = 0;
  if (mode == 0) {
    for (int k = 0; k < 4; k++)
      for (int j = 0; j < 8; j++) sig += (unsigned)acc[k][j];
  } else if (mode == 1) {
    union { float f; unsigned u; } bits;
    for (int k = 0; k < 8; k++) { bits.f = x[k]; sig += bits.u; }
  } else {
    sig = threadIdx.x;
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    rt1 = realtime();
    cyc1 = cyc64();
    out[b * 5 + 0] = rt0;
    out[b * 5 + 1] = cyc0;
    out[b * 5 + 2] = rt1;
    out[b * 5 + 3] = cyc1;
    out[b * 5 + 4] = hwid;
  }
  if (sig == 0x7fffffffull) out[b * 5 + 4] = sig;  // unreachable; keeps the loop from being removed
}

static void die(hipError_t e, const char *what, int line) {
  fprintf(stderr, "HIP error at line %d (%s): %s\n", line, what, hipGetErrorString(e));
  exit(1);
}
#define HC(x) do { hipError_t _e = (x); if (_e != hipSuccess) die(_e, #x, __LINE__); } while (0)

static double med(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static double pctl(std::vector<double> v, double p) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[(size_t)(p * (double)(v.size() - 1))];
}

static void stamp(const char *tag) {
  auto now = std::chrono::system_clock::now();
  time_t secs = std::chrono::system_clock::to_time_t(now);
  long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000;
  struct tm tmv;
  localtime_r(&secs, &tmv);
  char buf[64];
  strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%S", &tmv);
  printf("%s %s.%03lld\n", tag, buf, ms < 0 ? ms + 1000 : ms);
}

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: effclk <mode 0|1|2> [seconds] [--break]\n"); return 1; }
  int mode = atoi(argv[1]);
  double seconds = 15.0;
  bool brk = false;
  for (int i = 2; i < argc; i++) {
    if (strcmp(argv[i], "--break") == 0) brk = true;
    else seconds = atof(argv[i]);
  }
  if (mode < 0 || mode > 2) { fprintf(stderr, "effclk: mode must be 0, 1 or 2\n"); return 1; }
  if (!(seconds > 0.0)) seconds = 15.0;

  const double rt_hz = brk ? 50e6 : 100e6;
  const double waves = (double)GRID * (double)BLOCK / 32.0;

  unsigned long long *d_out = nullptr, *h_out = (unsigned long long *)malloc(sizeof(unsigned long long) * NOUT);
  if (!h_out) { fprintf(stderr, "effclk: out of memory\n"); return 1; }
  HC(hipMalloc((void **)&d_out, sizeof(unsigned long long) * NOUT));
  hipEvent_t ev0, ev1;
  HC(hipEventCreate(&ev0));
  HC(hipEventCreate(&ev1));

  auto run = [&](int it, double &wall_ms) {
    HC(hipEventRecord(ev0));
    load_kernel<<<GRID, BLOCK>>>(it, d_out, mode);
    HC(hipGetLastError());
    HC(hipEventRecord(ev1));
    HC(hipEventSynchronize(ev1));
    float ev_ms = 0.0f;
    HC(hipEventElapsedTime(&ev_ms, ev0, ev1));
    wall_ms = (double)ev_ms;
  };

  stamp("START");

  // Calibrate to a ~0.5 s launch: double until the launch clears 0.25 s, then scale.
  int iters = 1;
  double ms = 0.0;
  run(iters, ms);
  while (ms < 250.0 && iters < (1 << 29)) {
    iters *= 2;
    run(iters, ms);
  }
  if (ms > 0.0) {
    double target = (double)iters * (500.0 / ms);
    if (target < 1.0) target = 1.0;
    if (target > (double)(1 << 29)) target = (double)(1 << 29);
    iters = (int)target;
  }
  run(iters, ms);
  printf("CALIB iters=%d wall_ms=%.3f\n", iters, ms);

  auto t0 = std::chrono::steady_clock::now();
  std::vector<double> l_eff, l_cpi, l_rtvw;
  int launches = 0;
  double tsec = 0.0;

  while (launches == 0 || tsec < seconds) {
    double wall_ms = 0.0;
    run(iters, wall_ms);
    tsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    HC(hipMemcpy(h_out, d_out, sizeof(unsigned long long) * NOUT, hipMemcpyDeviceToHost));

    std::vector<double> eff, cpi;
    unsigned long long rt_first = ~0ull, rt_last = 0;
    for (int i = 0; i < GRID; i++) {
      unsigned long long rt0 = h_out[i * 5 + 0], cyc0 = h_out[i * 5 + 1];
      unsigned long long rt1 = h_out[i * 5 + 2], cyc1 = h_out[i * 5 + 3];
      if (rt1 <= rt0) continue;
      eff.push_back((double)(cyc1 - cyc0) / ((double)(rt1 - rt0) / 100.0));
      cpi.push_back((double)(cyc1 - cyc0) / (double)iters);
      rt_first = std::min(rt_first, rt0);
      rt_last = std::max(rt_last, rt1);
    }
    if (eff.empty()) { fprintf(stderr, "effclk: no usable blocks\n"); return 1; }

    const double emed = med(eff);
    // Blocks do not all run at once, so compare the span from the first block's start to the last block's end.
    const double rtvw = ((double)(rt_last - rt_first) / rt_hz) / (wall_ms / 1000.0);
    const double cpim = med(cpi);
    std::sort(eff.begin(), eff.end());

    printf("LAUNCH t=%.3f wall_ms=%.3f blocks=%zu effMHz med=%.1f min=%.1f max=%.1f"
           " rt_vs_wall=%.4f cycles_per_iter med=%.1f",
           tsec, wall_ms, eff.size(), emed, eff.front(), eff.back(), rtvw, cpim);
    if (mode == 0) {
      double tops = 2.0 * 16.0 * 16.0 * 16.0 * 4.0 * waves * (double)iters / (wall_ms / 1000.0) / 1e12;
      printf(" INT8 TOPS=%.3f", tops);
    } else if (mode == 1) {
      double tflops = 2.0 * 16.0 * 32.0 * waves * (double)iters / (wall_ms / 1000.0) / 1e12;
      printf(" FP32 TFLOP/s=%.3f", tflops);
    }
    printf("\n");

    l_eff.push_back(emed);
    l_cpi.push_back(cpim);
    l_rtvw.push_back(rtvw);
    launches++;
  }

  stamp("END");

  const double emed = med(l_eff);
  printf("SUMMARY mode=%d launches=%d effMHz median=%.1f p10=%.1f p90=%.1f cycles_per_iter median=%.1f\n",
         mode, launches, emed, pctl(l_eff, 0.10), pctl(l_eff, 0.90), med(l_cpi));

  char reason[192];
  reason[0] = '\0';
  for (size_t i = 0; i < l_rtvw.size(); i++) {
    if (fabs(l_rtvw[i] - 1.0) > 0.02) {
      snprintf(reason, sizeof reason, "rt_vs_wall %.4f outside 1+/-0.02 on launch %zu", l_rtvw[i], i);
      break;
    }
  }
  if (!reason[0] && (emed < 300.0 || emed > 4000.0))
    snprintf(reason, sizeof reason, "effMHz median %.1f outside 300..4000", emed);

  HC(hipEventDestroy(ev0));
  HC(hipEventDestroy(ev1));
  HC(hipFree(d_out));
  free(h_out);

  if (reason[0]) { printf("VERDICT effclk: FAIL %s\n", reason); return 1; }
  printf("VERDICT effclk: PASS\n");
  return 0;
}
