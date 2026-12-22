// FP64 GEMM emulated with INT8 WMMA residues (Ozaki scheme II, CRT) on gfx1201.
// Measurement driver: phase timings, rocBLAS dgemm baseline, accuracy against a
// double-double CPU reference. Algorithm and layouts: SPEC.md in the fragment set.
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <chrono>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "emu_host.h"
#include "emu_gemm.h"
#include "emu_gemm2.h"
#include "emu_split.h"
#include "emu_recombine.h"
#include "emu_recombine2.h"

#define HCHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "HIP error %s at %s:%d: %s\n", hipGetErrorName(e_), __FILE__, __LINE__, hipGetErrorString(e_)); \
    std::exit(2); } } while (0)
#define RCHECK(x) do { rocblas_status s_ = (x); if (s_ != rocblas_status_success) { \
    std::fprintf(stderr, "rocBLAS error %d at %s:%d\n", (int)s_, __FILE__, __LINE__); std::exit(2); } } while (0)

static int round_up(int x, int m) { return (x + m - 1) / m * m; }

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Time one launch with hipEvents (ms).
template <class F>
static double time_ms(hipEvent_t e0, hipEvent_t e1, F&& f) {
    HCHECK(hipEventRecord(e0, 0));
    f();
    HCHECK(hipEventRecord(e1, 0));
    HCHECK(hipEventSynchronize(e1));
    float ms = 0.f;
    HCHECK(hipEventElapsedTime(&ms, e0, e1));
    return ms;
}

// Distance in units of the larger value's ulp. Non-finite input gives infinity unless both are the same value.
static double ulps_apart(double a, double b) {
    if (a == b) return 0.0;
    if (!std::isfinite(a) || !std::isfinite(b)) return INFINITY;
    const double m = std::max(std::fabs(a), std::fabs(b));
    const double ulp = (m == DBL_MAX) ? m - std::nextafter(m, 0.0) : std::nextafter(m, INFINITY) - m;
    return std::fabs(a - b) / ulp;
}

static bool all_finite(const std::vector<double>& v) {
    for (double x : v) if (!std::isfinite(x)) return false;
    return true;
}

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: %s M N K n_moduli uniform|skew8|skew24|skew48 [--reps R] [--check] [--break] [--rec v1|v2] [--gemm v1|v2g2|v2g4] [--sgemm] [--rsrc-check] [--loop-gemm L]\n", argv[0]);
        return 2;
    }
    const int M = std::atoi(argv[1]), N = std::atoi(argv[2]), K = std::atoi(argv[3]);
    const int n = std::atoi(argv[4]);
    const std::string input = argv[5];
    int reps = 5;
    bool check = false, brk = false;
    int loop_gemm = 0;
    std::string rec = "v2";
    std::string gemm_ver = "v2g2";
    bool rsrc_check = false;
    bool sgemm = false;
    for (int a = 6; a < argc; ++a) {
        if (!std::strcmp(argv[a], "--reps") && a + 1 < argc) reps = std::atoi(argv[++a]);
        else if (!std::strcmp(argv[a], "--check")) check = true;
        else if (!std::strcmp(argv[a], "--gemm") && a + 1 < argc) gemm_ver = argv[++a];
        else if (!std::strcmp(argv[a], "--rsrc-check")) rsrc_check = true;
        else if (!std::strcmp(argv[a], "--sgemm")) sgemm = true;
        else if (!std::strcmp(argv[a], "--rec") && a + 1 < argc) rec = argv[++a];
        else if (!std::strcmp(argv[a], "--loop-gemm") && a + 1 < argc) loop_gemm = std::atoi(argv[++a]);
        else if (!std::strcmp(argv[a], "--break")) { brk = true; check = true; }
        else { std::fprintf(stderr, "unknown option %s\n", argv[a]); return 2; }
    }
    int phi = 0;
    if (input == "uniform") phi = 0;
    else if (input == "skew8") phi = 8;
    else if (input == "skew24") phi = 24;
    else if (input == "skew48") phi = 48;
    else { std::fprintf(stderr, "bad input kind %s\n", input.c_str()); return 2; }
    if (M < 1 || N < 1 || K < 1 || n < 6 || n > 20 || reps < 1) { std::fprintf(stderr, "bad arguments\n"); return 2; }

    const int Mp = round_up(M, 128), Np = round_up(N, 128), Kp = round_up(K, 16);
    if (Kp > 65536 || (long long)Mp * Np >= (1ll << 31)) { std::fprintf(stderr, "size outside kernel limits\n"); return 2; }
    const bool have128 = (n <= 16);
    if (gemm_ver != "v1" && gemm_ver != "v2g2" && gemm_ver != "v2g4") { std::fprintf(stderr, "--gemm must be v1, v2g2 or v2g4\n"); return 2; }
    const int gemm_g = gemm_ver == "v2g2" ? 2 : gemm_ver == "v2g4" ? 4 : 0;
    if (rec != "v1" && rec != "v2") { std::fprintf(stderr, "--rec must be v1 or v2\n"); return 2; }
    bool use_v2 = (rec == "v2");
    if (use_v2 && n != 12 && n != 14 && n != 16) {
        std::printf("NOTE: --rec v2 supports n = 12, 14, 16 only; using v1 for n = %d\n", n);
        use_v2 = false;
    }

    if (!emu_pairwise_coprime(n)) { std::fprintf(stderr, "moduli not coprime\n"); return 2; }
    const EmuTables tab = emu_tables(n);
    const int b = emu_bits(tab.log2P, K);  // padded zeros add nothing, so the true K sets the budget
    std::printf("fp64emu M=%d N=%d K=%d (padded %d x %d x %d) n=%d input=%s reps=%d log2P=%.2f b=%d\n",
                M, N, K, Mp, Np, Kp, n, input.c_str(), reps, tab.log2P, b);
    if (b < 8) { std::fprintf(stderr, "bit budget too small\n"); return 2; }

    // ---- inputs (original size), then padded copies ----
    std::vector<double> A((size_t)M * K), B((size_t)K * N);
    if (phi == 0) { emu_fill_uniform(A, 1234); emu_fill_uniform(B, 5678); }
    else { emu_fill_skewed(A, M, K, true, phi, 1234); emu_fill_skewed(B, K, N, false, phi, 5678); }
    if (sgemm) {  // FP32 study: every path (rocBLAS sgemm, emulation, reference) sees the same FP32-rounded inputs
        for (double& x : A) x = (double)(float)x;
        for (double& x : B) x = (double)(float)x;
    }
    std::vector<double> Ap((size_t)Mp * Kp, 0.0), Bp((size_t)Kp * Np, 0.0);
    for (int i = 0; i < M; ++i) std::memcpy(&Ap[(size_t)i * Kp], &A[(size_t)i * K], sizeof(double) * K);
    for (int k = 0; k < K; ++k) std::memcpy(&Bp[(size_t)k * Np], &B[(size_t)k * N], sizeof(double) * N);

    // ---- CPU reference runs while nothing else needs the CPU (before GPU work) ----
    std::vector<double> ref_hi, ref_lo, absprod;
    bool ref_ok = true;  // CPU reference has no NaN/Inf; every accuracy rule fails when it is false
    if (check) {
        auto t0 = std::chrono::steady_clock::now();
        emu_ref_gemm_dd(A, B, M, N, K, ref_hi, ref_lo, absprod);
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("CPU double-double reference: %.1f s\n", s);
        ref_ok = all_finite(ref_hi) && all_finite(ref_lo) && all_finite(absprod);
    }

    // ---- device buffers ----
    double *dA, *dB, *dCrb, *dC128, *dC64;
    int8_t *dApack, *dBpack, *dCres;
    int *dsA, *dsB, *dmod, *dpow, *dinv;
    float* dinvm;
    const size_t packA = (size_t)n * Mp * Kp, packB = (size_t)n * Np * Kp, resN = (size_t)n * Mp * Np;
    HCHECK(hipMalloc(&dA, sizeof(double) * Ap.size()));
    HCHECK(hipMalloc(&dB, sizeof(double) * Bp.size()));
    HCHECK(hipMalloc(&dCrb, sizeof(double) * (size_t)Mp * Np));
    dC128 = nullptr;
    if (have128) HCHECK(hipMalloc(&dC128, sizeof(double) * (size_t)Mp * Np));
    HCHECK(hipMalloc(&dC64, sizeof(double) * (size_t)Mp * Np));
    HCHECK(hipMalloc(&dApack, packA));
    HCHECK(hipMalloc(&dBpack, packB));
    HCHECK(hipMalloc(&dCres, resN));
    HCHECK(hipMalloc(&dsA, sizeof(int) * Mp));
    HCHECK(hipMalloc(&dsB, sizeof(int) * Np));
    HCHECK(hipMalloc(&dmod, sizeof(int) * n));
    HCHECK(hipMalloc(&dpow, sizeof(int) * n));
    HCHECK(hipMalloc(&dinvm, sizeof(float) * n));
    HCHECK(hipMalloc(&dinv, sizeof(int) * n * n));
    HCHECK(hipMemcpy(dA, Ap.data(), sizeof(double) * Ap.size(), hipMemcpyHostToDevice));
    HCHECK(hipMemcpy(dB, Bp.data(), sizeof(double) * Bp.size(), hipMemcpyHostToDevice));
    {
        std::vector<int> mod(n), pw(n), inv((size_t)n * n, 0);
        std::vector<float> im(n);
        for (int k = 0; k < n; ++k) { mod[k] = EMU_MODULI[k]; pw[k] = tab.pow16[k]; im[k] = tab.inv_m[k]; }
        // The recombine kernel reads inv[j * n + k]: pack the host's 20 x 20 table to stride n.
        for (int j = 0; j < n; ++j) for (int k = 0; k < n; ++k) inv[(size_t)j * n + k] = tab.inv[j][k];
        HCHECK(hipMemcpy(dmod, mod.data(), sizeof(int) * n, hipMemcpyHostToDevice));
        HCHECK(hipMemcpy(dpow, pw.data(), sizeof(int) * n, hipMemcpyHostToDevice));
        HCHECK(hipMemcpy(dinvm, im.data(), sizeof(float) * n, hipMemcpyHostToDevice));
        HCHECK(hipMemcpy(dinv, inv.data(), sizeof(int) * n * n, hipMemcpyHostToDevice));
    }
    float *dW2 = nullptr, *dR2 = nullptr, *dm2 = nullptr, *dim2 = nullptr;
    if (use_v2) {
        std::vector<float> W2, R2, m2, im2;
        std::vector<int> mod(EMU_MODULI, EMU_MODULI + n);
        emu_recombine2_tables(n, mod.data(), W2, R2, m2, im2);
        HCHECK(hipMalloc(&dW2, sizeof(float) * W2.size())); HCHECK(hipMalloc(&dR2, sizeof(float) * n));
        HCHECK(hipMalloc(&dm2, sizeof(float) * n)); HCHECK(hipMalloc(&dim2, sizeof(float) * n));
        HCHECK(hipMemcpy(dW2, W2.data(), sizeof(float) * W2.size(), hipMemcpyHostToDevice));
        HCHECK(hipMemcpy(dR2, R2.data(), sizeof(float) * n, hipMemcpyHostToDevice));
        HCHECK(hipMemcpy(dm2, m2.data(), sizeof(float) * n, hipMemcpyHostToDevice));
        HCHECK(hipMemcpy(dim2, im2.data(), sizeof(float) * n, hipMemcpyHostToDevice));
    }
    if (rsrc_check) {  // bring-up of the buffer descriptor used by GEMM v2: 8 bytes per lane, compare bytes
        const size_t bytes = 8192;
        std::vector<int8_t> hs(bytes), hd(256);
        std::mt19937_64 rg(7);
        for (auto& x : hs) x = (int8_t)rg();
        int8_t *ds, *dd;
        HCHECK(hipMalloc(&ds, bytes)); HCHECK(hipMalloc(&dd, 256));
        HCHECK(hipMemcpy(ds, hs.data(), bytes, hipMemcpyHostToDevice));
        int bad_total = 0;
        for (unsigned off : {0u, 256u, 512u, 4096u, 7936u}) {
            HCHECK(hipMemset(dd, 0, 256));
            emu_gemm2_rsrc_check<<<1, 32>>>(ds, dd, bytes, off);
            HCHECK(hipDeviceSynchronize());
            HCHECK(hipMemcpy(hd.data(), dd, 256, hipMemcpyDeviceToHost));
            int bad = 0, zeros = 0;
            for (int i = 0; i < 256; ++i) { if (hd[i] != hs[off + i]) ++bad; if (hd[i] == 0) ++zeros; }
            std::printf("RSRC check offset %5u: %d of 256 bytes differ (%d zero bytes returned)\n", off, bad, zeros);
            bad_total += bad;
        }
        std::printf("RSRC check (flags 0x%08x): %s\n", (unsigned)EMU_GEMM2_BUF_FLAGS, bad_total ? "FAIL" : "ok");
        return bad_total ? 1 : 0;
    }
    std::printf("gemm version: %s\n", gemm_ver.c_str());
    std::printf("recombine version: %s\n", use_v2 ? "v2 (dot-product Garner)" : "v1 (sequential Garner)");
    HCHECK(hipMemset(dCres, 0, resN));
    rocblas_handle rb;
    RCHECK(rocblas_create_handle(&rb));
    hipEvent_t e0, e1;
    HCHECK(hipEventCreate(&e0));
    HCHECK(hipEventCreate(&e1));

    float *dAf = nullptr, *dBf = nullptr, *dCf = nullptr;
    if (sgemm) {
        std::vector<float> f;
        f.assign(Ap.begin(), Ap.end());
        HCHECK(hipMalloc(&dAf, sizeof(float) * f.size()));
        HCHECK(hipMemcpy(dAf, f.data(), sizeof(float) * f.size(), hipMemcpyHostToDevice));
        f.assign(Bp.begin(), Bp.end());
        HCHECK(hipMalloc(&dBf, sizeof(float) * f.size()));
        HCHECK(hipMemcpy(dBf, f.data(), sizeof(float) * f.size(), hipMemcpyHostToDevice));
        HCHECK(hipMalloc(&dCf, sizeof(float) * (size_t)Mp * Np));
    }
    auto run_sg = [&]() {
        const float alpha = 1.0f, beta = 0.0f;
        RCHECK(rocblas_sgemm(rb, rocblas_operation_none, rocblas_operation_none, N, M, K, &alpha, dBf, Np, dAf, Kp, &beta, dCf, Np));
    };
    // Row-major C = A*B through column-major rocBLAS: C^T = B^T * A^T.
    auto run_rb = [&]() {
        const double alpha = 1.0, beta = 0.0;
        RCHECK(rocblas_dgemm(rb, rocblas_operation_none, rocblas_operation_none, N, M, K, &alpha, dB, Np, dA, Kp, &beta, dCrb, Np));
    };
    auto run_splitA = [&]() { HCHECK(emu_split_A_launch(dA, Mp, Kp, b, n, dmod, dpow, dinvm, dsA, dApack, 0)); };
    auto run_splitB = [&]() { HCHECK(emu_split_B_launch(dB, Kp, Np, b, n, dmod, dpow, dinvm, dsB, dBpack, 0)); };
    auto run_gemm = [&]() {
        if (gemm_g) emu_gemm_res2_dispatch(gemm_g, dApack, dBpack, dCres, Mp, Np, Kp, n, dmod, dpow, dinvm, 0);
        else emu_gemm_res_launch(dApack, dBpack, dCres, Mp, Np, Kp, n, dmod, dpow, dinvm, 0);
        HCHECK(hipPeekAtLastError()); };
    auto run_r128 = [&]() {
        if (use_v2) emu_recombine2_dispatch(n, true, dCres, Mp, Np, dW2, dR2, dm2, dim2, dsA, dsB, dC128, 0);
        else emu_recombine_launch<true>(dCres, Mp, Np, n, dmod, dinv, dinvm, dsA, dsB, dC128, 0);
        HCHECK(hipPeekAtLastError()); };
    auto run_r64 = [&]() {
        if (use_v2) emu_recombine2_dispatch(n, false, dCres, Mp, Np, dW2, dR2, dm2, dim2, dsA, dsB, dC64, 0);
        else emu_recombine_launch<false>(dCres, Mp, Np, n, dmod, dinv, dinvm, dsA, dsB, dC64, 0);
        HCHECK(hipPeekAtLastError()); };

    // warm-up (also loads rocBLAS kernels)
    if (loop_gemm > 0) {  // clock sampling aid: run only the GEMM phase repeatedly, then exit
        run_splitA(); run_splitB(); run_gemm();
        HCHECK(hipDeviceSynchronize());
        const double ms = time_ms(e0, e1, [&]() { for (int r = 0; r < loop_gemm; ++r) run_gemm(); }) / loop_gemm;
        std::printf("GEMM-only loop: %d runs, %.3f ms each, %.1f INT8 TOPS\n", loop_gemm, ms, 2.0 * Mp * (double)Np * Kp * n / (ms * 1e-3) / 1e12);
        return 0;
    }
    // Warm up for at least 0.5 s of wall time so the clocks are up before timing.
    {
        const auto w0 = std::chrono::steady_clock::now();
        do {
            run_rb(); run_splitA(); run_splitB(); run_gemm(); if (have128) run_r128(); run_r64();
            HCHECK(hipDeviceSynchronize());
        } while (std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count() < 0.5);
    }

    // Three separate loops so each sees its own cache state: rocBLAS alone, the emulation pipeline back to back
    // (one event pair around all its kernels), and the per-phase breakdown.
    std::vector<double> t_rb, t_pipe128, t_pipe64, t_sA, t_sB, t_g, t_r128, t_r64;
    for (int r = 0; r < reps; ++r) t_rb.push_back(time_ms(e0, e1, run_rb));
    if (sgemm) {
        for (int w = 0; w < 5; ++w) run_sg();
        HCHECK(hipDeviceSynchronize());
        std::vector<double> t_sg;
        for (int r = 0; r < reps; ++r) t_sg.push_back(time_ms(e0, e1, run_sg));
        const double msg = median(t_sg);
        std::printf("  rocblas_sgemm      %9.3f ms   %8.3f FP32 TFLOP/s\n", msg, 2.0 * M * (double)N * K / (msg * 1e-3) / 1e12);
        std::printf("CSVSG,%d,%d,%d,%.4f\n", M, N, K, msg);
    }
    for (int r = 0; r < reps; ++r) {
        if (have128) t_pipe128.push_back(time_ms(e0, e1, [&]() { run_splitA(); run_splitB(); run_gemm(); run_r128(); }));
        t_pipe64.push_back(time_ms(e0, e1, [&]() { run_splitA(); run_splitB(); run_gemm(); run_r64(); }));
    }
    for (int r = 0; r < reps; ++r) {
        t_sA.push_back(time_ms(e0, e1, run_splitA));
        t_sB.push_back(time_ms(e0, e1, run_splitB));
        t_g.push_back(time_ms(e0, e1, run_gemm));
        if (have128) t_r128.push_back(time_ms(e0, e1, run_r128));
        t_r64.push_back(time_ms(e0, e1, run_r64));
    }
    const double m_rb = median(t_rb), m_sA = median(t_sA), m_sB = median(t_sB), m_g = median(t_g);
    const double m_r128 = have128 ? median(t_r128) : 0.0, m_r64 = median(t_r64);
    const double p128 = have128 ? median(t_pipe128) : 0.0, p64 = median(t_pipe64);
    const double flop = 2.0 * M * (double)N * K;
    const double tf_rb = flop / (m_rb * 1e-3) / 1e12;
    const double tf_128 = have128 ? flop / (p128 * 1e-3) / 1e12 : 0.0;
    const double tf_64 = flop / (p64 * 1e-3) / 1e12;
    const double tops = 2.0 * Mp * (double)Np * Kp * n / (m_g * 1e-3) / 1e12;
    std::printf("TIMES median ms over %d reps:\n", reps);
    std::printf("  rocblas_dgemm      %9.3f ms   %8.3f FP64 TFLOP/s\n", m_rb, tf_rb);
    std::printf("  split A            %9.3f ms\n", m_sA);
    std::printf("  split B            %9.3f ms\n", m_sB);
    std::printf("  GEMM (%2d moduli)   %9.3f ms   %8.2f INT8 TOPS\n", n, m_g, tops);
    if (have128) std::printf("  recombine INT128   %9.3f ms\n", m_r128); else std::printf("  recombine INT128   n/a (n > 16)\n");
    std::printf("  recombine FP64     %9.3f ms\n", m_r64);
    if (have128) std::printf("  pipeline back-to-back (INT128) %9.3f ms   %8.3f FP64 TFLOP/s   (%.2fx rocBLAS)   sum of phases %9.3f ms\n",
                             p128, tf_128, tf_128 / tf_rb, m_sA + m_sB + m_g + m_r128);
    std::printf("  pipeline back-to-back (FP64)   %9.3f ms   %8.3f FP64 TFLOP/s   (%.2fx rocBLAS)   sum of phases %9.3f ms\n",
                p64, tf_64, tf_64 / tf_rb, m_sA + m_sB + m_g + m_r64);
    std::printf("CSV,%d,%d,%d,%d,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", M, N, K, n, input.c_str(),
                m_rb, m_sA, m_sB, m_g, m_r128, m_r64, tf_rb, tf_64);
    std::printf("CSVPIPE,%d,%d,%d,%d,%s,%.4f,%.4f\n", M, N, K, n, input.c_str(), p128, p64);

    int rc = 0;
    bool v2_host_ok = true;
    if (check) {
        if (use_v2) {
            std::vector<int> mod(EMU_MODULI, EMU_MODULI + n);
            const bool hok = emu_recombine2_host_check(n, mod.data(), 12345, 20000);
            std::printf("v2 host self-check (20000 random X, same float code on the CPU): %s\n", hok ? "ok" : "FAIL");
            v2_host_ok = hok;
        }
        if (brk) {
            // Add 1 to one residue byte of plane 2 at element (0,0), then recombine again.
            int8_t byte = 0;
            int8_t* p = dCres + (size_t)2 * Mp * Np;
            HCHECK(hipMemcpy(&byte, p, 1, hipMemcpyDeviceToHost));
            byte = (int8_t)(byte + 1);
            HCHECK(hipMemcpy(p, &byte, 1, hipMemcpyHostToDevice));
            if (have128) run_r128();
            run_r64();
            HCHECK(hipDeviceSynchronize());
            std::printf("BREAK: added 1 to Cres plane 2, element (0,0), before recombine\n");
        }
        std::vector<double> hrb((size_t)Mp * Np), h128(have128 ? (size_t)Mp * Np : 0), h64((size_t)Mp * Np);
        HCHECK(hipMemcpy(hrb.data(), dCrb, sizeof(double) * hrb.size(), hipMemcpyDeviceToHost));
        if (have128) HCHECK(hipMemcpy(h128.data(), dC128, sizeof(double) * h128.size(), hipMemcpyDeviceToHost));
        HCHECK(hipMemcpy(h64.data(), dC64, sizeof(double) * h64.size(), hipMemcpyDeviceToHost));
        std::vector<double> crb((size_t)M * N), c128(have128 ? (size_t)M * N : 0), c64((size_t)M * N);
        for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) {
            const size_t s = (size_t)i * Np + j, d = (size_t)i * N + j;
            crb[d] = hrb[s]; if (have128) c128[d] = h128[s]; c64[d] = h64[s];
        }
        const double u53 = std::ldexp(1.0, -53);
        // Per-element denominator of the truncation bound (see RESULTS.md): rowmax|A_i| * sum|B_j| + sum|A_i| * colmax|B_j|.
        std::vector<double> rmaxA(M, 0.0), rsumA(M, 0.0), cmaxB(N, 0.0), csumB(N, 0.0);
        for (int i = 0; i < M; ++i) for (int k = 0; k < K; ++k) {
            const double v = std::fabs(A[(size_t)i * K + k]); rmaxA[i] = std::max(rmaxA[i], v); rsumA[i] += v;
        }
        for (int k = 0; k < K; ++k) for (int j = 0; j < N; ++j) {
            const double v = std::fabs(B[(size_t)k * N + j]); cmaxB[j] = std::max(cmaxB[j], v); csumB[j] += v;
        }
        struct Acc { bool finite; size_t zero_bad; EmuErr e; double err2; };
        // Finite check and zero-product check first (emu_error skips absprod == 0 and cannot sort NaN).
        auto analyse = [&](const std::vector<double>& c) {
            Acc a{ref_ok && all_finite(c), 0, EmuErr{INFINITY, INFINITY}, INFINITY};
            if (!a.finite) return a;
            double e2 = 0.0;
            for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) {
                const size_t d = (size_t)i * N + j;
                if (absprod[d] == 0.0 && c[d] != 0.0) ++a.zero_bad;
                const double den = rmaxA[i] * csumB[j] + rsumA[i] * cmaxB[j];
                const double diff = std::fabs((c[d] - ref_hi[d]) - ref_lo[d]);
                if (den == 0.0) { if (!(diff == 0.0)) e2 = INFINITY; }
                else { const double q = diff / den; if (!(q <= e2)) e2 = q; }  // std::max would drop a NaN
            }
            a.e = emu_error(c, ref_hi, ref_lo, absprod);
            a.err2 = e2;
            return a;
        };
        bool sg_finite = true, sg_emu_finite = true;
        if (sgemm) {  // errors against the exact product of the FP32-rounded inputs, in units of 2^-24
            std::vector<float> hcf((size_t)Mp * Np);
            HCHECK(hipMemcpy(hcf.data(), dCf, sizeof(float) * hcf.size(), hipMemcpyDeviceToHost));
            std::vector<double> csg((size_t)M * N), cef((size_t)M * N);
            for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) {
                csg[(size_t)i * N + j] = hcf[(size_t)i * Np + j];
                cef[(size_t)i * N + j] = (double)(float)(have128 ? c128[(size_t)i * N + j] : c64[(size_t)i * N + j]);
            }
            const double u24 = std::ldexp(1.0, -24);
            // emu_error sorts, and a NaN in std::sort is undefined behaviour: only call it on finite data.
            sg_finite = ref_ok && all_finite(csg);
            sg_emu_finite = ref_ok && all_finite(cef);
            const EmuErr nonfinite{INFINITY, INFINITY};
            const EmuErr es = sg_finite ? emu_error(csg, ref_hi, ref_lo, absprod) : nonfinite;
            const EmuErr ef = sg_emu_finite ? emu_error(cef, ref_hi, ref_lo, absprod) : nonfinite;
            std::printf("SGEMM ACCURACY vs double-double product of the FP32-rounded inputs, units of 2^-24:\n");
            std::printf("  rocblas_sgemm (FP32 out)          max %.3e (%7.3f u)  median %.3e (%7.3f u)\n", es.max_rel, es.max_rel / u24, es.median_rel, es.median_rel / u24);
            std::printf("  emulation n=%d rounded to FP32     max %.3e (%7.3f u)  median %.3e (%7.3f u)\n", n, ef.max_rel, ef.max_rel / u24, ef.median_rel, ef.median_rel / u24);
        }
        const Acc arb = analyse(crb);
        const Acc a128 = have128 ? analyse(c128) : Acc{true, 0, EmuErr{0, 0}, 0.0};
        const Acc a64 = analyse(c64);
        const EmuErr erb = arb.e, e128 = a128.e, e64 = a64.e;
        std::printf("ACCURACY (|C-Cref| / sum|A||B|), max and median, in absolute and in units of 2^-53:\n");
        std::printf("  rocblas_dgemm     max %.3e (%8.2f u)  median %.3e (%8.2f u)\n", erb.max_rel, erb.max_rel / u53, erb.median_rel, erb.median_rel / u53);
        if (have128) std::printf("  emulation INT128  max %.3e (%8.2f u)  median %.3e (%8.2f u)\n", e128.max_rel, e128.max_rel / u53, e128.median_rel, e128.median_rel / u53);
        std::printf("  emulation FP64    max %.3e (%8.2f u)  median %.3e (%8.2f u)\n", e64.max_rel, e64.max_rel / u53, e64.median_rel, e64.median_rel / u53);
        const double trunc_term = 1.5 * std::ldexp(1.0, 1 - b);
        const double lim2_128 = trunc_term + 4.0 * u53, lim2_64 = trunc_term + n * u53;
        std::printf("ERR2 (|C-Cref| / (rowmax|A| sum|B| + sum|A| colmax|B|)), max: rocBLAS %.3e", arb.err2);
        if (have128) std::printf("  INT128 %.3e (bound %.3e)", a128.err2, lim2_128);
        std::printf("  FP64 %.3e (bound %.3e)   b=%d\n", a64.err2, lim2_64, b);

        // INT128 vs FP64 recombine, per element, in ulps.
        double maxulp = 0.0; size_t over4 = 0;
        if (have128) for (size_t i = 0; i < c128.size(); ++i) {
            const double u = ulps_apart(c128[i], c64[i]);
            if (!(u <= maxulp)) maxulp = u;
            if (!(u <= 4.0)) ++over4;
        }

        // Host Garner cross-check on 16 random elements.
        std::vector<int8_t> hres(resN);
        std::vector<int> hsA(Mp), hsB(Np);
        HCHECK(hipMemcpy(hres.data(), dCres, resN, hipMemcpyDeviceToHost));
        HCHECK(hipMemcpy(hsA.data(), dsA, sizeof(int) * Mp, hipMemcpyDeviceToHost));
        HCHECK(hipMemcpy(hsB.data(), dsB, sizeof(int) * Np, hipMemcpyDeviceToHost));
        std::mt19937_64 rng(99);
        double g128 = 0.0, g64 = 0.0;
        for (int s = 0; s < 16; ++s) {
            const int i = (int)(rng() % (uint64_t)M), j = (int)(rng() % (uint64_t)N);
            int c[20];
            for (int k = 0; k < n; ++k) c[k] = hres[(size_t)k * Mp * Np + (size_t)i * Np + j];
            long double X = 0.0L;
            emu_garner_reference(c, n, tab, &X);
            const double expect = (double)std::ldexp(X, -(hsA[i] + hsB[j]));
            if (have128) { const double u = ulps_apart(c128[(size_t)i * N + j], expect); if (!(u <= g128)) g128 = u; }
            { const double u = ulps_apart(c64[(size_t)i * N + j], expect); if (!(u <= g64)) g64 = u; }
        }
        if (have128) std::printf("GARNER host cross-check, 16 elements: max diff INT128 %.2f ulp, FP64 %.2f ulp\n", g128, g64);
        else std::printf("GARNER host cross-check, 16 elements: max diff FP64 %.2f ulp\n", g64);
        if (have128) std::printf("INT128 vs FP64 recombine: max %.2f ulp, elements over 4 ulp: %zu of %zu\n", maxulp, over4, c128.size());

        // ---- verdict ----
        bool fail = false;
        auto rule = [&](bool ok, const char* text) { std::printf("RULE %s: %s\n", text, ok ? "ok" : "FAIL"); if (!ok) fail = true; };
        char buf[256];
        if (use_v2) rule(v2_host_ok, "v2 host self-check");
        rule(ref_ok, "CPU double-double reference finite");
        if (sgemm) {  // the accuracy numbers above stay INFO; only finiteness is judged
            rule(sg_finite, "rocblas_sgemm output finite");
            rule(sg_emu_finite, "emulation output rounded to FP32 finite");
        }
        rule(a64.finite && a64.zero_bad == 0, "FP64 output finite and zero where the product is zero");
        if (have128) rule(a128.finite && a128.zero_bad == 0, "INT128 output finite and zero where the product is zero");
        // Rule 3 (every n and input): truncation bound from the method.
        if (have128) {
            std::snprintf(buf, sizeof buf, "truncation bound INT128: err2 max %.3e <= %.3e", a128.err2, lim2_128);
            rule(std::isfinite(lim2_128) && a128.err2 <= lim2_128, buf);
        }
        std::snprintf(buf, sizeof buf, "truncation bound FP64: err2 max %.3e <= %.3e", a64.err2, lim2_64);
        rule(std::isfinite(lim2_64) && a64.err2 <= lim2_64, buf);
        // Rule 1: against rocBLAS, n = 16 uniform.
        const double lim50 = std::ldexp(1.0, -50);
        const bool rule1 = brk || (n == 16 && phi == 0 && K <= 4096);
        if (rule1) {
            rule(arb.finite && arb.zero_bad == 0, "rocBLAS dgemm output finite and zero where the product is zero");
            auto judge = [&](const char* name, const EmuErr& e) {
                std::snprintf(buf, sizeof buf, "accuracy %s max error %.3e <= 4 x rocBLAS max (%.3e) or < 2^-50 (%.3e)",
                              name, e.max_rel, 4.0 * erb.max_rel, lim50);
                // erb.max_rel is INFINITY when rocBLAS output is not finite: the bound would then accept anything.
                rule(std::isfinite(erb.max_rel) && std::isfinite(e.max_rel) &&
                         (e.max_rel <= 4.0 * erb.max_rel || e.max_rel < lim50), buf);
            };
            if (have128) judge("INT128", e128);
            judge("FP64", e64);
        } else {
            std::printf("INFO (no bound) accuracy vs rocBLAS: no bound for this case (rule needs n=16, uniform, K<=4096); "
                        "only the method's truncation bound above is judged, FP64-level accuracy is not claimed\n");
        }
        // Host Garner: INT128 within 4 ulp; FP64 Horner within n-1 ulp (n-1 fma roundings of 2^-53 relative).
        if (have128) {
            std::snprintf(buf, sizeof buf, "host Garner INT128 within 4 ulp on 16 elements (max %.2f)", g128);
            rule(g128 <= 4.0, buf);
            std::printf("INFO recombines: INT128 vs FP64 max %.2f ulp, elements over 4 ulp: %zu of %zu (not judged)\n",
                        maxulp, over4, c128.size());
        }
        std::snprintf(buf, sizeof buf, "host Garner FP64 within %d ulp on 16 elements (max %.2f)", n - 1, g64);
        rule(g64 <= (double)(n - 1), buf);
        std::printf("VERDICT: %s%s%s\n", fail ? "FAIL" : "PASS", brk ? (fail ? " (perturbation caught)" : " (perturbation NOT caught)") : "",
                    (!fail && !rule1) ? " (truncation bound only; no FP64-accuracy bound for this case)" : "");
        if (fail) rc = 1;
    }
    RCHECK(rocblas_destroy_handle(rb));
    return rc;
}
