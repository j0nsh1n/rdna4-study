// N12 step 4: is hipBLASLt's mode-2 main loop numerically right with real (non-constant) data? gemm_drv.cpp fills A and B with one constant, so a
// register overwritten one generation early gives the same sum. Here A and B hold random small integers (exact in f16 and e4m3, sums exact in f32),
// the GEMM runs `reps` times, and a sample of D (every 13th row, every 17th column) is compared with an exact reference kernel after every run.
// Usage: vendor_check fp8|f16 M N K reps
// Build: hipcc --rocm-path=$ROCM -isystem $ROCM/include -O3 -std=c++17 --offload-arch=gfx1201 src/study/vendor_check.hip -L$ROCM/lib -lhipblaslt -lhipblas -o vendor_check
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); std::exit(1);} } while (0)
#define CB(x) do { hipblasStatus_t s_ = (x); if (s_ != HIPBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "%s:%d blas %d\n", __FILE__, __LINE__, (int) s_); std::exit(1);} } while (0)

// D[m + n*M] = sum_k A[k + m*K] * B[k + n*K], A and B as int8 integers
__global__ void ref_kernel(const int8_t * a, const int8_t * b, float * ref, int M, int N, int K, int sm, int sn, int nm, int nn) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nm * nn) return;
    const int m = (i % nm) * sm, n = (i / nm) * sn;
    float s = 0;
    for (int k = 0; k < K; ++k) s += (float) a[(size_t) m * K + k] * (float) b[(size_t) n * K + k];
    ref[i] = s;
}

static uint8_t e4m3(int v) { static const uint8_t pos[4] = {0x00, 0x38, 0x40, 0x44}; const int a = v < 0 ? -v : v; return pos[a] | (v < 0 ? 0x80 : 0); }
static uint16_t f16bits(int v) { static const uint16_t pos[4] = {0x0000, 0x3c00, 0x4000, 0x4200}; const int a = v < 0 ? -v : v; return pos[a] | (v < 0 ? 0x8000 : 0); }

int main(int argc, char ** argv) {
    if (argc < 6) return 2;
    const bool fp8 = !std::strcmp(argv[1], "fp8");
    const int M = atoi(argv[2]), N = atoi(argv[3]), K = atoi(argv[4]), reps = atoi(argv[5]);
    const size_t es = fp8 ? 1 : 2, ws_size = 64u << 20;
    std::vector<int8_t> ia((size_t) K * M), ib((size_t) K * N);
    srand(12345);
    for (auto & x : ia) x = (int8_t) (rand() % 7 - 3);
    for (auto & x : ib) x = (int8_t) (rand() % 7 - 3);
    std::vector<uint8_t> ha((size_t) K * M * es), hb((size_t) K * N * es);
    for (size_t i = 0; i < ia.size(); ++i) { if (fp8) ha[i] = e4m3(ia[i]); else ((uint16_t *) ha.data())[i] = f16bits(ia[i]); }
    for (size_t i = 0; i < ib.size(); ++i) { if (fp8) hb[i] = e4m3(ib[i]); else ((uint16_t *) hb.data())[i] = f16bits(ib[i]); }
    void *a, *b, *d, *ws; int8_t *ra, *rb; float * ref;
    CK(hipMalloc(&a, ha.size())); CK(hipMalloc(&b, hb.size())); CK(hipMalloc(&d, (size_t) M * N * 4)); CK(hipMalloc(&ws, ws_size));
    CK(hipMalloc(&ra, ia.size())); CK(hipMalloc(&rb, ib.size()));
    CK(hipMemcpy(a, ha.data(), ha.size(), hipMemcpyHostToDevice)); CK(hipMemcpy(b, hb.data(), hb.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(ra, ia.data(), ia.size(), hipMemcpyHostToDevice)); CK(hipMemcpy(rb, ib.data(), ib.size(), hipMemcpyHostToDevice));
    const int sm = 13, sn = 17, nm = (M + sm - 1) / sm, nn = (N + sn - 1) / sn;
    CK(hipMalloc(&ref, (size_t) nm * nn * 4));
    hipLaunchKernelGGL(ref_kernel, dim3((nm * nn + 255) / 256), dim3(256), 0, 0, ra, rb, ref, M, N, K, sm, sn, nm, nn);
    CK(hipDeviceSynchronize());
    std::vector<float> href((size_t) nm * nn); CK(hipMemcpy(href.data(), ref, href.size() * 4, hipMemcpyDeviceToHost));
    if (std::getenv("VC_BREAK")) href[0] += 1.0f;  // negative control: the check must then report one differing output per run
    const float alpha = 1, beta = 0;
    std::function<void()> run;
    hipblasLtHandle_t lt; hipblasHandle_t h; hipblasLtMatmulDesc_t desc; hipblasLtMatrixLayout_t la, lb, ld; hipblasLtMatmulHeuristicResult_t heur[8]; int found = 0;
    if (fp8) {
        CB(hipblasLtCreate(&lt)); CB(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
        const hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
        CB(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof opT));
        CB(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof opN));
        CB(hipblasLtMatrixLayoutCreate(&la, HIP_R_8F_E4M3, K, M, K)); CB(hipblasLtMatrixLayoutCreate(&lb, HIP_R_8F_E4M3, K, N, K)); CB(hipblasLtMatrixLayoutCreate(&ld, HIP_R_32F, M, N, M));
        hipblasLtMatmulPreference_t pref; CB(hipblasLtMatmulPreferenceCreate(&pref));
        CB(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof ws_size));
        CB(hipblasLtMatmulAlgoGetHeuristic(lt, desc, la, lb, ld, ld, pref, 8, heur, &found));
        if (!found) return 1;
        run = [&] { CB(hipblasLtMatmul(lt, desc, &alpha, a, la, b, lb, &beta, d, ld, d, ld, &heur[0].algo, ws, ws_size, 0)); };
    } else {
        CB(hipblasCreate(&h));
        run = [&] { CB(hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, M, N, K, &alpha, a, HIP_R_16F, K, b, HIP_R_16F, K, &beta, d, HIP_R_32F, M, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT)); };
    }
    std::vector<float> hd((size_t) M * N);
    long long bad_total = 0;
    for (int r = 0; r < reps; ++r) {
        CK(hipMemset(d, 0xff, (size_t) M * N * 4));
        run(); CK(hipDeviceSynchronize());
        CK(hipMemcpy(hd.data(), d, hd.size() * 4, hipMemcpyDeviceToHost));
        long long bad = 0;
        for (int j = 0; j < nn; ++j) for (int i = 0; i < nm; ++i) if (hd[(size_t) (j * sn) * M + i * sm] != href[(size_t) j * nm + i]) ++bad;
        bad_total += bad;
        if (r < 3 || bad) std::printf("run %d: %lld of %zu sampled outputs differ from the exact reference\n", r, bad, href.size());
    }
    std::printf("RESULT vendor_check %s %d %d %d reps %d: total differing sampled outputs %lld\n", argv[1], M, N, K, reps, bad_total);
    return 0;
}
