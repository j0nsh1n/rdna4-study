#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

// Host-side helpers for the FP64-via-INT8 (Ozaki scheme II, CRT) emulation.
// See SPEC.md for the algorithm and bit-budget definitions.

constexpr int EMU_MODULI[20] = {
    256, 255, 253, 251, 247, 241, 239, 233, 229, 227,
    223, 217, 211, 199, 197, 193, 191, 181, 179, 173
};

inline bool emu_pairwise_coprime(int n) {
    if (n < 0) n = 0;
    if (n > 20) n = 20;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (std::gcd(EMU_MODULI[i], EMU_MODULI[j]) != 1) return false;
        }
    }
    return true;
}

// Inverse of a modulo m by extended Euclid. Returns value in [1, m-1], or 0 if none.
inline int emu_inverse(int a, int m) {
    if (m <= 1) return 0;
    int t = 0;
    int newt = 1;
    int r = m;
    int newr = a % m;
    if (newr < 0) newr += m;
    while (newr != 0) {
        int q = r / newr;
        int tmp_t = t - q * newt;
        t = newt;
        newt = tmp_t;
        int tmp_r = r - q * newr;
        r = newr;
        newr = tmp_r;
    }
    if (r != 1) return 0;
    if (t < 0) t += m;
    return t;
}

struct EmuTables {
    int n;
    double log2P;
    int inv[20][20];   // inv[j][k] = inverse of m_j modulo m_k for j < k, else 0
    int pow16[20];     // 65536 mod m_k
    float inv_m[20];   // 1.0f / m_k
};

inline EmuTables emu_tables(int n) {
    EmuTables t;
    t.n = n;
    t.log2P = 0.0;
    for (int j = 0; j < 20; ++j) {
        for (int k = 0; k < 20; ++k) {
            t.inv[j][k] = 0;
        }
    }
    for (int k = 0; k < 20; ++k) {
        t.pow16[k] = 0;
        t.inv_m[k] = 0.0f;
    }
    for (int k = 0; k < n; ++k) {
        const int mk = EMU_MODULI[k];
        t.log2P += std::log2(static_cast<double>(mk));
        t.pow16[k] = 65536 % mk;
        t.inv_m[k] = 1.0f / static_cast<float>(mk);
    }
    for (int j = 0; j < n; ++j) {
        for (int k = j + 1; k < n; ++k) {
            const int mk = EMU_MODULI[k];
            const int mj_mod = EMU_MODULI[j] % mk;
            t.inv[j][k] = emu_inverse(mj_mod, mk);
        }
    }
    return t;
}

inline int emu_bits(double log2P, int K) {
    const double val = (log2P - 1.0 - std::log2(static_cast<double>(K))) / 2.0 - 1.0;
    int b = static_cast<int>(std::floor(val));
    if (b > 62) b = 62;
    return b;
}

// Balanced residue representative in [-(m>>1), m - (m>>1) - 1].
inline int emu_balanced(long long x, int m) {
    long long r = x % static_cast<long long>(m);
    if (r < 0) r += m;
    const int half = m >> 1;
    const int upper = m - half - 1;
    if (r > upper) r -= m;
    return static_cast<int>(r);
}

// Host Garner with balanced digits. Writes the exact integer value X (as a long
// double, via Horner) into *approx and returns 0. Used to cross-check the GPU.
inline long long emu_garner_reference(const int* c, int n, const EmuTables& t, long double* approx) {
    int v[20];
    for (int i = 0; i < 20; ++i) v[i] = 0;

    if (n <= 0) {
        if (approx) *approx = 0.0L;
        return 0;
    }

    v[0] = emu_balanced(static_cast<long long>(c[0]), EMU_MODULI[0]);
    for (int k = 1; k < n; ++k) {
        int tk = emu_balanced(static_cast<long long>(c[k]), EMU_MODULI[k]);
        const int mk = EMU_MODULI[k];
        for (int j = 0; j < k; ++j) {
            // t = balanced((t - v_j) * inv[j][k] mod m_k)
            const long long diff = static_cast<long long>(tk) - static_cast<long long>(v[j]);
            const long long prod = diff * static_cast<long long>(t.inv[j][k]);
            tk = emu_balanced(prod, mk);
        }
        v[k] = tk;
    }

    // X = v_0 + m_0*(v_1 + m_1*(... + m_{n-2}*v_{n-1}))
    long double x = static_cast<long double>(v[n - 1]);
    for (int k = n - 2; k >= 0; --k) {
        x = x * static_cast<long double>(EMU_MODULI[k]) + static_cast<long double>(v[k]);
    }
    if (approx) *approx = x;
    return 0;
}

inline void emu_fill_uniform(std::vector<double>& a, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = dist(rng);
    }
}

// Skewed inputs: element = u * 2^(-floor(v*phi)), u in [-1,1), v in [0,1).
// Then multiply every row (scale_rows == true, for A) or every column (false, for B)
// by 2^(integer uniform in [-20,20]). Row-major, rows x cols.
inline void emu_fill_skewed(std::vector<double>& a, int rows, int cols, bool scale_rows, int phi, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> du(-1.0, 1.0);
    std::uniform_real_distribution<double> dv(0.0, 1.0);
    std::uniform_int_distribution<int> dexp(-20, 20);

    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (a.size() < n) a.resize(n);

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            const double u = du(rng);
            const double v = dv(rng);
            const int p = static_cast<int>(std::floor(v * static_cast<double>(phi)));
            a[static_cast<size_t>(i) * static_cast<size_t>(cols) + static_cast<size_t>(j)] =
                u * std::ldexp(1.0, -p);
        }
    }

    if (scale_rows) {
        for (int i = 0; i < rows; ++i) {
            const int e = dexp(rng);
            const double s = std::ldexp(1.0, e);
            for (int j = 0; j < cols; ++j) {
                a[static_cast<size_t>(i) * static_cast<size_t>(cols) + static_cast<size_t>(j)] *= s;
            }
        }
    } else {
        for (int j = 0; j < cols; ++j) {
            const int e = dexp(rng);
            const double s = std::ldexp(1.0, e);
            for (int i = 0; i < rows; ++i) {
                a[static_cast<size_t>(i) * static_cast<size_t>(cols) + static_cast<size_t>(j)] *= s;
            }
        }
    }
}

inline void emu_twosum(double a, double b, double& s, double& e) {
    s = a + b;
    const double v = s - a;
    e = (a - (s - v)) + (b - v);
}

inline void emu_twoprod(double a, double b, double& p, double& e) {
    p = a * b;
    e = std::fma(a, b, -p);
}

// Double-double reference GEMM: C = A*B (row-major), accumulated in double-double.
// absprod[i*N+j] = sum_k |A[i][k]|*|B[k][j]|. B is transposed once for contiguous access.
inline void emu_ref_gemm_dd(const std::vector<double>& A, const std::vector<double>& B,
                            int M, int N, int K,
                            std::vector<double>& C_hi, std::vector<double>& C_lo,
                            std::vector<double>& absprod) {
    const size_t mn = static_cast<size_t>(M) * static_cast<size_t>(N);
    const size_t nk = static_cast<size_t>(N) * static_cast<size_t>(K);
    const size_t mk = static_cast<size_t>(M) * static_cast<size_t>(K);

    (void)mk;
    std::vector<double> Bt(nk, 0.0);
    for (int k = 0; k < K; ++k) {
        const size_t kN = static_cast<size_t>(k) * static_cast<size_t>(N);
        for (int j = 0; j < N; ++j) {
            Bt[static_cast<size_t>(j) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                B[kN + static_cast<size_t>(j)];
        }
    }

    C_hi.assign(mn, 0.0);
    C_lo.assign(mn, 0.0);
    absprod.assign(mn, 0.0);

    unsigned hw = std::thread::hardware_concurrency();
    int nthreads = static_cast<int>(hw);
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 8) nthreads = 8;
    if (nthreads > M) nthreads = M;
    if (M <= 0 || N <= 0) return;

    auto worker = [&](int r0, int r1) {
        for (int i = r0; i < r1; ++i) {
            const double* Ai = &A[static_cast<size_t>(i) * static_cast<size_t>(K)];
            double* Chi = &C_hi[static_cast<size_t>(i) * static_cast<size_t>(N)];
            double* Clo = &C_lo[static_cast<size_t>(i) * static_cast<size_t>(N)];
            double* Ap = &absprod[static_cast<size_t>(i) * static_cast<size_t>(N)];
            for (int j = 0; j < N; ++j) {
                const double* Btj = &Bt[static_cast<size_t>(j) * static_cast<size_t>(K)];
                double hi = 0.0;
                double lo = 0.0;
                double ap = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double av = Ai[k];
                    const double bv = Btj[k];
                    double p = 0.0;
                    double pe = 0.0;
                    emu_twoprod(av, bv, p, pe);
                    double s = 0.0;
                    double e = 0.0;
                    emu_twosum(hi, p, s, e);
                    lo = lo + e + pe;
                    hi = s;
                    ap += std::abs(av) * std::abs(bv);
                }
                // Renormalise at the end.
                double s = 0.0;
                double e = 0.0;
                emu_twosum(hi, lo, s, e);
                Chi[j] = s;
                Clo[j] = e;
                Ap[j] = ap;
            }
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(nthreads));
    const int rows_per = (M + nthreads - 1) / nthreads;
    for (int tix = 0; tix < nthreads; ++tix) {
        const int r0 = tix * rows_per;
        int r1 = r0 + rows_per;
        if (r1 > M) r1 = M;
        if (r0 >= r1) break;
        threads.emplace_back(worker, r0, r1);
    }
    for (size_t tix = 0; tix < threads.size(); ++tix) {
        threads[tix].join();
    }
}

struct EmuErr {
    double max_rel;
    double median_rel;
};

inline EmuErr emu_error(const std::vector<double>& C,
                        const std::vector<double>& C_hi,
                        const std::vector<double>& C_lo,
                        const std::vector<double>& absprod) {
    std::vector<double> errs;
    errs.clear();
    errs.reserve(C.size());

    const size_t n = C.size();
    for (size_t i = 0; i < n; ++i) {
        const double ap = absprod[i];
        if (ap == 0.0) continue;
        const double diff = (C[i] - C_hi[i]) - C_lo[i];
        const double rel = std::abs(diff) / ap;
        errs.push_back(rel);
    }

    EmuErr out;
    out.max_rel = 0.0;
    out.median_rel = 0.0;
    if (errs.empty()) return out;

    std::sort(errs.begin(), errs.end());
    out.max_rel = errs.back();
    const size_t mid = errs.size() / 2;
    if ((errs.size() % 2) == 1) {
        out.median_rel = errs[mid];
    } else {
        out.median_rel = 0.5 * (errs[mid - 1] + errs[mid]);
    }
    return out;
}
