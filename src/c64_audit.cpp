// LYRA aa_cubic64_audit/1: independent exhaustive audit of NOVA's Track-A Cubic-64 Ewald direct-force table.
//
// Gate (spec section 2, special functions; LYRA 1009 section 4): over EVERY float32 r2 in [0, p.rc2),
//   max |g_dev(r2) - g_exact(r2)| * r^3 <= 1e-6, g(x) = (erf(u) - (2/sqrt(pi)) u exp(-u^2)) / r^3, u = beta r,
// for both compiler forms of t (pos - idx unfused, or contracted into fma(r2, cubicScale, -idx)).
//
// Independence: NOVA's header is used ONLY for (a) the deployed table builder aaBuildEwaldCubic64Host and
// (b) the engine parameters from makeDefaultDdaoParams(). The device-evaluation emulation, the FP64 and
// long-double references, the independent table (4x4 Vandermonde solve in long double), the energy-
// consistency integral, the boundary jumps and the controls are LYRA's own code.
//
// Build: g++ -O2 -std=c++17 -fopenmp -ffp-contract=off -fno-fast-math -I<src> c64_audit.cpp -o c64_audit -lquadmath
// Usage: c64_audit <raw.json> <table_nova.bin>      (refuses to overwrite either output)
#include "aa_types.cuh"

#include <quadmath.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <vector>

using namespace gmx5x::aa;

namespace {

constexpr int    kN        = 64;
constexpr double kTwoSqPiD = 1.1283791670955125738961589031215452;
constexpr long double kTwoSqPiL = 1.1283791670955125738961589031215452L;
constexpr long double kPiL      = 3.1415926535897932384626433832795029L;

float    fOf(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }
uint32_t bOf(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }

struct Tab { float c[kN][4]; };   // c[k] = {x, y, z, w} = {c0, c1, c2, c3}

// ---------------- references ----------------
double gRefD(double x, double beta, double g0coef)
{
    const double r = std::sqrt(x), u = beta * r;
    if (u < 0.5)
    {   // g = (2 beta^3/sqrt(pi)) sum_{n>=1} (-1)^{n+1} (2n/(2n+1)) u^{2n-2}/n!
        const double u2 = u * u;
        double p = 1.0, s = 0.0;
        for (int n = 1; n <= 40; ++n)
        {
            const double term = (2.0 * n / (2.0 * n + 1.0)) * p;
            s += (n & 1) ? term : -term;
            if (term < 1e-19 * s) break;
            p *= u2 / double(n + 1);
        }
        return g0coef * s;
    }
    return (std::erf(u) - kTwoSqPiD * u * std::exp(-u * u)) / (x * r);
}

long double gRefL(long double x, long double beta)
{
    const long double r = sqrtl(x), u = beta * r;
    const long double g0coef = 2.0L * beta * beta * beta / sqrtl(kPiL);
    if (u < 0.5L)
    {
        const long double u2 = u * u;
        long double p = 1.0L, s = 0.0L;
        for (int n = 1; n <= 60; ++n)
        {
            const long double term = (2.0L * n / (2.0L * n + 1.0L)) * p;
            s += (n & 1) ? term : -term;
            if (term < 1e-22L * s) break;
            p *= u2 / (long double)(n + 1);
        }
        return g0coef * s;
    }
    return (erfl(u) - kTwoSqPiL * u * expl(-u * u)) / (x * r);
}

double fRefD(double x, double beta)
{   // full direct-space force scalar F/(qq r) = (erfc(u) + (2/sqrt(pi)) u e^{-u^2}) / r^3
    const double r = std::sqrt(x), u = beta * r;
    return (std::erfc(u) + kTwoSqPiD * u * std::exp(-u * u)) / (x * r);
}

// ---------------- device emulation (aaEwaldDirectForceCubic64, aa_types.cuh d787b7d5) ----------------
struct Ev { float g; float t; int idx; };

inline Ev evalDev(float r2, float cs, const Tab& T, bool fused)
{
    const float pos = r2 * cs;
    const float fl  = std::floor(pos);
    int idx = (fl >= 2147483520.0f) ? 2147483647 : int(fl);   // __float2int_rz saturates
    if (idx > kN - 1) idx = kN - 1;                             // min(..., 63)
    const float t = fused ? std::fmaf(r2, cs, -float(idx)) : (pos - float(idx));
    const float* c = T.c[idx];
    float g = std::fmaf(c[3], t, c[2]);
    g = std::fmaf(g, t, c[1]);
    g = std::fmaf(g, t, c[0]);
    return {g, t, idx};
}

inline float fmaQ(float a, float b, float c)
{
    return float(__float128(a) * __float128(b) + __float128(c));
}

inline Ev evalDevQ(float r2, float cs, const Tab& T, bool fused)
{   // identical, but every FMA emulated through binary128 (cross-check of libm fmaf rounding)
    const float pos = r2 * cs;
    const float fl  = std::floor(pos);
    int idx = (fl >= 2147483520.0f) ? 2147483647 : int(fl);
    if (idx > kN - 1) idx = kN - 1;
    const float t = fused ? fmaQ(r2, cs, -float(idx)) : (pos - float(idx));
    const float* c = T.c[idx];
    float g = fmaQ(c[3], t, c[2]);
    g = fmaQ(g, t, c[1]);
    g = fmaQ(g, t, c[0]);
    return {g, t, idx};
}

// exact (long double) evaluation of the float table at the builder's own mapping: method error only
inline long double evalMethod(long double x, long double hB, const Tab& T)
{
    long double q = x / hB;
    int k = int(floorl(q));
    if (k > kN - 1) k = kN - 1;
    const long double t = q - k;
    const float* c = T.c[k];
    return ((((long double)c[3] * t + c[2]) * t + c[1]) * t + c[0]);
}

// ---------------- independent table: Chebyshev-node cubic per segment via 4x4 Vandermonde solve ----------------
Tab buildLyra(long double beta, long double rc)
{
    Tab T{};
    const long double h = rc * rc / kN;
    long double tn[4];
    for (int m = 0; m < 4; ++m) tn[m] = 0.5L * (1.0L + cosl((2.0L * m + 1.0L) * kPiL / 8.0L));
    for (int k = 0; k < kN; ++k)
    {
        long double A[4][5];
        for (int m = 0; m < 4; ++m)
        {
            long double pw = 1.0L;
            for (int d = 0; d < 4; ++d) { A[m][d] = pw; pw *= tn[m]; }
            A[m][4] = gRefL(((long double)k + tn[m]) * h, beta);
        }
        for (int col = 0; col < 4; ++col)
        {
            int piv = col;
            for (int rr = col + 1; rr < 4; ++rr) if (fabsl(A[rr][col]) > fabsl(A[piv][col])) piv = rr;
            if (piv != col) for (int cc = 0; cc < 5; ++cc) std::swap(A[col][cc], A[piv][cc]);
            for (int rr = col + 1; rr < 4; ++rr)
            {
                const long double f = A[rr][col] / A[col][col];
                for (int cc = col; cc < 5; ++cc) A[rr][cc] -= f * A[col][cc];
            }
        }
        long double c[4];
        for (int rr = 3; rr >= 0; --rr)
        {
            long double s = A[rr][4];
            for (int cc = rr + 1; cc < 4; ++cc) s -= A[rr][cc] * c[cc];
            c[rr] = s / A[rr][rr];
        }
        for (int d = 0; d < 4; ++d) T.c[k][d] = float(c[d]);
    }
    return T;
}

Tab fromNova(double beta, double rc)
{
    float4 c4[kN];
    aaBuildEwaldCubic64Host(c4, beta, rc);
    Tab T{};
    for (int k = 0; k < kN; ++k) { T.c[k][0] = c4[k].x; T.c[k][1] = c4[k].y; T.c[k][2] = c4[k].z; T.c[k][3] = c4[k].w; }
    return T;
}

// ---------------- sweep ----------------
struct Stats
{
    double   mg[2] = {0, 0};          uint32_t amg[2] = {0, 0};   // [0] unfused t, [1] fused t
    double   mgPhys[2] = {0, 0};                                  // r >= 0.08 nm only (descriptive)
    double   mf[2] = {0, 0};          uint32_t amf[2] = {0, 0};   // end-to-end vs full force, r2 >= 1e-6
    double   meth = 0;                uint32_t ameth = 0;         // table/method only (exact evaluation)
    double   seg[2][kN] = {};
    float    tmin[2] = {1e30f, 1e30f}, tmax[2] = {-1e30f, -1e30f};
    uint64_t nNegT = 0, nTgt1[2] = {0, 0}, nonfinite = 0, nDiffUF = 0;
    double   ldRel = 0, ldAbs = 0;    uint64_t nLd = 0;
    uint64_t nQ = 0, qMis = 0;
    uint64_t nPts = 0;

    void merge(const Stats& o)
    {
        for (int v = 0; v < 2; ++v)
        {
            if (o.mg[v] > mg[v]) { mg[v] = o.mg[v]; amg[v] = o.amg[v]; }
            if (o.mf[v] > mf[v]) { mf[v] = o.mf[v]; amf[v] = o.amf[v]; }
            mgPhys[v] = std::max(mgPhys[v], o.mgPhys[v]);
            for (int k = 0; k < kN; ++k) seg[v][k] = std::max(seg[v][k], o.seg[v][k]);
            tmin[v] = std::min(tmin[v], o.tmin[v]); tmax[v] = std::max(tmax[v], o.tmax[v]);
            nTgt1[v] += o.nTgt1[v];
        }
        if (o.meth > meth) { meth = o.meth; ameth = o.ameth; }
        nNegT += o.nNegT; nonfinite += o.nonfinite; nDiffUF += o.nDiffUF;
        ldRel = std::max(ldRel, o.ldRel); ldAbs = std::max(ldAbs, o.ldAbs); nLd += o.nLd;
        nQ += o.nQ; qMis += o.qMis; nPts += o.nPts;
    }
};

struct Integral { double vBoundary[3] = {0, 0, 0}, vBound[3] = {0, 0, 0}; double rAtMax[3] = {0, 0, 0}; };

struct SweepOut { Stats s; Integral I; };

SweepOut sweep(const Tab& T, float rc2F, float cs, double beta, long double hB, bool full)
{
    const double   g0coef = 2.0 * beta * beta * beta / std::sqrt(3.14159265358979323846);
    const uint32_t nPts   = bOf(rc2F);             // bit patterns [0, nPts) == every float in [0, rc2F)
    const uint32_t CH     = 1u << 16;
    const int64_t  nCh    = (int64_t(nPts) + CH - 1) / CH;
    // per-chunk signed integrals of dg dx/2 and absolute sums, variants: 0 unfused, 1 fused, 2 method
    std::vector<long double> sSum(3 * nCh, 0.0L), sAbs(3 * nCh, 0.0L);
    std::vector<double> xStart(nCh + 1, 0.0);
    for (int64_t c = 0; c < nCh; ++c) xStart[c] = double(fOf(uint32_t(c * CH)));
    xStart[nCh] = double(rc2F);
    Stats glob;
#pragma omp parallel
    {
        Stats st;
#pragma omp for schedule(dynamic, 4)
        for (int64_t c = 0; c < nCh; ++c)
        {
            const uint32_t b0 = uint32_t(c * CH);
            const uint32_t b1 = uint32_t(std::min<int64_t>(int64_t(nPts), int64_t(b0) + CH));
            long double su[3] = {0, 0, 0}, sa[3] = {0, 0, 0};
            for (uint32_t b = b0; b < b1; ++b)
            {
                const float  r2 = fOf(b);
                const double x  = double(r2);
                const double dx = double(fOf(b + 1)) - x;
                const double r  = std::sqrt(x);
                const double r3 = x * r;
                const double gr = gRefD(x, beta, g0coef);
                const Ev e[2] = {evalDev(r2, cs, T, false), evalDev(r2, cs, T, true)};
                st.nPts++;
                if (bOf(e[0].g) != bOf(e[1].g)) st.nDiffUF++;
                for (int v = 0; v < 2; ++v)
                {
                    if (!std::isfinite(e[v].g)) st.nonfinite++;
                    const double dg = double(e[v].g) - gr;
                    const double m  = std::fabs(dg) * r3;
                    if (m > st.mg[v]) { st.mg[v] = m; st.amg[v] = b; }
                    if (m > st.seg[v][e[v].idx]) st.seg[v][e[v].idx] = m;
                    if (r >= 0.08 && m > st.mgPhys[v]) st.mgPhys[v] = m;
                    st.tmin[v] = std::min(st.tmin[v], e[v].t);
                    st.tmax[v] = std::max(st.tmax[v], e[v].t);
                    if (e[v].t > 1.0f) st.nTgt1[v]++;
                    su[v] += (long double)dg * dx * 0.5L;
                    sa[v] += fabsl((long double)dg) * dx * 0.5L;
                }
                if (e[1].t < 0.0f) st.nNegT++;
                if (full)
                {
                    const long double gm = evalMethod((long double)x, hB, T);
                    const double dgm = double(gm - (long double)gr);
                    const double mm  = std::fabs(dgm) * r3;
                    if (mm > st.meth) { st.meth = mm; st.ameth = b; }
                    su[2] += (long double)dgm * dx * 0.5L;
                    sa[2] += fabsl((long double)dgm) * dx * 0.5L;
                    if (x >= 1e-6)
                    {
                        const float  invR = float(1.0L / sqrtl((long double)x));
                        const double fr   = fRefD(x, beta);
                        for (int v = 0; v < 2; ++v)
                        {
                            const float out = std::fmaf(invR, invR * invR, -e[v].g);
                            const double mf = std::fabs(double(out) - fr) * r3;
                            if (mf > st.mf[v]) { st.mf[v] = mf; st.amf[v] = b; }
                        }
                    }
                    if ((b & 1023u) == 0)
                    {
                        const long double gl = gRefL((long double)x, (long double)beta);
                        if (gl != 0.0L)
                        {
                            st.ldRel = std::max(st.ldRel, double(fabsl(((long double)gr - gl) / gl)));
                            st.ldAbs = std::max(st.ldAbs, double(fabsl((long double)gr - gl)) * r3);
                        }
                        st.nLd++;
                    }
                    if ((b & 255u) == 0)
                    {
                        for (int v = 0; v < 2; ++v)
                        {
                            const Ev q = evalDevQ(r2, cs, T, v == 1);
                            if (bOf(q.g) != bOf(e[v].g) || bOf(q.t) != bOf(e[v].t)) st.qMis++;
                            st.nQ++;
                        }
                    }
                }
            }
            for (int v = 0; v < 3; ++v) { sSum[3 * c + v] = su[v]; sAbs[3 * c + v] = sa[v]; }
        }
#pragma omp critical
        glob.merge(st);
    }
    SweepOut out;
    out.s = glob;
    // dV(x) = -int_x^{rc2} dg(x')/2 dx' ; relative to bare Coulomb: |dV| * r
    for (int v = 0; v < 3; ++v)
    {
        long double suffix = 0.0L;   // integral from xStart[c+1] to rc2
        for (int64_t c = nCh - 1; c >= 0; --c)
        {
            const double rHi = std::sqrt(xStart[c + 1]);
            const double bnd = double((fabsl(suffix) + sAbs[3 * c + v]) * rHi);   // rigorous for x in chunk c
            if (bnd > out.I.vBound[v]) out.I.vBound[v] = bnd;
            suffix += sSum[3 * c + v];
            const double atStart = double(fabsl(suffix)) * std::sqrt(xStart[c]);
            if (atStart > out.I.vBoundary[v]) { out.I.vBoundary[v] = atStart; out.I.rAtMax[v] = std::sqrt(xStart[c]); }
        }
    }
    return out;
}

struct OutDomain { uint64_t n = 0, nonfinite = 0, idxNot63 = 0; double maxAbsOut = 0; float tmax = 0; };

OutDomain outOfDomain(const Tab& T, float rc2F, float cs, float r2Max)
{
    OutDomain o;
    const uint32_t b0 = bOf(rc2F), b1 = bOf(r2Max);
    for (uint32_t b = b0; b <= b1; ++b)
    {
        const float r2 = fOf(b);
        const float invR = float(1.0L / sqrtl((long double)r2));
        for (int v = 0; v < 2; ++v)
        {
            const Ev e = evalDev(r2, cs, T, v == 1);
            const float out = std::fmaf(invR, invR * invR, -e.g);
            o.n++;
            if (!std::isfinite(out) || !std::isfinite(e.g)) o.nonfinite++;
            if (e.idx != kN - 1) o.idxNot63++;
            o.maxAbsOut = std::max(o.maxAbsOut, double(std::fabs(out)));
            o.tmax = std::max(o.tmax, e.t);
        }
    }
    return o;
}

void putStats(FILE* f, const char* name, const SweepOut& o, bool full)
{
    const Stats& s = o.s;
    std::fprintf(f, "  \"%s\": {\n", name);
    std::fprintf(f, "    \"n_points\": %llu, \"nonfinite\": %llu,\n", (unsigned long long)s.nPts, (unsigned long long)s.nonfinite);
    for (int v = 0; v < 2; ++v)
    {
        const char* vn = v == 0 ? "unfused" : "fused";
        const float r2a = fOf(s.amg[v]);
        std::fprintf(f, "    \"max_dg_r3_%s\": %.6e, \"argmax_r_%s\": %.9f, \"max_dg_r3_phys_r_ge_0p08_%s\": %.6e,\n",
                     vn, s.mg[v], vn, std::sqrt(double(r2a)), vn, s.mgPhys[v]);
        std::fprintf(f, "    \"t_min_%s\": %.9e, \"t_max_%s\": %.9e, \"n_t_gt_1_%s\": %llu,\n",
                     vn, double(s.tmin[v]), vn, double(s.tmax[v]), vn, (unsigned long long)s.nTgt1[v]);
        std::fprintf(f, "    \"seg_max_dg_r3_%s\": [", vn);
        for (int k = 0; k < kN; ++k) std::fprintf(f, "%s%.4e", k ? ", " : "", s.seg[v][k]);
        std::fprintf(f, "],\n");
        std::fprintf(f, "    \"dV_cons_r_boundary_%s\": %.6e, \"dV_cons_r_rigorous_bound_%s\": %.6e, \"dV_cons_r_at_%s\": %.6f,\n",
                     vn, o.I.vBoundary[v], vn, o.I.vBound[v], vn, o.I.rAtMax[v]);
    }
    std::fprintf(f, "    \"n_fused_t_negative\": %llu, \"n_g_bits_differ_unfused_vs_fused\": %llu",
                 (unsigned long long)s.nNegT, (unsigned long long)s.nDiffUF);
    if (full)
    {
        std::fprintf(f, ",\n    \"max_method_dg_r3\": %.6e, \"argmax_method_r\": %.9f,\n", s.meth, std::sqrt(double(fOf(s.ameth))));
        std::fprintf(f, "    \"dV_cons_r_boundary_method\": %.6e, \"dV_cons_r_rigorous_bound_method\": %.6e,\n", o.I.vBoundary[2], o.I.vBound[2]);
        std::fprintf(f, "    \"max_df_r3_end_to_end_unfused_r2_ge_1e-6\": %.6e, \"max_df_r3_end_to_end_fused_r2_ge_1e-6\": %.6e,\n", s.mf[0], s.mf[1]);
        std::fprintf(f, "    \"ref_fp64_vs_longdouble_max_rel\": %.3e, \"ref_fp64_vs_longdouble_max_abs_r3\": %.3e, \"ref_ld_samples\": %llu,\n",
                     s.ldRel, s.ldAbs, (unsigned long long)s.nLd);
        std::fprintf(f, "    \"binary128_fma_crosscheck_evals\": %llu, \"binary128_fma_mismatches\": %llu\n",
                     (unsigned long long)s.nQ, (unsigned long long)s.qMis);
    }
    else
    {
        std::fprintf(f, "\n");
    }
    std::fprintf(f, "  }");
}

bool exists(const char* p) { struct stat sb; return stat(p, &sb) == 0; }

}  // namespace

int main(int argc, char** argv)
{
    if (argc != 3) { std::fprintf(stderr, "usage: c64_audit <raw.json> <table_nova.bin>\n"); return 2; }
    if (exists(argv[1]) || exists(argv[2])) { std::fprintf(stderr, "refusing to overwrite outputs\n"); return 2; }

    // ---- engine inputs, exactly as the engine forms them ----
    const AaPhysicsParams p = makeDefaultDdaoParams();
    const float  betaF = p.ewaldBeta;
    const float  rcF   = p.rc;
    const float  rc2F  = p.rc2;
    const bool   betaOk = (betaF == 2.60284423828125f) && (solveEwaldBetaGmxFloat(1.2, 1e-5) == betaF);
    const bool   rc2Ok  = (rc2F == float(1.2 * 1.2)) && (rc2F == float(double(rcF) * double(rcF))) && (rc2F == rcF * rcF);
    const float  cs     = float(kN) / rc2F;                      // device: float(kEwaldCubicN) / p.rc2
    const double betaD  = double(betaF), rcD = double(rcF);
    const long double hB = (long double)(rcD * rcD) / kN;       // builder's segment width (double rc2 / 64)
    // systematic index-mapping scale: device pos*hB vs x
    const long double mapScale = (long double)cs * hB;

    const Tab nova = fromNova(betaD, rcD);
    const Tab lyra = buildLyra((long double)betaD, (long double)rcD);

    // table parity: NOVA builder (double, Lagrange) vs LYRA (long double, Vandermonde)
    int nDiff = 0; long maxUlp = 0;
    for (int k = 0; k < kN; ++k)
        for (int d = 0; d < 4; ++d)
        {
            const int32_t a = int32_t(bOf(nova.c[k][d])), b = int32_t(bOf(lyra.c[k][d]));
            if (a != b) { ++nDiff; maxUlp = std::max<long>(maxUlp, std::labs(long(a) - long(b))); }
        }

    // boundary jumps of the piecewise cubic (relative to bare Coulomb), exact evaluation of the float table
    double maxJump = 0; int kJump = 0;
    for (int k = 1; k < kN; ++k)
    {
        const float* a = nova.c[k - 1];
        const float* b = nova.c[k];
        const long double left  = (long double)a[0] + a[1] + a[2] + a[3];
        const long double right = (long double)b[0];
        const long double xk = hB * k;
        const double j = double(fabsl(left - right) * xk * sqrtl(xk));
        if (j > maxJump) { maxJump = j; kJump = k; }
    }

    FILE* tb = std::fopen(argv[2], "wb");
    if (!tb) return 3;
    for (int k = 0; k < kN; ++k)
    {
        const float4 v = make_float4(nova.c[k][0], nova.c[k][1], nova.c[k][2], nova.c[k][3]);
        std::fwrite(&v, sizeof(float4), 1, tb);
    }
    std::fclose(tb);

    const double t0 = omp_get_wtime();
    const SweepOut mainRes = sweep(nova, rc2F, cs, betaD, hB, true);
    const double t1 = omp_get_wtime();
    const OutDomain od = outOfDomain(nova, rc2F, cs, 4.2f);

    // ---- controls (exhaustive, same sweep) ----
    const SweepOut p1 = sweep(lyra, rc2F, cs, betaD, hB, false);                 // must PASS
    const Tab n1t = fromNova(double(betaF) * (1.0 + 3.0e-6), rcD);               // wrong beta, +3 ppm
    const SweepOut n1 = sweep(n1t, rc2F, cs, betaD, hB, false);                  // must FAIL
    Tab n2t = nova; for (int k = 0; k < kN; ++k) n2t.c[k][3] = 0.0f;             // cubic term dropped
    const SweepOut n2 = sweep(n2t, rc2F, cs, betaD, hB, false);                  // must FAIL
    Tab n3t = nova;                                                              // one-segment defect
    const long double x17 = hB * 17.5L;
    n3t.c[17][0] = float((long double)nova.c[17][0] + 1.5e-6L / (x17 * sqrtl(x17)));
    const SweepOut n3 = sweep(n3t, rc2F, cs, betaD, hB, false);                  // must FAIL (segment 17 only)
    const double t2 = omp_get_wtime();

    FILE* f = std::fopen(argv[1], "w");
    if (!f) return 3;
    std::fprintf(f, "{\n");
    std::fprintf(f, "  \"tool\": \"lyra aa_cubic64_audit/1\",\n");
    std::fprintf(f, "  \"engine_inputs\": {\"beta\": %.17g, \"rc\": %.17g, \"rc2_float\": %.17g, \"cubic_scale_float\": %.17g, \"beta_ok\": %s, \"rc2_ok\": %s, \"builder_h\": %.17Lg, \"map_scale_minus_1\": %.6Le},\n",
                 betaD, rcD, double(rc2F), double(cs), betaOk ? "true" : "false", rc2Ok ? "true" : "false", hB, mapScale - 1.0L);
    std::fprintf(f, "  \"table_parity\": {\"coeffs\": %d, \"n_bits_differ_nova_vs_lyra\": %d, \"max_ulp\": %ld},\n", 4 * kN, nDiff, maxUlp);
    std::fprintf(f, "  \"boundary_jump\": {\"max_jump_r3\": %.6e, \"at_k\": %d},\n", maxJump, kJump);
    std::fprintf(f, "  \"threads\": %d, \"sweep_seconds\": %.1f, \"total_seconds\": %.1f,\n", omp_get_max_threads(), t1 - t0, t2 - t0);
    putStats(f, "main_nova_table", mainRes, true);   std::fprintf(f, ",\n");
    std::fprintf(f, "  \"out_of_domain_rc2_to_4p2\": {\"evals\": %llu, \"nonfinite\": %llu, \"idx_not_63\": %llu, \"max_abs_fscalar\": %.6e, \"t_max\": %.6e},\n",
                 (unsigned long long)od.n, (unsigned long long)od.nonfinite, (unsigned long long)od.idxNot63, od.maxAbsOut, double(od.tmax));
    putStats(f, "P1_lyra_independent_table", p1, false); std::fprintf(f, ",\n");
    putStats(f, "N1_beta_plus_3ppm", n1, false);         std::fprintf(f, ",\n");
    putStats(f, "N2_cubic_term_dropped", n2, false);     std::fprintf(f, ",\n");
    putStats(f, "N3_segment17_c0_defect", n3, false);    std::fprintf(f, "\n");
    std::fprintf(f, "}\n");
    std::fclose(f);
    return 0;
}
