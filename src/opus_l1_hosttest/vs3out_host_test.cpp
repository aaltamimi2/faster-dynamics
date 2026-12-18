// Host-side check of the patched GPU vsite device functions (compiled verbatim with mocks).
// References: transcriptions of constr_vsite3OUT() / spread_vsite3OUT() from GROMACS vsite.cpp.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

// Build: g++ -std=c++17 -O2 -I <patched gromacs>/src -I src/opus_l1_hosttest/mock src/opus_l1_hosttest/vs3out_host_test.cpp
#include "gromacs/mdlib/vsite_gpu_internal_shared.h"

struct D3
{
    double x, y, z;
};
static D3 operator+(D3 a, D3 b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
static D3 operator-(D3 a, D3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
static D3 operator*(double s, D3 a) { return { s * a.x, s * a.y, s * a.z }; }
static double dot(D3 a, D3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static double norm(D3 a) { return std::sqrt(dot(a, a)); }
static D3     cprod(D3 a, D3 b)
{
    return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
}
static const D3 L = { 6.913, 6.913, 11.294 }; // system A box (rectangular)
static D3       pbcd(D3 a, D3 b)
{
    D3 d = a - b;
    d.x -= L.x * std::nearbyint(d.x / L.x);
    d.y -= L.y * std::nearbyint(d.y / L.y);
    d.z -= L.z * std::nearbyint(d.z / L.z);
    return d;
}
static D3 wrap(D3 a)
{
    return { a.x - L.x * std::floor(a.x / L.x), a.y - L.y * std::floor(a.y / L.y), a.z - L.z * std::floor(a.z / L.z) };
}
static D3 refConstruct(D3 xi, D3 xj, D3 xk, double a, double b, double c)
{
    D3 xij = pbcd(xj, xi), xik = pbcd(xk, xi);
    return xi + a * xij + b * xik + c * cprod(xij, xik);
}
static void refSpread(D3 xi, D3 xj, D3 xk, double a, double b, double c, D3 fv, D3& fi, D3& fj, D3& fk)
{
    D3     xij = pbcd(xj, xi), xik = pbcd(xk, xi);
    double cfx = c * fv.x, cfy = c * fv.y, cfz = c * fv.z;
    fj         = { a * fv.x - xik.z * cfy + xik.y * cfz,
           xik.z * cfx + a * fv.y - xik.x * cfz,
           -xik.y * cfx + xik.x * cfy + a * fv.z };
    fk         = { b * fv.x + xij.z * cfy - xij.y * cfz,
           -xij.z * cfx + b * fv.y + xij.x * cfz,
           xij.y * cfx - xij.x * cfy + b * fv.z };
    fi         = fv - fj - fk;
}
static float3 f3(D3 a) { return { float(a.x), float(a.y), float(a.z) }; }
static D3     d3(float3 a) { return { a.x, a.y, a.z }; }

int main()
{
    // CHOL VS3OUT sites (martini_v3.0.0_sterols_v1): constructed from atoms 8 (i), 3 (j), 2 (k)
    const double P[5][3] = { { 1.08999, 0.35891, 0.22947 },
                             { -0.41067, 0.83597, -0.05311 },
                             { 0.69138, -0.10352, 0.17476 },
                             { 0.77524, 0.22413, 0.92700 },
                             { 0.06219, 0.32398, 0.76967 } };
    // rigid triangle: |ij| = d83, |ik| = d82, |jk| = d32
    const double d83 = 0.75012, d82 = 0.78504, d32 = 0.34797;
    const double cosA = (d83 * d83 + d82 * d82 - d32 * d32) / (2 * d83 * d82);
    const D3     tj = { d83, 0, 0 }, tk = { d82 * cosA, d82 * std::sqrt(1 - cosA * cosA), 0 };

    PbcAiuc pbc;
    pbc.invBoxDiagZ = 1.0F / float(L.z);
    pbc.boxZX = 0; pbc.boxZY = 0; pbc.boxZZ = float(L.z);
    pbc.invBoxDiagY = 1.0F / float(L.y);
    pbc.boxYX = 0; pbc.boxYY = float(L.y);
    pbc.invBoxDiagX = 1.0F / float(L.x);
    pbc.boxXX = float(L.x);

    std::mt19937_64                  rng(20261217);
    std::uniform_real_distribution<> U(0.0, 1.0), N(-1.0, 1.0);
    double maxPosErr = 0, maxImgErr = 0, maxFErrRel = 0, maxJacRel = 0, maxScaleErr = 0, maxLinScaleErr = 0;
    int    nStraddle = 0, nTests = 0;
    for (int trial = 0; trial < 20000; trial++)
    {
        // random rotation (via random orthonormal frame)
        D3 e1 = { N(rng), N(rng), N(rng) };
        e1    = (1 / norm(e1)) * e1;
        D3 t  = { N(rng), N(rng), N(rng) };
        D3 e2 = t - dot(t, e1) * e1;
        e2    = (1 / norm(e2)) * e2;
        D3 e3 = cprod(e1, e2);
        auto rot = [&](D3 v) { return v.x * e1 + v.y * e2 + v.z * e3; };
        // place i near a random corner region so that many triangles straddle the box
        D3 xi = { L.x * (U(rng) < 0.5 ? U(rng) * 0.05 : U(rng)), L.y * U(rng), L.z * (U(rng) < 0.5 ? 0.995 + 0.005 * U(rng) : U(rng)) };
        D3 xj = wrap(xi + rot(tj)), xk = wrap(xi + rot(tk));
        xi    = wrap(xi);
        if (norm(xj - xi) > 1.0 || norm(xk - xi) > 1.0) { nStraddle++; }
        const int s  = trial % 5;
        double    a = P[s][0], b = P[s][1], c = P[s][2];

        // ---- construction ----
        D3 ref = refConstruct(xi, xj, xk, a, b, c);
        // old vsite position: in a random periodic image, slightly off
        D3 shift  = { L.x * double(int(3 * U(rng)) - 1), L.y * double(int(3 * U(rng)) - 1), L.z * double(int(3 * U(rng)) - 1) };
        D3 old    = ref + shift + D3{ 0.01 * N(rng), 0.01 * N(rng), 0.01 * N(rng) };
        float3 x[4] = { f3(old), f3(xi), f3(xj), f3(xk) };
        const int   iat[4] = { 0, 1, 2, 3 };
        const float par[3] = { float(a), float(b), float(c) };
        gmx::constructVSite3OutGpu(0, iat, par, x, pbc);
        D3 got = d3(x[0]);
        maxPosErr = std::max(maxPosErr, norm(got - (ref + shift))); // same image as old
        maxImgErr = std::max(maxImgErr, norm(pbcd(got, ref)));

        // ---- spreading: float device function vs double CPU reference ----
        D3     fv = { 200 * N(rng), 200 * N(rng), 200 * N(rng) };
        D3     base[3] = { { N(rng), N(rng), N(rng) }, { N(rng), N(rng), N(rng) }, { N(rng), N(rng), N(rng) } };
        float3 f[4] = { f3(fv), f3(base[0]), f3(base[1]), f3(base[2]) };
        float3 xs[4] = { f3(ref), f3(xi), f3(xj), f3(xk) };
        gmx::spreadVSite3OutForceGpu(0, iat, par, xs, f, pbc);
        D3 fi, fj, fk;
        refSpread(xi, xj, xk, a, b, c, fv, fi, fj, fk);
        const double fs = norm(fv);
        maxFErrRel      = std::max({ maxFErrRel,
                                norm(d3(f[1]) - base[0] - fi) / fs,
                                norm(d3(f[2]) - base[1] - fj) / fs,
                                norm(d3(f[3]) - base[2] - fk) / fs });

        // ---- reference spread == J^T fv (central finite differences, double) ----
        D3*       atoms[3] = { &xi, &xj, &xk };
        const D3* fr[3]    = { &fi, &fj, &fk };
        for (int p = 0; p < 3; p++)
        {
            double jt[3];
            for (int d = 0; d < 3; d++)
            {
                const double h  = 1e-6;
                double*      cp = (d == 0) ? &atoms[p]->x : (d == 1) ? &atoms[p]->y : &atoms[p]->z;
                const double c0 = *cp;
                *cp             = c0 + h;
                D3 xp           = refConstruct(xi, xj, xk, a, b, c);
                *cp             = c0 - h;
                D3 xm           = refConstruct(xi, xj, xk, a, b, c);
                *cp             = c0;
                jt[d]           = dot((1 / (2 * h)) * (xp - xm), fv);
            }
            maxJacRel = std::max(maxJacRel, norm(D3{ jt[0], jt[1], jt[2] } - *fr[p]) / fs);
        }

        // ---- why the rebuild after scaling is needed: scale vs. reconstruct (no PBC crossing) ----
        if (nStraddle == 0 || norm(xj - xi) < 1.0)
        {
            const double e = 1e-4; // C-rescale semi-isotropic: mu_xy = 1+e, mu_z = 1-e/2
            auto mu = [&](D3 v) { return D3{ (1 + e) * v.x, (1 + e) * v.y, (1 - 0.5 * e) * v.z }; };
            D3 xiu = xi, xju = xi + pbcd(xj, xi), xku = xi + pbcd(xk, xi); // unwrapped triangle
            D3 scaled = mu(refConstruct(xiu, xju, xku, a, b, c));
            D3 rebuilt = refConstruct(mu(xiu), mu(xju), mu(xku), a, b, c);
            maxScaleErr = std::max(maxScaleErr, norm(scaled - rebuilt));
            // a linear type (c = 0) is kept exact by the scaling
            D3 scaledLin  = mu(refConstruct(xiu, xju, xku, a, b, 0));
            D3 rebuiltLin = refConstruct(mu(xiu), mu(xju), mu(xku), a, b, 0);
            maxLinScaleErr = std::max(maxLinScaleErr, norm(scaledLin - rebuiltLin));
        }
        nTests++;
    }
    std::printf("tests=%d straddling_pbc=%d\n", nTests, nStraddle);
    std::printf("construct: max |x_v - ref| in old image = %.3e nm ; max min-image err = %.3e nm\n", maxPosErr, maxImgErr);
    std::printf("spread   : max |f_gpu - f_cpu_ref| / |f_v| = %.3e\n", maxFErrRel);
    std::printf("reference: max |J^T f_v - f_ref| / |f_v| (FD) = %.3e\n", maxJacRel);
    std::printf("scaling  : VS3OUT |mu*x_v - x_v(mu*x)| max = %.3e nm (mu-1 = 1e-4); linear (c=0): %.3e nm\n",
                maxScaleErr, maxLinScaleErr);
    const bool ok = maxPosErr < 5e-6 && maxImgErr < 5e-6 && maxFErrRel < 1e-5 && maxJacRel < 1e-6
                    && nStraddle > 100 && maxLinScaleErr < 1e-12;
    std::printf("%s\n", ok ? "HOST TEST PASS" : "HOST TEST FAIL");
    return ok ? 0 : 1;
}
