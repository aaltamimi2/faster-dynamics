// Host check of the bonded evaluators in aa_bonded.cuh (KIRA): forces against central differences of the FP64 energy,
// zero net force and torque, virial against -1/2 sum x f, the 2 pi wrap of harmonic impropers and straight dihedrals.
// Build and run: g++ -std=c++17 -O2 -Isrc src/tests/aa_bonded_host_test.cpp -o /tmp/b && /tmp/b ; exit 0 = pass
#include "../aa_bonded.cuh"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace gmx5x::aa;

namespace
{
struct D3
{
    double x, y, z;
};
D3     sub(D3 a, D3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
D3     cross(D3 a, D3 b) { return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x }; }
double dot(D3 a, D3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
double norm(D3 a) { return std::sqrt(dot(a, a)); }

// Written from the definition, not from the code under test: signed angle between the planes ijk and jkl (IUPAC).
double phi64(const D3* x)
{
    const D3 b1 = sub(x[1], x[0]), b2 = sub(x[2], x[1]), b3 = sub(x[3], x[2]);
    const D3 u = cross(b1, b2), w = cross(b2, b3);
    return std::atan2(norm(b2) * dot(b1, w), dot(u, w));
}
double angle64(const D3* x)
{
    const D3 a = sub(x[0], x[1]), b = sub(x[2], x[1]);
    return std::atan2(norm(cross(a, b)), dot(a, b));
}

int bad = 0;
void check(bool ok, const char* what, double got, double limit)
{
    std::printf("%-46s %.3e (limit %.1e) %s\n", what, got, limit, ok ? "ok" : "FAIL");
    bad += ok ? 0 : 1;
}
} // namespace

int main()
{
    std::mt19937_64                       g(17);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    const float  L = 6.0F;
    const float3 box = make_float3(L, L, L), inv = make_float3(1.0F / L, 1.0F / L, 1.0F / L);
    double       worst[4] = {}, net = 0, tor = 0, dvir = 0, de = 0;
    for (int t = 0; t < 40000; ++t)
    {
        const int kind = t % 4, n = kind == 0 ? 2 : kind == 1 ? 3 : 4;  // bond, angle, periodic, harmonic improper
        D3        x[4];
        // a bent chain with bonds of 0.10-0.16 nm; no angle closer than 20 degrees to a line
        for (;;)
        {
            x[0] = { 3 + u(g), 3 + u(g), 3 + u(g) };
            for (int a = 1; a < 4; ++a)
            {
                D3           d = { u(g), u(g), u(g) };
                const double s = (0.13 + 0.03 * u(g)) / norm(d);
                x[a]           = { x[a - 1].x + s * d.x, x[a - 1].y + s * d.y, x[a - 1].z + s * d.z };
            }
            const double lo = 20 * M_PI / 180, a1 = angle64(x), a2 = angle64(x + 1);
            if (a1 > lo && a1 < M_PI - lo && a2 > lo && a2 < M_PI - lo)
            {
                break;
            }
        }
        float3 xf[4], f[4] = {};
        for (int a = 0; a < 4; ++a)
        {
            xf[a] = make_float3(float(x[a].x), float(x[a].y), float(x[a].z));
            x[a]  = { double(xf[a].x), double(xf[a].y), double(xf[a].z) };
        }
        const AaHarmBond     b{ 0, 1, 0.13F, 3.0e5F };
        const AaHarmAngle    an{ 0, 1, 2, float(1.9 + 0.1 * u(g)), 450.0F };
        const AaPeriodicDih  p{ 0, 1, 2, 3, float(M_PI) * float(t % 2), 4.0F, 1 + t % 6, t % 8 == 2 };
        const AaHarmImproper h{ 0, 1, 2, 3, float((t / 4) % 3 == 0 ? M_PI : (t / 4) % 3 == 1 ? 0.0 : u(g)), 300.0F };
        const auto           V = [&](const D3* y) {
            if (kind == 0) return 0.5 * double(b.kb) * std::pow(norm(sub(y[0], y[1])) - double(b.r0), 2);
            if (kind == 1) return 0.5 * double(an.kt) * std::pow(angle64(y) - double(an.th0Rad), 2);
            if (kind == 2) return double(p.kd) * (1 + std::cos(p.mult * phi64(y) - double(p.phi0Rad)));
            return 0.5 * double(h.kxi) * std::pow(std::remainder(phi64(y) - double(h.xi0Rad), 2 * M_PI), 2);
        };
        double e = 0, e2 = 0, vir[6] = {};
        if (kind == 0) aaEvalHarmBond<true>(b, xf[0], xf[1], box, inv, f[0], f[1], e, vir);
        if (kind == 1) aaEvalHarmAngle<true>(an, xf[0], xf[1], xf[2], box, inv, f[0], f[1], f[2], e, vir);
        if (kind == 2) aaEvalPeriodicDih<true>(p, xf[0], xf[1], xf[2], xf[3], box, inv, f[0], f[1], f[2], f[3], e, e2, vir);
        if (kind == 3) aaEvalHarmImproper<true>(h, xf[0], xf[1], xf[2], xf[3], box, inv, f[0], f[1], f[2], f[3], e, vir);
        const double eps = 1e-6;
        // the FD of a harmonic improper is meaningless where dxi jumps between +pi and -pi (a real cusp of the energy)
        if (kind == 3 && std::fabs(std::remainder(phi64(x) - double(h.xi0Rad), 2 * M_PI)) > 3.10) continue;
        double fmax = 1.0, err = 0;
        D3     sumF = { 0, 0, 0 }, sumT = { 0, 0, 0 };
        double w[6] = {};
        for (int a = 0; a < n; ++a)
        {
            const double fd[3] = { double(f[a].x), double(f[a].y), double(f[a].z) };
            for (int c = 0; c < 3; ++c)
            {
                D3 lo[4], hi[4];
                std::copy(x, x + 4, lo);
                std::copy(x, x + 4, hi);
                (&lo[a].x)[c] -= eps;
                (&hi[a].x)[c] += eps;
                fmax = std::fmax(fmax, std::fabs(fd[c]));
                err  = std::fmax(err, std::fabs(fd[c] + (V(hi) - V(lo)) / (2 * eps)));
            }
            const D3 F = { fd[0], fd[1], fd[2] }, r = sub(x[a], x[0]), T = cross(r, F);
            sumF       = { sumF.x + F.x, sumF.y + F.y, sumF.z + F.z };
            sumT       = { sumT.x + T.x, sumT.y + T.y, sumT.z + T.z };
            const double q[6] = { r.x * F.x, r.y * F.y, r.z * F.z, r.x * F.y, r.x * F.z, r.y * F.z };
            for (int c = 0; c < 6; ++c) w[c] -= 0.5 * q[c];
        }
        worst[kind] = std::fmax(worst[kind], err / fmax);
        net         = std::fmax(net, norm(sumF) / fmax);
        tor         = std::fmax(tor, norm(sumT) / (0.13 * fmax));
        for (int c = 0; c < 6; ++c) dvir = std::fmax(dvir, std::fabs(vir[c] - w[c]) / (0.13 * fmax));
        de = std::fmax(de, std::fabs(e + e2 - V(x)) / (1 + std::fabs(V(x))));
    }
    // float32 bond vectors carry 2.4e-7 nm of rounding: 2e-6 of a bond, times the force constant and 1 / sin(20 deg)
    check(worst[0] < 2e-2, "bond force vs FP64 energy", worst[0], 2e-2);
    check(worst[1] < 1e-3, "angle force", worst[1], 1e-3);
    check(worst[2] < 1e-3, "periodic dihedral force", worst[2], 1e-3);
    check(worst[3] < 1e-3, "harmonic improper force", worst[3], 1e-3);
    check(net < 1e-6, "net force", net, 1e-6);
    check(tor < 3e-5, "net torque", tor, 3e-5);
    check(dvir < 3e-5, "virial vs -1/2 sum x f", dvir, 3e-5);
    check(de < 2e-3, "energy", de, 2e-3);
    {  // exactly straight i-j-k: finite, no force, as stock
        float3 f[4];
        double e = 0, e2 = 0, vir[6] = {};
        const float3         y[4] = { make_float3(1.0F, 1, 1), make_float3(1.125F, 1, 1), make_float3(1.25F, 1, 1), make_float3(1.3F, 1.1F, 1) };
        const AaPeriodicDih  p{ 0, 1, 2, 3, 0.0F, 4.0F, 2, 0 };
        const AaHarmImproper h{ 0, 1, 2, 3, 0.0F, 300.0F };
        aaEvalPeriodicDih<true>(p, y[0], y[1], y[2], y[3], box, inv, f[0], f[1], f[2], f[3], e, e2, vir);
        double s = 0;
        for (float3 q : f) s += std::fabs(double(q.x)) + std::fabs(double(q.y)) + std::fabs(double(q.z));
        aaEvalHarmImproper<true>(h, y[0], y[1], y[2], y[3], box, inv, f[0], f[1], f[2], f[3], e2, vir);
        for (float3 q : f) s += std::fabs(double(q.x)) + std::fabs(double(q.y)) + std::fabs(double(q.z));
        check(s == 0 && std::isfinite(e) && std::isfinite(e2), "straight dihedral: total |force|", s, 0);
    }
    {  // dense and sparse exclusion tables describe the same pairs
        const int             n = 300, words = (n + 31) / 32;
        std::vector<uint32_t> dense(size_t(n) * words, 0), sparse(size_t(n) + 1);
        for (int k = 0; k < 2500; ++k)
        {
            const int i = int(g() % n), j = int(g() % (n - 7));  // some rows stay empty
            dense[size_t(i) * words + (j >> 5)] |= 1U << (j & 31);
            dense[size_t(j) * words + (i >> 5)] |= 1U << (i & 31);
        }
        for (int i = 0; i < n; ++i)
        {
            sparse[size_t(i)] = uint32_t(sparse.size());
            for (int j = 0; j < n; ++j)
            {
                if ((dense[size_t(i) * words + (j >> 5)] >> (j & 31)) & 1U) sparse.push_back(uint32_t(j));
            }
        }
        sparse[size_t(n)] = uint32_t(sparse.size());
        int       wrong = 0, hits = 0;
        const int nEx = int(sparse.size()) - n - 1;
        for (int i = 0; i < n; ++i)
        {
            for (int j = 0; j < n; ++j)
            {
                const bool a = aaSoluteExcluded({ n, words, dense.data() }, i, j);
                wrong += a != aaSoluteExcluded({ n, 0, sparse.data() }, i, j);
                hits += a;
            }
        }
        check(wrong == 0 && hits == nEx && hits > 3000, "sparse against dense exclusions: wrong pairs", wrong, 0);
    }
    std::printf("%s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
