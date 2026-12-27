// AA-v3: are the functions for tilted boxes right? Against sums over all images in long double (ORION).
//   g++ -std=c++17 -O2 -Wall -Wextra -Isrc aa_v3_tilt_check.cpp -o check && ./check
#include "aa_v3_tilt.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <random>

using namespace gmx5x::aa;
using namespace gmx5x::aa::v3;
using Real = long double;
using V    = std::array<Real, 3>;

static int bad = 0;
#define EXPECT(what, ...) \
    do \
    { \
        if (!(what)) \
        { \
            if (++bad <= 20) std::printf("FAIL line %d: ", __LINE__), std::printf(__VA_ARGS__), std::puts(""); \
        } \
    } while (0)

struct Box
{
    const char* name;
    float3      box, inv;
    AaTilt      t;
    V           v[3]; // a, b, c
    Box(const char* n, double ax, double by, double cz, double xy, double xz, double yz) : name(n), box(make_float3(float(ax), float(by), float(cz)))
    {
        inv = make_float3(1.0f / box.x, 1.0f / box.y, 1.0f / box.z), t = { float(xy), float(xz), float(yz) };
        v[0] = { box.x, 0, 0 }, v[1] = { Real(t.xy) * box.x, box.y, 0 }, v[2] = { Real(t.xz) * box.x, Real(t.yz) * box.y, box.z };
    }
    V at(Real i, Real j, Real k) const
    {
        V r{};
        for (int d = 0; d < 3; ++d) r[size_t(d)] = i * v[0][size_t(d)] + j * v[1][size_t(d)] + k * v[2][size_t(d)];
        return r;
    }
    float edge() const { return std::min({ box.x, box.y, box.z }); }
};
static Real norm(const V& a) { return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }

// the shortest image of d
static V nearest(const Box& b, const V& d)
{
    V    best = d;
    Real r    = 1e30L;
    for (int k = -2; k <= 2; ++k)
        for (int j = -3; j <= 3; ++j)
            for (int i = -4; i <= 4; ++i)
            {
                const V s = b.at(i, j, k), e = { d[0] + s[0], d[1] + s[1], d[2] + s[2] };
                if (norm(e) < r) r = norm(e), best = e;
            }
    return best;
}

int main()
{
    std::mt19937_64 gen(7);
    const auto      uni = [&](double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(gen); };
    const double    d = 7.1;
    const Box       boxes[] = { { "rectangular", 6.2, 7.3, 8.4, 0, 0, 0 },
                          { "dodecahedron", d, d, d * std::sqrt(0.5), 0, 0.5, 0.5 },
                          { "hexagonal dodecahedron", d, d * std::sqrt(0.75), d * std::sqrt(2.0 / 3.0), 0.5, 0.5, 1.0 / 3.0 },
                          { "dodecahedron of a .gro file", 7.01235, 7.01235, 4.95848, 0, 0.5000007, 0.5000007 },
                          { "octahedron", d, d * std::sqrt(8.0 / 9.0), d * std::sqrt(2.0 / 3.0), 1.0 / 3.0, -1.0 / 3.0, 0.5 },
                          { "hexagonal prism", d, d * std::sqrt(0.75), 9.3, 0.5, 0, 0 },
                          { "hexagonal prism, other way", d, d * std::sqrt(0.75), 9.3, -0.5, 0, 0 },
                          { "small and skewed", 3.1, 3.0, 3.2, 0.5, -0.5, 0.5 },
                          { "any", 5.3, 6.1, 4.9, -0.21, 0.43, -0.37 } };
    for (const Box& b : boxes)
    {
        const float half = 0.5f * b.edge();
        int         near = 0, face = 0, images = 0;
        float       most = 0.0f;
        for (int n = 0; n < 60000; ++n)
        {
            // two points of the block; every second pair is a near one, across a face or not
            float3 p = make_float3(float(uni(0, 1)) * b.box.x, float(uni(0, 1)) * b.box.y, float(uni(0, 1)) * b.box.z), q;
            if (n % 4 == 0) (n % 8 ? p.z : p.x) = (n % 16 < 8 ? 1e-7f : 1.0f - 1e-6f) * (n % 8 ? b.box.z : b.box.x);
            if (n % 2) q = make_float3(float(uni(0, 1)) * b.box.x, float(uni(0, 1)) * b.box.y, float(uni(0, 1)) * b.box.z);
            else
            {
                V e = { uni(-1, 1), uni(-1, 1), uni(-1, 1) };
                const Real r = uni(0.05, 0.999) * half / norm(e);
                V          w = { Real(p.x) + r * e[0], Real(p.y) + r * e[1], Real(p.z) + r * e[2] };
                for (int c = 2; c >= 0; --c) // into the block: z, y, x
                {
                    const Real k = std::floor(w[size_t(c)] / b.v[c][size_t(c)]);
                    for (int a = 0; a < 3; ++a) w[size_t(a)] -= k * b.v[c][size_t(a)];
                }
                q = make_float3(float(w[0]), float(w[1]), float(w[2]));
            }
            const V      raw = { Real(p.x) - Real(q.x), Real(p.y) - Real(q.y), Real(p.z) - Real(q.z) }, truth = nearest(b, raw);
            float3       k;
            const float3 di = aaTiltImage(make_float3(p.x - q.x, p.y - q.y, p.z - q.z), b.box, b.inv, b.t, k), s = aaTiltShift(k, b.box, b.t);
            const V      got = { di.x, di.y, di.z };
            EXPECT(std::abs(p.x - q.x - s.x - di.x) < 4e-6f && std::abs(p.y - q.y - s.y - di.y) < 4e-6f && std::abs(p.z - q.z - s.z - di.z) < 4e-6f, "%s: shift and image differ", b.name);
            if (norm(truth) < Real(half) - 1e-5L)
            {
                ++near;
                const uint32_t code = aaTiltCode(k);
                const float3   same = aaTiltDecode(code);
                EXPECT(std::abs(k.x) <= 2.0f && std::abs(k.y) <= 1.0f && std::abs(k.z) <= 1.0f, "%s: image %g %g %g", b.name, double(k.x), double(k.y), double(k.z));
                EXPECT(code < 45u && same.x == k.x && same.y == k.y && same.z == k.z, "%s: image code %u", b.name, code);
                Real off = 0;
                for (size_t c = 0; c < 3; ++c) off = std::max(off, std::abs(got[c] - truth[c]));
                most = std::max(most, float(off));
                EXPECT(off < 4e-6L, "%s: not the nearest image, off by %Lg", b.name, off);

                // the midpoint: from both ends, and where it really is
                const uint32_t pa[3] = { aaTiltFraction32(p.x, b.inv.x), aaTiltFraction32(p.y, b.inv.y), aaTiltFraction32(p.z, b.inv.z) };
                const uint32_t pc[3] = { aaTiltFraction32(q.x, b.inv.x), aaTiltFraction32(q.y, b.inv.y), aaTiltFraction32(q.z, b.inv.z) };
                uint32_t       m[3], o[3];
                const AaTiltBins bins = aaTiltBins(b.t);
                aaTiltMidpoint(pa, pc, bins, m), aaTiltMidpoint(pc, pa, bins, o);
                EXPECT(m[0] == o[0] && m[1] == o[1] && m[2] == o[2], "%s: two midpoints for one pair", b.name);
                V       w    = { Real(p.x) - truth[0] / 2, Real(p.y) - truth[1] / 2, Real(p.z) - truth[2] / 2 };
                const V mine = { Real(m[0]) / 4294967296.0L * b.box.x, Real(m[1]) / 4294967296.0L * b.box.y, Real(m[2]) / 4294967296.0L * b.box.z };
                const V gap  = nearest(b, { w[0] - mine[0], w[1] - mine[1], w[2] - mine[2] });
                EXPECT(norm(gap) < 4e-6L, "%s: the midpoint is off by %Lg", b.name, norm(gap));
                face += !(std::abs(w[0] - mine[0]) + std::abs(w[1] - mine[1]) + std::abs(w[2] - mine[2]) < 1e-3L);
            }

            // fractions: rebuild the point; forces and wave vectors: the chain rule, and phases that don't notice whole box vectors
            const float3 u = make_float3(p.x * b.inv.x, p.y * b.inv.y, p.z * b.inv.z), f = aaTiltFraction(u, b.t);
            const V      back = b.at(f.x, f.y, f.z);
            EXPECT(std::abs(back[0] - p.x) + std::abs(back[1] - p.y) + std::abs(back[2] - p.z) < 6e-6L, "%s: fractions", b.name);
            const float3 g = make_float3(float(uni(-1, 1)), float(uni(-1, 1)), float(uni(-1, 1))), h = aaTiltForce(g, b.t);
            // g . df = (h * inv) . dx for a move along each axis
            const Real   want[3] = { Real(g.x) / b.box.x, (Real(g.y) - Real(b.t.xy) * g.x) / b.box.y,
                                   (Real(g.z) - Real(b.t.xz) * g.x - Real(b.t.yz) * (Real(g.y) - Real(b.t.xy) * g.x)) / b.box.z };
            const float  have[3] = { h.x * b.inv.x, h.y * b.inv.y, h.z * b.inv.z };
            for (int c = 0; c < 3; ++c) EXPECT(std::abs(want[c] - have[c]) < 1e-7L, "%s: force along %d", b.name, c);
            const float3 whole = make_float3(float(int(uni(-9, 9))), float(int(uni(-9, 9))), float(int(uni(-9, 9)))), wave = aaTiltForce(whole, b.t);
            for (int c = 0; c < 3; ++c)
            {
                const Real turn = Real(wave.x * b.inv.x) * b.v[c][0] + Real(wave.y * b.inv.y) * b.v[c][1] + Real(wave.z * b.inv.z) * b.v[c][2];
                EXPECT(std::abs(turn - std::round(turn)) < 5e-6L && std::abs(std::round(turn) - Real(c == 0 ? whole.x : c == 1 ? whole.y : whole.z)) < 0.1L, "%s: wave vector %d", b.name, c);
            }

            // bricks: every image of B that has a point within `reach` of one of A must be named
            if (n % 20 == 0)
            {
                const float3 size = make_float3(float(uni(0.1, 0.5)) * b.box.x, float(uni(0.1, 0.5)) * b.box.y, float(uni(0.1, 0.5)) * b.box.z);
                const float  r = half * float(uni(0.3, 1.0));
                const float3 reach = make_float3(size.x + r, size.y + r, size.z + r);
                int          named = 0, all = 0;
                aaTiltImages(make_float3(q.x - p.x, q.y - p.y, q.z - p.z), reach, b.box, b.t, [&](int, int, int) { ++named; });
                for (int kk = -3; kk <= 3; ++kk)
                    for (int jj = -4; jj <= 4; ++jj)
                        for (int ii = -6; ii <= 6; ++ii)
                        {
                            const V e = b.at(ii, jj, kk);
                            all += std::abs(e[0] - raw[0]) <= Real(reach.x) && std::abs(e[1] - raw[1]) <= Real(reach.y) && std::abs(e[2] - raw[2]) <= Real(reach.z);
                        }
                EXPECT(named == all, "%s: %d images of a brick, not %d", b.name, named, all);
                images += all;
            }
        }
        std::printf("  %-28s %5d near pairs, off by at most %.1e nm; %5d midpoints beyond a face; %5d images of bricks\n", b.name, near, double(most), face, images);
        // rectangular: exactly today's numbers
        if (!b.t.any())
        {
            for (int n = 0; n < 100000; ++n)
            {
                const float3 e = make_float3(float(uni(-9, 9)), float(uni(-9, 9)), float(uni(-9, 9))), i = aaTiltImage(e, b.box, b.inv, b.t);
                EXPECT(i.x == e.x - aaRintf(e.x * b.inv.x) * b.box.x && i.y == e.y - aaRintf(e.y * b.inv.y) * b.box.y && i.z == e.z - aaRintf(e.z * b.inv.z) * b.box.z, "rectangular: other bits");
            }
        }
    }
    std::puts(bad ? "FAIL" : "PASS");
    return bad != 0;
}
