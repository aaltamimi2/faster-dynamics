// Checks the shared functions of CG-V79 on the host: tilted boxes (with KIRA's functions for images and fractions), the bead word, positions as 32-bit fractions (ORION).
// Build: bash tests/cuda_on_cpu/build.sh tests/v79/orion_v79_state_check.cpp state_check
#include "kira_v79_common.cuh"
#include "orion_v79_state.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>

using namespace gmx5x::v79;
using Vec3 = kira::Vec<float>;

static int  g_failed = 0;
static void check(bool ok, const char* what, double value, double limit)
{
    std::printf("  %-66s %10.3g  limit %8.2g  %s\n", what, value, limit, ok ? "ok" : "FAILED");
    g_failed += !ok;
}

// RC4's packU32GhostSlot for one axis (neon_i16_nb.cuh), with the host's functions
static uint32_t packRc4(float v, double edge)
{
    const float bf = float(edge), r = 1.0f / bf, lo = std::fma(-r, bf, 1.0f) * r;
    const float sHi = r * 0x1p32f, sLo = lo * 0x1p32f, sHi16 = sHi * 0x1p-16f;
    const float tf = rintf(v * sHi16), rem = std::fma(v, sLo, std::fma(v, sHi, tf * -0x1p16f));
    return (uint32_t(int(rintf(tf))) << 16) + uint32_t(int(rintf(rem)));
}

struct Shape
{
    const char* name;
    double      a[3];
    double      bx, cx, cy;
};

int main()
{
    const Shape shapes[] = {
        { "cube", { 12.0, 12.0, 12.0 }, 0, 0, 0 },
        { "slab", { 21.3, 20.9, 11.7 }, 0, 0, 0 },
        { "rhombic dodecahedron (xy square)", { 14.0, 14.0, 9.89949 }, 0, 7.0, 7.0 },
        { "rhombic dodecahedron (xy hexagon)", { 14.0, 12.12436, 11.43095 }, 7.0, 7.0, 4.04145 },
        { "truncated octahedron", { 13.0, 12.25652, 10.61446 }, 4.33333, -4.33333, 6.12826 },
        { "hexagonal prism", { 15.0, 12.99038, 9.0 }, 7.5, 0, 0 },
        { "general", { 11.0, 13.5, 12.2 }, -4.9, 3.1, -6.2 },
        { "dodecahedron with the digits of a .gro file", { 9.99999, 9.99999, 7.07106 }, 0, 5.0, 5.0 },
        { "large box of 2 million beads", { 62.7, 62.7, 62.7 }, 0, 0, 0 },
        { "large tilted box", { 70.1, 70.1, 49.56 }, 0, 35.05, 35.05 },
    };
    std::mt19937_64                  gen(79);
    std::uniform_real_distribution<> uni(0.0, 1.0);

    for (const Shape& s : shapes)
    {
        Box box;
        box.edge = { s.a[0], s.a[1], s.a[2] };
        box.tilt = { float(s.bx / s.a[0]), float(s.cx / s.a[0]), float(s.cy / s.a[1]) };
        for (double& e : box.edge) e = double(float(e)); // the kernels see the edges as floats, like V78 and stock
        const auto   H   = box.matrix();
        const auto   h   = box.heights();
        const double hm  = std::min({ h[0], h[1], h[2] });
        const float3 len = edges(box.edge.data()), inv = inverse(len);
        const Packer pk  = makePacker(box.edge.data(), box.tilt);
        const float3 unit = make_float3(float(std::ldexp(double(len.x), -32)), float(std::ldexp(double(len.y), -32)), float(std::ldexp(double(len.z), -32)));
        const kira::Cell<float> cell{ { len.x, len.y, len.z }, box.tilt.xy, box.tilt.xz, box.tilt.yz };
        const kira::Around      around{ cell, { inv.x, inv.y, inv.z } };
        std::printf("%s, smallest height %.4f nm\n", s.name, hm);

        // heights: |volume| / |cross product of the other two vectors|
        {
            const auto cross = [](const std::array<double, 3>& p, const std::array<double, 3>& q) {
                const double x = p[1] * q[2] - p[2] * q[1], y = p[2] * q[0] - p[0] * q[2], z = p[0] * q[1] - p[1] * q[0];
                return std::sqrt(x * x + y * y + z * z);
            };
            const double v = box.volume();
            const double e = std::max({ std::fabs(h[0] - v / cross(H[1], H[2])), std::fabs(h[1] - v / cross(H[2], H[0])), std::fabs(h[2] - v / cross(H[0], H[1])) });
            check(e < 1e-9 * hm, "heights of the box (nm)", e, 1e-9 * hm);
        }

        double worstFar = 0, worstImage = 0, worstPack = 0, worstNear = 0, worstTurn = 0, worstFraction = 0, worstInto = 0, worstGrad = 0;
        long   bitsRc4 = 0, wrongImage = 0;
        const int N = 200000;
        for (int n = 0; n < N; ++n)
        {
            // a point of the box, up to 1 nm outside of it as between two searches, and a partner at less than 0.49 heights
            double x[3], d[3], r2;
            const double u[3] = { uni(gen), uni(gen), uni(gen) };
            for (int c = 0; c < 3; ++c) x[c] = u[0] * H[0][c] + u[1] * H[1][c] + u[2] * H[2][c] + (uni(gen) - 0.5) * 2.0;
            do
            {
                r2 = 0;
                for (double& c : d) c = (2.0 * uni(gen) - 1.0) * 0.49 * hm, r2 += c * c;
            } while (r2 > 0.49 * 0.49 * hm * hm);
            const bool near = n & 1; // every other partner within a cutoff
            if (near)
            {
                const double shrink = std::min(1.0, 1.7 / std::sqrt(r2));
                for (double& c : d) c *= shrink;
            }
            // the partner in another image, up to 7 boxes away
            const int far = n % 5 ? 3 : 15, k[3] = { int(uni(gen) * far) - far / 2, int(uni(gen) * far) - far / 2, int(uni(gen) * far) - far / 2 };
            double    y[3];
            for (int c = 0; c < 3; ++c) y[c] = x[c] + d[c] + k[0] * H[0][c] + k[1] * H[1][c] + k[2] * H[2][c];
            float3 fx = make_float3(float(x[0]), float(x[1]), float(x[2])), fy = make_float3(float(y[0]), float(y[1]), float(y[2]));
            // what the rounding of the two positions leaves of d
            const double e[3] = { double(fy.x) - double(fx.x), double(fy.y) - double(fx.y), double(fy.z) - double(fx.z) };
            double       want[3];
            for (int c = 0; c < 3; ++c) want[c] = e[c] - k[0] * H[0][c] - k[1] * H[1][c] - k[2] * H[2][c];
            const auto off = [&](Vec3 g, const double (&w)[3]) { return std::max({ std::fabs(g.x - w[0]), std::fabs(g.y - w[1]), std::fabs(g.z - w[2]) }); };

            Vec3       turns;
            const Vec3 image = around.nearest(Vec3{ fy.x - fx.x, fy.y - fx.y, fy.z - fx.z }, turns);
            wrongImage += !(int(turns.x) == k[0] && int(turns.y) == k[1] && int(turns.z) == k[2]);
            (far > 3 ? worstFar : worstImage) = std::max(far > 3 ? worstFar : worstImage, off(image, want));

            uint32_t word = uint32_t(gen()) & ~bead::kZeroBits;
            float    w;
            std::memcpy(&w, &word, 4);
            const float4 qx = make_float4(fx.x, fx.y, fx.z, w), qy = make_float4(fy.x, fy.y, fy.z, w);
            const uint4  px = box.tilted() ? pack<true>(qx, pk) : pack<false>(qx, pk), py = box.tilted() ? pack<true>(qy, pk) : pack<false>(qy, pk);
            if (px.w != word || !std::isfinite(w)) ++g_failed;
            const Vec3 diff = box.tilted() ? kira::unpacked<true>(py, px, unit, box.tilt) : kira::unpacked<false>(py, px, unit, box.tilt);
            (near ? worstNear : worstPack) = std::max(near ? worstNear : worstPack, off(diff, want));
            const Vec3 back = box.tilted() ? kira::unpacked<true>(px, py, unit, box.tilt) : kira::unpacked<false>(px, py, unit, box.tilt);
            if (back.x != -diff.x || back.y != -diff.y || back.z != -diff.z) ++worstTurn;
            if (!box.tilted()) bitsRc4 += !(px.x == packRc4(fx.x, s.a[0]) && px.y == packRc4(fx.y, s.a[1]) && px.z == packRc4(fx.z, s.a[2]));

            const float  s3[3] = { float(uni(gen)), float(uni(gen)), float(uni(gen)) };
            const Vec3   g     = kira::fromFraction(Vec3{ s3[0], s3[1], s3[2] }, cell);
            double       place[3];
            for (int c = 0; c < 3; ++c) place[c] = s3[0] * H[0][c] + s3[1] * H[1][c] + s3[2] * H[2][c];
            worstFraction = std::max(worstFraction, off(g, place));

            float3 in = fx;
            if (!intoBox(in, len, box.tilt) || in.x < 0 || in.x >= len.x || in.y < 0 || in.y >= len.y || in.z < 0 || in.z >= len.z) ++g_failed;
            const Vec3 moved = around.nearest(Vec3{ in.x - fx.x, in.y - fx.y, in.z - fx.z });
            worstInto = std::max({ worstInto, double(std::fabs(moved.x)), double(std::fabs(moved.y)), double(std::fabs(moved.z)) });

            // E = c . s has dE/dx . dx = c . ds
            const float3 c  = make_float3(float(uni(gen)), float(uni(gen)), float(uni(gen))), m = fromGradient(c, inv, box.tilt);
            double       ds[3]; // H^-1 d
            ds[2] = d[2] / H[2][2], ds[1] = (d[1] - ds[2] * H[2][1]) / H[1][1], ds[0] = (d[0] - ds[1] * H[1][0] - ds[2] * H[2][0]) / H[0][0];
            worstGrad = std::max(worstGrad, std::fabs(double(m.x) * d[0] + double(m.y) * d[1] + double(m.z) * d[2] - (double(c.x) * ds[0] + double(c.y) * ds[1] + double(c.z) * ds[2])));
        }
        const double ulp = std::ldexp(double(std::max({ len.x, len.y, len.z })), -23);
        check(wrongImage == 0, "nearest image: wrong images", double(wrongImage), 0);
        check(worstImage < 2.0 * ulp, "nearest image against FP64 (nm)", worstImage, 2.0 * ulp);
        const double farUlp = std::ldexp(8.5 * std::max({ H[0][0] + std::fabs(H[1][0]) + std::fabs(H[2][0]), H[1][1] + std::fabs(H[2][1]), H[2][2] }), -23);
        check(worstFar < 1.5 * farUlp, "the same from up to 7 boxes away, where floats are coarser (nm)", worstFar, 1.5 * farUlp);
        // floats of the difference (24 bits), of the edge and of the ratios; 4 units of the packed positions
        const double unitMax = std::ldexp(double(std::max({ len.x, len.y, len.z })), -32), eps = std::ldexp(1.0, -24);
        check(worstNear < 4.0 * unitMax + 4.0 * eps * 1.7, "difference of two packed positions up to 1.7 nm apart (nm)", worstNear, 4.0 * unitMax + 4.0 * eps * 1.7);
        check(worstPack < 4.0 * unitMax + 4.0 * eps * 0.5 * hm, "the same up to half a box apart (nm)", worstPack, 4.0 * unitMax + 4.0 * eps * 0.5 * hm);
        check(worstTurn == 0, "packed differences that aren't opposite from both ends", worstTurn, 0);
        if (!box.tilted()) check(bitsRc4 == 0, "packed positions with other bits than RC4's", double(bitsRc4), 0);
        check(worstFraction < 3.0 * ulp, "from fractions to places, against FP64 (nm)", worstFraction, 3.0 * ulp);
        check(worstInto < 3.0 * ulp, "back into the box: another place than before (nm)", worstInto, 3.0 * ulp);
        check(worstGrad < 1.0e-6, "gradients", worstGrad, 1.0e-6);
    }

    // the bead word
    {
        const uint32_t w = 511u | (7u << bead::kTcShift) | (3u << bead::kComShift) | (5u * bead::kFrozenX) | bead::kSite | bead::kConstrained | (2u << bead::kOwnerShift);
        const bool     ok = bead::type(w) == 511 && bead::tcGroup(w) == 7 && bead::comGroup(w) == 3 && ((w / bead::kFrozenX) & 7u) == 5u && bead::owner(w) == 2 && (w & bead::kSite)
                        && !(w & (bead::kCharged | bead::kBonded)) && (w & bead::kConstrained) && !(w & bead::kZeroBits);
        check(ok, "fields of the bead word", ok ? 0 : 1, 0);
        float f;
        const uint32_t all = ~bead::kZeroBits;
        std::memcpy(&f, &all, 4);
        check(std::isfinite(f), "a full bead word as a float", f, 1);
    }

    // a captured graph has to be one chain; the numbers of nodes and edges alone don't show a fork
    {
        using List = std::vector<int>;
        const auto chain = [](std::size_t nodes, const List& from, const List& to, bool want, const char* what) { check(oneChain(nodes, from, to) == want, what, want, 1); };
        chain(1, {}, {}, true, "one launch: a chain");
        chain(4, { 2, 0, 1 }, { 3, 1, 2 }, true, "0 1 2 3: a chain");
        chain(0, {}, {}, false, "nothing: no chain");
        chain(4, { 0, 1 }, { 1, 2 }, false, "0 1 2 and 3 alone: no chain");
        chain(4, { 0, 1, 1 }, { 1, 2, 3 }, false, "a fork behind 1, as many edges as in a chain: no chain");
        chain(4, { 0, 1, 2 }, { 2, 2, 3 }, false, "two beginnings that join in 2: no chain");
        chain(4, { 0, 0, 1, 2 }, { 1, 2, 3, 3 }, false, "a fork that joins again: no chain");
        chain(6, { 0, 1, 3, 4 }, { 1, 2, 4, 5 }, false, "two chains: no chain");
    }
    std::printf("%s\n", g_failed ? "FAIL" : "PASS");
    return g_failed != 0;
}
