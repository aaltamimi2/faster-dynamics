// AA-v3: tilted boxes (ORION). Draft, see .work/aa_v3/shared/tilted_boxes.md.
//
// GROMACS writes every box as a = (ax, 0, 0), b = (bx, by, 0), c = (cx, cy, cz). AaBoxState holds ax, by, cz and their inverses, as for a rectangular
// box. The tilt is three ratios that never change during a run, because every barostat here scales x and y alike. The block ax * by * cz fills space
// like the tilted box does, only its neighbours are shifted: lists and bricks work with this block.
// With all ratios 0 every function gives exactly what the rectangular code gives.
#ifndef GMX5X_AA_V3_TILT_HPP
#define GMX5X_AA_V3_TILT_HPP

#include "aa_types.cuh"

#include <cmath>
#include <cstdint>

namespace gmx5x
{
namespace aa
{
namespace v3
{

struct AaTilt
{
    float xy = 0.0f, xz = 0.0f, yz = 0.0f; // bx / ax, cx / ax, cy / by, each within +-0.5

    AA_HD bool any() const { return xy != 0.0f || xz != 0.0f || yz != 0.0f; }
};
struct AaNoTilt // for kernels that are built for rectangular boxes only
{
};

// The image of d nearest to the origin, if that is nearer than half of the smallest edge of the block; k: how many box vectors were taken away.
// If d is the difference of two points of the block, k.x is -2 to 2, k.y and k.z are -1 to 1 (k.y also 2 if a ratio is a little above 0.5 and d half a box).
AA_HD float3 aaTiltImage(float3 d, float3 box, float3 inv, const AaTilt& t, float3& k)
{
    k.z = aaRintf(d.z * inv.z);
    d.z -= k.z * box.z, d.y -= k.z * (t.yz * box.y), d.x -= k.z * (t.xz * box.x);
    k.y = aaRintf(d.y * inv.y);
    d.y -= k.y * box.y, d.x -= k.y * (t.xy * box.x);
    k.x = aaRintf(d.x * inv.x);
    d.x -= k.x * box.x;
    return d;
}
AA_HD float3 aaTiltImage(float3 d, float3 box, float3 inv, const AaTilt& t)
{
    float3 k;
    return aaTiltImage(d, box, inv, t, k);
}

// k box vectors
AA_HD float3 aaTiltShift(float3 k, float3 box, const AaTilt& t) { return make_float3((k.x + k.y * t.xy + k.z * t.xz) * box.x, (k.y + k.z * t.yz) * box.y, k.z * box.z); }

AA_HD float3 aaTiltShift(float3 k, float3 box, AaNoTilt) { return make_float3(k.x * box.x, k.y * box.y, k.z * box.z); }

// The image of a slot in 6 bits: 45 values. Only for what is really near: at half a box ky can be 2, since the five digits of a .gro file allow ratios of 0.5000007.
AA_HD uint32_t aaTiltCode(float3 k) { return uint32_t((int(k.x) + 2) + 5 * (int(k.y) + 1) + 15 * (int(k.z) + 1)); }
AA_HD float3   aaTiltDecode(uint32_t code) { return make_float3(float(int(code % 5u) - 2), float(int(code / 5u % 3u) - 1), float(int(code / 15u) - 1)); }

// Points u = x * inv as fractions of a, b and c (not wrapped)
AA_HD float3 aaTiltFraction(float3 u, const AaTilt& t)
{
    u.y -= t.yz * u.z;
    u.x -= t.xy * u.y + t.xz * u.z;
    return u;
}
// dE/dx * (ax, by, cz) from g = dE/d(fraction). The same turns whole numbers k into a wave vector: m = aaTiltForce(k) * inv.
AA_HD float3 aaTiltForce(float3 g, const AaTilt& t)
{
    g.y -= t.xy * g.x;
    g.z -= t.xz * g.x + t.yz * g.y;
    return g;
}

// ------------------------------------------------------------------------------------------- positions in the block as 32-bit fractions
struct AaTiltBins
{
    int64_t xy, xz, yz; // the ratios * 2^32
};
AA_HD AaTiltBins aaTiltBins(const AaTilt& t)
{
    const double one = 4294967296.0;
    return { int64_t(double(t.xy) * one), int64_t(double(t.xz) * one), int64_t(double(t.yz) * one) }; // exact, a float has 24 bits
}
// The midpoint of two points of the block (32-bit fractions of ax, by, cz) and of their nearest images, wrapped into the block. Exactly the same number from
// both ends and whoever asks, so every pair has one owner.
AA_HD void aaTiltMidpoint(const uint32_t (&a)[3], const uint32_t (&c)[3], const AaTiltBins& t, uint32_t (&m)[3])
{
    const auto turns = [](int64_t v, int32_t near) { return (v - int64_t(near)) >> 32; };
    // from a to the nearest image of c, which is c without kz, ky and any number of whole vectors along x
    const int64_t z = int64_t(c[2]) - int64_t(a[2]);
    const int32_t dz = int32_t(uint32_t(z));
    const int64_t kz = turns(z, dz), y = int64_t(c[1]) - int64_t(a[1]) - kz * t.yz;
    const int32_t dy = int32_t(uint32_t(y));
    const int64_t ky = turns(y, dy), x = int64_t(c[0]) - int64_t(a[0]) - kz * t.xz - ky * t.xy;
    const int32_t dx = int32_t(uint32_t(x));
    // a + floor(d / 2), then into the block
    const int64_t mz = int64_t(a[2]) + (dz >> 1), nz = mz >> 32;
    const int64_t my = int64_t(a[1]) + (dy >> 1) - nz * t.yz, ny = my >> 32;
    const int64_t mx = int64_t(a[0]) + (dx >> 1) - nz * t.xz - ny * t.xy;
    m[0] = uint32_t(mx), m[1] = uint32_t(my), m[2] = uint32_t(mz);
}
// Fraction of an edge for the functions above. A point that rounding has put just outside of the block stays at its face: wrapping it here would
// move it by a whole vector along one axis and not along the others.
AA_HD uint32_t aaTiltFraction32(float x, float inv)
{
    const float u = x * inv;
    return u <= 0.0f ? 0u : u >= 1.0f ? 0xffffffffu : uint32_t(double(u) * 4294967296.0);
}

// ------------------------------------------------------------------------------------------- which images of one brick are near another one
// d: from the middle of brick A to that of brick B, both in the block; reach: half of A plus half of B plus the distance that matters, for each axis.
// Calls f(k) for all shifts k (box vectors that are added to B) with |d + shift| <= reach along every axis. A large brick can be near in several images.
template<class F>
AA_HD void aaTiltImages(float3 d, float3 reach, float3 box, const AaTilt& t, F&& f)
{
    for (int kz = -1; kz <= 1; ++kz)
    {
        const float z = d.z + float(kz) * box.z;
        if (!(fabsf(z) <= reach.z)) continue;
        const float dy = d.y + float(kz) * (t.yz * box.y);
        for (int ky = -2; ky <= 2; ++ky)
        {
            const float y = dy + float(ky) * box.y;
            if (!(fabsf(y) <= reach.y)) continue;
            const float dx = d.x + (float(kz) * t.xz + float(ky) * t.xy) * box.x;
            for (int kx = -3; kx <= 3; ++kx)
            {
                if (fabsf(dx + float(kx) * box.x) <= reach.x) f(kx, ky, kz);
            }
        }
    }
}

} // namespace v3
} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V3_TILT_HPP
