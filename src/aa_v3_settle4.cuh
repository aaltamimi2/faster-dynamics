// AA-v3: rigid water with 3 or 4 sites in the update (KIRA).
//
// The M site of a 4-site water (TIP4P, TIP4P-Ew, TIP4P/2005, OPC) has no mass and takes no part in the motion. Whoever computes a force on it
// has handed it to O and H with aaSpreadM, and nobody stores its place: aaMSite gives it from O and H. So the update of all models is the same:
// leap-frog and SETTLE of O, H and H with the sealed functions of AA-V2, statement for statement those of stock on the GPU. What belongs to the
// model is its two distances and two masses.
#ifndef GMX5X_AA_V3_SETTLE4_CUH
#define GMX5X_AA_V3_SETTLE4_CUH

#include "aa_integrator.cuh"
#include "aa_v3_types.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace gmx5x
{
namespace aa
{
namespace v3
{

struct AaWaterMotion
{
    AaSettleParams settle{};
    float          invMO = 0.0f, invMH = 0.0f, dt = 0.0f, invdt = 0.0f;
    float          invRa = 0.0f; // 1 / settle.ra; as a parameter of the kernel it needs no register
};

inline AaWaterMotion aaWaterMotion(const AaWaterModel& w, float dt)
{
    const auto need = [](bool ok, const char* why) { if (!ok) throw std::runtime_error(std::string("AA-v3 water: ") + why); };
    need(w.sites == 3 || w.sites == 4, "needs 3 or 4 sites");
    need(w.mO > 0.0f && w.mH > 0.0f, "O and H need masses");
    need(w.dOH > 0.0f && w.dHH > 0.0f && w.dHH < 2.0f * w.dOH, "its distances don't form a triangle");
    // M lies on the axis between O and the middle of the hydrogens; outside of the triangle a model would be mistyped
    need(w.sites == 3 || (w.a > 0.0f && w.a < 0.5f), "the M site has to lie between O and the hydrogens");
    AaWaterMotion m;
    m.settle = aaSettleParams(w.mO, w.mH, w.dOH, w.dHH);
    m.invMO = float(1.0 / double(w.mO)), m.invMH = float(1.0 / double(w.mH));
    m.dt = dt, m.invdt = 1.0f / dt;
    m.invRa = aaStockRsqrt(m.settle.ra * m.settle.ra);
    return m;
}

// Distance between O and M in a rigid water, for checks and messages.
inline double aaDistanceOM(const AaWaterModel& w)
{
    const double h = std::sqrt(double(w.dOH) * w.dOH - 0.25 * double(w.dHH) * w.dHH);
    return 2.0 * double(w.a) * h;
}

// One step of one water with the forces f. Virial: constraint virial in the order of the contract, scaled. Returns stock's SETTLE warning.
template<bool Virial>
AA_HD bool aaMoveWater(const AaWaterMotion& m, float3 box, float3 invBox, float lambda, bool scaleV, float3 (&x)[3], float3 (&v)[3], const float3 (&f)[3], float (&virial)[6])
{
    float      vir[6]; // xx, xy, xz, yy, yz, zz
    const bool warned = aaWaterStep<Virial>(m.settle, m.dt, m.invdt, m.invMO, m.invMH, lambda, scaleV, box, invBox, x, v, f, vir);
    if (Virial)
    {
        const float s = 0.5f * m.invdt * m.invdt;
        virial[0] = s * vir[0], virial[1] = s * vir[3], virial[2] = s * vir[5], virial[3] = s * vir[1], virial[4] = s * vir[2], virial[5] = s * vir[4];
    }
    return warned;
}

// SETTLE for a thread that has room for few numbers: from the edges H1 - O and H2 - O before the step (old) and after leap-frog (now), what O, H1 and H2 still have to move by.
// Statement for statement aaSettleWater, which also keeps the positions. False: there is no such place.
AA_HD bool aaSettleShifts(const AaWaterMotion& m, const float3 (&old)[2], const float3 (&now)[2], float3 (&shift)[3])
{
    const AaSettleParams& pars        = m.settle;
    constexpr float       almost_zero = 1e-12f;
    const float3          a1 = aaScale(make_float3(-now[0].x - now[1].x, -now[0].y - now[1].y, -now[0].z - now[1].z), pars.wh);
    const float3          b1 = aaAdd(now[0], a1), c1 = aaAdd(now[1], a1);
    const auto            cross = [](float3 p, float3 q) { return make_float3(p.y * q.z - p.z * q.y, p.z * q.x - p.x * q.z, p.x * q.y - p.y * q.x); };
    const auto            along = [](float3 p, float3 q) { return p.x * q.x + p.y * q.y + p.z * q.z; };
    // the axes: z on the old plane, x on z and a1, y on both
    const float3 kz = cross(old[0], old[1]), kx = cross(a1, kz), ky = cross(kz, kx);
    const float3 ex = aaScale(kx, aaStockRsqrt(along(kx, kx))), ey = aaScale(ky, aaStockRsqrt(along(ky, ky))), ez = aaScale(kz, aaStockRsqrt(along(kz, kz)));

    const float b0x = along(ex, old[0]), b0y = along(ey, old[0]), c0x = along(ex, old[1]), c0y = along(ey, old[1]);
    const float az = along(ez, a1), bz = along(ez, b1), cz = along(ez, c1);

    const float sinphi = az * m.invRa;
    float       tmp2   = 1.0f - sinphi * sinphi;
    const bool  possible = !(tmp2 <= almost_zero);
    if (almost_zero > tmp2) tmp2 = almost_zero;
    const float tmp    = aaStockRsqrt(tmp2), cosphi = tmp2 * tmp;
    const float sinpsi = (bz - cz) * pars.irc2 * tmp;
    tmp2               = 1.0f - sinpsi * sinpsi;
    const float cospsi = tmp2 * aaStockRsqrt(tmp2);

    const float a2y = pars.ra * cosphi, b2x = -pars.rc * cospsi, t1 = -pars.rb * cosphi, t2 = pars.rc * sinpsi * sinphi, b2y = t1 - t2, c2y = t1 + t2;

    const float alpha  = b2x * (b0x - c0x) + b0y * b2y + c0y * c2y;
    const float beta   = b2x * (c0y - b0y) + b0x * b2y + c0x * c2y;
    const float gamma  = b0x * along(ey, b1) - along(ex, b1) * b0y + c0x * along(ey, c1) - along(ex, c1) * c0y;
    const float al2be2 = alpha * alpha + beta * beta;
    tmp2               = al2be2 - gamma * gamma;
    const float sinthe = (alpha * gamma - beta * tmp2 * aaStockRsqrt(tmp2)) * aaStockRsqrt(al2be2 * al2be2);
    tmp2               = 1.0f - sinthe * sinthe;
    const float costhe = tmp2 * aaStockRsqrt(tmp2);

    const auto back = [&](float x, float y, float z) {
        return make_float3(ex.x * x + ey.x * y + ez.x * z, ex.y * x + ey.y * y + ez.y * z, ex.z * x + ey.z * y + ez.z * z);
    };
    shift[0] = aaSub(back(-a2y * sinthe, a2y * costhe, az), a1);
    shift[1] = aaSub(back(b2x * costhe - b2y * sinthe, b2x * sinthe + b2y * costhe, bz), b1);
    shift[2] = aaSub(back(-b2x * costhe - c2y * sinthe, -b2x * sinthe + c2y * costhe, cz), c1);
    return possible;
}

// Is one of the three distances more than 1 % off?
AA_HD bool aaWaterOff(const AaWaterMotion& m, const float3 (&x)[3])
{
    const auto off = [](float3 a, float3 b, float len) {
        const float r2 = (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z), l2 = len * len;
        return !(r2 < 1.0201f * l2 && r2 > 0.9801f * l2);
    };
    return off(x[0], x[1], m.settle.dOH) || off(x[0], x[2], m.settle.dOH) || off(x[1], x[2], m.settle.dHH);
}

} // namespace v3
} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V3_SETTLE4_CUH
