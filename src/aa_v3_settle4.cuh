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
