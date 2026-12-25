// CG-V79: what a checkpoint keeps of ATLAS's plans (ORION, see orion_v79_plans.hpp). A new member of these structs needs a place here; the sizes remind of it.
#ifndef GMX5X_ORION_V79_KEEP_CUH
#define GMX5X_ORION_V79_KEEP_CUH

#include "atlas_v79_pairs.cuh"
#include "orion_v79_plans.hpp"

namespace gmx5x
{
namespace v79
{

inline void fields(Numbers& to, lists::Layout& y)
{
    static_assert(sizeof(lists::Layout) == 80);
    to(y.nBricks, y.kx, y.ky, y.even, y.other, y.slotStride, y.rawStride, y.haloStride, y.groupRows, y.threads, y.first, y.from, y.launch);
}
inline void fields(Numbers& to, PairPlan& p)
{
    static_assert(sizeof(PairPlan) == 232);
    to(p.renew, p.search, p.renewCharges, p.waterType, p.direct, p.directCharges, p.radius, p.chargeRadius, p.beads, p.charges, p.charge);
}

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_KEEP_CUH
