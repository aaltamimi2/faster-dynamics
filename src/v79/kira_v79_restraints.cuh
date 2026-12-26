// CG-V79: restraints of positions on the device (KIRA). Torsions with a restraint are rows like any dihedral, see kira_v79_terms.cuh. Formulas: kira_v79_physics.hpp.
//
// The importer has put the reference into two parts, x0 + frac of the box vectors: refcoord-scaling = no has everything in x0, `all` everything in frac, `com` the centre
// in frac and the rest in x0. So one function does all three, with the box of the moment, tilted or not, in the launch for terms and in the blocks of the update.
#ifndef GMX5X_KIRA_V79_RESTRAINTS_CUH
#define GMX5X_KIRA_V79_RESTRAINTS_CUH

#include "kira_v79_common.cuh"

namespace gmx5x
{
namespace v79
{
namespace kira
{
#ifdef __CUDACC__
// Energy and force on the bead at x. vir: the diagonal, -1/2 (distance from the reference + x0) f, as stock books it.
__device__ __forceinline__ float restrain(Kind kind, const float* p, Vec<float> x, const Around& box, bool virial, Vec<float>& f, float (&vir)[6])
{
    const bool       flat = kind == Kind::FlatBottomRestraint;
    const Vec<float> d    = box.nearest(x - referenceOf(p, p + 6, box.cell));
    const float      e    = flat ? flatBottom(int(p[3]), p[4], p[5], d, f) : positionRestraint(p + 3, d, f);
    f = onGrid(f);
    if (virial)
    {
        vir[0] = fmaf(-0.5f * (d.x + p[0]), f.x, vir[0]);
        vir[1] = fmaf(-0.5f * (d.y + p[1]), f.y, vir[1]);
        vir[2] = fmaf(-0.5f * (d.z + p[2]), f.z, vir[2]);
    }
    return e;
}
#endif
} // namespace kira
} // namespace v79
} // namespace gmx5x

#endif // GMX5X_KIRA_V79_RESTRAINTS_CUH
