// CG-V79: one bonded term between two, three or four beads (KIRA). The launch of the terms and the blocks of the update call the same code, so both give the same bits.
#ifndef GMX5X_KIRA_V79_TIE_CUH
#define GMX5X_KIRA_V79_TIE_CUH

#include "kira_v79_common.cuh"

namespace gmx5x
{
namespace v79
{
namespace kira
{

#ifdef __CUDACC__
struct TermSums
{
    float vir[6];
    float energy, coulomb; // of the kind that the warp is at
    int   flags;
};
// g.at(m): place of bead m as fractions of the box. g.apart(a, b): the nearest image of a - b. g.push(m, f): a force on bead m, already on the grid
template<bool Virial, bool Energies, class Beads>
__device__ __forceinline__ void tie(const Kind kind, const int beads, const float4* from, const float charge, const Beads& g, TermSums& sum)
{
    float      p[8];
    const auto take = [&](int n) { const float4 a = from[n]; p[4 * n] = a.x, p[4 * n + 1] = a.y, p[4 * n + 2] = a.z, p[4 * n + 3] = a.w; };
    take(0);
    if (beads == 2)
    {
        const Vec<float> dx = g.apart(g.at(0), g.at(1));
        const float      r2 = dot(dx, dx);
        float            v = 0.0f, s = 0.0f;
        if (kind == Kind::Pair14 || kind == Kind::Pair14Charges)
        {
            float c6 = p[0], c12 = p[1], coulomb;
            if (kind == Kind::Pair14Charges) c6 = p[3], c12 = from[1].x; // behind fqq, qi, qj
            pair14(c6, c12, charge, r2, v, coulomb, s);
            if (Energies) sum.coulomb += coulomb;
        }
        else if (!bond(kind, p, r2, v, s)) sum.flags = 1;
        const Vec<float> f = onGrid(s * dx);
        g.push(0, f), g.push(1, -f);
        if (Virial) addVirial(sum.vir, dx, f);
        if (Energies) sum.energy += v;
    }
    else if (beads == 3)
    {
        const auto       mid = g.at(1);
        const Vec<float> a = g.apart(g.at(0), mid), b = g.apart(g.at(2), mid);
        Vec<float>       fa, fb;
        const float      v = angle(kind, p, a, b, fa, fb);
        fa = onGrid(fa), fb = onGrid(fb); // the bead between them gets the rest, so no momentum is lost
        g.push(0, fa), g.push(2, fb), g.push(1, -(fa + fb));
        if (Virial) addVirial(sum.vir, a, fa), addVirial(sum.vir, b, fb);
        if (Energies) sum.energy += v;
    }
    else
    {
        if (isPowerSeries(kind) || kind == Kind::CombinedBendingTorsion) take(1); // six numbers
        const auto       p1 = g.at(1), p2 = g.at(2);
        const Vec<float> a = g.apart(g.at(0), p1), b = g.apart(p2, p1), c = g.apart(p2, g.at(3));
        Vec<float>       f[4];
        const float      v = dihedral(kind, p, a, b, c, f);
        f[0] = onGrid(f[0]), f[2] = onGrid(f[2]), f[3] = onGrid(f[3]);
        g.push(0, f[0]), g.push(1, -(f[0] + f[2] + f[3])), g.push(2, f[2]), g.push(3, f[3]);
        if (Virial) addVirial(sum.vir, a, f[0]), addVirial(sum.vir, b, f[2]), addVirial(sum.vir, b - c, f[3]);
        if (Energies) sum.energy += v;
    }
}
#endif // __CUDACC__

} // namespace kira
} // namespace v79
} // namespace gmx5x

#endif // GMX5X_KIRA_V79_TIE_CUH
