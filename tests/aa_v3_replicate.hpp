// Copies of a system side by side, for tests with up to 2^21 atoms (ORION). Host only.
#ifndef GMX5X_AA_V3_REPLICATE_HPP
#define GMX5X_AA_V3_REPLICATE_HPP

#include "aa_v3_raw_topology.hpp"

#include <cmath>

namespace gmx5x
{
namespace aa
{
namespace v3
{

// Coordinates and edges are rounded to multiples of `grid` first. If all coordinates are below 2^24 grid, FP32 holds them exactly. Then every copy has the
// same distances to the last bit, and the forces on one copy are the forces on all of them. Molecules that lie across the border of the box are made whole:
// every atom goes to the image nearest to the atom before it.
inline RawSystem aaReplicate(const RawSystem& a, int nx, int ny, int nz, double grid)
{
    const int    n[3] = { nx, ny, nz };
    const size_t atoms = a.x.size();
    const auto   round = [&](double v) { return std::rint(v / grid) * grid; };
    RawSystem    r = a;
    double       edge[3];
    r.blocks.clear(), r.x.clear(), r.v.clear(), r.run.tc.clear(), r.run.com.clear();
    r.x.reserve(atoms * size_t(nx) * size_t(ny) * size_t(nz));
    for (int d = 0; d < 3; ++d) edge[d] = round(a.box[d]), r.box[d] = edge[d] * n[d], r.run.mesh[d] = a.run.mesh[d] * n[d];
    std::vector<std::array<double, 3>> whole;
    whole.reserve(atoms);
    for (const RawBlock& b : a.blocks)
    {
        for (int m = 0; m < b.count; ++m)
        {
            for (size_t k = 0; k < a.molecules[size_t(b.molecule)].atoms.size(); ++k)
            {
                std::array<double, 3> p = a.x[whole.size()];
                for (size_t d = 0; d < 3; ++d)
                {
                    p[d] = round(p[d]);
                    if (k) p[d] -= edge[d] * std::rint((p[d] - whole.back()[d]) / edge[d]);
                }
                whole.push_back(p);
            }
        }
    }
    for (int g = 0; g < r.run.groups.nTc; ++g) r.run.groups.nrdf[g] *= double(nx) * ny * nz;
    for (auto& c : r.run.posresCom) // fractions of the box: the same places in the larger one
        for (size_t d = 0; d < 3; ++d) c[d] /= n[d];
    for (int i = 0; i < nx; ++i)
    {
        for (int j = 0; j < ny; ++j)
        {
            for (int k = 0; k < nz; ++k)
            {
                const int    copy[3]  = { i, j, k };
                const double shift[3] = { i * edge[0], j * edge[1], k * edge[2] };
                for (RawBlock b : a.blocks)
                {
                    for (auto& p : b.posresX)
                        for (size_t d = 0; d < 3; ++d) p[d] = a.run.posresReference == 1 ? (p[d] + copy[d]) / n[d] : round(p[d]) + shift[d];
                    r.blocks.push_back(b);
                }
                for (const auto& p : whole) r.x.push_back({ p[0] + shift[0], p[1] + shift[1], p[2] + shift[2] });
                r.v.insert(r.v.end(), a.v.begin(), a.v.end());
                r.run.tc.insert(r.run.tc.end(), a.run.tc.begin(), a.run.tc.end());
                r.run.com.insert(r.run.com.end(), a.run.com.begin(), a.run.com.end());
            }
        }
    }
    return r;
}

} // namespace v3
} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V3_REPLICATE_HPP
