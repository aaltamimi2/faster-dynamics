// Copies of a system side by side, for tests with up to 2^21 atoms (ORION). Host only.
#ifndef GMX5X_AA_V3_REPLICATE_HPP
#define GMX5X_AA_V3_REPLICATE_HPP

#include "aa_v3_raw_topology.hpp"

#include <cmath>
#include <stdexcept>

namespace gmx5x
{
namespace aa
{
namespace v3
{

// Coordinates and edges are rounded to multiples of `grid` first. If all coordinates are below 2^24 grid, FP32 holds them exactly. Then every copy has the
// same distances to the last bit, and the forces on one copy are the forces on all of them. In a tilted box the shifts have to be exact as well, so its ratios
// are rounded to 1/256, which moves a face by at most 0.002 of its edge: right for 1, 2, 4, 8 ... copies along x and y.
// Molecules that lie across the border of the box are made whole:
// every atom goes to the image nearest to the atom before it.
inline RawSystem aaReplicate(const RawSystem& a, int nx, int ny, int nz, double grid)
{
    const int    n[3] = { nx, ny, nz };
    const size_t atoms = a.x.size();
    const auto   round = [&](double v) { return std::rint(v / grid) * grid; };
    const bool   tilted = a.tilt[0] != 0.0 || a.tilt[1] != 0.0 || a.tilt[2] != 0.0;
    RawSystem    r = a;
    double       edge[3], lean[3]; // of one copy: ax, by, cz and bx, cx, cy
    r.blocks.clear(), r.x.clear(), r.v.clear(), r.run.tc.clear(), r.run.com.clear();
    r.x.reserve(atoms * size_t(nx) * size_t(ny) * size_t(nz));
    for (int d = 0; d < 3; ++d) edge[d] = tilted ? std::rint(a.box[d] / (256.0 * grid)) * 256.0 * grid : round(a.box[d]), r.box[d] = edge[d] * n[d], r.run.mesh[d] = a.run.mesh[d] * n[d];
    for (int k = 0; k < 3; ++k) lean[k] = std::rint(a.tilt[k] * 256.0) / 256.0 * edge[k == 2];
    r.tilt[0] = lean[0] * ny / r.box[0], r.tilt[1] = lean[1] * nz / r.box[0], r.tilt[2] = lean[2] * nz / r.box[1];
    for (double t : r.tilt)
        if (std::abs(t) > 0.5001) throw std::runtime_error("these numbers of copies make the box too skewed: take at least as many along x as along y and z");
    std::vector<std::array<double, 3>> whole;
    whole.reserve(atoms);
    for (const RawBlock& b : a.blocks)
    {
        for (int m = 0; m < b.count; ++m)
        {
            for (size_t k = 0; k < a.molecules[size_t(b.molecule)].atoms.size(); ++k)
            {
                std::array<double, 3> p = a.x[whole.size()];
                for (size_t d = 0; d < 3; ++d) p[d] = round(p[d]);
                if (k)
                {
                    const std::array<double, 3> q = whole.back();
                    const double z = std::rint((p[2] - q[2]) / edge[2]);
                    p[2] -= z * edge[2], p[1] -= z * lean[2], p[0] -= z * lean[1];
                    const double y = std::rint((p[1] - q[1]) / edge[1]);
                    p[1] -= y * edge[1], p[0] -= y * lean[0];
                    p[0] -= edge[0] * std::rint((p[0] - q[0]) / edge[0]);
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
                const double shift[3] = { i * edge[0] + j * lean[0] + k * lean[1], j * edge[1] + k * lean[2], k * edge[2] };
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
