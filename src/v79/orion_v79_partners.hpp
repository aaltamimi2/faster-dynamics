// CG-V79: how much beads have crowded together (ORION). Host code.
#ifndef GMX5X_ORION_V79_PARTNERS_HPP
#define GMX5X_ORION_V79_PARTNERS_HPP

#include "atlas_v79_tail.hpp"

namespace gmx5x
{
namespace v79
{

// The most partners that a bead (or, with `charges`, a charge among the charges) has within `radius`, counted on the host from the positions alone. In large boxes
// every second, third ... bead is asked, 20,000 at least.
inline int partnersWithin(const System& s, const Frame& f, double radius, bool charges)
{
    std::vector<std::array<double, 3>> at; // fractions
    for (std::size_t i = 0; i < f.x->size(); ++i)
    {
        if (charges && s.charge[i] == 0.0f) continue;
        const std::array<float, 3>& x = (*f.x)[i];
        const double w = double(x[2]) / f.box.edge[2], v = double(x[1]) / f.box.edge[1] - double(f.box.tilt.yz) * w, u = double(x[0]) / f.box.edge[0] - double(f.box.tilt.xy) * v - double(f.box.tilt.xz) * w;
        at.push_back({ u - std::floor(u), v - std::floor(v), w - std::floor(w) });
    }
    return at.empty() || !(radius > 0.0) ? 0 : mostPartners(at, f.box, radius, 40000);
}

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_PARTNERS_HPP
