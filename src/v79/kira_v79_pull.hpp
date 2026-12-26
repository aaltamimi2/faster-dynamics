// CG-V79: pulling of centres of mass (KIRA), input, plan and formulas. Plain C++17. Centres and coordinates are FP64. What is done for every bead is a template: FP32 on the
// card, where most have two FP64 operations per clock and SM, and FP64 for comparisons with stock. The kernels are in kira_v79_pull.cuh.
//
// Formulas: GROMACS main 05a553da8a, pulling/pullutil.cpp and pulling/pull.cpp. Types umbrella, constant-force, flat-bottom and flat-bottom-high, all geometries but
// transformation. As in stock, the virial has no part from the forces on the two groups that define the direction of direction-relative.
// Five errors of stock aren't copied. Every force here is the slope of the energy that is printed:
//   direction-relative: calculateVectorForces() never sets force23 (found by LYRA); it is zero
//   cylinder: make_cyl_refgrps() adds up the deviation cyl_dev over x, y, z. That is right only if vec is the positive x, y or z axis
//   cylinder behind any other coordinate: make_cyl_refgrps() looks for its sums in the wrong place and stops
//   angle and dihedral with an absolute reference: low_get_pull_coord_dr() uses the origin in place of groups 3 and 5, too, also in grompp for start = yes
//   (direction-relative has that only in its check of the distance: its direction comes straight from groups 3 and 4)
//   dihedral with a moving reference: make_periodic_2pi() takes back one turn only, so beyond two turns the force is wrong (found by VERA); here the reference stays within half a turn
#ifndef GMX5X_KIRA_V79_PULL_HPP
#define GMX5X_KIRA_V79_PULL_HPP

#include "kira_v79_physics.hpp"

#include <algorithm>
#include <cfloat>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <string>

namespace gmx5x
{
namespace v79
{

constexpr int kMaxPullGroups = 64, kMaxPullCoords = 32;

enum class PullType : uint8_t
{
    Umbrella,
    ConstantForce,
    FlatBottom,
    FlatBottomHigh
};
enum class PullGeometry : uint8_t
{
    Distance,
    Direction,
    DirectionPeriodic,
    DirectionRelative,
    Cylinder,
    Angle,
    AngleAxis,
    Dihedral
};

// ------------------------------------------------------------------------- what the .tpr says; the importer fills it in
struct PullGroup
{
    std::vector<int>      beads;          // input order. Empty only for group 0, the absolute reference
    std::vector<float>    weights;        // pull-group-weights; empty: all 1
    int                   reference = -1; // pbcatom of the .tpr: the bead whose nearest images are taken; ignored for a single bead
};
struct PullCoordinate
{
    PullType              type     = PullType::Umbrella;
    PullGeometry          geometry = PullGeometry::Distance;
    int                   groups   = 2;            // 2, 4 or 6
    std::array<int, 6>    group{};
    std::array<int, 3>    dim{ { 1, 1, 1 } };
    std::array<double, 3> origin{}, vec{};
    double                init = 0.0, rate = 0.0, k = 0.0; // units of the .tpr: nm or degrees; per ps; k per nm^2 or rad^2, constant-force per nm or rad
};
struct PullSetup
{
    std::vector<PullGroup>      groups; // as in the .tpr, number 0 is the absolute reference
    std::vector<PullCoordinate> coords;
    double                      cylinderRadius = 0.0;
    bool                        previousCentre = false; // pull-pbc-ref-prev-step-com: Terms::startPull() gets the centres of the step before the first one
    double                      startTime      = 0.0;   // init-t; time of step s: startTime + s dt
    mutable std::shared_ptr<void> onCard;               // the forces on the groups on their way from the launch of the terms to the update, see pullForces()
};

// ------------------------------------------------------------------------------------------------- one row per step
// Everything that pullx, pullf and a checkpoint may want, of the positions in front of the update, in stock's internal units (nm, rad). The kernel writes one at every step, so averages can be
// made from them, and the centres of row s - 1 are pull_com_prev_step of a checkpoint in front of step s.
namespace pullrow
{
constexpr int kStep = 0, kFirst = 1; // place 0: number of the step
enum Coord : int                     // kCoordValues numbers per coordinate
{
    kValue,
    kReference,
    kForce,     // pullf
    kD01,       // 3 numbers each
    kD23 = 6,
    kD45 = 9,
    kCylinder = 12, // centre of the cylinder's group
    kCoordValues = 15
};
KIRA_HD constexpr int coord(int c) { return kFirst + c * kCoordValues; }
KIRA_HD constexpr int centre(int coords, int g) { return kFirst + coords * kCoordValues + 3 * g; } // 0 for groups without a centre
KIRA_HD constexpr int values(int coords, int groups) { return centre(coords, groups); }
} // namespace pullrow

namespace kira
{

// ------------------------------------------------------------------------------------------------ plan, for the kernels
struct PullCoordPlan
{
    int         groups, group[6], dim[3];
    int         type, geometry;
    int         absolute, unused;         // group 0 is a place, `origin`
    Vec<double> origin, vec;
    double      init, rate, k;            // nm or rad
};
struct PullGroupPlan
{
    int    first = 0, count = 0;          // of the beads
    int    centre = 0;                    // it needs one
    int    reference = -1;                // place in `beads` + 1 of the reference bead behind all groups, see pullPlan(); -1: single bead
    double scale = 0.0;                   // 1 / sum of weight * mass, rounded to FP32 as in stock
};
struct PullChunk // of beads of one group for one block; the centre is the sum over its chunks in this order, so it doesn't depend on the card
{
    int owner, first, count;              // group, or coordinate with a cylinder
    int group, origin;                    // the group whose centre the block works for or needs: the owner, or group 1 of the cylinder's coordinate. Origin of its distances: a place in
                                          // `beads` (the bead of reference, or the only one of the group), -1: its centre in the last step
};
struct PullShare // part of the force on a bead that comes from one group
{
    int   group;                          // >= 0: group; < 0: -1 - coordinate, the bead belongs to the cylinder's group
    float weight;                         // weight * mass
};
struct PullPlan
{
    std::vector<PullCoordPlan> coords;
    std::vector<PullGroupPlan> groups;
    std::vector<int>           beads;     // of all groups, one after another, then the reference beads
    std::vector<float>         weights;   // weight * mass, 1 for a single bead
    std::vector<PullChunk>     chunks, cylinderChunks;
    std::vector<int>           target, shareStart; // every bead that gets a force, once
    std::vector<PullShare>     shares;
    double                     cylinderRadius = 0.0, startTime = 0.0, dt = 0.0;
    bool                       previousCentre = false;

    int values() const { return pullrow::values(int(coords.size()), int(groups.size())); }
};
constexpr int kPullChunk = 512, kMaxPullChunks = 256; // the chunks grow if there would be more than so many of a sort

inline PullPlan pullPlan(const System& s)
{
    PullPlan p;
    if (!s.pull) return p;
    const PullSetup& in = *s.pull;
    demand(!in.groups.empty() && in.groups[0].beads.empty(), "pull", "pull group 0 has to be the absolute reference");
    demand(int(in.groups.size()) <= kMaxPullGroups && int(in.coords.size()) <= kMaxPullCoords, "pull", "more than 64 pull groups or 32 pull coordinates");
    p.cylinderRadius = in.cylinderRadius, p.startTime = in.startTime, p.dt = s.periods.dt, p.previousCentre = in.previousCentre;
    p.groups.resize(in.groups.size());
    std::vector<int> reference;
    for (std::size_t g = 1; g < in.groups.size(); ++g)
    {
        const PullGroup& from = in.groups[g];
        PullGroupPlan&   to   = p.groups[g];
        const std::string name = "pull group " + std::to_string(g);
        demand(!from.beads.empty(), "pull", name + " is empty");
        demand(from.weights.empty() || from.weights.size() == from.beads.size(), "pull", name + ": as many weights as beads are needed");
        to.first = int(p.beads.size()), to.count = int(from.beads.size());
        double sum = 0.0;
        for (std::size_t n = 0; n < from.beads.size(); ++n)
        {
            const int bead = from.beads[n];
            demand(bead >= 0 && bead < s.size(), "pull", name + ": bead number out of range");
            const float w = to.count == 1 ? 1.0f : (from.weights.empty() ? 1.0f : from.weights[n]) * s.mass[std::size_t(bead)];
            p.beads.push_back(bead), p.weights.push_back(w);
            sum += double(w);
        }
        demand(sum != 0.0, "pull", name + " has no mass");
        to.scale = to.count == 1 ? 1.0 : double(float(1.0 / sum));
        reference.push_back(to.count == 1 ? -1 : from.reference);
    }
    for (std::size_t c = 0; c < in.coords.size(); ++c)
    {
        const PullCoordinate& from = in.coords[c];
        const std::string     name = "pull coordinate " + std::to_string(c + 1);
        const bool            cylinder = from.geometry == PullGeometry::Cylinder;
        const bool            degrees  = from.geometry == PullGeometry::Angle || from.geometry == PullGeometry::AngleAxis || from.geometry == PullGeometry::Dihedral;
        const int             wanted   = from.geometry == PullGeometry::Dihedral ? 6 : from.geometry == PullGeometry::Angle || from.geometry == PullGeometry::DirectionRelative ? 4 : 2;
        demand(from.groups == wanted, "pull", name + " needs " + std::to_string(wanted) + " groups");
        PullCoordPlan to{};
        to.groups = from.groups, to.type = int(from.type), to.geometry = int(from.geometry);
        for (int n = 0; n < from.groups; ++n)
        {
            const int g = from.group[std::size_t(n)];
            demand(g >= 0 && g < int(in.groups.size()), "pull", name + ": there is no such group");
            demand(g > 0 || (n == 0 && !cylinder), "pull", name + ": only its first group can be an absolute reference, and not that of a cylinder");
            to.group[n] = g;
            if (g > 0 && !(cylinder && n == 0)) p.groups[std::size_t(g)].centre = 1;
        }
        demand(!cylinder || in.cylinderRadius > 0.0, "pull", "pull-cylinder-r has to be positive");
        to.absolute = to.group[0] == 0;
        for (int d = 0; d < 3; ++d) to.dim[d] = from.dim[std::size_t(d)] != 0;
        to.origin = { from.origin[0], from.origin[1], from.origin[2] }, to.vec = { from.vec[0], from.vec[1], from.vec[2] };
        const double unit = degrees ? 0.017453292519943295769 : 1.0;
        to.init = from.init * unit, to.rate = from.rate * unit, to.k = double(float(from.k));
        p.coords.push_back(to);
    }
    // reference beads behind all groups, so that one array of slots is enough
    for (std::size_t g = 1; g < p.groups.size(); ++g)
    {
        PullGroupPlan& to = p.groups[g];
        if (!to.centre || to.count == 1) continue;
        demand(reference[g - 1] >= 0 && reference[g - 1] < s.size(), "pull-cosine", "pull group " + std::to_string(g) + ": cosine weighting (pbcatom = -1) isn't available");
        if (in.previousCentre) continue;
        to.reference = int(p.beads.size());
        p.beads.push_back(reference[g - 1]);
    }
    const auto cut = [&](std::vector<PullChunk>& chunks, const std::vector<std::pair<int, PullGroupPlan>>& all) { // owner and group
        const auto number = [&](int size) { std::size_t sum = 0; for (const auto& g : all) sum += std::size_t((g.second.count + size - 1) / size); return sum; };
        int        size   = kPullChunk;
        while (number(size) > std::size_t(kMaxPullChunks)) size *= 2;
        for (const auto& g : all)
            for (int n = 0; n < g.second.count; n += size)
            {
                const int group = &chunks == &p.chunks ? g.first : p.coords[std::size_t(g.first)].group[1];
                const PullGroupPlan& q = p.groups[std::size_t(group)];
                chunks.push_back({ g.first, g.second.first + n, std::min(size, g.second.count - n), group, q.count == 1 ? q.first : q.reference });
            }
    };
    std::vector<std::pair<int, PullGroupPlan>> whole, cylinders;
    for (std::size_t g = 1; g < p.groups.size(); ++g)
        if (p.groups[g].centre) whole.push_back({ int(g), p.groups[g] });
    for (std::size_t c = 0; c < p.coords.size(); ++c)
        if (p.coords[c].geometry == int(PullGeometry::Cylinder)) cylinders.push_back({ int(c), p.groups[std::size_t(p.coords[c].group[0])] });
    cut(p.chunks, whole), cut(p.cylinderChunks, cylinders);
    // who pushes which bead
    std::vector<std::pair<int, PullShare>> all;
    for (std::size_t g = 1; g < p.groups.size(); ++g)
    {
        bool plain = false; // gets a force as a whole
        for (const PullCoordPlan& c : p.coords)
            for (int n = 0; n < c.groups; ++n) plain = plain || (c.group[n] == int(g) && !(c.geometry == int(PullGeometry::Cylinder) && n == 0));
        for (int n = 0; plain && n < p.groups[g].count; ++n) all.push_back({ p.beads[std::size_t(p.groups[g].first + n)], { int(g), p.weights[std::size_t(p.groups[g].first + n)] } });
    }
    for (const PullChunk& k : p.cylinderChunks)
        for (int n = k.first; n < k.first + k.count; ++n) all.push_back({ p.beads[std::size_t(n)], { -1 - k.owner, p.weights[std::size_t(n)] } });
    std::stable_sort(all.begin(), all.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (std::size_t n = 0; n < all.size(); ++n)
    {
        if (n == 0 || all[n].first != all[n - 1].first) p.target.push_back(all[n].first), p.shareStart.push_back(int(n));
        p.shares.push_back(all[n].second);
    }
    p.shareStart.push_back(int(all.size()));
    return p;
}

using PullCentres = std::vector<std::array<double, 3>>; // [groups] in the order of the .tpr, 0 for those without one: pull_com_prev_step of a checkpoint
inline std::vector<double> pullRowOf(const PullPlan& p, int64_t step, const PullCentres& centres) // the row of a step of which only the centres are known
{
    demand(centres.size() == p.groups.size(), "pull", "the checkpoint has the centres of " + std::to_string(centres.size()) + " pull groups, the run input has " + std::to_string(p.groups.size()));
    std::vector<double> row(std::size_t(p.values()), 0.0);
    row[pullrow::kStep] = double(step);
    for (std::size_t g = 0; g < p.groups.size(); ++g)
        for (int d = 0; p.groups[g].centre && d < 3; ++d)
        {
            demand(std::isfinite(centres[g][std::size_t(d)]), "pull", "the checkpoint has no centre of pull group " + std::to_string(g));
            row[std::size_t(pullrow::centre(int(p.coords.size()), int(g)) + d)] = centres[g][std::size_t(d)];
        }
    return row;
}

// -------------------------------------------------------------------------------------------------------- one coordinate
// Tilted, Rare, Cylinder: kernels leave out the code that they don't need, for boxes that aren't tilted and for coordinates without these geometries
KIRA_HD constexpr bool isRare(int geometry)
{
    return geometry == int(PullGeometry::Angle) || geometry == int(PullGeometry::AngleAxis) || geometry == int(PullGeometry::Dihedral) || geometry == int(PullGeometry::DirectionRelative);
}
// Pull forces that ride: on steps on which bonded terms ride, too, the block of their launch that ends its sum last works out the coordinates and the forces on the groups, and the update
// adds them to its beads. So pulling has no launch of its own on these steps. Only for plans as simple as most of them are: distance, direction or direction-periodic, a few groups, no bead
// in two of them. GMX5X_PULL=apart: never.
constexpr int kFewPullCoords = 8, kFewPullGroups = 16, kFewPullChunks = 128;
struct BeadPull
{
    float weight; // weight * mass
    int   group;  // -1: nobody pulls it
};
inline std::vector<BeadPull> ridingPull(const PullPlan& p, int beads) // of every bead; empty: they don't ride
{
    std::vector<BeadPull> out;
    const char*           v = std::getenv("GMX5X_PULL");
    if (p.coords.empty() || (v && std::string(v) == "apart") || !p.cylinderChunks.empty() || p.chunks.empty()) return out;
    if (p.coords.size() > std::size_t(kFewPullCoords) || p.groups.size() > std::size_t(kFewPullGroups) || p.chunks.size() > std::size_t(kFewPullChunks)) return out;
    for (const PullCoordPlan& c : p.coords)
        if (isRare(c.geometry)) return out;
    if (p.shares.size() != p.target.size()) return out;
    out.assign(std::size_t(beads), BeadPull{ 0.0f, -1 });
    for (std::size_t n = 0; n < p.target.size(); ++n) out[std::size_t(p.target[n])] = { p.shares[n].weight, p.shares[n].group };
    return out;
}
template<bool Rare = true>
KIRA_HD double pullReference(const PullCoordPlan& c, double time, bool& ok)
{
    double r = fused(c.rate, time, c.init);
    if (c.geometry == int(PullGeometry::Distance)) ok = ok && r >= 0.0;
    if (Rare && (c.geometry == int(PullGeometry::Angle) || c.geometry == int(PullGeometry::AngleAxis))) ok = ok && r >= 0.0 && r <= 0.5 * twoPi<double>() * (1.0 + 1e-12);
    if (Rare && c.geometry == int(PullGeometry::Dihedral))
    {
        const double turn = twoPi<double>(), half = 0.5 * turn;
        r = r >= half ? r - turn : r < -half ? r + turn : r; // the same bits as stock, which leaves it at that
        if (r >= half || r < -half) r = fused(-turn, floor(fused(1.0 / turn, r, 0.5)), r); // the other turns
    }
    return r;
}
template<class R>
struct CylinderSums // over the beads of the reference group, dx taken from place(): see addToCylinder
{
    R      mass = 0, axial = 0;
    Vec<R> slope{ 0, 0, 0 }, slopeAxial{ 0, 0, 0 };
};
template<class R>
struct CylinderShape // what every bead has to know of it
{
    Vec<R> axis;
    R      inverse2; // 1 / radius^2
};
template<class R>
KIRA_HD CylinderShape<R> cylinderShape(const PullCoordPlan& c, double radius) { return { convert<R>(c.vec), R(1.0 / (radius * radius)) }; }
KIRA_HD Vec<double> cylinderPlace(const PullCoordPlan& c, double reference, Vec<double> centre1) { return fused(-reference, c.vec, centre1); }
// One bead: its weight (1 - r^2 / radius^2)^2 and the derivative of it, both times its mass, and its place along the axis. dx in FP32 as in stock, nearest image. False
// outside of the cylinder.
template<class R>
KIRA_HD bool inCylinder(const CylinderShape<R>& c, Vec<float> dx, float mass, R& weight, R& axial, Vec<R>& slope)
{
    const Vec<R> d = convert<R>(dx);
    axial          = dot(c.axis, d);
    const Vec<R> r = fused(-axial, c.axis, d);
    const R      y = fused(-dot(r, r), c.inverse2, R(1));
    if (!(y > R(0))) return false;
    weight = times(R(mass), y * y);
    slope  = (R(-4) * R(mass) * y * c.inverse2) * r;
    return true;
}
template<class R>
KIRA_HD void addToCylinder(const CylinderShape<R>& c, Vec<float> dx, float mass, CylinderSums<R>& s)
{
    R      weight, axial;
    Vec<R> slope;
    if (!inCylinder(c, dx, mass, weight, axial, slope)) return;
    s.mass += weight, s.axial = fused(weight, axial, s.axial);
    s.slope = s.slope + slope, s.slopeAxial = fused(axial, slope, s.slopeAxial);
}

struct PullResult // without initial values, because the kernel keeps it in shared memory
{
    double      value, reference, force, energy;
    Vec<double> d01, d23, d45;
    Vec<double> f[6];              // on its groups. Cylinder: f[0] is along the axis, see cylinderForce()
    Vec<double> cylinder;
    double      cylinderShift, cylinderScale;
    double      virial[9];         // -1/2 f (x) d as stock books it: the row is the axis of the force
};
// The nearest image of the distance of two centres. FP32 finds out which one it is.
template<bool Tilted = true>
KIRA_HD Vec<double> nearestOfCentres(Vec<double> d, const Cell<double>& c, const Cell<float>& cell) // cell: the same in FP32
{
    const Vec<float> first = convert<float>(d);
    Vec<float>       k     = imageOf(first, cell);
    if (Tilted && (cell.xy != 0.0f || cell.xz != 0.0f || cell.yz != 0.0f))
    {
        const Vec<float> here = first - fromFraction(k, cell);
        Vec<float>       best{ 0, 0, 0 };
        float            min = dot(here, here);
        for (int n = 0; n < 27; ++n)
        {
            const Vec<float> m{ float(n % 3 - 1), float(n / 3 % 3 - 1), float(n / 9 - 1) }, e = here + fromFraction(m, cell);
            const float      l = dot(e, e);
            if (l < min) min = l, best = m;
        }
        k = k - best;
    }
    if (k.x == 0.0f && k.y == 0.0f && k.z == 0.0f) return d; // mostly. FP64 is slow on most cards, and the whole launch waits for it
    return d - fromFraction(convert<double>(k), c);
}
KIRA_HD Vec<double> onAxes(const PullCoordPlan& c, Vec<double> d) { return { c.dim[0] ? d.x : 0.0, c.dim[1] ? d.y : 0.0, c.dim[2] ? d.z : 0.0 }; }
// 0.98^2 times the square of the longest distance that a coordinate may have; negative: no limit
template<class R>
KIRA_HD R pullLimit2(const PullCoordPlan& c, Vec<double> vec, const Cell<R>& cell)
{
    if (c.geometry == int(PullGeometry::DirectionPeriodic)) return R(-1);
    const R      a[3][3] = { { cell.edge.x, 0, 0 }, { cell.xy * cell.edge.x, cell.edge.y, 0 }, { cell.xz * cell.edge.x, cell.yz * cell.edge.y, cell.edge.z } };
    const bool   along   = c.geometry == int(PullGeometry::Direction) || c.geometry == int(PullGeometry::DirectionRelative) || c.geometry == int(PullGeometry::Cylinder);
    R            least   = R(FLT_MAX);
    for (int m = 0; m < 3; ++m)
    {
        R l = times(a[m][m], a[m][m]);
        if (along)
        {
            if ((&vec.x)[m] == 0.0) continue;
            for (int d = m + 1; d < 3; ++d) l = fused(-a[d][m], a[d][m], l);
        }
        else
        {
            if (!c.dim[m]) continue;
            for (int d = 0; d < m; ++d)
                if (c.dim[d]) l = fused(a[m][d], a[m][d], l);
        }
        least = l < least ? l : least;
    }
    return R(0.98 * 0.98 * 0.25) * least;
}
template<bool Tilted = true>
KIRA_HD Vec<double> pullDistance(const PullCoordPlan& c, Vec<double> vec, double reference, const Cell<double>& cell, const Cell<float>& cellF, Vec<double> to, Vec<double> from, float limit2, bool& ok)
{
    const bool periodic = c.geometry == int(PullGeometry::DirectionPeriodic);
    const bool along    = periodic || c.geometry == int(PullGeometry::Direction) || c.geometry == int(PullGeometry::DirectionRelative) || c.geometry == int(PullGeometry::Cylinder);
    if (periodic) from = fused(reference, vec, from);
    const Vec<double> d = onAxes(c, nearestOfCentres<Tilted>(to - from, cell, cellF));
    const Vec<float>  e = convert<float>(d);
    float             l = 0.0f; // the limit is one of the plan's own, a rounding of FP32 more or less doesn't matter
    for (int m = 0; m < 3; ++m)
        if (!(along && (&vec.x)[m] == 0.0)) l = fused((&e.x)[m], (&e.x)[m], l);
    if (limit2 > 0.0f && !(l <= limit2)) ok = false;
    return periodic ? fused(reference, vec, d) : d;
}
KIRA_HD double angleBetween(Vec<double> a, Vec<double> b)
{
    const Vec<double> n = cross(a, b);
    return atan2(sqrt(dot(n, n)), dot(a, b));
}
// centre[n]: of its n-th group (its origin if that is an absolute reference). Cylinder: centre[0] isn't read, `sums` counts. False if stock would stop here.
template<bool Tilted = true, bool Rare = true, bool Cylinder = true>
KIRA_HD bool pullCoordinate(const PullCoordPlan& c, const Cell<double>& cell, const Cell<float>& cellF, double time, const Vec<double> (&centre)[6], const CylinderSums<double>& sums, bool virial, PullResult& r)
{
    bool              ok   = true;
    const Vec<double> none{ 0, 0, 0 };
    const int         geometry = c.geometry;
    const bool        angle = Rare && geometry == int(PullGeometry::Angle), angleAxis = Rare && geometry == int(PullGeometry::AngleAxis), dihedral = Rare && geometry == int(PullGeometry::Dihedral);
    const bool        relative = Rare && geometry == int(PullGeometry::DirectionRelative);
    KIRA_UNROLL
    for (int n = 0; n < 6; ++n) r.f[n] = none;
    KIRA_UNROLL
    for (int n = 0; n < 9; ++n) r.virial[n] = 0.0;
    r.d23 = r.d45 = r.cylinder = none, r.cylinderShift = r.cylinderScale = 0.0;
    r.reference = pullReference<Rare>(c, time, ok);
    Vec<double> vec = c.vec, from = c.absolute ? c.origin : centre[0], radial = none;
    double      vecLength = 0.0;
    if (relative)
    {
        const Vec<double> e = onAxes(c, nearestOfCentres<Tilted>(centre[3] - centre[2], cell, cellF));
        vecLength = sqrt(dot(e, e));
        ok        = ok && vecLength > 0.0;
        vec       = (1.0 / vecLength) * e;
    }
    if (Cylinder && geometry == int(PullGeometry::Cylinder))
    {
        ok                       = ok && sums.mass > 0.0; // stock: the group does not cover the whole area
        const double inverse     = 1.0 / sums.mass;
        r.cylinderScale          = double(float(inverse));
        const double      along  = sums.axial * r.cylinderScale;
        r.cylinder               = fused(along, vec, cylinderPlace(c, r.reference, centre[1]));
        r.cylinderShift          = -along;
        radial                   = inverse * fused(r.cylinderShift, sums.slope, sums.slopeAxial);
        from                     = r.cylinder;
    }
    const float limit2 = pullLimit2(c, vec, cellF);
    r.d01              = pullDistance<Tilted>(c, vec, r.reference, cell, cellF, centre[1], from, limit2, ok);
    if (Rare && c.groups >= 4) r.d23 = pullDistance<Tilted>(c, vec, r.reference, cell, cellF, centre[3], centre[2], limit2, ok);
    if (Rare && c.groups >= 6) r.d45 = pullDistance<Tilted>(c, vec, r.reference, cell, cellF, centre[5], centre[4], limit2, ok);
    Vec<double> m = none, n = none;
    if (geometry == int(PullGeometry::Distance)) r.value = sqrt(dot(r.d01, r.d01));
    else if (angle) r.value = angleBetween(r.d01, r.d23);
    else if (angleAxis) r.value = angleBetween(r.d01, vec);
    else if (dihedral)
    {
        m = cross(r.d01, -r.d23), n = cross(-r.d23, r.d45);
        r.value = (dot(r.d01, n) < 0.0 ? 1.0 : -1.0) * angleBetween(m, n);
    }
    else r.value = dot(vec, r.d01);
    double off = r.value - r.reference;
    if (geometry == int(PullGeometry::Distance) && r.value == 0.0) off = 0.0;
    if (dihedral) off = off >= 0.5 * twoPi<double>() ? off - twoPi<double>() : off < -0.5 * twoPi<double>() ? off + twoPi<double>() : off;
    if (c.type == int(PullType::ConstantForce)) r.force = -c.k, r.energy = c.k * r.value;
    else
    {
        if ((c.type == int(PullType::FlatBottom) && off < 0.0) || (c.type == int(PullType::FlatBottomHigh) && off > 0.0)) off = 0.0;
        r.force = -c.k * off, r.energy = 0.5 * c.k * off * off;
    }
    // forces on groups 1, 3 and 5; 0, 2 and 4 get the opposite
    Vec<double> f01 = none, f23 = none, f45 = none;
    if (geometry == int(PullGeometry::Distance)) f01 = (r.value > 0.0 ? r.force / r.value : 0.0) * r.d01;
    else if (angle || angleAxis)
    {
        const Vec<double> other = angle ? r.d23 : vec;
        const double      l1 = sqrt(dot(r.d01, r.d01)), l2 = sqrt(dot(other, other)), co = cos(r.value);
        if (co * co < 1.0)
        {
            const Vec<double> u1 = (1.0 / l1) * r.d01, u2 = (1.0 / l2) * other;
            const double      a  = -1.0 / sqrt(fused(-co, co, 1.0)), b = a * co;
            f01 = (r.force / l1) * fused(a, u2, -(b * u1));
            if (angle) f23 = (r.force / l2) * fused(a, u1, -(b * u2));
        }
    }
    else if (dihedral)
    {
        const Vec<double> d32 = -r.d23;
        const double      m2 = dot(m, m), n2 = dot(n, n), l2 = dot(d32, d32), limit = l2 * 1.1920929e-07;
        if (m2 > limit && n2 > limit)
        {
            const double l = sqrt(l2);
            f01 = (-r.force * l / m2) * m, f45 = (-r.force * l / n2) * n;
            f23 = fused(dot(r.d01, d32) / l2, f01, (dot(r.d45, d32) / l2) * f45);
        }
    }
    else f01 = r.force * vec;
    if (virial && geometry != int(PullGeometry::DirectionPeriodic))
    {
        const Vec<double> d[3] = { r.d01, r.d23, r.d45 }, f[3] = { f01, f23, f45 };
        KIRA_UNROLL
        for (int q = 0; q < (Rare ? 3 : 1); ++q) // the others have at most two groups
            for (int j = 0; j < 9; ++j) r.virial[j] = fused(-0.5 * (&f[q].x)[j / 3], (&d[q].x)[j % 3], r.virial[j]);
    }
    r.f[0] = -f01, r.f[1] = Cylinder ? fused(r.force, radial, f01) : f01, r.f[2] = -f23, r.f[3] = f23, r.f[4] = -f45, r.f[5] = f45;
    if (relative)
    {
        const Vec<double> across = (r.force / vecLength) * fused(-dot(r.d01, vec), vec, r.d01);
        r.f[2] = r.f[2] - across, r.f[3] = r.f[3] + across;
    }
    return ok;
}
// Force on a bead of the cylinder's group
template<class R>
struct CylinderPush
{
    Vec<R> along;
    R      force, shift;
};
template<class R>
KIRA_HD CylinderPush<R> cylinderPush(const PullResult& r) { return { convert<R>(r.cylinderScale * r.f[0]), R(r.cylinderScale * r.force), R(r.cylinderShift) }; }
template<class R>
KIRA_HD Vec<R> cylinderForce(const CylinderShape<R>& c, Vec<float> dx, float mass, const CylinderPush<R>& push)
{
    R      weight, axial;
    Vec<R> slope;
    if (!inCylinder(c, dx, mass, weight, axial, slope)) return { 0, 0, 0 };
    return fused(weight, push.along, -(((axial + push.shift) * push.force) * slope));
}

// ------------------------------------------------------------------------------- one step on the host, for tests and checks
struct PullStep
{
    std::vector<Vec<double>> force;  // input order
    std::vector<double>      row;
    double                   energy = 0.0, virial[9] = {};
    bool                     ok = true;
    int                      undefined = -1; // the first coordinate that isn't ok
};
// N sums over the beads of a chunk, added in the same order as in a block of the card: thread by thread, then pair by pair in each warp, then the warps. add(n, to): bead n
template<class R, int N, class Add>
inline std::array<double, std::size_t(N)> sumLikeBlock(const PullChunk& part, int threads, Add add)
{
    std::vector<std::array<R, std::size_t(N)>> v(std::size_t(threads), std::array<R, std::size_t(N)>{});
    for (int n = 0; n < part.count; ++n) add(part.first + n, v[std::size_t(n % threads)].data());
    std::array<R, std::size_t(N)>      all{};
    std::array<double, std::size_t(N)> out{};
    for (std::size_t w = 0; w < v.size(); w += 32)
    {
        for (std::size_t o = 16; o > 0; o >>= 1)
            for (std::size_t l = 0; l + o < 32; ++l)
                for (std::size_t k = 0; k < std::size_t(N); ++k) v[w + l][k] = v[w + l][k] + v[w + l + o][k];
        for (std::size_t k = 0; k < std::size_t(N); ++k) all[k] = all[k] + v[w][k];
    }
    for (std::size_t k = 0; k < std::size_t(N); ++k) out[k] = double(all[k]);
    return out;
}
template<class R = double> // of everything that is done for each bead; the card takes FP32
inline PullStep pullOnHost(const PullPlan& p, const std::vector<std::array<float, 3>>& x, const Cell<double>& cell, int64_t step, const std::vector<double>& before)
{
    PullStep    out;
    const int   nc = int(p.coords.size()), ng = int(p.groups.size());
    const Cell<float> cellF{ convert<float>(cell.edge), float(cell.xy), float(cell.xz), float(cell.yz) };
    const auto  at = [&](int place) { const auto& q = x[std::size_t(p.beads[std::size_t(place)])]; return Vec<float>{ q[0], q[1], q[2] }; };
    const double time = p.startTime + double(step) * p.dt;
    out.force.assign(x.size(), { 0, 0, 0 });
    out.row.assign(std::size_t(p.values()), 0.0);
    out.row[pullrow::kStep] = double(step);
    std::vector<Vec<double>> centre(std::size_t(ng), { 0, 0, 0 });
    for (int g = 1; g < ng; ++g)
    {
        const PullGroupPlan& q = p.groups[std::size_t(g)];
        if (!q.centre) continue;
        if (q.count == 1) centre[std::size_t(g)] = convert<double>(at(q.first));
        else
        {
            const double*    old = before.data() + pullrow::centre(nc, g);
            const Vec<float> r   = p.previousCentre ? convert<float>(Vec<double>{ old[0], old[1], old[2] }) : at(q.reference);
            Vec<double>      sum{ 0, 0, 0 };
            for (const PullChunk& part : p.chunks)
            {
                if (part.owner != g) continue;
                const auto some = sumLikeBlock<R, 3>(part, 128, [&](int n, R* to) {
                    const Vec<float> d = p.weights[std::size_t(n)] * nearestOfAll(at(n) - r, cellF);
                    to[0] += R(d.x), to[1] += R(d.y), to[2] += R(d.z);
                });
                sum = sum + Vec<double>{ some[0], some[1], some[2] };
            }
            centre[std::size_t(g)] = q.scale * sum + convert<double>(r);
        }
        for (int d = 0; d < 3; ++d) out.row[std::size_t(pullrow::centre(nc, g) + d)] = (&centre[std::size_t(g)].x)[d];
    }
    std::vector<Vec<double>> force(std::size_t(ng), Vec<double>{ 0, 0, 0 });
    std::vector<PullResult>  results(p.coords.size());
    std::vector<Vec<float>>  places(p.coords.size(), Vec<float>{ 0, 0, 0 });
    for (int k = 0; k < nc; ++k)
    {
        const PullCoordPlan& c = p.coords[std::size_t(k)];
        Vec<double>          of[6];
        for (int n = 0; n < 6; ++n) of[n] = n < c.groups ? centre[std::size_t(c.group[n])] : Vec<double>{ 0, 0, 0 };
        CylinderSums<double> sums;
        if (c.geometry == int(PullGeometry::Cylinder))
        {
            bool ok = true;
            places[std::size_t(k)] = convert<float>(cylinderPlace(c, pullReference(c, time, ok), of[1]));
            for (const PullChunk& part : p.cylinderChunks)
            {
                if (part.owner != k) continue;
                const auto some = sumLikeBlock<R, 8>(part, 256, [&](int n, R* to) {
                    CylinderSums<R> s{ to[0], to[1], { to[2], to[3], to[4] }, { to[5], to[6], to[7] } };
                    addToCylinder(cylinderShape<R>(c, p.cylinderRadius), nearestOfAll(at(n) - places[std::size_t(k)], cellF), p.weights[std::size_t(n)], s);
                    to[0] = s.mass, to[1] = s.axial, to[2] = s.slope.x, to[3] = s.slope.y, to[4] = s.slope.z, to[5] = s.slopeAxial.x, to[6] = s.slopeAxial.y, to[7] = s.slopeAxial.z;
                });
                sums.mass += some[0], sums.axial += some[1];
                sums.slope = sums.slope + Vec<double>{ some[2], some[3], some[4] }, sums.slopeAxial = sums.slopeAxial + Vec<double>{ some[5], some[6], some[7] };
            }
        }
        PullResult& r = results[std::size_t(k)];
        if (!pullCoordinate(c, cell, cellF, time, of, sums, true, r) && out.ok) out.ok = false, out.undefined = k;
        for (int n = c.geometry == int(PullGeometry::Cylinder); n < c.groups; ++n) force[std::size_t(c.group[n])] = force[std::size_t(c.group[n])] + r.f[n];
        out.energy += r.energy;
        for (int n = 0; n < 9; ++n) out.virial[n] += r.virial[n];
        double* row = out.row.data() + pullrow::coord(k);
        row[pullrow::kValue] = r.value, row[pullrow::kReference] = r.reference, row[pullrow::kForce] = r.force;
        for (int d = 0; d < 3; ++d)
            row[pullrow::kD01 + d] = (&r.d01.x)[d], row[pullrow::kD23 + d] = (&r.d23.x)[d], row[pullrow::kD45 + d] = (&r.d45.x)[d], row[pullrow::kCylinder + d] = (&r.cylinder.x)[d];
    }
    for (std::size_t t = 0; t < p.target.size(); ++t)
        for (int n = p.shareStart[t]; n < p.shareStart[t + 1]; ++n)
        {
            const PullShare& a  = p.shares[std::size_t(n)];
            Vec<double>&     to = out.force[std::size_t(p.target[t])];
            if (a.group >= 0) to = to + convert<double>(R(a.weight) * convert<R>(p.groups[std::size_t(a.group)].scale * force[std::size_t(a.group)]));
            else
            {
                const std::size_t k = std::size_t(-1 - a.group);
                const auto&       q = x[std::size_t(p.target[t])];
                to = to + convert<double>(cylinderForce(cylinderShape<R>(p.coords[k], p.cylinderRadius), nearestOfAll(Vec<float>{ q[0], q[1], q[2] } - places[k], cellF), a.weight, cylinderPush<R>(results[k])));
            }
        }
    return out;
}

// Centres of the groups at the start of a new run with pull-pbc-ref-prev-step-com, distances from the reference beads of the .tpr, as stock's initPullComFromPrevStep()
struct FirstPull
{
    PullPlan     plan;
    Cell<double> cell;
    PullStep     step;
};
inline FirstPull firstPull(const System& s, const std::vector<std::array<float, 3>>& x, const Box& box)
{
    System t;
    t.periods = s.periods, t.x = x, t.mass = s.mass;
    auto setup            = std::make_shared<PullSetup>(*s.pull);
    setup->previousCentre = false;
    t.pull                = setup;
    FirstPull out{ pullPlan(t), { { box.edge[0], box.edge[1], box.edge[2] }, double(box.tilt.xy), double(box.tilt.xz), double(box.tilt.yz) }, {} };
    out.step = pullOnHost(out.plan, x, out.cell, s.periods.initStep, {});
    return out;
}
inline PullCentres firstPullCentres(const System& s, const std::vector<std::array<float, 3>>& x, const Box& box)
{
    const FirstPull first = firstPull(s, x, box);
    const PullPlan& p     = first.plan;
    const PullStep& q     = first.step;
    PullCentres     out(p.groups.size());
    for (std::size_t g = 0; g < out.size(); ++g)
        for (std::size_t d = 0; d < 3; ++d) out[g][d] = q.row[std::size_t(pullrow::centre(int(p.coords.size()), int(g))) + d];
    return out;
}
// The start structure has to define every coordinate. Otherwise the run would stop at its first step, without the reason in numbers.
inline void demandDefinedPull(const System& s)
{
    const FirstPull first = firstPull(s, s.x, s.box);
    const int       k     = first.step.undefined;
    if (k < 0) return;
    const PullCoordPlan& c        = first.plan.coords[std::size_t(k)];
    const double*        row      = first.step.row.data() + pullrow::coord(k);
    const auto           distance = [&](int n) { const double* d = row + (n == 0 ? pullrow::kD01 : n == 1 ? pullrow::kD23 : pullrow::kD45); return Vec<double>{ d[0], d[1], d[2] }; };
    const bool           relative = c.geometry == int(PullGeometry::DirectionRelative);
    const bool           along    = relative || c.geometry == int(PullGeometry::Direction) || c.geometry == int(PullGeometry::Cylinder);
    const Vec<double>    vec      = relative ? distance(1) : c.vec;
    const double         limit    = std::sqrt(std::max(0.0, pullLimit2(c, vec, first.cell)));
    std::string          why      = "its reference value is impossible, the groups that give its direction are at the same place, or its cylinder is empty";
    for (int n = c.groups / 2 - 1; n >= 0; --n)
    {
        const Vec<double> d = distance(n);
        double            l = 0.0;
        for (int m = 0; m < 3; ++m)
            if (!(along && (&vec.x)[m] == 0.0)) l += (&d.x)[m] * (&d.x)[m];
        if (limit > 0.0 && std::sqrt(l) > limit)
            why = "groups " + std::to_string(c.group[2 * n]) + " and " + std::to_string(c.group[2 * n + 1]) + " are " + std::to_string(std::sqrt(l)) + " nm apart, but only "
                  + std::to_string(limit) + " nm are allowed (0.49 of the box, as in stock)";
    }
    throw Refusal("pull", "pull coordinate " + std::to_string(k + 1) + " has no defined value in the start structure: " + why);
}

} // namespace kira
} // namespace v79
} // namespace gmx5x

#endif // GMX5X_KIRA_V79_PULL_HPP
