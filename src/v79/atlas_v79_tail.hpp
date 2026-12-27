// CG-V79 (ATLAS): what the importer and the planner of the mesh ask me for. Plain C++17 without CUDA.
//   sortTypes(system)        numbers the Lennard-Jones types by the number of their beads: table, words and stockType follow
//   tailCorrection(system)   DispCorr = Ener, EnerPres
//   chargesFit(system, frame, rc)   whether the lists of the charges can have this cutoff, with the same answer for every card
#ifndef GMX5X_ATLAS_V79_TAIL_HPP
#define GMX5X_ATLAS_V79_TAIL_HPP

#include "orion_v79_system.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace gmx5x
{
namespace v79
{

// For tests, to run the rare ways in small systems: GMX5X_PAIRS=bricks|all and GMX5X_CHARGES=bricks|all (bricks, or every point with every other one; otherwise the
// planner decides), GMX5X_TABLE=wide (all types but the most frequent one are treated like those behind the first 32), GMX5X_DIVIDE=most (bricks of the charges have as
// many blocks of the force kernel as they can, even if that saves nothing). To compare with V79.1: GMX5X_DIVIDE=no (one block for every brick), GMX5X_HALO=long (room for
// three turns in every halo list).
struct Ways
{
    int  pairs = 0, charges = 0; // 1: bricks, 2: all
    bool wide = false, undivided = false, divideMost = false, longHalo = false;
    static Ways fromEnvironment()
    {
        const auto choice = [](const char* name, std::initializer_list<const char*> known) {
            const char* v = std::getenv(name);
            if (!v || !*v) return 0;
            int         k = 0;
            std::string words;
            for (const char* w : known)
            {
                if (++k; !std::strcmp(v, w)) return k;
                words += (words.empty() ? "" : " or ") + std::string(w);
            }
            throw Refusal("pairs", std::string(name) + " must be " + words + ", not " + v);
        };
        Ways w;
        w.pairs = choice("GMX5X_PAIRS", { "bricks", "all" }), w.charges = choice("GMX5X_CHARGES", { "bricks", "all" }), w.wide = choice("GMX5X_TABLE", { "wide" }) != 0;
        const int divide = choice("GMX5X_DIVIDE", { "no", "most" });
        w.undivided = divide == 1, w.divideMost = divide == 2, w.longHalo = choice("GMX5X_HALO", { "long" }) != 0;
        return w;
    }
};

// Most frequent type first; equal numbers keep their order. The force kernel has the first 32 types in fast memory. Types without a bead come last.
inline void sortTypes(System& s)
{
    const std::size_t n = static_cast<std::size_t>(s.lj.nTypes);
    demand(s.lj.nTypes > 0 && s.lj.nTypes <= kMaxTypes && s.lj.table.size() == n * n, "lj_types", "the table of the Lennard-Jones types has an impossible size");
    std::vector<int64_t> beads(n, 0);
    for (const uint32_t w : s.word)
    {
        demand(static_cast<std::size_t>(w & bead::kTypeMask) < n, "lj_types", "a bead has a type that is not in the table");
        ++beads[w & bead::kTypeMask];
    }
    std::vector<int> old(n), now(n);
    std::iota(old.begin(), old.end(), 0);
    std::stable_sort(old.begin(), old.end(), [&beads](int a, int b) { return beads[static_cast<std::size_t>(a)] > beads[static_cast<std::size_t>(b)]; });
    for (std::size_t k = 0; k < n; ++k) now[static_cast<std::size_t>(old[k])] = static_cast<int>(k);
    auto table = s.lj.table;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
        {
            table[i * n + j] = s.lj.table[static_cast<std::size_t>(old[i]) * n + static_cast<std::size_t>(old[j])];
            demand(s.lj.table[i * n + j] == s.lj.table[j * n + i], "lj_types", "the table of the Lennard-Jones types isn't symmetric");
        }
    s.lj.table = std::move(table);
    if (s.stockType.size() == n)
    {
        std::vector<int> stock(n);
        for (std::size_t k = 0; k < n; ++k) stock[k] = s.stockType[static_cast<std::size_t>(old[k])];
        s.stockType = std::move(stock);
    }
    if (Ways::fromEnvironment().wide) // for tests: 31 types without beads behind the first one
    {
        constexpr std::size_t gap = 31;
        const std::size_t     m = n + gap;
        const auto            to = [](std::size_t k) { return k ? k + gap : k; };
        demand(m <= static_cast<std::size_t>(kMaxTypes), "pairs", "too many types for GMX5X_TABLE=wide");
        std::vector<std::array<float, 2>> spread(m * m, std::array<float, 2>{ 0.0f, 0.0f });
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) spread[to(i) * m + to(j)] = s.lj.table[i * n + j];
        s.lj.table = std::move(spread), s.lj.nTypes = static_cast<int>(m);
        if (s.stockType.size() == n && n > 0) s.stockType.insert(s.stockType.begin() + 1, gap, -1);
        for (int& k : now) k = static_cast<int>(to(static_cast<std::size_t>(k)));
    }
    for (uint32_t& w : s.word) w = (w & ~bead::kTypeMask) | static_cast<uint32_t>(now[w & bead::kTypeMask]);
}

// Average C6 of all pairs that aren't excluded, and with it E = tailE + tailEperV / V, p = tailPressure / V^2: dispersioncorrection.cpp of stock. With potential
// shift or force switch stock takes the cutoffs from a table with 500 points per nm and rounds them to it, the outer one up; so do I. Where stock integrates its
// table, the integrals here are exact, which makes a difference of less than 1e-7.
inline void tailCorrection(System& s)
{
    LennardJones& lj = s.lj;
    lj.tailE = lj.tailEperV = s.coupling.tailPressure = 0.0;
    if (!lj.tail) return;
    const std::size_t    n = static_cast<std::size_t>(lj.nTypes);
    std::vector<int64_t> beads(n, 0);
    const auto           type = [&s](std::size_t i) { return static_cast<std::size_t>(s.word[i] & bead::kTypeMask); };
    for (std::size_t i = 0; i < s.word.size(); ++i) ++beads[type(i)];
    double  c6    = 0.0;
    int64_t pairs = 0;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = i; j < n; ++j)
        {
            const int64_t many = i == j ? beads[i] * (beads[i] - 1) / 2 : beads[i] * beads[j];
            c6 += static_cast<double>(many) * static_cast<double>(lj.table[i * n + j][0]) / 6.0, pairs += many;
        }
    for (std::size_t i = 0; i + 1 < s.exclStart.size(); ++i)
        for (int e = s.exclStart[i]; e < s.exclStart[i + 1]; ++e)
            if (const std::size_t j = static_cast<std::size_t>(s.exclBead[static_cast<std::size_t>(e)]); j > i)
                c6 -= static_cast<double>(lj.table[type(i) * n + type(j)][0]) / 6.0, --pairs;
    c6 = pairs > 0 ? c6 / static_cast<double>(pairs) : 0.0;

    // Per pair of unit C6 and unit density: energy and twice the virial that the cutoff has taken away, and the shift of the potential at short distances.
    constexpr double pi = 3.14159265358979323846, points = 500.0;
    double           shift = 0.0, energy = 0.0, virial = 0.0, from = static_cast<double>(lj.rc);
    if (lj.form == Vdw::PotentialShift)
    {
        from  = static_cast<double>(std::ceil(lj.rc * static_cast<float>(points)) / static_cast<float>(points));
        shift = -std::pow(from, -6);
    }
    if (lj.form == Vdw::ForceSwitch)
    {
        demand(lj.rSwitch > 0.0f, "dispcorr", "a dispersion correction with force-switch needs rvdw-switch > 0");
        from               = static_cast<double>(std::floor(lj.rSwitch * static_cast<float>(points)) / static_cast<float>(points));
        const double r1    = static_cast<double>(lj.rSwitch), rc = static_cast<double>(lj.rc), d = rc - r1;
        const double a     = -(10.0 * rc - 7.0 * r1) / (std::pow(rc, 8) * d * d), b = (9.0 * rc - 7.0 * r1) / (std::pow(rc, 8) * d * d * d); // -d/dr(r^-6) / 6 gets a s^2 + b s^3
        const double constant = -std::pow(rc, -6) + 6.0 * (a / 3.0 * d * d * d + b / 4.0 * d * d * d * d);
        shift              = constant;
        // -(r^-6 + constant) up to rSwitch, from there on with 6 (a/3 s^3 + b/4 s^4). Both integrals are those of polynomials and powers of r; a Gauss rule of order 20
        // on short pieces gives them to the last digit.
        static constexpr double node[5]   = { 0.1488743389816312, 0.4333953941292472, 0.6794095682990244, 0.8650633666889845, 0.9739065285171717 };
        static constexpr double weight[5] = { 0.2955242247147529, 0.2692667193099963, 0.2190863625159820, 0.1494513491505806, 0.0666713443086881 };
        const auto integrate = [&](double lo, double hi) {
            constexpr int pieces = 8;
            for (int k = 0; k < pieces; ++k)
            {
                const double h = 0.5 * (hi - lo) / pieces, mid = lo + (2 * k + 1) * h;
                for (int q = 0; q < 5; ++q)
                    for (const double r : { mid - h * node[q], mid + h * node[q] })
                    {
                        const double x = std::max(0.0, r - r1), v = -(std::pow(r, -6) + constant - 6.0 * (a / 3.0 * x * x * x + b / 4.0 * x * x * x * x));
                        const double slope = 6.0 * (std::pow(r, -7) + a * x * x + b * x * x * x);
                        energy -= 4.0 * pi * h * weight[q] * r * r * v, virial -= 4.0 * pi * h * weight[q] * r * r * r * slope;
                    }
            }
        };
        if (from < r1) integrate(from, r1);
        integrate(r1, rc);
    }
    energy += 4.0 * pi * shift * from * from * from / 3.0 - 4.0 * pi / (3.0 * from * from * from);
    virial += 8.0 * pi / (from * from * from);

    const double beadsAll = static_cast<double>(s.word.size());
    lj.tailE              = -0.5 * beadsAll * c6 * shift;
    lj.tailEperV          = 0.5 * beadsAll * beadsAll * c6 * energy;
    if (lj.tailPressure) s.coupling.tailPressure = -beadsAll * beadsAll * c6 * 0.5 * virial * 16.6053906660 / 3.0;
}

namespace lists
{
constexpr int kMostZ = 60; // bricks along z

// The frame of a brick has to hold the brick and the inner radius on both sides in less than a box, see brickRowsKernel. In small boxes that decides about the cuts.
// Cuts by the weight of the beads make bricks of equal work, but the widest brick of a list is wider than its share of the box: half its width by kWider on average, and
// in one of e^t lists by t * kFrameSlope more. Both in units of the distance between neighbours, counted in 50,000 lists of a small box, 12 % of its beads solute, and
// in cubes of up to 10 nm cut from it. They grow with the weight w of the solute: first number for w = 16, second one for what w = 37 adds.
// Cuts at equal distances leave only the motion of the beads between two orders, in nm.
struct Spread
{
    double at16, more;
    double operator()(double w) const { return at16 + more * (w - 16) / 21; }
};
constexpr std::array<Spread, 3> kWider{ { { 0.25, 0.08 }, { 0.27, 0.16 }, { 0.34, 0.33 } } }, kFrameSlope{ { { 0.034, 0.004 }, { 0.038, 0.033 }, { 0.067, 0.080 } } };
constexpr double                kWiderEven = 0.11, kFrameSlopeEven = 0.016;
constexpr int                   kFewBeads  = 96; // per brick. With fewer a leaf is one tile, wherever its column is cut; with more columns are cut at every 16th bead,
                                                 // which adds the room of kGrainBeads beads of a column to half the height of a brick
constexpr double                kGrainBeads = 6;
constexpr double                kGoodTail  = 15; // 1 list of e^15 = 3e6 does not fit, one in six runs of 500 ns: then the loop goes back and makes a new plan
struct Shape
{
    int    kx = 0, ky = 0; // strips along x and y
    bool   even  = false;  // cut at equal distances
    double tail  = 0;      // 1 list of e^tail does not fit into the frame
    double beads = 0;      // volume of a brick with its halo, nm^3
};
inline Shape shapeOf(const std::array<double, 3>& L, double rin, double points, int nB, int kx, int ky, bool even)
{
    const int few = nB / kx, many = (nB + kx - 1) / kx; // bricks of a slab
    const auto   wide    = [&](int here) { return static_cast<double>((here + ky - 1) / ky) / here; };
    const double part[3] = { static_cast<double>(many) / nB, std::max(wide(few), wide(many)), 1.0 / (few / ky) }, apart = std::cbrt(L[0] * L[1] * L[2] / std::max(points, 1.0));
    Shape        s{ kx, ky, even, 1.0e9, 1.0 };
    for (std::size_t d = 0; d < 3; ++d)
    {
        constexpr double weight = 28; // which one is known only after the trials
        const double     grain  = d == 2 && points >= kFewBeads * static_cast<double>(nB) ? kGrainBeads * 4 * kx * ky / points * L[2] : 0.0;
        const double     wider  = even ? kWiderEven : kWider[d](weight) * apart + grain, slope = even ? kFrameSlopeEven : kFrameSlope[d](weight) * apart;
        s.tail = std::min(s.tail, (0.5 * L[d] * (1.0 - part[d]) - rin - wider) / slope);
        s.beads *= std::min(L[d], part[d] * L[d] + 2 * rin);
    }
    return s;
}
// Equal distances: the strips with the fewest halo beads that fit well, or else those that fit best.
inline Shape evenStripsFor(const std::array<double, 3>& L, double rin, double points, int nB)
{
    Shape        best;
    const double e = std::cbrt(L[0] * L[1] * L[2] / nB); // never more than three times as many strips as cubes would have: a large box has thousands of bricks
    for (int kx = std::min(nB, static_cast<int>(3 * L[0] / e) + 3); kx > 0; --kx)
        for (int ky = std::min(nB / kx, static_cast<int>(3 * L[1] / e) + 3); ky > 0; --ky)
        {
            if ((nB + kx - 1) / kx > (kMostZ - 1) * ky) continue;
            const Shape s = shapeOf(L, rin, points, nB, kx, ky, true);
            if (best.kx == 0 || (s.tail >= kGoodTail ? best.tail < kGoodTail || s.beads < best.beads : s.tail > best.tail)) best = s;
        }
    return best;
}
// Bricks of equal weight, close to cubes, at least three along z, as thin boxes need, and never more than kMostZ.
inline Shape equalStripsFor(const std::array<double, 3>& L, double rin, double points, int nB)
{
    const double e  = std::cbrt(L[0] * L[1] * L[2] / nB);
    int          kx = std::max(1, static_cast<int>(std::lround(L[0] / e))), ky = std::max(1, static_cast<int>(std::lround(L[1] / e)));
    while (nB / kx < 3 * ky && kx * ky > 1) --(kx > ky ? kx : ky);
    while ((nB + kx - 1) / kx > (kMostZ - 1) * ky) ++(kx <= ky ? kx : ky);
    return shapeOf(L, rin, points, nB, kx, ky, false);
}
// Both, the better one first: equal weight as long as the frame allows it.
inline std::array<Shape, 2> stripsFor(const std::array<double, 3>& L, double rin, double points, int nB)
{
    const Shape a = equalStripsFor(L, rin, points, nB), b = evenStripsFor(L, rin, points, nB);
    if (a.tail >= kGoodTail || a.tail >= b.tail) return { a, b };
    return { b, a };
}
} // namespace lists

// The most partners that a bead has within `radius`, itself not counted, out of at most `samples` beads. `at`: fractions in 0 <= u < 1. Stops at `enough`.
inline int mostPartners(const std::vector<std::array<double, 3>>& at, const Box& box, double radius, std::size_t samples, int enough = 1 << 30)
{
    const std::array<double, 3>   h = box.heights();
    std::array<std::size_t, 3>    k; // cells of at least the radius
    for (std::size_t d = 0; d < 3; ++d) k[d] = static_cast<std::size_t>(std::max(1.0, std::min(64.0, std::floor(h[d] / radius))));
    std::vector<std::vector<int>> cell(k[0] * k[1] * k[2]);
    const auto                    place = [&k](double u, std::size_t d) { return std::min(k[d] - 1, static_cast<std::size_t>(u * static_cast<double>(k[d]))); };
    for (std::size_t i = 0; i < at.size(); ++i) cell[(place(at[i][2], 2) * k[1] + place(at[i][1], 1)) * k[0] + place(at[i][0], 0)].push_back(static_cast<int>(i));
    const double xy = static_cast<double>(box.tilt.xy), xz = static_cast<double>(box.tilt.xz), yz = static_cast<double>(box.tilt.yz);
    int          most = 0;
    for (std::size_t i = 0, step = 1 + at.size() / samples; i < at.size() && most < enough; i += step)
    {
        const auto axis = [&k](std::size_t of, std::size_t d) { // cells next to this one, each once
            std::vector<std::size_t> v{ of };
            if (k[d] > 1) v.push_back((of + 1) % k[d]);
            if (k[d] > 2) v.push_back((of + k[d] - 1) % k[d]);
            return v;
        };
        int many = -1; // it finds itself
        for (const std::size_t cz : axis(place(at[i][2], 2), 2))
            for (const std::size_t cy : axis(place(at[i][1], 1), 1))
                for (const std::size_t cx : axis(place(at[i][0], 0), 0))
                    for (const int j : cell[(cz * k[1] + cy) * k[0] + cx])
                    {
                        std::array<double, 3> d{ at[i][0] - at[static_cast<std::size_t>(j)][0], at[i][1] - at[static_cast<std::size_t>(j)][1], at[i][2] - at[static_cast<std::size_t>(j)][2] };
                        for (double& u : d) u -= std::rint(u);
                        const double dx = (d[0] + xy * d[1] + xz * d[2]) * box.edge[0], dy = (d[1] + yz * d[2]) * box.edge[1], dz = d[2] * box.edge[2];
                        many += dx * dx + dy * dy + dz * dz < radius * radius;
                    }
        most = std::max(most, many);
    }
    return most;
}

// For SOLIS's planner: whether lists of the charges can have the cutoff rc, whatever the card. Two limits:
// - A bead can have about 400 partners in its list; more than 300 within the radius of the list aren't planned.
// - A brick and the radius on both sides of it have to fit into the box.
constexpr double kChargeBuffer       = 0.25; // nm that the lists of the charges reach beyond the cutoff, about
constexpr int    kMostChargePartners = 300;
inline bool chargesFit(const System& s, const Frame& f, double rc)
{
    const std::array<double, 3>        h      = f.box.heights();
    const double                       radius = rc + kChargeBuffer;
    std::vector<std::array<double, 3>> at; // fractions
    const auto&                        x = *f.x;
    for (std::size_t i = 0; i < s.charge.size(); ++i)
        if (s.charge[i] != 0.0f)
        {
            const double w = static_cast<double>(x[i][2]) / f.box.edge[2], v = static_cast<double>(x[i][1]) / f.box.edge[1] - static_cast<double>(f.box.tilt.yz) * w,
                         u = static_cast<double>(x[i][0]) / f.box.edge[0] - static_cast<double>(f.box.tilt.xy) * v - static_cast<double>(f.box.tilt.xz) * w;
            at.push_back({ u - std::floor(u), v - std::floor(v), w - std::floor(w) });
        }
    if (at.empty()) return true;
    // Up to 16,384 charges can do without lists, see planPairs.
    const double points = static_cast<double>(at.size()), least = at.size() > 16384 ? lists::kGoodTail : 1.0;
    bool         room   = false;
    for (int m = std::min<int>(256, static_cast<int>(at.size())); m > 0 && !room; m = m * 3 / 4) room = lists::stripsFor(h, radius, points, m)[0].tail >= least;
    if (!room) return false;
    return mostPartners(at, f.box, radius, 20000, kMostChargePartners + 1) <= kMostChargePartners;
}

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ATLAS_V79_TAIL_HPP
