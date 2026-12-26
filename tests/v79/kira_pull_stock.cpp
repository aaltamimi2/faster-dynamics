// Pulling of centres of mass, kira_v79_pull.hpp, against stock's own init_pull(), pull_potential() and pull_apply_forces() (KIRA). No MD: one configuration at a time.
// Random systems of 700 beads in rectangular and tilted boxes, every bead in a periodic image of its own.
// direction-relative: stock adds a force to groups 3 and 4 that it never sets (force23 in calculateVectorForces(), found by LYRA). Zero is right, so for this geometry the forces on
// groups 3 and 4 and the virial aren't compared with stock; the slope of the energy judges the forces. The same for forces of a cylinder along a negative axis (see kira_v79_pull.hpp).
// Nearly straight angles are left out: there the rounding of the positions grows without limit in the value and in the forces, in stock, too.
#include "config.h"

#include "gromacs/domdec/localatomsetmanager.h"
#include "gromacs/mdlib/gmx_omp_nthreads.h"
#include "gromacs/mdtypes/forceoutput.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/md_enums.h"
#include "gromacs/mdtypes/pull_params.h"
#include "gromacs/pbcutil/pbc.h"
#include "gromacs/pulling/pull.h"
#include "gromacs/pulling/pull_internal.h"
#include "gromacs/topology/topology.h"
#include "gromacs/utility/mpicomm.h"
#include "gromacs/utility/vec.h"

#include "kira_v79_pull.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <random>

using namespace gmx5x::v79;
using namespace gmx5x::v79::kira;
using D = Vec<double>;

static int  g_checks = 0, g_bad = 0;
static void below(double value, double limit, const std::string& what)
{
    ++g_checks;
    const bool ok = value <= limit;
    g_bad += !ok;
    std::printf("  %-92s %9.2e (limit %.0e)%s\n", what.c_str(), value, limit, ok ? "" : "  FAIL");
}
static std::mt19937_64 rng(79);
static double          uniform(double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); }
static D               direction()
{
    std::normal_distribution<double> g;
    const D                          v{ g(rng), g(rng), g(rng) };
    return (1.0 / std::sqrt(dot(v, v))) * v;
}
static double norm(D a) { return std::sqrt(dot(a, a)); }
static D      wide(const gmx::DVec& a) { return { a[0], a[1], a[2] }; }
static D      wide(const gmx::RVec& a) { return { a[0], a[1], a[2] }; }

struct Shape
{
    PullGeometry      mine;
    PullGroupGeometry stock;
    const char*       name;
    int               groups;
};
static const Shape kShapes[] = { { PullGeometry::Distance, PullGroupGeometry::Distance, "distance", 2 },
                                 { PullGeometry::Direction, PullGroupGeometry::Direction, "direction", 2 },
                                 { PullGeometry::DirectionPeriodic, PullGroupGeometry::DirectionPBC, "direction-periodic", 2 },
                                 { PullGeometry::DirectionRelative, PullGroupGeometry::DirectionRelative, "direction-relative", 4 },
                                 { PullGeometry::Cylinder, PullGroupGeometry::Cylinder, "cylinder", 2 },
                                 { PullGeometry::Angle, PullGroupGeometry::Angle, "angle", 4 },
                                 { PullGeometry::AngleAxis, PullGroupGeometry::AngleAxis, "angle-axis", 2 },
                                 { PullGeometry::Dihedral, PullGroupGeometry::Dihedral, "dihedral", 6 } };
static const std::pair<PullType, PullingAlgorithm> kTypes[] = { { PullType::Umbrella, PullingAlgorithm::Umbrella },
                                                                { PullType::ConstantForce, PullingAlgorithm::ConstantForce },
                                                                { PullType::FlatBottom, PullingAlgorithm::FlatBottom },
                                                                { PullType::FlatBottomHigh, PullingAlgorithm::FlatBottomHigh } };

struct Worst
{
    double centre = 0, value = 0, energy = 0, force = 0, virial = 0, row = 0, sum = 0, slope = 0;
    int    pushed = 0, cases = 0;
};

// One random system with one or more coordinates of a geometry, stock and mine
static void compare(const Shape& shape, bool tilted, bool previous, int coords, Worst (&worst)[2]) // of the formulas in FP64, of what the card does in FP32
{
    matrix box = {};
    box[0][0] = float(uniform(11, 14)), box[1][1] = float(uniform(11, 14)), box[2][2] = float(uniform(11, 14));
    if (tilted) // the usual shapes and a little skewed ones; stock gives up on part of the images if a box is skewed in all directions at once
    {
        const double ratio[4][3] = { { 0, 0.5, 0.5 }, { 1.0 / 3, -1.0 / 3, 0.5 }, { 0.5, 0, 0 }, { uniform(0.3, 0.33), uniform(-0.39, -0.36), uniform(0.23, 0.27) } };
        const auto&  t = ratio[rng() % 4];
        box[1][0] = float(t[0]) * box[0][0], box[2][0] = float(t[1]) * box[0][0], box[2][1] = float(t[2]) * box[1][1];
    }
    const Cell<double> cell{ { box[0][0], box[1][1], box[2][2] }, double(box[1][0]) / box[0][0], double(box[2][0]) / box[0][0], double(box[2][1]) / box[1][1] };
    System     s;
    const int  n = 700, sheet = 400, perGroup = 40; // beads 0 to 399: a layer for cylinders, then small groups of 40
    const auto image = [&]() { return fromFraction(D{ double(int(rng() % 3) - 1), double(int(rng() % 3) - 1), double(int(rng() % 3) - 1) }, cell); };
    std::vector<gmx::RVec> stockX; // for stock, which takes one box vector from a distance at most when it looks for beads of a cylinder. Mine get any image of them
    std::vector<D> centre;
    const D        o{ uniform(0, 11), uniform(0, 11), uniform(0, 11) };
    centre.push_back(o);
    for (int g = 1; g < 7; ++g) centre.push_back(o + uniform(0.6, 2.2) * direction()); // stock wants all of them within 0.49 of the box
    for (int i = 0; i < n; ++i)
    {
        D place;
        if (i < sheet) place = o + D{ uniform(-5, 5), uniform(-5, 5), uniform(-0.4, 0.4) };
        else place = centre[size_t((i - sheet) / perGroup)] + uniform(0, 0.8) * direction();
        stockX.emplace_back(float(place.x), float(place.y), float(place.z));
        const D x = place + image();
        s.x.push_back({ float(x.x), float(x.y), float(x.z) });
        const float m[4] = { 72.0F, 54.0F, 36.0F, 45.0F };
        s.mass.push_back(m[rng() % 4]);
    }
    s.periods.dt = 0.02, s.periods.initStep = 1000;
    const int64_t step = 1000;

    // groups: 0 absolute, 1 the layer, 2 to 7 the small ones; 3 has weights, 5 is a single bead
    pull_params_t in;
    auto          setup = std::make_shared<PullSetup>();
    in.ngroup = 8, setup->groups.resize(8), in.group.resize(8);
    PullCentres before(8);
    in.group[0].pbcatom = in.group[0].pbcatom_input = -1;
    for (int g = 1; g < 8; ++g)
    {
        const int first = g == 1 ? 0 : sheet + (g - 2) * perGroup, count = g == 1 ? sheet : g == 5 ? 1 : perGroup;
        PullGroup& to = setup->groups[size_t(g)];
        for (int i = 0; i < count; ++i) to.beads.push_back(first + i);
        if (g == 3) for (int i = 0; i < count; ++i) to.weights.push_back(float(uniform(0.1, 2.0)));
        to.reference = first + count / 2;
        in.group[size_t(g)].ind = to.beads, in.group[size_t(g)].weight.assign(to.weights.begin(), to.weights.end());
        in.group[size_t(g)].pbcatom = in.group[size_t(g)].pbcatom_input = count == 1 ? -1 : to.reference;
        const D old = (g == 1 ? o : centre[size_t(g - 2)]) + 0.02 * direction() + image();
        before[size_t(g)] = { old.x, old.y, old.z };
    }
    in.cylinder_r = 1.5F, setup->cylinderRadius = in.cylinder_r;
    in.bSetPbcRefToPrevStepCOM = previous, setup->previousCentre = previous;
    setup->startTime = 5.0;
    const double time = setup->startTime + double(step) * s.periods.dt;
    const bool   degrees = shape.mine == PullGeometry::Angle || shape.mine == PullGeometry::AngleAxis || shape.mine == PullGeometry::Dihedral;
    in.ncoord = coords;
    for (int c = 0; c < coords; ++c)
    {
        const auto&    type = kTypes[rng() % 4];
        PullCoordinate to;
        t_pull_coord   from;
        to.type = type.first, from.eType = type.second, to.geometry = shape.mine, from.eGeom = shape.stock, to.groups = from.ngroup = shape.groups, from.coordIndex = c;
        std::vector<int> pick{ 2, 3, 4, 5, 6, 7 };
        const auto       fine = [&]() { // far from the places where an angle isn't defined, and from the jump of the energy of a constant force at 180 degrees
            const auto at = [&](int g) { return centre[size_t(pick[size_t(g)] - 2)]; };
            const D    a = at(1) - at(0), b = at(3) - at(2), e = at(5) - at(4), m = cross(a, b), k = cross(b, e);
            if (shape.groups >= 4 && (norm(b) < 0.4 || norm(a) < 0.4 || norm(m) < 0.4 * norm(a) * norm(b))) return false;
            return shape.groups < 6 || (norm(e) > 0.4 && norm(k) > 0.4 * norm(e) * norm(b) && dot(m, k) > -0.9 * norm(m) * norm(k));
        };
        do std::shuffle(pick.begin(), pick.end(), rng);
        while (!fine());
        for (int g = 0; g < 6; ++g) to.group[size_t(g)] = from.group[size_t(g)] = g < shape.groups ? pick[size_t(g)] : 0;
        const bool cylinder = shape.mine == PullGeometry::Cylinder, absolute = shape.groups == 2 && !cylinder && rng() % 4 == 0; // stock takes the origin for groups 3 and 5, too (pull.cpp:477)
        if (cylinder) to.group[0] = from.group[0] = 1;
        if (absolute) to.group[0] = from.group[0] = 0;
        for (int d = 0; d < 3; ++d) from.dim[d] = (c % 3 == 0 || shape.mine != PullGeometry::Distance) ? 1 : int(d == 2 || rng() % 2), to.dim[size_t(d)] = from.dim[d];
        const D near = centre[size_t(to.group[1] - 2)] + 1.5 * direction();
        if (absolute) from.origin = gmx::RVec(float(near.x), float(near.y), float(near.z));
        D v = direction();
        if (shape.mine == PullGeometry::AngleAxis)
            for (D d{ 0, 0, 0 };;)
            {
                d = centre[size_t(pick[1] - 2)] - (absolute ? near : centre[size_t(pick[0] - 2)]);
                if (norm(cross(d, v)) > 0.4 * norm(d)) break;
                v = direction();
            }
        if (cylinder) v = { 0, 0, rng() % 2 ? 1.0 : -1.0 };
        if (shape.mine != PullGeometry::Distance && shape.mine != PullGeometry::DirectionRelative && shape.mine != PullGeometry::Angle && shape.mine != PullGeometry::Dihedral)
            from.vec = gmx::RVec(float(v.x), float(v.y), float(v.z));
        for (int d = 0; d < 3; ++d) to.origin[size_t(d)] = from.origin[d], to.vec[size_t(d)] = from.vec[d];
        from.init = float(degrees ? uniform(10, 150) : uniform(0.2, 2.5)), from.rate = float(rng() % 2 ? uniform(-0.002, 0.01) : 0.0), from.k = from.kB = float(uniform(50, 3000));
        to.init = from.init, to.rate = from.rate, to.k = from.k;
        in.coord.push_back(from), setup->coords.push_back(to);
    }
    s.pull = setup;

    gmx_mtop_t    mtop;
    gmx_moltype_t type;
    type.atoms.nr = n;
    std::vector<t_atom> atoms(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) atoms[size_t(i)].m = atoms[size_t(i)].mB = s.mass[size_t(i)];
    type.atoms.atom = atoms.data();
    mtop.moltype.push_back(type), mtop.molblock.push_back({ 0, 1, {}, {} });
    type.atoms.atom = nullptr, type.atoms.nr = 0; // the vector above owns the array, stock would free it
    mtop.natoms = n, mtop.finalize();
    t_inputrec ir;
    ir.pbcType = PbcType::Xyz, ir.eI = IntegrationAlgorithm::MD, ir.delta_t = s.periods.dt, ir.bDoAwh = false;
    const gmx::MpiComm       comm(gmx::MpiComm::SingleRank{});
    gmx::LocalAtomSetManager sets;
    pull_t*                  pull = init_pull(nullptr, &in, &ir, mtop, comm, nullptr, &sets, 0.0F);
    pull->group[0].x_prev_step = { 0, 0, 0 };
    for (int g = 1; g < 8; ++g) pull->group[size_t(g)].x_prev_step = { before[size_t(g)][0], before[size_t(g)][1], before[size_t(g)][2] };
    for (auto& c : pull->coord)
        if (c.dynamicGroup0) c.dynamicGroup0->x_prev_step = pull->group[size_t(c.params_.group[0])].x_prev_step;
    std::vector<gmx::RVec> f(size_t(n), gmx::RVec(0, 0, 0));
    t_pbc pbc;
    set_pbc(&pbc, PbcType::Xyz, box);
    real                  dvdl   = 0;
    const double          energy = pull_potential(pull, s.mass, pbc, comm, time, 0.0F, stockX, &dvdl);
    gmx::ForceWithVirial  out(f, true);
    pull_apply_forces(pull, s.mass, comm, &out);

    const PullPlan plan = pullPlan(s);
    const auto     row0 = pullRowOf(plan, step - 1, before);
    const PullStep both[2] = { pullOnHost<double>(plan, s.x, cell, step, row0), pullOnHost<float>(plan, s.x, cell, step, row0) }; // formulas; what the card does
    for (const PullStep& mine : both)
    {
    Worst& w       = worst[&mine - both];
    double         biggest = 1.0, total = 0.0;
    for (const D& a : mine.force) biggest = std::max(biggest, norm(a));
    double stiff = 1.0; // the force of 1 nm or 1 rad. Places are floats, 1e-6 nm from 16 nm on: forces are wrong by that times the force constant, however small they are
    for (const auto& c : setup->coords) stiff = std::max(stiff, c.k);
    const double scale = std::max(biggest, 0.1 * stiff);
    ++w.cases, w.pushed += biggest > 1.0;
    if (!mine.ok) w.value = 1e9;
    const auto worse = [](double& a, double b) { a = std::isfinite(b) ? std::max(a, b) : 1e9; };
    const auto apart = [&](D a, const gmx::DVec& b) { return norm(nearestOfAll(a - wide(b), cell)); }; // two places, any image
    for (int g = 1; g < 8; ++g)
        if (plan.groups[size_t(g)].centre)
        {
            const double* q = mine.row.data() + pullrow::centre(coords, g);
            worse(w.centre, apart({ q[0], q[1], q[2] }, pull->group[size_t(g)].x));
        }
    for (int c = 0; c < coords; ++c)
    {
        const auto&   q   = pull->coord[size_t(c)];
        const double* row = mine.row.data() + pullrow::coord(c);
        worse(w.value, std::abs(row[pullrow::kValue] - q.spatialData.value)), worse(w.row, std::abs(row[pullrow::kReference] - q.value_ref));
        worse(w.row, std::abs(row[pullrow::kForce] - q.scalarForce) / (setup->coords[size_t(c)].k + std::abs(q.scalarForce)));
        worse(w.row, norm(D{ row[pullrow::kD01], row[pullrow::kD01 + 1], row[pullrow::kD01 + 2] } - wide(q.spatialData.dr01)));
        if (shape.groups >= 4) worse(w.row, norm(D{ row[pullrow::kD23], row[pullrow::kD23 + 1], row[pullrow::kD23 + 2] } - wide(q.spatialData.dr23)));
        if (shape.groups >= 6) worse(w.row, norm(D{ row[pullrow::kD45], row[pullrow::kD45 + 1], row[pullrow::kD45 + 2] } - wide(q.spatialData.dr45)));
        if (q.dynamicGroup0) worse(w.row, apart({ row[pullrow::kCylinder], row[pullrow::kCylinder + 1], row[pullrow::kCylinder + 2] }, q.dynamicGroup0->x));
    }
    worse(w.energy, std::abs(energy - mine.energy) / (stiff + std::abs(mine.energy)));
    D sum{ 0, 0, 0 };
    const bool        undefined = shape.mine == PullGeometry::DirectionRelative;
    std::vector<char> skip(size_t(n), 0);
    for (const auto& c : setup->coords)
        if (shape.mine == PullGeometry::Cylinder && c.vec[2] < 0)
            for (int i = 0; i < n; ++i) skip[size_t(i)] = 1;
    if (undefined)
        for (int g = 2; g < 4; ++g)
            for (int b : setup->groups[size_t(setup->coords[0].group[size_t(g)])].beads) skip[size_t(b)] = 1;
    for (int i = 0; i < n; ++i)
    {
        if (!skip[size_t(i)]) worse(w.force, norm(mine.force[size_t(i)] - wide(f[size_t(i)])) / scale);
        sum = sum + mine.force[size_t(i)], total += norm(mine.force[size_t(i)]);
    }
    if (std::all_of(setup->coords.begin(), setup->coords.end(), [](const PullCoordinate& c) { return c.group[0] > 0; })) worse(w.sum, norm(sum) / (1.0 + total));
    double size = stiff;
    for (double v : mine.virial) size = std::max(size, std::abs(v));
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3 && !undefined; ++b) worse(w.virial, std::abs(mine.virial[3 * a + b] - out.getVirial()[a][b]) / size);

    // dV/dx of a few beads, by central differences: the centres take FP32 distances, so the step has to be large. The energy is smooth except at the edge of a flat bottom.
    if (!previous)
        for (int m = 0; m < 3; ++m)
        {
            const int i = plan.target[rng() % plan.target.size()], axis = int(rng() % 3);
            const float h = 0.0078125F;
            auto        up = s.x, down = s.x;
            up[size_t(i)][size_t(axis)] += h, down[size_t(i)][size_t(axis)] -= h;
            const double g = -(pullOnHost(plan, up, cell, step, row0).energy - pullOnHost(plan, down, cell, step, row0).energy) / double(up[size_t(i)][size_t(axis)] - down[size_t(i)][size_t(axis)]);
            worse(w.slope, std::abs(g - (&mine.force[size_t(i)].x)[axis]) / biggest);
        }
    }
    finish_pull(pull);
    mtop.moltype[0].atoms.atom = nullptr, mtop.moltype[0].atoms.nr = 0;
}

int main()
{
    gmx_omp_nthreads_set(ModuleMultiThread::Default, 1); // mdrun does this, without it they are 0
    for (const Shape& shape : kShapes)
        for (int tilted = 0; tilted < 2; ++tilted)
            for (int previous = 0; previous < 2; ++previous)
            {
                Worst both[2];
                for (int n = 0; n < 120; ++n) compare(shape, tilted, previous, shape.mine == PullGeometry::DirectionRelative ? 1 : 1 + n % 4, both);
                for (const Worst& w : both)
                {
                    const bool        card = &w == both + 1;
                    const std::string s    = std::string(shape.name) + (tilted ? ", tilted" : "") + (previous ? ", centre of the step before" : "") + (card ? ", FP32: " : ": ");
                    std::printf("%s%d systems, %d with forces\n", s.c_str(), w.cases, w.pushed);
                    below(w.centre, 4e-6, s + "centres, nm");
                    // direction-relative: an error of the direction, at least 0.4 nm long, counts as often as it fits into the distance, up to 4 nm.
                    // the others: places are floats for stock and for mine, 2e-6 nm apart from 16 nm on, and mine are other images
                    below(w.value, shape.mine == PullGeometry::DirectionRelative ? 2e-5 : 1e-5, s + "value of the coordinate, nm or rad");
                    below(w.row, 1e-5, s + "reference, force and distances of the row"), below(w.energy, 1e-5, s + "energy");
                    below(w.force, 4e-5, s + "forces on the beads, of the largest"), below(w.virial, 1e-5, s + "virial, of its largest element");
                    below(w.sum, 1e-6, s + "sum of all forces");
                    if (!previous) below(w.slope, 2e-2, s + "forces against -dV/dx, of the largest");
                }
            }
    // A dihedral reference that has moved by whole turns is the same reference. Stock takes back one of them only
    const double turn = 2.0 * M_PI;
    double       fixed = 0.0, moving = 0.0, one = 0.0;
    for (int n = 0; n < 20000; ++n)
    {
        const double  at = uniform(-3.1, 3.1), time = uniform(1.0, 5000.0);
        const int     turns = int(rng() % 41) - 20;
        bool          ok = true;
        PullCoordPlan c{};
        c.geometry = int(PullGeometry::Dihedral), c.init = at + turns * turn, c.rate = 0.0;
        const double a = pullReference(c, time, ok);
        fixed = std::max(fixed, std::abs(a - at));
        if (std::abs(turns) == 1) one = std::max(one, std::abs(a - (turns > 0 ? c.init - turn : c.init + turn)));
        c.init = at, c.rate = turns * turn / time;
        moving = std::max(moving, std::abs(pullReference(c, time, ok) - at));
    }
    std::printf("dihedral, up to 20 turns\n");
    below(fixed, 1e-13, "reference far from zero, rad"), below(moving, 1e-13, "moving reference, rad"), below(one, 1e-300, "one turn: difference to stock, rad");
    std::printf("%d checks, %d failed\n%s\n", g_checks, g_bad, g_bad ? "FAIL" : "PASS");
    return g_bad != 0;
}
