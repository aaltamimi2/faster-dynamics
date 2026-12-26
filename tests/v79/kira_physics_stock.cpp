// Formulas of kira_v79_physics.hpp against the functions of stock's own library (KIRA). No MD: calculateSimpleBond(), do_pairs(), the two position restraints and the
// virtual site handler are called one by one, on random geometries. Stock computes in FP32, so its rounding sets the limits; the derivative checks in FP64 have limits of their own.
#include "gromacs/listed_forces/bonded.h"
#include "gromacs/listed_forces/pairs.h"
#include "gromacs/listed_forces/position_restraints.h"
#include "gromacs/math/paddedvector.h"
#include "gromacs/gmxlib/nrnb.h"
#include "gromacs/mdlib/gmx_omp_nthreads.h"
#include "gromacs/mdlib/vsite.h"
#include "gromacs/mdtypes/enerdata.h"
#include "gromacs/mdtypes/fcdata.h"
#include "gromacs/mdtypes/forcerec.h"
#include "gromacs/mdtypes/interaction_const.h"
#include "gromacs/mdtypes/simulation_workload.h"
#include "gromacs/pbcutil/ishift.h"
#include "gromacs/pbcutil/pbc.h"
#include "gromacs/topology/idef.h"
#include "gromacs/topology/ifunc.h"
#include "gromacs/topology/mtop_util.h"
#include "gromacs/topology/topology.h"
#include "gromacs/utility/arrayref.h"

#include "kira_v79_physics.hpp"

#include <algorithm>
#include <cstdio>
#include <random>

using namespace gmx5x::v79;
using namespace gmx5x::v79::kira;
using IF = InteractionFunction;
using D  = Vec<double>;
using F  = Vec<float>;

static int  g_checks = 0, g_bad = 0;
static void below(double value, double limit, const std::string& what)
{
    ++g_checks;
    const bool ok = value <= limit;
    g_bad += !ok;
    std::printf("  %-78s %9.2e (limit %.0e)%s\n", what.c_str(), value, limit, ok ? "" : "  FAIL");
}
static std::mt19937_64 rng(20261224);
static double          uniform(double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); }
static D               direction()
{
    std::normal_distribution<double> g;
    D v{ g(rng), g(rng), g(rng) };
    return (1.0 / std::sqrt(dot(v, v))) * v;
}
static double norm(D a) { return std::sqrt(dot(a, a)); }
static void   grow(double& most, double v) { if (!(v <= most)) most = std::isnan(v) ? INFINITY : v; } // std::max(most, v) loses a NaN

// ------------------------------------------------------------------------------------------------------- one term, any precision
template<class R>
static double term(Kind k, const float* p, const Vec<R>* x, Vec<R>* f, bool withVirial = true)
{
    const int n = beadsOf(k);
    for (int i = 0; i < 4; ++i) f[i] = { R(0), R(0), R(0) };
    if (n == 2)
    {
        const Vec<R> d = x[0] - x[1];
        R            v, s;
        bond(k, p, dot(d, d), v, s);
        f[0] = s * d, f[1] = -f[0];
        return v;
    }
    if (n == 3)
    {
        const R v = angle(k, p, x[0] - x[1], x[2] - x[1], f[0], f[2]);
        f[1]      = -(f[0] + f[2]);
        return v;
    }
    Vec<R>  g[4];
    const R v = dihedral(k, p, x[0] - x[1], x[2] - x[1], x[2] - x[3], g, withVirial);
    for (int i = 0; i < 4; ++i) f[i] = g[i];
    return v;
}
struct Case
{
    Kind        kind;
    IF          stock;
    const char* name;
    double      limit; // relative force error against stock (FP32)
};
static t_iparams parameters(Kind k, float (&p)[kMaxParams])
{
    t_iparams t{};
    const auto set = [&](std::initializer_list<double> v) { int n = 0; for (double a : v) p[n++] = float(a); };
    switch (k)
    {
        case Kind::Bond:
        case Kind::HarmonicPotential: set({ uniform(0.2, 0.5), uniform(500, 50000) }); t.harmonic.rA = p[0], t.harmonic.krA = p[1]; break;
        case Kind::G96Bond: set({ uniform(0.04, 0.25), uniform(500, 50000) }); t.harmonic.rA = p[0], t.harmonic.krA = p[1]; break;
        case Kind::FeneBond: set({ uniform(1.0, 1.5), uniform(50, 5000) }); t.fene.bm = p[0], t.fene.kb = p[1]; break;
        case Kind::RestraintPotential:
        {
            const double a = uniform(0.2, 0.4), b = a + uniform(0, 0.1), c = b + uniform(0, 0.1);
            set({ a, b, c, uniform(500, 5000) });
            t.restraint.lowA = p[0], t.restraint.up1A = p[1], t.restraint.up2A = p[2], t.restraint.kA = p[3];
            break;
        }
        case Kind::Angle:
        case Kind::RestrictedAngle: set({ uniform(60, 170), uniform(10, 500) }); t.harmonic.rA = p[0], t.harmonic.krA = p[1]; break;
        case Kind::G96Angle: set({ uniform(-0.99, 0.5), uniform(10, 500) }); t.harmonic.rA = p[0], t.harmonic.krA = p[1]; break;
        case Kind::UreyBradley:
            set({ uniform(60, 170), uniform(10, 500), uniform(0.3, 0.6), uniform(100, 5000) });
            t.u_b.thetaA = p[0], t.u_b.kthetaA = p[1], t.u_b.r13A = p[2], t.u_b.kUBA = p[3];
            break;
        case Kind::ProperDihedral:
        case Kind::PeriodicImproper: set({ uniform(-180, 180), uniform(1, 50), double(1 + rng() % 6) }); t.pdihs.phiA = p[0], t.pdihs.cpA = p[1], t.pdihs.mult = int(p[2]); break;
        case Kind::ImproperDihedral: set({ uniform(-180, 180), uniform(10, 500) }); t.harmonic.rA = p[0], t.harmonic.krA = p[1]; break;
        case Kind::DihedralRestraint: set({ uniform(-180, 180), uniform(0, 60), uniform(10, 500) }); t.dihres.phiA = p[0], t.dihres.dphiA = p[1], t.dihres.kfacA = p[2]; break;
        case Kind::RyckaertBellemans:
        case Kind::FourierDihedral: for (int i = 0; i < 6; ++i) p[i] = float(uniform(-30, 30)), t.rbdihs.rbcA[i] = p[i]; break;
        case Kind::CombinedBendingTorsion: for (int i = 0; i < 6; ++i) p[i] = float(i ? uniform(-30, 30) : uniform(1, 5)), t.cbtdihs.cbtcA[i] = p[i]; break;
        default: break;
    }
    return t;
}

static void terms()
{
    const Case cases[] = {
        { Kind::Bond, IF::Bonds, "bonds 1", 5e-5 },
        { Kind::G96Bond, IF::GROMOS96Bonds, "bonds 2", 5e-5 },
        { Kind::HarmonicPotential, IF::HarmonicPotential, "bonds 6", 5e-5 },
        { Kind::FeneBond, IF::FENEBonds, "bonds 7", 5e-5 },
        { Kind::RestraintPotential, IF::RestraintBonds, "bonds 10", 5e-5 },
        { Kind::Angle, IF::Angles, "angles 1", 2e-4 },
        { Kind::G96Angle, IF::GROMOS96Angles, "angles 2", 2e-4 },
        { Kind::UreyBradley, IF::UreyBradleyPotential, "angles 5", 2e-4 },
        { Kind::RestrictedAngle, IF::RestrictedBendingPotential, "angles 10", 2e-4 },
        { Kind::ProperDihedral, IF::ProperDihedrals, "dihedrals 1 and 9", 2e-4 },
        { Kind::RyckaertBellemans, IF::RyckaertBellemansDihedrals, "dihedrals 3", 2e-4 },
        { Kind::FourierDihedral, IF::FourierDihedrals, "dihedrals 5", 2e-4 },
        { Kind::CombinedBendingTorsion, IF::CombinedBendingTorsionPotential, "dihedrals 11", 2e-4 },
        { Kind::ImproperDihedral, IF::ImproperDihedrals, "dihedrals 2", 2e-4 },
        { Kind::PeriodicImproper, IF::PeriodicImproperDihedrals, "dihedrals 4", 2e-4 },
        { Kind::DihedralRestraint, IF::DihedralRestraints, "dihedral restraints", 2e-4 },
    };
    const matrix box = { { 20, 0, 0 }, { 0, 20, 0 }, { 0, 0, 20 } };
    t_pbc        pbc;
    set_pbc(&pbc, PbcType::Xyz, box);
    for (const Case& c : cases)
    {
        const int           n = beadsOf(c.kind);
        std::vector<double> dv, df, own, floats, slope;
        for (int sample = 0; sample < 4000; ++sample)
        {
            float            p[kMaxParams] = {};
            const t_iparams  t = parameters(c.kind, p);
            std::vector<D>   x{ D{ uniform(1, 3), uniform(1, 3), uniform(1, 3) } };
            while (int(x.size()) < n) x.push_back(x.back() + uniform(0.2, 0.6) * direction());
            bool plane = true; // the direction of the forces is ill-defined for nearly straight angles; FP32 decides there what stock gives
            for (int i = 0; i + 2 < n; ++i)
            {
                const D a = x[size_t(i)] - x[size_t(i + 1)], b = x[size_t(i + 2)] - x[size_t(i + 1)];
                plane     = plane && norm(cross(a, b)) > 0.1 * norm(a) * norm(b);
            }
            if (!plane) { --sample; continue; }
            alignas(32) rvec4   f4[8] = {};
            gmx::PaddedVector<gmx::RVec> xs(8);
            rvec                fshift[gmx::c_numShiftVectors] = {};
            D                   xd[4];
            F                   xf[4];
            for (int i = 0; i < n; ++i)
            {
                xs[size_t(i)] = gmx::RVec{ float(x[size_t(i)].x), float(x[size_t(i)].y), float(x[size_t(i)].z) };
                xf[i] = { xs[size_t(i)][0], xs[size_t(i)][1], xs[size_t(i)][2] }, xd[i] = convert<double>(xf[i]);
            }
            const std::vector<t_iatom> atoms = { 0, 0, 1, 2, 3 };
            std::vector<int>           global = { 0, 1, 2, 3 };
            real                       dvdl   = 0;
            const double v = calculateSimpleBond(c.stock, n + 1, atoms.data(), &t, as_rvec_array(xs.data()), f4, fshift, &pbc, 0.0F, &dvdl, {}, nullptr, nullptr, nullptr, global.data(),
                                                 BondedKernelFlavor::ForcesAndVirialAndEnergy);
            D            fd[4];
            F            ff[4];
            const double w = term(c.kind, p, xd, fd), wf = term(c.kind, p, xf, ff);
            double       most = 1e-3 * std::abs(p[1]), off = 0.0, offFloat = 0.0;
            for (int i = 0; i < n; ++i) most = std::max(most, norm(fd[i]));
            for (int i = 0; i < n; ++i) grow(off, norm(fd[i] - D{ f4[i][0], f4[i][1], f4[i][2] })), grow(offFloat, norm(fd[i] - convert<double>(ff[i])));
            const double size = std::abs(w) + 0.01 * most;
            dv.push_back(std::abs(v - w) / size), df.push_back(off / most), floats.push_back(std::max(offFloat / most, std::abs(wf - w) / size));
            // dV/dx by central differences, FP64
            const int    i = int(rng() % unsigned(n)), axis = int(rng() % 3u);
            const double h = 1e-6;
            D            up[4], down[4], none[4];
            std::copy(xd, xd + 4, up), std::copy(xd, xd + 4, down);
            (&up[i].x)[axis] += h, (&down[i].x)[axis] -= h;
            const double g = -(term(c.kind, p, up, none) - term(c.kind, p, down, none)) / (2.0 * h);
            slope.push_back(std::abs(g - (&fd[i].x)[axis]) / most);
            D sum{ 0, 0, 0 }, torque{ 0, 0, 0 };
            for (int a = 0; a < n; ++a) sum = sum + fd[a], torque = torque + cross(xd[a] - xd[0], fd[a]);
            own.push_back(std::max(norm(sum), norm(torque)) / most);
        }
        const auto top = [](std::vector<double>& v, double part) { std::sort(v.begin(), v.end()); return v[size_t(double(v.size() - 1) * part)]; };
        const std::string s = c.name;
        below(top(dv, 0.99), c.limit, s + ": energy against stock (99 %)"), below(top(df, 0.99), c.limit, s + ": forces against stock (99 %)");
        below(top(slope, 0.99), 3e-6, s + ": forces against -dV/dx, FP64 (99 %)"), below(top(own, 1.0), 1e-9, s + ": sum of forces and torque");
        below(top(floats, 0.99), 1e-4, s + ": FP32 against FP64 (99 %)");
    }
}

// ------------------------------------------------------------------------------------------------- dihedrals over a nearly straight angle
// One or both outer beads sit close to the axis j-k: 0 to 1e-2 nm away from it; stock's two rules differ up to 4.9e-4 nm. The axis is x, y or z and all places are whole multiples of
// 2^-23 nm, so that differences and cross products lose nothing, and stock's kernels can be compared closely. "size" is the largest force that the parameters allow at this place.
static void straight()
{
    const struct { Kind kind; IF stock; const char* name; bool simd; } cases[] = {
        { Kind::ProperDihedral, IF::ProperDihedrals, "dihedrals 1 and 9", true }, { Kind::PeriodicImproper, IF::PeriodicImproperDihedrals, "dihedrals 4", true },
        { Kind::RyckaertBellemans, IF::RyckaertBellemansDihedrals, "dihedrals 3", true }, { Kind::FourierDihedral, IF::FourierDihedrals, "dihedrals 5", true },
        { Kind::ImproperDihedral, IF::ImproperDihedrals, "dihedrals 2", false }, { Kind::DihedralRestraint, IF::DihedralRestraints, "dihedral restraints", false } };
    const matrix box = { { 20, 0, 0 }, { 0, 20, 0 }, { 0, 0, 20 } };
    t_pbc        pbc;
    set_pbc(&pbc, PbcType::Xyz, box);
    const double limit = std::sqrt(2.0 * 1.1920929e-07), cut = std::sqrt(1.1920929e-07); // nm from the axis: of the soft rule and of the hard one
    for (const auto& c : cases)
    {
        double off[2] = {}, highest[2] = {}, floats = 0.0, energy = 0.0, sums = 0.0; // [0] steps with energies and virial, [1] without
        int    inside = 0, between = 0, dead = 0, lost = 0;
        for (int sample = 0; sample < 40000; ++sample)
        {
            float           p[kMaxParams] = {};
            const t_iparams t             = parameters(c.kind, p);
            const auto      whole = [](double v) { return std::rint(v * 0x1p23) * 0x1p-23; };
            const auto      place = [&](double along, double away, int axis) { // from a point of the axis
                const double turn = uniform(-M_PI, M_PI), q[3] = { whole(away * std::cos(turn)), whole(away * std::sin(turn)), std::rint(along * 1024.0) / 1024.0 };
                return D{ q[(3 - axis) % 3], q[(4 - axis) % 3], q[(5 - axis) % 3] };
            };
            const auto   near = [&] { return rng() % 20 ? std::pow(10.0, uniform(-6.5, -2.0)) : 0.0; };
            const auto   far  = [&] { return uniform(0.1, 0.4); };
            const int    axis = int(rng() % 3u), ends = int(rng() % 3u);                     // which ends are close to the axis
            const double length = rng() % 50 ? uniform(0.2, 0.45) : 0.0;                      // sometimes both beads of the axis are at the same place
            const double away[2] = { ends != 1 ? near() : far(), ends != 0 ? near() : far() }; // i, l
            const D      j{ 1.5, 1.5, 1.5 }, k = j + place(length, 0.0, axis);
            const D      x[4] = { j + place(uniform(-0.45, 0.45), away[0], axis), j, k, k + place(uniform(-0.45, 0.45), away[1], axis) };
            gmx::PaddedVector<gmx::RVec> xs(8);
            D                            xd[4];
            F                            xf[4];
            for (int i = 0; i < 4; ++i) xf[i] = convert<float>(x[i]), xd[i] = convert<double>(xf[i]), xs[size_t(i)] = gmx::RVec{ xf[i].x, xf[i].y, xf[i].z };
            const double strength = isPowerSeries(c.kind) ? std::abs(p[1]) + 2 * std::abs(p[2]) + 3 * std::abs(p[3]) + 4 * std::abs(p[4]) + 5 * std::abs(p[5])
                                    : c.kind == Kind::ImproperDihedral ? M_PI * p[1] : c.kind == Kind::DihedralRestraint ? M_PI * p[2] : double(p[1]) * p[2];
            const double len = norm(xd[2] - xd[1]), rho[2] = { len > 0.0 ? norm(cross(xd[0] - xd[1], xd[2] - xd[1])) / len : 0.0, len > 0.0 ? norm(cross(xd[2] - xd[1], xd[2] - xd[3])) / len : 0.0 };
            const auto   pull = [&](double r) { return strength * r / std::max(r * r, limit * limit); };
            const double size = std::max(pull(rho[0]), pull(rho[1])) + 1.0, closest = std::min(rho[0], rho[1]);
            const bool   within = !(len > 0.0) || closest < limit * 1.0001;
            inside += within && len > 0.0, between += closest > cut && closest < limit, dead += !(len > 0.0);
            for (int flavor = 0; flavor < 2; ++flavor)
            {
                const std::vector<t_iatom> atoms = { 0, 0, 1, 2, 3 };
                std::vector<int>           global = { 0, 1, 2, 3 };
                real                       dvdl   = 0;
                alignas(32) rvec4          f4[8] = {};
                rvec                       fshift[gmx::c_numShiftVectors] = {};
                D                          fd[4];
                F                          ff[4];
                const double v = calculateSimpleBond(c.stock, 5, atoms.data(), &t, as_rvec_array(xs.data()), f4, fshift, &pbc, 0.0F, &dvdl, {}, nullptr, nullptr, nullptr, global.data(),
                                                     flavor ? BondedKernelFlavor::ForcesSimdWhenAvailable : BondedKernelFlavor::ForcesAndVirialAndEnergy);
                const double w = term(c.kind, p, xd, fd, flavor == 0);
                term(c.kind, p, xf, ff, flavor == 0);
                double a = 0.0, d = 0.0;
                for (int i = 0; i < 4; ++i) grow(a, norm(fd[i] - D{ f4[i][0], f4[i][1], f4[i][2] })), grow(d, norm(fd[i] - convert<double>(ff[i])));
                // Both beads within 1e-5 nm of the axis and in one plane: the SIMD square root of stock makes a NaN of a number below 1.2e-38. Ours stay finite (FP32 against FP64).
                const bool number = !(flavor == 1 && c.simd) || std::isfinite(double(f4[0][0]) + f4[0][1] + f4[0][2] + f4[3][0] + f4[3][1] + f4[3][2]);
                lost += !number;
                const bool other = kSoftAlways && within && (flavor == 0 || !c.simd); // departs from stock on purpose
                if (number && !other) grow(off[flavor], a / size);
                grow(floats, d / size), grow(sums, norm(fd[0] + fd[1] + fd[2] + fd[3]) / size);
                if (flavor == 0) grow(energy, std::abs(v - w) / (strength + std::abs(w)));
                if (len > 0.0) grow(highest[flavor], norm(fd[0]) * limit / strength), grow(highest[flavor], norm(fd[3]) * limit / strength);
            }
        }
        const std::string s = std::string("nearly straight, ") + c.name;
        below(off[1], 2e-5, s + ": forces, steps without energies and virial, against stock's " + (c.simd ? "SIMD" : "C") + " kernel");
        below(off[0], 2e-5, s + ": forces, steps with them, against stock's C kernel");
        below(floats, 2e-5, s + ": FP32 against FP64"), below(energy, 1e-5, s + ": energy against stock"), below(sums, 1e-12, s + ": sum of forces");
        const double part = isPowerSeries(c.kind) ? 0.3 : 0.9, most[2] = { kSoftAlways ? 1.0 : std::sqrt(2.0), kSoftAlways || c.simd ? 1.0 : std::sqrt(2.0) };
        for (int flavor = 1; flavor >= 0; --flavor)
            below(highest[flavor] > part * most[flavor] ? highest[flavor] : INFINITY, most[flavor] + 1e-6, s + ": largest force of an outer bead, steps " + (flavor ? "without" : "with"));
        below(inside > 5000 && between > 500 && dead > 500 && lost < 20 ? 0.0 : 1.0, 0.5, s + ": " + std::to_string(inside) + " places inside the limit, " + std::to_string(between)
              + " between both, " + std::to_string(dead) + " without an axis, " + std::to_string(lost) + " NaN of stock");
    }
}

// ------------------------------------------------------------------------------------------------------------------- virtual sites
static void sites()
{
    const struct { Kind kind; IF stock; const char* name; } cases[] = {
        { Kind::Site2, IF::VirtualSite2, "site 2" }, { Kind::Site2FD, IF::VirtualSite2FixedDistance, "site 2fd" }, { Kind::Site3, IF::VirtualSite3, "site 3" },
        { Kind::Site3FD, IF::VirtualSite3FixedDistance, "site 3fd" }, { Kind::Site3FAD, IF::VirtualSite3FixedAngleDistance, "site 3fad" },
        { Kind::Site3Out, IF::VirtualSite3Outside, "site 3out" }, { Kind::Site4FDN, IF::VirtualSite4FixedDistanceNormalization, "site 4fdn" } };
    const matrix box = { { 20, 0, 0 }, { 0, 20, 0 }, { 0, 0, 20 } };
    for (const auto& c : cases)
    {
        const int           n = beadsOf(c.kind);
        std::vector<double> place, force, virial, work, speed, floats;
        for (int sample = 0; sample < 2000; ++sample)
        {
            float     p[kMaxParams] = {};
            t_iparams t{};
            p[0] = float(uniform(-0.8, 0.8)), p[1] = float(uniform(-0.8, 0.8)), p[2] = float(uniform(-3, 3));
            if (c.kind == Kind::Site3FD || c.kind == Kind::Site3FAD) p[1] = float(uniform(0.05, 0.4));
            if (c.kind == Kind::Site2FD || c.kind == Kind::Site3FAD) p[0] = float(uniform(-0.4, 0.4));
            if (c.kind == Kind::Site4FDN) p[2] = float(uniform(0.05, 0.4)), p[0] = float(uniform(0.3, 1.5)), p[1] = float(uniform(0.3, 1.5));
            t.vsite.a = p[0], t.vsite.b = p[1], t.vsite.c = p[2];
            std::vector<D> x{ D{ uniform(3, 5), uniform(3, 5), uniform(3, 5) } };
            x.push_back(x[0] + 0.1 * direction());
            while (int(x.size()) < n) x.push_back(x[1] + uniform(0.2, 0.5) * direction());
            std::vector<gmx::RVec> xs, vs, fs;
            for (const D& q : x)
            {
                xs.emplace_back(float(q.x), float(q.y), float(q.z));
                vs.emplace_back(float(uniform(-1, 1)), float(uniform(-1, 1)), float(uniform(-1, 1)));
                fs.emplace_back(0.0F, 0.0F, 0.0F);
            }
            const F force0{ float(uniform(-500, 500)), float(uniform(-500, 500)), float(uniform(-500, 500)) };
            fs[0] = { force0.x, force0.y, force0.z };
            // stock's handler with a topology of one molecule
            gmx_mtop_t    mtop;
            gmx_moltype_t type;
            type.atoms.nr = n;
            std::vector<int> atoms{ 0 };
            for (int i = 0; i < n; ++i) atoms.push_back(i);
            type.ilist[c.stock].iatoms = atoms;
            mtop.moltype.push_back(type), mtop.molblock.push_back({ 0, 1, {}, {} });
            mtop.ffparams.iparams.push_back(t), mtop.ffparams.functype.push_back(c.stock);
            const auto                handler = gmx::makeVirtualSitesHandler(mtop, nullptr, PbcType::Xyz, {});
            std::vector<ParticleType> kinds(size_t(n), ParticleType::Atom);
            kinds[0] = ParticleType::VSite;
            handler->setVirtualSites(type.ilist, n, n, kinds);
            handler->construct(xs, vs, box, gmx::VSiteOperation::PositionsAndVelocities);
            matrix vir = {};
            t_nrnb flops; // stock counts its operations there
            handler->spreadForces(xs, fs, gmx::VirtualSitesHandler::VirialHandling::NonLinear, {}, vir, &flops, box, nullptr);
            // mine
            const auto wide = [](const gmx::RVec& a) { return D{ a[0], a[1], a[2] }; };
            const D    o = wide(xs[1]), a = wide(xs[2]) - o, b = n > 3 ? wide(xs[3]) - o : D{ 0, 0, 0 }, d = n > 4 ? wide(xs[4]) - o : D{ 0, 0, 0 };
            bool       ok = true;
            const D    s = placeSite(c.kind, p, a, b, d, ok);
            const F    sf = placeSite(c.kind, p, convert<float>(a), convert<float>(b), convert<float>(d), ok);
            D          g[4];
            F          gf[4];
            spreadSite(c.kind, p, a, b, d, convert<double>(force0), g), spreadSite(c.kind, p, convert<float>(a), convert<float>(b), convert<float>(d), force0, gf);
            const double big = norm(convert<double>(force0));
            double       most = big;
            for (int i = 0; i < 4; ++i) most = std::max(most, norm(g[i]));
            place.push_back(ok ? norm(o + s - wide(xs[0])) : 1.0);
            double worst = 0.0, single = norm(s - convert<double>(sf)) / 0.3;
            for (int i = 1; i < n; ++i) worst = std::max(worst, norm(g[i - 1] - wide(fs[size_t(i)])) / most), single = std::max(single, norm(g[i - 1] - convert<double>(gf[i - 1])) / most);
            force.push_back(worst), floats.push_back(single);
            const D va = wide(vs[2]) - wide(vs[1]), vb = n > 3 ? wide(vs[3]) - wide(vs[1]) : D{ 0, 0, 0 }, vc = n > 4 ? wide(vs[4]) - wide(vs[1]) : D{ 0, 0, 0 };
            const D v = wide(vs[1]) + siteVelocity(c.kind, p, a, b, d, va, vb, vc);
            speed.push_back(norm(v - wide(vs[0])) / (1.0 + norm(v)));
            // stock's change of the virial: -1/2 (sum over parents of x f - x F)
            const D rel[4] = { D{ 0, 0, 0 }, a, b, d };
            double  mine[3][3] = {}, off = 0.0;
            for (int i = 0; i < 4; ++i)
                for (int r = 0; r < 3; ++r)
                    for (int q = 0; q < 3; ++q) mine[r][q] -= 0.5 * (&rel[i].x)[r] * (&g[i].x)[q];
            const D whole = convert<double>(force0);
            for (int r = 0; r < 3; ++r)
                for (int q = 0; q < 3; ++q) mine[r][q] += 0.5 * (&s.x)[r] * (&whole.x)[q];
            if (isNonlinear(c.kind))
                for (int r = 0; r < 3; ++r)
                    for (int q = 0; q < 3; ++q) off = std::max(off, std::abs(mine[r][q] - vir[r][q]) / (most * 0.3));
            else
                for (int r = 0; r < 3; ++r)
                    for (int q = 0; q < 3; ++q) off = std::max(off, std::abs(mine[r][q]) / (most * 0.3)); // linear ones change nothing
            virial.push_back(off);
            // work: F ds = sum f dx for a small motion of the parents, FP64
            const double h = 1e-7;
            const D      m0 = direction(), m1 = direction(), m2 = direction(), m3 = direction();
            const D      up = placeSite(c.kind, p, a + h * (m1 - m0), b + h * (m2 - m0), d + h * (m3 - m0), ok), down = placeSite(c.kind, p, a - h * (m1 - m0), b - h * (m2 - m0), d - h * (m3 - m0), ok);
            const D      ds = m0 + (0.5 / h) * (up - down);
            work.push_back(std::abs(dot(whole, ds) - dot(g[0], m0) - dot(g[1], m1) - dot(g[2], m2) - dot(g[3], m3)) / most);
        }
        const auto top = [](std::vector<double>& v, double part) { std::sort(v.begin(), v.end()); return v[size_t(double(v.size() - 1) * part)]; };
        const std::string s = c.name;
        below(top(place, 0.99), 2e-6, s + ": place against stock, nm (99 %)"), below(top(speed, 0.99), 2e-5, s + ": velocity against stock (99 %)");
        below(top(force, 0.99), 2e-5, s + ": forces on the parents against stock (99 %)"), below(top(virial, 0.99), 3e-5, s + ": change of the virial against stock (99 %)");
        below(top(work, 0.99), 1e-6, s + ": work of a small motion, FP64 (99 %)"), below(top(floats, 0.99), 2e-5, s + ": FP32 against FP64 (99 %)");
    }
}

// ------------------------------------------------------------------------------------------------ pairs and restraints of positions
static void randomBox(bool tilted, matrix box, Cell<double>& cell)
{
    clear_mat(box);
    box[0][0] = float(uniform(6, 9)), box[1][1] = float(uniform(6, 9)), box[2][2] = float(uniform(6, 9));
    if (tilted) // the usual shapes and a little skewed ones; stock gives up on part of the images if a box is skewed in all directions at once
    {
        const double shape[4][3] = { { 0, 0.5, 0.5 }, { 1.0 / 3, -1.0 / 3, 0.5 }, { 0.5, 0, 0 }, { uniform(0.3, 0.33), uniform(-0.39, -0.36), uniform(0.23, 0.27) } };
        const auto&  t = shape[rng() % 4];
        box[1][0] = float(t[0]) * box[0][0], box[2][0] = float(t[1]) * box[0][0], box[2][1] = float(t[2]) * box[1][1];
    }
    cell = { { box[0][0], box[1][1], box[2][2] }, double(box[1][0]) / box[0][0], double(box[2][0]) / box[0][0], double(box[2][1]) / box[1][1] };
}
static void pairsAndRestraints()
{
    const gmx::HostAllocationPolicy policy;
    t_forcerec                      fr(policy);
    fr.ic                 = std::make_unique<interaction_const_t>();
    fr.ic->coulomb.epsfac = float(138.93545764498768 / 15.0), fr.fudgeQQ = 0.7F, fr.use_simd_kernels = false;
    const std::vector<real> lambda(size_t(FreeEnergyPerturbationCouplingType::Count), 0.0F);
    const auto              top = [](std::vector<double>& v, double part) { std::sort(v.begin(), v.end()); return v[size_t(double(v.size() - 1) * part)]; };
    std::vector<double>     force, slope, single; // 0.35 nm and r^-13: 1e-6 nm, the rounding of places at 9 nm, is 4e-5 of the force
    for (int n = 0; n < 4000; ++n)
    {
        matrix       box;
        Cell<double> cell;
        randomBox(n % 2 == 1, box, cell);
        t_pbc pbc;
        set_pbc(&pbc, PbcType::Xyz, box);
        float     p[kMaxParams] = { float(uniform(0.02, 0.3)), float(uniform(0.0002, 0.003)) };
        t_iparams t{};
        t.lj14.c6A = t.lj14.c6B = p[0], t.lj14.c12A = t.lj14.c12B = p[1];
        const std::vector<real> charge{ float(uniform(-1, 1)), float(uniform(-1, 1)) };
        const D                 x0{ uniform(0, 6), uniform(0, 6), uniform(0, 6) }, step = uniform(0.35, 1.2) * direction();
        const D                 x1 = x0 - step + fromFraction(D{ double(int(rng() % 3) - 1), double(int(rng() % 3) - 1), double(int(rng() % 3) - 1) }, cell);
        const rvec              x[2] = { { float(x0.x), float(x0.y), float(x0.z) }, { float(x1.x), float(x1.y), float(x1.z) } };
        alignas(32) rvec4       f[2] = {};
        rvec                    shift[gmx::c_numShiftVectors] = {};
        const t_iatom           atoms[3] = { 0, 0, 1 };
        gmx::StepWorkload       work;
        work.computeForces = true;
        do_pairs(IF::LennardJones14, 3, atoms, &t, x, f, shift, &pbc, lambda.data(), nullptr, charge, charge, {}, {}, 1, fr, false, work, nullptr, nullptr);
        const D      d  = nearest(D{ double(x[0][0]) - x[1][0], double(x[0][1]) - x[1][1], double(x[0][2]) - x[1][2] }, cell);
        const double qq = double(charge[0]) * charge[1] * fr.ic->coulomb.epsfac * fr.fudgeQQ;
        double       lj, co, s, up, down, none;
        pair14<double>(p[0], p[1], qq, dot(d, d), lj, co, s);
        const D g = s * d;
        force.push_back(norm(g - D{ f[0][0], f[0][1], f[0][2] }) / (1.0 + norm(g)));
        const double r = norm(d), h = 1e-6;
        pair14<double>(p[0], p[1], qq, (r + h) * (r + h), lj, co, none), up = lj + co;
        pair14<double>(p[0], p[1], qq, (r - h) * (r - h), lj, co, none), down = lj + co;
        slope.push_back(std::abs(-(up - down) / (2 * h) - s * r) / (1.0 + std::abs(s) * r));
        float a, b, c;
        pair14<float>(p[0], p[1], float(qq), float(dot(d, d)), a, b, c);
        single.push_back(std::abs(c - s) / (1.0 + std::abs(s)));
    }
    below(top(force, 0.99), 5e-5, "pairs 1: forces against stock, tilted boxes too (99 %)"), below(top(slope, 0.99), 1e-6, "pairs 1: forces against -dV/dr, FP64 (99 %)");
    below(top(single, 0.99), 2e-5, "pairs 1: FP32 against FP64 (99 %)");

    for (int geometry = 0; geometry <= 8; ++geometry) // 0: position restraint
        for (int scaling = 0; scaling < 3; ++scaling)
        {
            std::vector<double> value, push, press, small;
            int                 active = 0;
            for (int n = 0; n < 1500; ++n)
            {
                matrix       box;
                Cell<double> cell;
                randomBox(n % 2 == 1, box, cell);
                t_pbc pbc;
                set_pbc(&pbc, PbcType::Xyz, box);
                fr.rc_scaling = scaling == 0 ? RefCoordScaling::No : scaling == 1 ? RefCoordScaling::All : RefCoordScaling::Com;
                const D com{ uniform(0, 1), uniform(0, 1), uniform(0, 1) }; // fraction of the box, as mdrun keeps it
                fr.posresCom = { gmx::RVec(float(com.x), float(com.y), float(com.z)) }, fr.posresComB = fr.posresCom;
                // stock's pos0: nm; with `all` fractions of the box; with `com` nm relative to the centre
                const bool   all = scaling == 1;
                const D      q   = all ? D{ uniform(0, 1), uniform(0, 1), uniform(0, 1) } : D{ uniform(-3, 6), uniform(-3, 6), uniform(-3, 6) };
                const float  pos[3] = { float(q.x), float(q.y), float(q.z) };
                float        x0[3] = { 0, 0, 0 }, frac[3] = { 0, 0, 0 };
                for (int d = 0; d < 3; ++d) (all ? frac : x0)[d] = pos[d];
                if (scaling == 2) frac[0] = fr.posresCom[0][0], frac[1] = fr.posresCom[0][1], frac[2] = fr.posresCom[0][2];
                const D place = D{ x0[0], x0[1], x0[2] } + fromFraction(D{ frac[0], frac[1], frac[2] }, cell);
                const D away  = uniform(0.0, 1.2) * direction();
                const D xd    = place + away + fromFraction(D{ double(int(rng() % 3) - 1), double(int(rng() % 3) - 1), double(int(rng() % 3) - 1) }, cell);
                const rvec x[1] = { { float(xd.x), float(xd.y), float(xd.z) } };
                std::vector<rvec4>      f(1);
                gmx::RVec               vir = { 0, 0, 0 };
                std::vector<gmx::RVec>  buffer(1), bufferB(1);
                t_iparams               t{};
                std::vector<t_iparams>  params;
                const std::vector<int>  atoms{ 0, 0 };
                real                    dvdl = 0, v;
                const float             k[3] = { float(uniform(100, 2000)), float(uniform(100, 2000)), n % 3 ? 0.0F : float(uniform(100, 2000)) };
                const float             radius = float(uniform(0.1, 0.8)) * (n % 5 == 0 ? -1.0F : 1.0F);
                if (geometry == 0)
                {
                    for (int d = 0; d < 3; ++d) t.posres.pos0A[d] = t.posres.pos0B[d] = pos[d], t.posres.fcA[d] = t.posres.fcB[d] = k[d];
                    params = { t };
                    v = posres_wrapper(atoms, params, pbc, x, lambda, fr, {}, buffer, bufferB, f, &vir, &dvdl);
                }
                else
                {
                    for (int d = 0; d < 3; ++d) t.fbposres.pos0[d] = pos[d];
                    t.fbposres.geom = geometry, t.fbposres.r = radius, t.fbposres.k = k[0];
                    params = { t };
                    v = fbposres_wrapper(atoms, params, pbc, x, fr, {}, buffer, f, &vir);
                }
                const D      d = toReference(D{ x[0][0], x[0][1], x[0][2] }, x0, frac, cell);
                const F      df = toReference(F{ x[0][0], x[0][1], x[0][2] }, x0, frac, Cell<float>{ convert<float>(cell.edge), float(cell.xy), float(cell.xz), float(cell.yz) });
                D            g;
                F            gf;
                const double w  = geometry == 0 ? positionRestraint(k, d, g) : flatBottom(geometry, double(radius), double(k[0]), d, g);
                const double wf = geometry == 0 ? positionRestraint(k, df, gf) : flatBottom(geometry, radius, k[0], df, gf);
                active += w > 0.0;
                // Force of the rounding of a place at 8 nm times the largest force constant. The direction of a flat bottom's force is d / r, so near its axis this grows with radius / r.
                const D      used{ geometry == 6 ? 0.0 : d.x, geometry == 7 ? 0.0 : d.y, geometry == 2 || geometry == 8 ? 0.0 : d.z };
                const double lever = geometry == 0 || (geometry >= 3 && geometry <= 5) ? 0.0 : std::abs(radius) / std::max(norm(used), 1e-9), unit = 1e-6 * 2000.0 * (1.0 + lever);
                value.push_back(std::abs(v - w) / (unit * (1.0 + norm(away)))), push.push_back(norm(g - D{ f[0][0], f[0][1], f[0][2] }) / unit);
                const D stay{ d.x + x0[0], d.y + x0[1], d.z + x0[2] }, mine{ -0.5 * stay.x * g.x, -0.5 * stay.y * g.y, -0.5 * stay.z * g.z };
                press.push_back(norm(mine - D{ vir[0], vir[1], vir[2] }) / (unit * 10.0 + 1e-6 * norm(mine)));
                small.push_back(std::max(norm(g - convert<double>(gf)), std::abs(w - wf)) / unit);
            }
            const std::string s = (geometry ? "flat bottom " + std::to_string(geometry) : std::string("position restraint")) + (scaling == 0 ? ", no" : scaling == 1 ? ", all" : ", com");
            below(top(value, 1.0), 2.0, s + ": energy against stock, in units of rounding"), below(top(push, 1.0), 2.0, s + ": force against stock, in units of rounding");
            below(top(press, 1.0), 2.0, s + ": virial against stock, in units of rounding"), below(top(small, 1.0), 2.0, s + ": FP32 against FP64, in units of rounding");
            below(active > 300 ? 0.0 : 1.0, 0.5, s + ": " + std::to_string(active) + " of 1500 pushed");
        }
}

int main()
{
    gmx_omp_nthreads_set(ModuleMultiThread::Default, 1), gmx_omp_nthreads_set(ModuleMultiThread::VirtualSite, 1); // mdrun does this, without it they are 0
    terms();
    straight();
    pairsAndRestraints();
    sites();
    std::printf("%d checks, %d failed\n%s\n", g_checks, g_bad, g_bad ? "FAIL" : "PASS");
    return g_bad != 0;
}
