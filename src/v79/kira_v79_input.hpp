// CG-V79: KIRA's part of the import, host only: pulling as the .tpr describes it, and the flags of the beads that bonded terms, sites and constraints need.
#ifndef GMX5X_KIRA_V79_INPUT_HPP
#define GMX5X_KIRA_V79_INPUT_HPP

#include "kira_v79_motion.hpp"
#include "kira_v79_pull.hpp"
#include "orion_v79_raw.hpp"

namespace gmx5x
{
namespace v79
{

// The numbers of type and geometry are those of PullingAlgorithm and PullGroupGeometry in stock's md_enums.h.
inline std::shared_ptr<const PullSetup> pullSetup(const raw::Input& in, const System& s)
{
    const raw::Pull& from = in.run.pull;
    auto             out  = std::make_shared<PullSetup>();
    out->cylinderRadius = double(float(from.cylinderR)), out->previousCentre = from.pbcFromLastStep, out->startTime = in.run.initTime;
    for (const raw::PullGroup& g : from.groups)
    {
        PullGroup to;
        to.beads = g.atoms, to.weights.assign(g.weights.begin(), g.weights.end()), to.reference = g.pbcAtom;
        out->groups.push_back(std::move(to));
    }
    for (std::size_t c = 0; c < from.coords.size(); ++c)
    {
        const raw::PullCoord& k    = from.coords[c];
        const std::string     name = "pull coordinate " + std::to_string(c + 1);
        PullCoordinate        to;
        switch (k.type)
        {
            case 0: to.type = PullType::Umbrella; break;
            case 2: to.type = PullType::ConstantForce; break;
            case 3: to.type = PullType::FlatBottom; break;
            case 4: to.type = PullType::FlatBottomHigh; break;
            case 1: demand(false, "pull-constraint", name + ": type constraint isn't available, use umbrella with a large force constant"); break;
            default: demand(false, "pull-external", name + ": an external potential (AWH or another module) isn't available"); break;
        }
        switch (k.geometry)
        {
            case 0: to.geometry = PullGeometry::Distance; break;
            case 1: to.geometry = PullGeometry::Direction; break;
            case 2: to.geometry = PullGeometry::Cylinder; break;
            case 3: to.geometry = PullGeometry::DirectionPeriodic; break;
            case 4: to.geometry = PullGeometry::DirectionRelative; break;
            case 5: to.geometry = PullGeometry::Angle; break;
            case 6: to.geometry = PullGeometry::Dihedral; break;
            case 7: to.geometry = PullGeometry::AngleAxis; break;
            default: demand(false, "pull-transformation", name + ": geometry transformation isn't available"); break;
        }
        demand(k.group.size() <= 6, "pull", name + " has more than six groups");
        demand(!(k.start && k.group.size() > 2 && k.group[0] == 0 && to.geometry != PullGeometry::DirectionRelative), "pull-start",
               name + ": start = yes with an absolute reference isn't available for this geometry. grompp has measured the start value with its second vector from the origin, not between its groups, "
                      "so the reference is wrong. Use start = no and give the value in init");
        to.groups = int(k.group.size());
        std::copy(k.group.begin(), k.group.end(), to.group.begin());
        to.dim = k.dim;
        for (std::size_t d = 0; d < 3; ++d) to.origin[d] = double(float(k.origin[d])), to.vec[d] = double(float(k.vec[d]));
        to.init = double(float(k.init)), to.rate = double(float(k.rate)), to.k = double(float(k.k));
        out->coords.push_back(to);
    }
    System probe; // everything that can't run is refused here, before the run begins
    probe.periods = s.periods, probe.x = s.x, probe.mass = s.mass, probe.box = s.box, probe.pull = out;
    kira::demandDefinedPull(probe);
    return out;
}

// Where results differ from stock's on purpose: one line each for the log
inline void notePulling(System& s)
{
    for (std::size_t c = 0; c < s.pull->coords.size(); ++c)
    {
        const PullCoordinate& k    = s.pull->coords[c];
        const std::string     name = "pull coordinate " + std::to_string(c + 1) + ": ";
        const int             axes = int(k.vec[0] != 0.0) + int(k.vec[1] != 0.0) + int(k.vec[2] != 0.0);
        if (k.groups > 2 && k.group[0] == 0 && k.geometry != PullGeometry::DirectionRelative) s.notes.push_back(name + "only its first vector starts at the origin, as the manual says; GROMACS measures the others from there, too");
        if (k.geometry == PullGeometry::DirectionRelative) s.notes.push_back(name + "the two groups that give the direction only get the forces that turn it; GROMACS adds a second one to them that was never set");
        if (k.geometry == PullGeometry::Cylinder && (axes != 1 || k.vec[0] + k.vec[1] + k.vec[2] < 0.0))
            s.notes.push_back(name + "the radial forces are the slope of the energy; those of GROMACS are only right if vec is the positive x, y or z axis");
    }
}

inline void markBeads(System& s, const Card& card = {}) // card: the one that the loop gets, see marksFit()
{
    using namespace kira;
    const auto flag = [&](int b, uint32_t what) {
        demand(b >= 0 && b < s.size(), "topology", "a bonded term with a bead number out of range");
        s.word[std::size_t(b)] |= what;
    };
    const auto owner = [&](int b, Owner o) { s.word[std::size_t(b)] = (s.word[std::size_t(b)] & ~(3u << bead::kOwnerShift)) | uint32_t(o) << bead::kOwnerShift; };
    for (int k = 0; k < kKinds; ++k)
        for (const Term& t : s.of(Kind(k)))
        {
            const int n = beadsOf(Kind(k));
            for (int a = isSite(Kind(k)) ? 1 : 0; a < n; ++a) flag(t.a[std::size_t(a)], Kind(k) == Kind::Constraint ? bead::kConstrained : bead::kBonded);
            if (isSite(Kind(k))) owner(t.a[0], kOwnerSite);
        }
    for (const Term& t : s.of(Kind::Constraint))
        for (int a : { t.a[0], t.a[1] }) demand(!(s.word[std::size_t(a)] & bead::kSite), "constraints", "bead " + std::to_string(a + 1) + " is a virtual site and has a constraint");
    const MotionPlan plan = planMotion(s, card);
    for (int b : plan.beadInput)
        if (b >= 0 && !(s.word[std::size_t(b)] & bead::kSite)) owner(b, kOwnerFamily);
    for (int b : plan.networks.network) owner(b, kOwnerFamily);
    if (!s.pull) return;
    for (const PullGroup& g : s.pull->groups)
        for (int b : g.beads) flag(b, bead::kBonded);
    notePulling(s);
}

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_KIRA_V79_INPUT_HPP
