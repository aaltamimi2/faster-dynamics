// CG-V79: the parts of the universal loop (ORION; contract section 7). For a test of single parts see tests/v79/orion_v79_mixture.cuh.
#ifndef GMX5X_ORION_V79_PARTS_CUH
#define GMX5X_ORION_V79_PARTS_CUH

#include "atlas_v79_pairs.cuh"
#include "atlas_v79_tail.hpp"
#include "orion_v79_asks.cuh"
#include "kira_v79_input.hpp"
#include "kira_v79_pull.cuh"
#include "kira_v79_terms.cuh"
#include "kira_v79_update.cuh"
#include "orion_v79_import.hpp"
#include "orion_v79_keep.cuh"
#include "orion_v79_loop.cuh"
#include "orion_v79_partners.hpp"
#include "solis_v79_mesh.cuh"
#include "solis_v79_mesh_plan.hpp"

namespace gmx5x
{
namespace v79
{

struct Parts
{
    using PairPlan = v79::PairPlan;
    using Pairs    = v79::Pairs;
    using Mesh     = v79::Mesh;
    using Terms    = v79::Terms;
    using Update   = v79::Update;

    // below: lists of the charges only with shorter cutoffs than this one
    static ChargePlan planCharges(const System& s, const Frame& f, const Card& card, double below)
    {
        return v79::planCharges(s, f, [&](double rc) { return rc < below && chargesFit(s, f, rc); }, card);
    }
    // May a run go on with this plan when the box has left its range? And how much may the box grow until that is asked?
    static bool   chargesHold(const System& s, const Frame& f, const ChargePlan& p, const Card& card) { return v79::chargesHold(s, f, p, [&](double rc) { return chargesFit(s, f, rc); }, card); }
    static double growthOf(const ChargePlan& p) { return ewald::growthOf(p); }
    static bool   chargesReach(const ChargePlan& p, const Box& box) { return v79::chargesReach(p, box); } // far enough in this box?
    static int                   partners(const System& s, const Frame& f, double radius, bool charges) { return partnersWithin(s, f, radius, charges); }
    static std::array<double, 2> radii(const PairPlan& p) { return { double(p.radius), double(p.chargeRadius) }; } // of the lists of beads and charges
    static std::vector<Limit>    asks(const System& s, const Frame& f, const PairPlan& old, bool charges) { return asksOf(s, f, old, charges); }
    static PairPlan planPairs(const System& s, const Frame& f, const ChargePlan& c, const Card& card, const Room& room) { return v79::planPairs(s, f, c, card, room); }
    static bool     planHolds(const System& s, const Frame& f, const PairPlan& p, const Card& card, const Room& room) { return v79::planHolds(s, f, p, card, room); }

    // for the importer
    static void sortTypes(System& s) { v79::sortTypes(s); }
    static void tailCorrection(System& s) { v79::tailCorrection(s); }
    static void markBeads(System& s) { v79::markBeads(s, thisCard()); } // which beads are in blocks of the update depends on the card
    static std::shared_ptr<const PullSetup> pull(const raw::Input& in, const System& s) { return pullSetup(in, s); }
    // Centres of the pull groups in front of the first step of a new run, if the input asks for them
    static std::vector<std::array<double, 3>> firstPullCentres(const System& s)
    {
        if (s.pull && s.pull->previousCentre) return kira::firstPullCentres(s, s.x, s.box);
        return {};
    }
};
static_assert(kPullRows == Loop<Parts>::kPullTable, "the loop reads the rows of pulling from this table");
static_assert(kira::beadsOf(Kind::FourierDihedral) == 4, "the terms have to know every kind that the importer makes");
static_assert(kDirectAlways == ewald::kAllPairsBeads && kDirectCharges == ewald::kAllPairsCharges && kDirectMost == ewald::kMostAllPairs, "planCharges counts on these limits");

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_PARTS_CUH
