// CG-V79: real parts and plain stand-ins side by side (ORION), so that each lane can test its part in the real loop. Real are those that the build names:
//   -DREAL_PAIRS (ATLAS)   -DREAL_MESH (SOLIS)   -DREAL_TERMS   -DREAL_UPDATE (KIRA)
// The importer's finishers come with them: sorted types and tail correction with the pairs, marks and pulling with the terms.
#ifndef GMX5X_ORION_V79_MIXTURE_CUH
#define GMX5X_ORION_V79_MIXTURE_CUH

#include "orion_v79_import.hpp"
#include "orion_v79_plain.cuh"
#ifdef REAL_PAIRS
#    include "atlas_v79_pairs.cuh"
#    include "atlas_v79_tail.hpp"
#    include "orion_v79_keep.cuh"
#    include "orion_v79_asks.cuh"
#    include "orion_v79_partners.hpp"
#endif
#ifdef REAL_MESH
#    include "solis_v79_mesh.cuh"
#    include "solis_v79_mesh_plan.hpp"
#endif
#if defined(REAL_TERMS) || defined(REAL_UPDATE)
#    include "kira_v79_input.hpp"
#endif
#ifdef REAL_TERMS
#    include "kira_v79_pull.cuh"
#    include "kira_v79_terms.cuh"
#endif
#ifdef REAL_UPDATE
#    include "kira_v79_update.cuh"
#endif

namespace gmx5x
{
namespace v79
{

struct Mixture : plain::Parts
{
#ifdef REAL_PAIRS
    struct PairPlan : v79::PairPlan // with its Room, so that -fail works with these pairs, too
    {
        Room room{};
        PairPlan() = default;
        PairPlan(const v79::PairPlan& p, const Room& r) : v79::PairPlan(p), room(r) {}
        bool        operator==(const PairPlan& o) const { return v79::PairPlan::operator==(o) && room == o.room; }
        friend void fields(Numbers& to, PairPlan& p) { to(static_cast<v79::PairPlan&>(p), p.room); }
    };
    struct Pairs : v79::Pairs
    {
        Room room;
        Pairs(const System& s, const PairPlan& p) : v79::Pairs(s, p), room(p.room) {}
        template<class... Guests>
        void forces(cudaStream_t q, const State& st, const Step& k, const Guests&... guests) // not in rows(): these pairs may renew their lists at other steps than the plain ones
        {
            v79::Pairs::forces(q, st, k, guests...);
            plain::fail(q, st, k, room);
        }
        template<class Guest>
        void together(cudaStream_t q, const State& st, const Step& k, const Guest& guest) const
        {
            v79::Pairs::together(q, st, k, guest);
            plain::fail(q, st, k, room);
        }
        template<class Front, class... Guests>
        void forcesBehind(const Front& front, cudaStream_t q, const State& st, const Step& k, const Guests&... guests)
        {
            v79::Pairs::forcesBehind(front, q, st, k, guests...);
            plain::fail(q, st, k, room);
        }
    };
    static int                   partners(const System& s, const Frame& f, double radius, bool charges) { return partnersWithin(s, f, radius, charges); }
    static std::array<double, 2> radii(const PairPlan& p) { return { double(p.radius), double(p.chargeRadius) }; }
    static std::vector<Limit>    asks(const System& s, const Frame& f, const PairPlan& old, bool charges) { return asksOf(s, f, old, charges); }
    static void     sortTypes(System& s) { v79::sortTypes(s); }
    static void     tailCorrection(System& s) { v79::tailCorrection(s); }
    static PairPlan planPairs(const System& s, const Frame& f, const ChargePlan& c, const Card& card, const Room& room)
    {
        demand(plain::tests().search == 0 && plain::tests().renew == 0, "test", "-search and -renew work with the plain pairs only");
        plain::countPlan();
        return { v79::planPairs(s, f, c, card, room), room };
    }
    static bool planHolds(const System& s, const Frame& f, const PairPlan& p, const Card& card, const Room& room) { return v79::planHolds(s, f, p, card, room); }
#endif
#ifdef REAL_MESH
    using Mesh = v79::Mesh;
    static ChargePlan planCharges(const System& s, const Frame& f, const Card& card, [[maybe_unused]] double below = std::numeric_limits<double>::infinity())
    {
#    ifdef REAL_PAIRS
        return v79::planCharges(s, f, [&](double rc) { return rc < below && chargesFit(s, f, rc); }, card);
#    else
        ChargePlan p = plain::Parts::planCharges(s, f, card); // the plain pairs know the cutoff of the run input only
        if (p.form == Coulomb::Ewald)
        {
            const ChargePlan q = v79::planCharges(s, f, [](double) { return true; }, card, ewald::Wish::cutoff(s.el.rc)); // reads GMX5X_EWALD=mesh|direct, too
            demand(q.rc == p.rc, "stand-in", "the plain pairs need the mesh for the cutoff of the run input");
            return q;
        }
        return p;
#    endif
    }
    static double growthOf(const ChargePlan& p) { return ewald::growthOf(p); }
    static bool   chargesReach(const ChargePlan& p, const Box& box) { return v79::chargesReach(p, box); }
#    ifdef REAL_PAIRS
    static bool chargesHold(const System& s, const Frame& f, const ChargePlan& p, const Card& card) { return v79::chargesHold(s, f, p, [&](double rc) { return chargesFit(s, f, rc); }, card); }
#    else
    static bool chargesHold(const System& s, const Frame& f, const ChargePlan& p, const Card& card) { return planCharges(s, f, card) == p; }
#    endif
#endif
#ifdef REAL_TERMS
    using Terms = v79::Terms;
    static std::shared_ptr<const PullSetup> pull(const raw::Input& in, const System& s) { return pullSetup(in, s); }
#endif
#if defined(REAL_TERMS) || defined(REAL_UPDATE)
    static void markBeads(System& s) { v79::markBeads(s, thisCard()); } // which beads are in blocks of the update depends on the card
#endif
#ifdef REAL_UPDATE
    using Update = v79::Update;
#endif
    // Centres of the pull groups in front of the first step of a new run, if the input asks for them
    static std::vector<std::array<double, 3>> firstPullCentres([[maybe_unused]] const System& s)
    {
#ifdef REAL_TERMS
        if (s.pull && s.pull->previousCentre) return kira::firstPullCentres(s, s.x, s.box);
#endif
        return {};
    }
};

#ifdef REAL_TERMS
static_assert(kira::beadsOf(Kind::FourierDihedral) == 4, "the terms have to know every kind that the importer makes");
#endif

#if defined(REAL_PAIRS) && defined(REAL_MESH)
static_assert(kDirectAlways == ewald::kAllPairsBeads && kDirectCharges == ewald::kAllPairsCharges && kDirectMost == ewald::kMostAllPairs, "planCharges counts on these limits");
#endif

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_MIXTURE_CUH
