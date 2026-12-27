// CG-V79: all bonded terms, `[ pairs ]`, restraints, pulling and the forces of virtual sites on the device (KIRA).
//
// Every term is a row of its own: up to four beads, the number of its parameters and, for pairs, the product of the charges. 32 rows of one kind go to the 32 lanes of a warp.
// So any mixture of kinds is possible, and the size of a molecule doesn't matter: there are no blocks of whole molecules that a large network could be too big for.
// Distances come from the positions as fractions of the box, so they are nearest images whatever the images of the beads are, and the same number seen from both ends.
//
// [ pairs ] have no cutoff. Stock's CPU code takes the same formula on steps without energies; on the others it leaves out pairs beyond rlist + table-extension.
#ifndef GMX5X_KIRA_V79_TERMS_CUH
#define GMX5X_KIRA_V79_TERMS_CUH

#include "kira_v79_common.cuh"
#include "kira_v79_pull.cuh"
#include "kira_v79_restraints.cuh"
#include "kira_v79_sites.cuh"
#include "kira_v79_tie.cuh"

#include <string>

namespace gmx5x
{
namespace v79
{
namespace kira
{

// --------------------------------------------------------------------------------------------------------------- plan
struct TermPlan
{
    std::vector<TermBundle> bundles;
    std::vector<int>        beads;  // [4 * rows], input order; places that a kind doesn't use: -1
    std::vector<int>        type;   // [rows]
    std::vector<float>      charge; // [rows] epsfac fudge qi qj; empty without pairs
    std::vector<float>      params; // [12 * types]
    int                     riding = 0; // the first so many bundles belong to blocks of the update, too (kira_v79_motion.hpp)
};
inline TermPlan planTerms(const System& s, const MotionPlan& motion)
{
    TermPlan p;
    bool     pairs = false;
    for (int ride = 1; ride >= 0; --ride)
    {
        for (int k = 0; k < kKinds; ++k)
        {
            if (!isTerm(Kind(k))) continue;
            const std::vector<Term>& terms = s.of(Kind(k));
            const std::vector<char>& rides = motion.rides[k];
            int                      room  = 0;
            for (std::size_t n = 0; n < terms.size(); ++n)
            {
                if ((!rides.empty() && rides[n]) != (ride == 1)) continue;
                const Term& t = terms[n];
                checkTerm(s, Kind(k), t);
                if (room == 0) p.bundles.push_back({ k, beadsOf(Kind(k)), int(energyOf(Kind(k))), 0, int(p.type.size()) }), room = 32;
                ++p.bundles.back().count, --room;
                for (int a = 0; a < 4; ++a) p.beads.push_back(a < beadsOf(Kind(k)) ? t.a[std::size_t(a)] : -1);
                p.type.push_back(t.type), p.charge.push_back(pairCharge(s, Kind(k), t));
                pairs = pairs || Kind(k) == Kind::Pair14 || Kind(k) == Kind::Pair14Charges;
            }
        }
        if (ride == 1) p.riding = int(p.bundles.size());
    }
    if (!pairs) p.charge.clear();
    for (const TermType& t : s.types) p.params.insert(p.params.end(), t.p.begin(), t.p.end());
    static_assert(kMaxParams == 12, "three float4 per type");
    if (p.type.size() > std::size_t(INT32_MAX) / 8) throw Refusal("bonded", "more than 2^28 bonded terms");
    return p;
}

struct TermDev
{
    const TermBundle* bundles = nullptr;
    const int4*       slots   = nullptr; // [rows], from the table of the owner
    const int*        type    = nullptr;
    const float*      charge  = nullptr;
    const float4*     params  = nullptr; // [3 * types]
    int               n = 0, riding = 0; // bundles

    void upload(Arrays& a, const TermPlan& p)
    {
        n = int(p.bundles.size()), riding = p.riding;
        if (n) bundles = a.upload(p.bundles), type = a.upload(p.type), charge = a.upload(p.charge), params = reinterpret_cast<const float4*>(a.upload(p.params));
    }
};

// ------------------------------------------------------------------------------------------------------------- kernel
#ifdef __CUDACC__
template<bool Tilted>
struct BeadsOnCard // of a term, with their places and forces in the big arrays
{
    const State& st;
    const float3 step;
    const int4   slot;
    __device__ __forceinline__ uint4 at(int m) const { return st.p[m == 0 ? slot.x : m == 1 ? slot.y : m == 2 ? slot.z : slot.w]; }
    __device__ __forceinline__ Vec<float> apart(uint4 a, uint4 b) const { return unpacked<Tilted>(a, b, step, st.tilt); }
    __device__ __forceinline__ void push(int m, Vec<float> f) const { addForce(st.f, m == 0 ? slot.x : m == 1 ? slot.y : m == 2 ? slot.z : slot.w, f); }
};
template<bool Tilted, bool Virial, bool Energies>
__device__ __forceinline__ void oneTerm(const TermDev& d, const TermBundle& q, const int row, const State& st, const float3 step, const Around& box, TermSums& sum)
{
    const Kind    kind = Kind(q.kind);
    const int4    slot = d.slots[row];
    const float4* from = d.params + 3 * d.type[row];
    if (q.beads > 1)
    {
        const float4 a = from[0];
        float        p[6] = { a.x, a.y, a.z, a.w, 0.0f, 0.0f }; // as in termRow()
        if (isPowerSeries(kind) || kind == Kind::CombinedBendingTorsion || kind == Kind::Pair14Charges) p[4] = from[1].x, p[5] = from[1].y;
        if (kind == Kind::Pair14Charges) p[0] = p[3], p[1] = p[4];
        if (kind == Kind::Pair14Charges || kind == Kind::Pair14) p[2] = d.charge[row];
        tie<Virial, Energies>(kind, q.beads, p, BeadsOnCard<Tilted>{ st, step, slot }, sum);
        return;
    }
    float p[12];
    KIRA_UNROLL
    for (int n = 0; n < 3; ++n) p[4 * n] = from[n].x, p[4 * n + 1] = from[n].y, p[4 * n + 2] = from[n].z, p[4 * n + 3] = from[n].w;
    Vec<float>  f;
    const float v = restrain(kind, p, xyz(st.x[slot.x]), Energies ? box : aroundOf(st), Virial, f, sum.vir);
    addForce(st.f, slot.x, f);
    if (Energies) sum.energy += v;
}

constexpr int kTermBlock = 128;
// Blocks 0 to blocks - 1 do the terms from bundle `from` on, those behind them the sums for the centres of the pull groups, which only read positions.
// Pulls: the last of these goes on to the forces on the groups, see finishPull()
template<bool Tilted, bool Virial, bool Energies, bool Pulls = false>
__device__ __forceinline__ void termsPart(const State& st, const Step& k, const TermDev& d, const PullDev& pull, const int from, const int blocks, const int block)
{
    if (block >= blocks)
    {
        sumOfChunk<kTermBlock, Tilted>(pull, st, k, block - blocks);
        if constexpr (Pulls) finishPull<kTermBlock, Tilted>(pull, st, k);
        return;
    }
    const int         lane = int(threadIdx.x) & 31, warp = block * (kTermBlock / 32) + (int(threadIdx.x) >> 5), warps = blocks * (kTermBlock / 32);
    const float3      len = edges(st.box), step = make_float3(len.x * 0x1p-32f, len.y * 0x1p-32f, len.z * 0x1p-32f);
    const Around      box  = Energies ? aroundOf(st) : Around{}; // for restraints. Without energies they get it when they need it: fewer registers. With energies ptxas 12.2 spills then (sm_90)
    TermSums          sum  = {};
    int               at   = -1; // energy that sum.energy belongs to
    const auto        book = [&]() {
        const double v = double(warpSum(sum.energy)), c = double(warpSum(sum.coulomb));
        if (lane == 0) addExactly(&st.acc->energy[at], v);
        if (lane == 0 && at == kEnLj14) addExactly(&st.acc->energy[kEnCoul14], c);
        sum.energy = sum.coulomb = 0.0f;
    };
    for (int n = from + warp; n < d.n; n += warps)
    {
        const TermBundle q = d.bundles[n];
        if (Energies && q.energy != at)
        {
            if (at >= 0) book();
            at = q.energy;
        }
        if (lane < q.count) oneTerm<Tilted, Virial, Energies>(d, q, q.first + lane, st, step, box, sum);
    }
    if (Energies && at >= 0) book();
    if (sum.flags) atomicOr(&st.acc->flags, uint32_t(kGeometry));
    if (Virial) blockSum<6, kTermBlock>(sum.vir, [&](int n, float s) { addExactly(&st.acc->sums.virialForces[n], double(s)); });
}
template<bool Tilted, bool Virial, bool Energies, bool Pulls = false>
__global__ void __launch_bounds__(kTermBlock) termsKernel(const State st, const Step k, const TermDev d, const PullDev pull, const int from, const int blocks)
{
    termsPart<Tilted, Virial, Energies, Pulls>(st, k, d, pull, from, blocks, int(blockIdx.x));
}
// With small work of other parts in the first blocks, see moreKernel in orion_v79_loop.cuh: these pieces take longer than a block of terms, and what starts last should be short
// Virial: the other work brings its part of the virial, too. The blocks of the terms are the same as in termsKernel, and all sums are whole numbers, so the bits are the same as with two launches
template<bool Tilted, bool Virial, bool Pulls, class More>
__global__ void __launch_bounds__(kTermBlock) termsAndKernel(const State st, const Step k, const TermDev d, const PullDev pull, const int from, const int blocks, const More more)
{
    const int b = int(blockIdx.x) - more.blocks();
    if (b < 0) more.run(int(blockIdx.x));
    else termsPart<Tilted, Virial, false, Pulls>(st, k, d, pull, from, blocks, b);
}
#endif // __CUDACC__

} // namespace kira

// ---------------------------------------------------------------------------------------------------------- the part
class Terms
{
public:
    Terms(const System& s, const Card& card)
    {
        const kira::MotionPlan motion = kira::planMotion(s, card);
        const kira::TermPlan   terms  = kira::planTerms(s, motion);
        const kira::SitePlan&  sites  = motion.sites;
        pullPlan_                     = kira::pullPlan(s);
        terms_.upload(arrays_, terms), sites_.upload(arrays_, sites);
        if (s.pull) pull_.upload(arrays_, pullPlan_);
        pullRides_ = !motion.pulls.empty();
        if (pullRides_) pull_.force = kira::pullForces(*s.pull);
        const std::size_t rows = slots_.add(terms.beads), parents = slots_.add(sites.beads), pulled = slots_.add(pullPlan_.beads), targets = slots_.add(pullPlan_.target);
        slots_.upload(arrays_);
        terms_.slots = reinterpret_cast<const int4*>(slots_.at(rows)), sites_.slots = slots_.at(parents), pull_.slots = slots_.at(pulled), pull_.targets = slots_.at(targets);
        termBlocks_ = kira::blocksFor(terms.bundles.size(), kira::kTermBlock / 32, 16 * std::max(1, card.sms));
        otherTermBlocks_ = kira::blocksFor(terms.bundles.size() - std::size_t(terms.riding), kira::kTermBlock / 32, 16 * std::max(1, card.sms));
        siteBlocks_ = kira::blocksFor(std::size_t(sites_.groups), 128, 16 * std::max(1, card.sms));
        otherBlocks_ = kira::blocksFor(std::size_t(sites_.groups - sites_.riding), 128, 16 * std::max(1, card.sms));
        pullBlocks_ = std::max(1, kira::blocksFor(pullPlan_.target.size(), kira::kPullBlock, 2 * std::max(1, card.sms)));
        path_       = "terms=" + std::to_string(terms.type.size()) + " sites=" + std::to_string(sites.rows.size());
        if (s.pull) path_ += " pull=" + std::to_string(pullPlan_.coords.size());
        if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("the bonded terms didn't get to the device");
    }
    void remap(cudaStream_t q, const State& st) { slots_.remap(q, st); }
    void forces(cudaStream_t q, const State& st, const Step& k) // on ordinary steps only the terms that don't ride in the update
    {
        const bool ride = kira::updatesThatCarry > 0 && kira::termsRide(k);
        const int  from = ride ? terms_.riding : 0, blocks = ride ? otherTermBlocks_ : termBlocks_;
        if (blocks + pull_.nChunks == 0) return;
        if (st.tilted) launchTerms<true>(q, st, k, from, blocks, ride && pullRides_);
        else launchTerms<false>(q, st, k, from, blocks, ride && pullRides_);
    }
    bool nothing(const Step& k) const { return (kira::updatesThatCarry > 0 && kira::termsRide(k) ? otherTermBlocks_ : termBlocks_) + pull_.nChunks == 0; } // no launch of the terms in this step
    // more: work of other parts for the same launch, on steps without energies. Virial: on steps with the virial, which `more` has to add to as well; not with pull forces that ride, see sharesVirial()
    static constexpr int kThreads = kira::kTermBlock;
    bool sharesVirial() const { return !pullRides_; }
    template<bool Virial = false, class More>
    void forces(cudaStream_t q, const State& st, const Step& k, const More& more)
    {
        if (k.energies || k.couple.pressure != Virial || (Virial && !sharesVirial())) throw std::logic_error("other work in the launch of the terms on a step of another kind");
        const bool ride = kira::updatesThatCarry > 0 && kira::termsRide(k);
        const int  from = ride ? terms_.riding : 0, blocks = ride ? otherTermBlocks_ : termBlocks_, all = blocks + pull_.nChunks + more.blocks();
        if (all == 0) return; // no terms, no excluded pairs, and a direct sum has no lists
        const bool pulls = ride && pullRides_;
        const auto go = [&](auto* kernel) {
            allowShared(kernel, more.shared());
            kernel<<<all, kira::kTermBlock, more.shared(), q>>>(st, k, terms_, pull_, from, blocks, more);
        };
        if constexpr (Virial)
        {
            if (st.tilted) go(kira::termsAndKernel<true, true, false, More>);
            else go(kira::termsAndKernel<false, true, false, More>);
        }
        else if (st.tilted && pulls) go(kira::termsAndKernel<true, false, true, More>);
        else if (st.tilted) go(kira::termsAndKernel<true, false, false, More>);
        else if (pulls) go(kira::termsAndKernel<false, false, true, More>);
        else go(kira::termsAndKernel<false, false, false, More>);
    }
    void pull(cudaStream_t q, const State& st, const Step& k)
    {
        if (pull_.nCoords == 0 || (pullRides_ && kira::updatesThatCarry > 0 && kira::termsRide(k))) return;
        if (st.tilted) launchPull<true>(q, st, k);
        else launchPull<false>(q, st, k);
    }
    // On steps without output only for sites that don't ride in the update
    void spread(cudaStream_t q, const State& st, const Step& k)
    {
        const bool ride   = kira::updatesThatCarry > 0 && kira::forcesRide(k);
        const int  from   = ride ? sites_.riding : 0, blocks = ride ? otherBlocks_ : siteBlocks_;
        if (blocks == 0) return;
        if (k.couple.pressure && k.output) kira::spreadSitesKernel<true, true><<<blocks, 128, 0, q>>>(st, sites_, from);
        else if (k.couple.pressure) kira::spreadSitesKernel<true, false><<<blocks, 128, 0, q>>>(st, sites_, from);
        else if (k.output) kira::spreadSitesKernel<false, true><<<blocks, 128, 0, q>>>(st, sites_, from);
        else kira::spreadSitesKernel<false, false><<<blocks, 128, 0, q>>>(st, sites_, from);
    }

    // The row of step s is at place (s modulo kPullRows) * pullValues(), see pullrow::. It is written at every step.
    const double* pullRows() const { return pull_.rows; }
    int           pullValues() const { return pull_.values; }
    // With pull-pbc-ref-prev-step-com: the centres of the step before `step`, for a checkpoint in front of `step`, and the way back. Without it there is nothing to do.
    kira::PullCentres pullCentres(int64_t step) const
    {
        kira::PullCentres out;
        if (!pull_.previousCentre) return out;
        std::vector<double> row(std::size_t(pull_.values));
        if (cudaMemcpy(row.data(), place(step - 1), row.size() * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) throw std::runtime_error("reading the pull groups failed");
        if (row[std::size_t(pullrow::kStep)] != double(step - 1)) throw std::logic_error("the pull groups of step " + std::to_string(step - 1) + " are no longer on the card");
        out.resize(std::size_t(pull_.nGroups));
        for (std::size_t g = 0; g < out.size(); ++g)
            for (std::size_t d = 0; d < 3; ++d) out[g][d] = row[std::size_t(pullrow::centre(pull_.nCoords, int(g))) + d];
        return out;
    }
    void startPull(int64_t step, const kira::PullCentres& centres)
    {
        if (!pull_.previousCentre) return;
        const std::vector<double> row = kira::pullRowOf(pullPlan_, step - 1, centres);
        if (cudaMemcpy(place(step - 1), row.data(), row.size() * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("writing the pull groups failed");
    }

    std::size_t        bytes() const { return arrays_.bytes(); }
    std::string        path() const { return path_; }
    std::vector<Limit> limits() const { return {}; } // nothing here can overflow

private:
    template<bool Tilted>
    void launchPull(cudaStream_t q, const State& st, const Step& k)
    {
        if (pull_.nCylinderChunks) kira::cylinderKernel<Tilted><<<pull_.nCylinderChunks, kira::kPullBlock, 0, q>>>(st, k, pull_);
        if (pull_.rare) kira::pullKernel<Tilted, true><<<pullBlocks_, kira::kPullBlock, 0, q>>>(st, k, pull_);
        else kira::pullKernel<Tilted, false><<<pullBlocks_, kira::kPullBlock, 0, q>>>(st, k, pull_);
    }
    template<bool Tilted>
    void launchTerms(cudaStream_t q, const State& st, const Step& k, int from, int blocks, bool pulls)
    {
        const int all = blocks + pull_.nChunks;
        if (pulls && k.couple.pressure) kira::termsKernel<Tilted, true, false, true><<<all, kira::kTermBlock, 0, q>>>(st, k, terms_, pull_, from, blocks);
        else if (pulls) kira::termsKernel<Tilted, false, false, true><<<all, kira::kTermBlock, 0, q>>>(st, k, terms_, pull_, from, blocks);
        else if (k.energies) kira::termsKernel<Tilted, true, true><<<all, kira::kTermBlock, 0, q>>>(st, k, terms_, pull_, from, blocks);
        else if (k.couple.pressure) kira::termsKernel<Tilted, true, false><<<all, kira::kTermBlock, 0, q>>>(st, k, terms_, pull_, from, blocks);
        else kira::termsKernel<Tilted, false, false><<<all, kira::kTermBlock, 0, q>>>(st, k, terms_, pull_, from, blocks);
    }
    double* place(int64_t step) const { return pull_.rows + std::size_t((step % kPullRows + kPullRows) % kPullRows) * std::size_t(pull_.values); }

    kira::Arrays    arrays_;
    kira::SlotTable slots_;
    kira::TermDev   terms_{};
    kira::SiteDev   sites_{};
    kira::PullDev   pull_{};
    kira::PullPlan  pullPlan_;
    bool            pullRides_ = false;
    int             termBlocks_ = 0, otherTermBlocks_ = 0, siteBlocks_ = 0, otherBlocks_ = 0, pullBlocks_ = 0;
    std::string     path_;
};

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_KIRA_V79_TERMS_CUH
