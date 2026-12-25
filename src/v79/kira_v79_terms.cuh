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

#include <string>

namespace gmx5x
{
namespace v79
{
namespace kira
{

// --------------------------------------------------------------------------------------------------------------- plan
struct TermBundle // rows of one kind for one warp
{
    int kind, beads, energy, count, first;
};
struct TermPlan
{
    std::vector<TermBundle> bundles;
    std::vector<int>        beads;  // [4 * rows], input order; places that a kind doesn't use: -1
    std::vector<int>        type;   // [rows]
    std::vector<float>      charge; // [rows] epsfac fudge qi qj; empty without pairs
    std::vector<float>      params; // [12 * types]
};
inline TermPlan planTerms(const System& s)
{
    TermPlan p;
    bool     pairs = false;
    for (int k = 0; k < kKinds; ++k)
    {
        if (!isTerm(Kind(k))) continue;
        const std::vector<Term>& terms = s.of(Kind(k));
        const int                beads = beadsOf(Kind(k));
        for (std::size_t n = 0; n < terms.size(); ++n)
        {
            const Term& t = terms[n];
            demand(t.type >= 0 && t.type < int(s.types.size()) && s.types[std::size_t(t.type)].kind == Kind(k), "bonded", "a term with parameters of another kind");
            if (n % 32 == 0) p.bundles.push_back({ k, beads, int(energyOf(Kind(k))), 0, int(p.type.size()) });
            ++p.bundles.back().count;
            for (int a = 0; a < 4; ++a)
            {
                const int b = a < beads ? t.a[std::size_t(a)] : -1;
                demand(a >= beads || (b >= 0 && b < s.size()), "bonded", "a term with a bead number out of range");
                p.beads.push_back(b);
            }
            float qq = 0.0f;
            if (Kind(k) == Kind::Pair14 || Kind(k) == Kind::Pair14Charges)
            {
                const auto& q = s.types[std::size_t(t.type)].p;
                const auto  c = [&](int a) { return s.charge.empty() ? 0.0 : double(s.charge[std::size_t(t.a[std::size_t(a)])]); };
                qq    = float(Kind(k) == Kind::Pair14 ? s.el.epsfac * s.el.fudgeQQ * c(0) * c(1) : s.el.epsfac * double(q[0]) * double(q[1]) * double(q[2]));
                pairs = true;
            }
            p.type.push_back(t.type), p.charge.push_back(qq);
        }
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
    int               n       = 0;       // bundles

    void upload(Arrays& a, const TermPlan& p)
    {
        n = int(p.bundles.size());
        if (n) bundles = a.upload(p.bundles), type = a.upload(p.type), charge = a.upload(p.charge), params = reinterpret_cast<const float4*>(a.upload(p.params));
    }
};

// ------------------------------------------------------------------------------------------------------------- kernel
#ifdef __CUDACC__
struct TermSums
{
    float vir[6];
    float energy, coulomb; // of the kind that the warp is at
    int   flags;
};
template<bool Tilted, bool Virial, bool Energies>
__device__ __forceinline__ void oneTerm(const TermDev& d, const TermBundle& q, const int row, const State& st, const float3 step, const Cell<float>& cell, TermSums& sum)
{
    const Kind    kind = Kind(q.kind);
    const int4    slot = d.slots[row];
    const float4* from = d.params + 3 * d.type[row];
    float         p[12];
    const auto    take = [&](int n) { const float4 a = from[n]; p[4 * n] = a.x, p[4 * n + 1] = a.y, p[4 * n + 2] = a.z, p[4 * n + 3] = a.w; };
    const auto    apart = [&](uint4 a, uint4 b) { return xyz(unpackDifference<Tilted>(a, b, step, st.tilt)); };
    take(0);
    if (q.beads == 2)
    {
        const Vec<float> dx = apart(st.p[slot.x], st.p[slot.y]);
        const float      r2 = dot(dx, dx);
        float            v = 0.0f, s = 0.0f;
        if (kind == Kind::Pair14 || kind == Kind::Pair14Charges)
        {
            float c6 = p[0], c12 = p[1], coulomb;
            if (kind == Kind::Pair14Charges) c6 = p[3], c12 = from[1].x; // behind fqq, qi, qj
            pair14(c6, c12, d.charge[row], r2, v, coulomb, s);
            if (Energies) sum.coulomb += coulomb;
        }
        else if (!bond(kind, p, r2, v, s)) sum.flags = 1;
        const Vec<float> f = onGrid(s * dx);
        addForce(st.f, slot.x, f), addForce(st.f, slot.y, -f);
        if (Virial) addVirial(sum.vir, dx, f);
        if (Energies) sum.energy += v;
    }
    else if (q.beads == 3)
    {
        const uint4      mid = st.p[slot.y];
        const Vec<float> a = apart(st.p[slot.x], mid), b = apart(st.p[slot.z], mid);
        Vec<float>       fa, fb;
        const float      v = angle(kind, p, a, b, fa, fb);
        fa = onGrid(fa), fb = onGrid(fb); // the bead between them gets the rest, so no momentum is lost
        addForce(st.f, slot.x, fa), addForce(st.f, slot.z, fb), addForce(st.f, slot.y, -(fa + fb));
        if (Virial) addVirial(sum.vir, a, fa), addVirial(sum.vir, b, fb);
        if (Energies) sum.energy += v;
    }
    else if (q.beads == 4)
    {
        if (isPowerSeries(kind) || kind == Kind::CombinedBendingTorsion) take(1); // six numbers
        const uint4      p1 = st.p[slot.y], p2 = st.p[slot.z];
        const Vec<float> a = apart(st.p[slot.x], p1), b = apart(p2, p1), c = apart(p2, st.p[slot.w]);
        Vec<float>       f[4];
        const float      v = dihedral(kind, p, a, b, c, f);
        f[0] = onGrid(f[0]), f[2] = onGrid(f[2]), f[3] = onGrid(f[3]);
        addForce(st.f, slot.x, f[0]), addForce(st.f, slot.y, -(f[0] + f[2] + f[3])), addForce(st.f, slot.z, f[2]), addForce(st.f, slot.w, f[3]);
        if (Virial) addVirial(sum.vir, a, f[0]), addVirial(sum.vir, b, f[2]), addVirial(sum.vir, b - c, f[3]);
        if (Energies) sum.energy += v;
    }
    else
    {
        take(1), take(2);
        Vec<float>  f;
        const float v = restrain(kind, p, xyz(st.x[slot.x]), cell, Virial, f, sum.vir);
        addForce(st.f, slot.x, f);
        if (Energies) sum.energy += v;
    }
}

constexpr int kTermBlock = 128;
// Blocks 0 to blocks - 1 do the terms, those behind them the sums for the centres of the pull groups, which only read positions.
template<bool Tilted, bool Virial, bool Energies>
__global__ void __launch_bounds__(kTermBlock) termsKernel(const State st, const Step k, const TermDev d, const PullDev pull, const int blocks)
{
    if (int(blockIdx.x) >= blocks)
    {
        sumOfChunk<kTermBlock>(pull, st, k, int(blockIdx.x) - blocks);
        return;
    }
    const int         lane = int(threadIdx.x) & 31, warp = int(blockIdx.x) * (kTermBlock / 32) + (int(threadIdx.x) >> 5), warps = blocks * (kTermBlock / 32);
    const float3      len = edges(st.box), step = make_float3(len.x * 0x1p-32f, len.y * 0x1p-32f, len.z * 0x1p-32f);
    const Cell<float> cell = cellOf(st);
    TermSums          sum  = {};
    int               at   = -1; // energy that sum.energy belongs to
    const auto        book = [&]() {
        const double v = double(warpSum(sum.energy)), c = double(warpSum(sum.coulomb));
        if (lane == 0) addExactly(&st.acc->energy[at], v);
        if (lane == 0 && at == kEnLj14) addExactly(&st.acc->energy[kEnCoul14], c);
        sum.energy = sum.coulomb = 0.0f;
    };
    for (int n = warp; n < d.n; n += warps)
    {
        const TermBundle q = d.bundles[n];
        if (Energies && q.energy != at)
        {
            if (at >= 0) book();
            at = q.energy;
        }
        if (lane < q.count) oneTerm<Tilted, Virial, Energies>(d, q, q.first + lane, st, step, cell, sum);
    }
    if (Energies && at >= 0) book();
    if (sum.flags) atomicOr(&st.acc->flags, uint32_t(kGeometry));
    if (Virial) blockSum<6, kTermBlock>(sum.vir, [&](int n, float s) { addExactly(&st.acc->sums.virialForces[n], double(s)); });
}
#endif // __CUDACC__

} // namespace kira

// ---------------------------------------------------------------------------------------------------------- the part
class Terms
{
public:
    Terms(const System& s, const Card& card)
    {
        const kira::TermPlan terms = kira::planTerms(s);
        const kira::SitePlan sites = kira::planSites(s);
        pullPlan_                  = kira::pullPlan(s);
        terms_.upload(arrays_, terms), sites_.upload(arrays_, sites), sites_.uploadSums(arrays_, sites);
        if (s.pull) pull_.upload(arrays_, pullPlan_);
        const std::size_t rows = slots_.add(terms.beads), parents = slots_.add(sites.beads), pulled = slots_.add(pullPlan_.beads), targets = slots_.add(pullPlan_.target), shared = slots_.add(sites.shared);
        slots_.upload(arrays_);
        terms_.slots = reinterpret_cast<const int4*>(slots_.at(rows)), sites_.slots = slots_.at(parents), pull_.slots = slots_.at(pulled), pull_.targets = slots_.at(targets), sites_.sharedSlots = slots_.at(shared);
        termBlocks_ = kira::blocksFor(terms.bundles.size(), kira::kTermBlock / 32, 16 * std::max(1, card.sms));
        siteBlocks_ = kira::blocksFor(std::size_t(sites_.groups), 128, 16 * std::max(1, card.sms));
        pullBlocks_ = std::max(1, kira::blocksFor(pullPlan_.target.size(), kira::kPullBlock, 2 * std::max(1, card.sms)));
        path_       = "terms=" + std::to_string(terms.type.size()) + " sites=" + std::to_string(sites.rows.size()) + (sites.shared.empty() ? "" : " shared-parents=" + std::to_string(sites.shared.size()));
        if (s.pull) path_ += " pull=" + std::to_string(pullPlan_.coords.size());
        if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("the bonded terms didn't get to the device");
    }
    void remap(cudaStream_t q, const State& st) { slots_.remap(q, st); }
    void forces(cudaStream_t q, const State& st, const Step& k)
    {
        if (termBlocks_ + pull_.nChunks == 0) return;
        if (st.tilted) launchTerms<true>(q, st, k);
        else launchTerms<false>(q, st, k);
    }
    void pull(cudaStream_t q, const State& st, const Step& k)
    {
        if (pull_.nCoords == 0) return;
        if (pull_.nCylinderChunks) kira::cylinderKernel<><<<pull_.nCylinderChunks, kira::kPullBlock, 0, q>>>(st, k, pull_);
        kira::pullKernel<><<<pullBlocks_, kira::kPullBlock, 0, q>>>(st, k, pull_);
    }
    void spread(cudaStream_t q, const State& st, const Step& k)
    {
        if (sites_.groups == 0) return;
        if (k.couple.pressure && k.output) kira::spreadSitesKernel<true, true><<<siteBlocks_, 128, 0, q>>>(st, sites_);
        else if (k.couple.pressure) kira::spreadSitesKernel<true, false><<<siteBlocks_, 128, 0, q>>>(st, sites_);
        else if (k.output) kira::spreadSitesKernel<false, true><<<siteBlocks_, 128, 0, q>>>(st, sites_);
        else kira::spreadSitesKernel<false, false><<<siteBlocks_, 128, 0, q>>>(st, sites_);
        if (sites_.shared) kira::sharedParentsKernel<><<<kira::blocksFor(std::size_t(sites_.shared), 128, 1024), 128, 0, q>>>(st, sites_);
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
    void launchTerms(cudaStream_t q, const State& st, const Step& k)
    {
        const int blocks = termBlocks_ + pull_.nChunks;
        if (k.energies) kira::termsKernel<Tilted, true, true><<<blocks, kira::kTermBlock, 0, q>>>(st, k, terms_, pull_, termBlocks_);
        else if (k.couple.pressure) kira::termsKernel<Tilted, true, false><<<blocks, kira::kTermBlock, 0, q>>>(st, k, terms_, pull_, termBlocks_);
        else kira::termsKernel<Tilted, false, false><<<blocks, kira::kTermBlock, 0, q>>>(st, k, terms_, pull_, termBlocks_);
    }
    double* place(int64_t step) const { return pull_.rows + std::size_t((step % kPullRows + kPullRows) % kPullRows) * std::size_t(pull_.values); }

    kira::Arrays    arrays_;
    kira::SlotTable slots_;
    kira::TermDev   terms_{};
    kira::SiteDev   sites_{};
    kira::PullDev   pull_{};
    kira::PullPlan  pullPlan_;
    int             termBlocks_ = 0, siteBlocks_ = 0, pullBlocks_ = 0;
    std::string     path_;
};

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_KIRA_V79_TERMS_CUH
