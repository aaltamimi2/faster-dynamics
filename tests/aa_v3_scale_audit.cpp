// AA-v3 safety audit on the CPU (ORION): schedule, order of launches, and later index sizes up to 2^21 atoms. No GPU, no nvcc.
//   g++ -std=c++17 -O2 -Wall -Wextra -fsanitize=undefined -fno-sanitize-recover=all -Isrc tests/aa_v3_scale_audit.cpp -o audit && ./audit
#include "aa_v3_parts.cuh"

#include "neon_epoch_scheduler.hpp"

#include <cstdio>
#include <cstring>
#include <random>
#include <set>

using namespace gmx5x::aa;
using namespace gmx5x::aa::v3;

static int g_failed = 0;
#define EXPECT(cond, ...)                                    \
    do                                                       \
    {                                                        \
        if (!(cond))                                         \
        {                                                    \
            if (++g_failed <= 20)                            \
            {                                                \
                std::printf("  FAIL line %d: ", __LINE__);   \
                std::printf(__VA_ARGS__);                    \
                std::printf("\n");                           \
            }                                                \
        }                                                    \
    } while (0)

// ------------------------------------------------------------------------------------------------ 1. schedule against stock's rules
// The sealed scheduler of AA-V2 follows mdrun step by step. V3 may do less (no energies that nobody reads), but never at another step.
static AaRun someRun(std::mt19937& rng)
{
    const auto pick = [&](std::initializer_list<int> v) { return *(v.begin() + rng() % v.size()); };
    AaRun      r;
    r.initStep         = pick({ 0, 0, 1, 7, 500, 1000000 });
    r.nsteps           = pick({ 0, 1, 2, 9, 10, 57, 400, 1234, 3000 });
    r.nstcalcenergy    = pick({ 1, 10, 50, 100, 100 });
    r.nstenergy        = pick({ 0, 1, 10, 100, 1000, 500 });
    r.nstlog           = pick({ 0, 100, 1000, 777 });
    r.nsttcouple       = pick({ 1, 5, 10, 10, 20, 25 });
    r.nstpcouple       = pick({ 1, 5, 10, 10, 20, 100 });
    r.nstcomm          = pick({ 0, 1, 10, 100, 100, 33 });
    r.nPme             = pick({ 1, 1, 2 });
    r.pressureCoupling = rng() % 2;
    return r;
}

static void auditSchedule()
{
    std::mt19937 rng(1);
    int64_t      steps = 0;
    size_t       most  = 0;
    for (int trial = 0; trial < 3000; ++trial)
    {
        const AaRun r = someRun(rng);
        AaGroups    g;
        g.nTc = 1 + int(rng() % 3), g.nCom = int(rng() % 3);
        const bool thermostat = rng() % 3 != 0;
        for (int n = 0; n < g.nTc; ++n) g.nrdf[n] = 1000.0, g.refT[n] = 300.0, g.tauT[n] = thermostat ? 1.0 : -1.0;
        const std::vector<int> outputs = { int(rng() % 2) * 1000, int(rng() % 2) * 250 };
        const AaSchedule       plan(r, g, 5, 10, outputs);

        gmx5x::ScheduleConfig c;
        c.nsttcouple = r.nsttcouple, c.nstpcouple = r.nstpcouple, c.nstcomm = r.nstcomm, c.nstcalcenergy = r.nstcalcenergy;
        c.nstenergy = r.nstenergy, c.nstlog = r.nstlog, c.initStep = r.initStep, c.nsteps = r.nsteps;
        c.useTCouple = thermostat, c.usePCouple = r.pressureCoupling, c.useStopCM = g.nCom > 0 && r.nstcomm > 0;

        const int64_t first = plan.firstStep(), last = plan.lastStep();
        for (int64_t s = first; s <= last; ++s, ++steps)
        {
            const AaStepV3         k = plan.at(s);
            const gmx5x::StepFlags f = gmx5x::computeStepFlags(c, s, s - first);
            EXPECT(k.pressure == f.doPC, "pressure coupling at step %ld", long(s));
            EXPECT(k.scaleV == f.doTC, "thermostat at step %ld", long(s));
            EXPECT(k.stopCom == f.bStopCM, "COM removal at step %ld", long(s));
            EXPECT(k.record == (f.doEne || f.doLog || s == first), "record at step %ld", long(s));
            EXPECT(!k.energies || f.bCalcVir || s == first, "energies at step %ld, stock has none", long(s));
            EXPECT(!(k.record || k.pressure) || (k.energies && k.kinetic), "step %ld needs energies", long(s));
            // both half steps for the pressure, also where mdrun takes an older one (periods that are no multiples of each other)
            if ((k.record || k.pressure) && s > first) EXPECT(plan.at(s - 1).kinetic, "kinetic energy missing before step %ld", long(s));
            // the thermostat needs the kinetic energy and the tail of the step before
            if (k.scaleV && s > first) EXPECT(plan.at(s - 1).kinetic && plan.at(s - 1).tail(), "no kinetic energy for the thermostat of step %ld", long(s));
            EXPECT(k.virial == (k.energies && !k.record), "virial without energies at step %ld", long(s));
            EXPECT(k.meshWeight == float(r.nPme == 1 ? 1 : s % 2 == 0 ? 2 : 0), "mesh weight at step %ld", long(s));
            EXPECT(k.mesh == (k.meshWeight != 0.0f || k.energies), "mesh at step %ld", long(s));
            EXPECT(k.check == (s % 5 == 0) && k.rebuild == (s % 10 == 0), "list check at step %ld", long(s));
        }
        // Segments: every step once, equal keys mean equal steps, few keys
        std::map<std::string, std::vector<AaStepV3>> seen;
        for (int64_t s = first; s <= last;)
        {
            const int n = plan.segment(s, last + 1);
            EXPECT(n >= 1 && n <= AaSchedule::kMaxSegment && s + n <= last + 1, "segment of %d steps at %ld", n, long(s));
            if (n < 1) break;
            std::vector<AaStepV3> all;
            for (int i = 0; i < n; ++i) all.push_back(plan.at(s + i));
            const auto at = seen.emplace(plan.key(s, n), all);
            if (!at.second)
            {
                EXPECT(at.first->second.size() == all.size(), "same key, other length");
                for (int i = 0; i < n; ++i)
                {
                    const AaStepV3 a = at.first->second[size_t(i)], b = all[size_t(i)];
                    EXPECT(a.check == b.check && a.rebuild == b.rebuild && a.energies == b.energies && a.virial == b.virial && a.mesh == b.mesh && a.meshWeight == b.meshWeight && a.scaleV == b.scaleV
                               && a.kinetic == b.kinetic && a.stopCom == b.stopCom && a.pressure == b.pressure && a.record == b.record,
                           "two different segments have the same key");
                }
            }
            s += n;
        }
        most = std::max(most, seen.size());
    }
    // the usual settings
    AaRun r;
    r.nsteps = 1000000, r.nstenergy = 1000, r.nstlog = 1000, r.nstcomm = 100, r.pressureCoupling = true;
    AaGroups g;
    g.nTc = 2, g.nrdf[0] = g.nrdf[1] = 1e5, g.tauT[0] = g.tauT[1] = 1.0;
    const AaSchedule      plan(r, g, 5, 10, { 5000, 0 });
    std::set<std::string> keys;
    int                   launches = 0, tails = 0;
    for (int64_t s = 0; s < 100000; s += plan.segment(s, 100000)) keys.insert(plan.key(s, plan.segment(s, 100000)));
    for (int64_t s = 1000; s < 2000; ++s) launches += 6 + plan.at(s).check + 4 * plan.at(s).rebuild + 2 * plan.at(s).tail(), tails += plan.at(s).tail();
    std::printf("  schedule: %ld steps of 3000 random runs, at most %zu graphs in a run; usual NPT run: graphs of %d steps, %zu different ones, %d tails in 1000 steps\n",
                long(steps), most, plan.segmentBase(), keys.size(), tails);
    EXPECT(keys.size() <= 4, "%zu graphs for the usual settings", keys.size());
}

// ------------------------------------------------------------------------------------------------ 2. order of launches, one chain
// The tables of the lanes by name
static const AaLaunchInfo* launch(const char* name)
{
    const auto in = [&](const auto& table) -> const AaLaunchInfo* {
        for (const AaLaunchInfo& l : table)
            if (std::string(l.name) == name) return &l;
        return nullptr;
    };
    for (const AaLaunchInfo* l : { in(kAaNbLaunches), in(kBondedLaunches), in(kPmeLaunches), in(kUpdateLaunches), in(kStepLaunches), in(kCouplingLaunches) })
        if (l) return l;
    throw std::runtime_error(std::string("no lane has a launch ") + name);
}

// May a and b run at the same time?
static bool independent(const AaLaunchInfo& a, const AaLaunchInfo& b)
{
    const auto touches = [](const AaLaunchInfo& w, const AaLaunchInfo& o) { return (w.writes & (o.reads | o.adds | o.writes)) != 0 || (w.adds & o.reads) != 0; };
    return !touches(a, b) && !touches(b, a);
}

struct Recorder
{
    struct Launch
    {
        std::vector<const AaLaunchInfo*> parts;    // side by side
        bool                             energies;
        bool                             phases = false; // from the second part on, each one waits for the one before it (AaPmePhases)
    };
    std::vector<Launch> chain;
    bool                coupled = false; // constraints outside of stars
    bool                joint   = false; // plain steps have the mesh inside the launch of the pair forces
    void add(const AaStepV3& k, std::initializer_list<const char*> names)
    {
        Launch l{ {}, k.energies };
        for (const char* n : names) l.parts.push_back(launch(n));
        chain.push_back(l);
    }
    // as in the lanes' enqueue functions
    void launchLists(const AaStepV3& k)
    {
        if (k.check) add(k, { "nb skin" });
        if (k.rebuild) add(k, { "nb plan" }), add(k, { "nb sort" }), add(k, { "nb search" });
        add(k, { "nb prune" });
    }
    bool meshIsInside(const AaStepV3& k) const { return joint && k.mesh && !k.energies; }
    void launchPairs(const AaStepV3& k)
    {
        if (meshIsInside(k)) add(k, { "nb forces", "pme forward", "pme lines", "pme backward" }), chain.back().phases = true;
        else add(k, { "nb forces" });
    }
    void launchBonded(const AaStepV3& k)
    {
        if (k.mesh) add(k, { "bonded", "pme locate (guest)" });
        else add(k, { "bonded" });
    }
    void launchMesh(const AaStepV3& k)
    {
        if (meshIsInside(k)) return;
        add(k, { "pme forward" }), add(k, { "pme lines" }), add(k, { "pme backward" });
        if (k.energies) add(k, { "pme store" });
    }
    void launchUpdate(const AaStepV3& k)
    {
        if (coupled) add(k, { "coupled constraints" });
        add(k, { "update" });
    }
    void launchTail(const AaStepV3& k, bool) { add(k, { "tail" }); }
    void launchMove(const AaStepV3& k) { add(k, { "move" }); }
};

static void auditOrder()
{
    AaRun r;
    r.nsteps = 2000, r.nstenergy = 500, r.nstcomm = 100, r.pressureCoupling = true;
    AaGroups g;
    g.nrdf[0] = 1e5, g.tauT[0] = 1.0;
    int most = 0;
    for (int variant = 0; variant < 8; ++variant)
    {
        r.nPme = 1 + variant % 2;
        const AaSchedule plan(r, g, 5, 10, {});
        // written before the first launch: state and first list by start(), sums zeroed at allocation
        uint32_t have = kBufSolX | kBufWatX | kBufSolV | kBufWatV | kBufSolFNb | kBufWatFNb | kBufLists | kBufBox | kBufCouple | kBufAcc | kBufSkin;
        for (int64_t s = 0; s <= 2000; ++s)
        {
            const AaStepV3 k = plan.at(s);
            Recorder       c;
            c.coupled = variant & 2, c.joint = variant & 4;
            aaRunStep(k, plan.scalesV(s + 1), c);
            uint32_t fresh = 0; // written in this step
            for (const auto& l : c.chain)
            {
                for (size_t a = 0; a < (l.phases ? 1 : l.parts.size()); ++a)
                {
                    for (size_t b = a + 1; b < l.parts.size(); ++b)
                        EXPECT(independent(*l.parts[a], *l.parts[b]), "%s and %s can't share a launch", l.parts[a]->name, l.parts[b]->name);
                }
                for (const AaLaunchInfo* p : l.parts)
                {
                    uint32_t reads = p->reads;
                    if (!k.mesh && (p == launch("update") || p == launch("coupled constraints"))) reads &= ~uint32_t(kBufPot); // AaNoMesh
                    EXPECT((reads & ~have) == 0, "%s reads what nobody has written (%x) at step %ld", p->name, reads & ~have, long(s));
                    // PME data must come from this step
                    const uint32_t mesh = kBufCharge | kBufSpec | kBufPot;
                    EXPECT((reads & mesh & ~fresh) == 0, "%s reads PME data of an old step at step %ld", p->name, long(s));
                    if (l.phases) have |= p->writes | p->adds, fresh |= p->writes;
                }
                for (const AaLaunchInfo* p : l.parts) have |= p->writes | p->adds, fresh |= p->writes;
            }
            if (!k.check && !k.tail() && k.mesh) EXPECT(c.chain.size() == size_t((c.joint ? 3 : 6) + c.coupled), "%zu launches in a plain PME step", c.chain.size());
            most = std::max(most, int(c.chain.size()));
        }
    }
    // The two mistakes that this test has to find
    EXPECT(!independent(*launch("pme locate (guest)"), *launch("update")), "the test is blind: locate beside the update");
    EXPECT(!independent(*launch("tail"), *launch("nb forces")), "the test is blind: tail beside pair forces");
    EXPECT(!independent(*launch("pme forward"), *launch("pme lines")), "the test is blind: phases of the mesh that don't wait");
    EXPECT(independent(*launch("nb forces"), *launch("bonded")), "pair forces and bonded terms may share a launch");
    std::printf("  order: 6 launches in a plain PME step, 3 with the mesh inside the pair forces, at most %d; every buffer is written before it is read; guests are independent\n", most);
}

// ------------------------------------------------------------------------------------------------ 3. the tail
struct CountingCoupling
{
    static void step(const gmx5x::CouplingParams&, const AaDispCorr&, const AaStepV3& k, gmx5x::CouplingState& cs, AaAccumulatorsV3& acc, AaBoxState& box, AaMove&)
    {
        for (int d = 0; d < 3; ++d) cs.lastBox[d] = cs.box[d];
        if (k.pressure) cs.box[0] += 1.0, box.box.x = float(cs.box[0]);
        cs.ekinh[0][0] = double(cs.currentStep);
        acc.base.overflowFlags |= 1 << 20;
    }
    static void nextLambda(const gmx5x::CouplingParams&, gmx5x::CouplingState& cs, int64_t step) { cs.lambda[0] = float(step), cs.thermIntegral[0] += 1.0; }
};

static void auditTail()
{
    AaRun r;
    r.nsteps = 500, r.nstenergy = 100, r.nstlog = 0, r.nstcomm = 50, r.pressureCoupling = true;
    AaGroups g;
    g.nrdf[0] = 1e5, g.tauT[0] = 1.0;
    const AaSchedule      plan(r, g, 5, 10, {});
    AaTailParams          p{};
    gmx5x::CouplingState  cs{};
    gmx5x::initCouplingState(cs, 5.0, 6.0, 7.0, 1, 0);
    AaAccumulatorsV3 acc{};
    AaBoxState       box{};
    AaMove           move{};
    p.ringSize = 4;
    std::vector<AaRecordV3> ring(4);
    int64_t                 records = 0, scaled = 0;
    double                  boxNow = 5.0;
    for (int64_t s = 0; s <= 500; ++s)
    {
        const AaStepV3 k = plan.at(s);
        // the energies are zero in front of every step that sums them
        for (double e : acc.base.energy) EXPECT(e == 0.0, "old energies at step %ld", long(s));
        for (double e : acc.extra) EXPECT(e == 0.0, "old energies at step %ld", long(s));
        EXPECT(cs.currentStep == s, "step counter %ld at step %ld", long(cs.currentStep), long(s));
        if (k.scaleV) EXPECT(cs.lambda[0] == float(s), "thermostat of step %ld belongs to step %g", long(s), double(cs.lambda[0]));
        scaled += k.scaleV;
        if (k.energies)
        {
            for (int n = 0; n < kEnerCount; ++n) acc.base.energy[n] = double(s) + n;
            for (int n = 0; n < kExtraCount; ++n) acc.extra[n] = double(s) - n;
            acc.base.virialForce[3] = acc.base.virialPme[4] = acc.base.virialConstraint[5] = double(s);
        }
        if (!k.tail()) { ++cs.currentStep; continue; }
        const int64_t before = records;
        aaTail<CountingCoupling>(k, plan.scalesV(s + 1), p, cs, acc, box, move, ring.data(), records);
        EXPECT(records == before + k.record, "record at step %ld", long(s));
        if (k.record)
        {
            const AaRecordV3& q = ring[size_t(before % 4)];
            EXPECT(q.step == s && q.energy[kEnerLjSr] == double(s) && q.extra[7] == double(s) - 7 && q.virialConstraint[5] == double(s), "wrong record at step %ld", long(s));
            EXPECT(q.box[0] == boxNow, "the record of step %ld has the box after scaling", long(s));
            EXPECT(q.thermIntegral[0] == double(scaled), "the record of step %ld has the thermostat of the next step", long(s));
        }
        if (k.pressure) boxNow += 1.0;
    }
    EXPECT(acc.base.overflowFlags == 1 << 20, "flags have to survive");
    std::printf("  tail: %ld records, %ld thermostat steps, counter, box and sums right at 501 steps\n", long(records), long(scaled));
}

// ------------------------------------------------------------------------------------------------ 4. thermodynamics and output order
static void auditThermo()
{
    AaSystem s;
    s.nWaters = 3, s.nSolute = 2, s.water.sites = 4, s.water.a = 0.1f, s.water.mO = 16.0f, s.water.mH = 1.0f;
    s.solMass = { 12.0f, 23.0f };
    s.groups.nTc = 2, s.groups.nrdf[0] = 3.0, s.groups.nrdf[1] = 5.0;
    s.dispCorr = { -1.0, -64.0, -500.0 };
    AaRecordV3 r{};
    r.box[0] = r.box[1] = r.box[2] = 2.0;
    r.energy[kEnerLjSr] = 5.0, r.extra[kExtraCmap] = 2.0;
    for (int c = 0; c < 3; ++c) r.ekinh[0][c] = 2.0, r.ekinhOld[0][c] = 4.0, r.ekinh[1][c] = r.ekinhOld[1][c] = 1.0, r.virialForce[c] = 0.5;
    r.thermIntegral[1] = 0.25, r.barosIntegral = 0.5;
    const AaThermo t = aaThermo(r, s, aaTotalMass(s));
    EXPECT(std::abs(t.potential - (5.0 + 2.0 - 1.0 - 8.0)) < 1e-12, "potential %g", t.potential);
    EXPECT(std::abs(t.kinetic - 12.0) < 1e-12 && std::abs(t.conserved - (t.potential + 12.0 + 0.75)) < 1e-12, "kinetic %g", t.kinetic);
    EXPECT(std::abs(t.temperature - 24.0 / (8.0 * gmx5x::c_boltz)) < 1e-9 && std::abs(t.groupT[0] - 18.0 / (3.0 * gmx5x::c_boltz)) < 1e-9, "temperature");
    EXPECT(std::abs(t.pressure - (2.0 * (4.0 - 0.5) / 8.0 * gmx5x::c_presfac - 500.0 / 64.0)) < 1e-9, "pressure %g", t.pressure);
    // input order: water 1, ion, water 0, water 2, ion; on the device the waters are shuffled
    s.inputAtom.resize(14);
    const int solAt[2] = { 4, 13 }, watAt[3] = { 0, 5, 9 };
    for (int i = 0; i < 2; ++i) s.inputAtom[size_t(i)] = solAt[i];
    for (int w = 0; w < 3; ++w)
    {
        for (int k = 0; k < 4; ++k) s.inputAtom[size_t(2 + 4 * w + k)] = watAt[w] + k;
    }
    const auto tag = [](float v) { return make_float4(v, v + 0.25f, v + 0.5f, 9.0f); };
    const std::vector<float4> sol = { tag(4), tag(13) }, o = { tag(9), tag(0), tag(5) }, h1 = { tag(10), tag(1), tag(6) }, h2 = { tag(11), tag(2), tag(7) };
    const int                 order[3] = { 2, 0, 1 };
    std::vector<float>        x;
    aaToInput(s, sol.data(), o.data(), h1.data(), h2.data(), order, AaFrameKind::Positions, x);
    for (int a = 0; a < 14; ++a)
    {
        const bool  m = a == 3 || a == 8 || a == 12;
        const float want = m ? float(a - 3) + 0.1f * 3.0f : float(a);
        EXPECT(std::abs(x[size_t(3 * a)] - want) < 1e-5f && std::abs(x[size_t(3 * a + 2)] - want - 0.5f) < 1e-5f, "atom %d at %g", a, double(x[size_t(3 * a)]));
    }
    aaToInput(s, sol.data(), o.data(), h1.data(), h2.data(), order, AaFrameKind::Velocities, x);
    EXPECT(x[9] == 0.0f && x[3 * 13] == 13.0f, "velocities");
    std::printf("  thermodynamics and output order with 4-site water: right\n");
}

int main()
{
    std::printf("AA-v3 audit, contract version %d\n", kContractVersion);
    auditSchedule();
    auditOrder();
    auditTail();
    auditThermo();
    if (g_failed) std::printf("FAIL (%d)\n", g_failed);
    else std::printf("PASS\n");
    return g_failed != 0;
}
