// CG-V79: the step loop "universal" (ORION). It puts the launches of ATLAS, KIRA and SOLIS in order: one stream, one chain (contract, section 6).
//
//   Schedule   what each step has to do, and which steps go into one graph                 host
//   Loop       plans, arrays, graphs, frames, records; goes back and plans anew by itself   nvcc
//
// Loop<Parts>: Parts names the classes of the other lanes, so tests can put a stand-in in the place of any of them:
//   struct Parts { using PairPlan, Pairs, Mesh, Terms, Update;  static ChargePlan planCharges(...);  static PairPlan planPairs(...);  static int partners(...);  static std::vector<Limit> asks(...); };
#ifndef GMX5X_ORION_V79_LOOP_CUH
#define GMX5X_ORION_V79_LOOP_CUH

#include "orion_v79_bias.cuh"
#include "orion_v79_cards.cuh"
#include "orion_v79_plans.hpp"
#include "orion_v79_state.cuh"
#include "orion_v79_turns.hpp"
#include "solis_v79_coupling.cuh"
#include "solis_v79_move.cuh"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace gmx5x
{
namespace v79
{

// ==================================================================================================== schedule of a run
// For tests: GMX5X_SEARCH=N orders the beads anew every N steps, or as soon after that as the inner lists end. Never less often than planned, so the lists' radii are always enough.
inline int searchEvery(int planned, int renew)
{
    static const char* set = std::getenv("GMX5X_SEARCH");
    const int          n   = set ? std::atoi(set) : 0;
    return n > 0 && renew > 0 ? std::min(planned, (n + renew - 1) / renew * renew) : planned;
}

// Steps first .. last inclusive, periods counted from step 0 of the simulation, as mdrun does it.
class Schedule
{
public:
    static constexpr int kLongest = 128; // steps in one graph

    Schedule() = default;
    // fresh: a new run. It has energies at its first step too; a run from a checkpoint only where the uninterrupted run has them.
    Schedule(const Periods& p, const CouplingSettings& c, int renew, int renewCharges, int search, bool fresh)
        : p_(p), c_(c), renew_(renew), renewCharges_(renewCharges > 0 ? renewCharges : search), search_(search), fresh_(fresh)
    {
        demand(renew > 0 && search > 0 && search % renew == 0 && renewCharges_ % renew == 0 && search <= kLongest, "plan", "the lists have impossible periods");
        // Every epoch starts with a new order. The longer it is, the fewer launches; the better it divides the periods of the run, the fewer different graphs.
        int64_t often = search, seldom = 0;
        for (int n : { c.nsttcouple, c.barostat == Barostat::None ? 0 : c.nstpcouple })
            if (n > 0 && std::lcm(often, int64_t(n)) <= kLongest) often = std::lcm(often, int64_t(n));
        for (int n : { p.energyCalc, p.energyOut, p.log, c.nCom > 0 ? c.nstcomm : 0, p.xOut, p.vOut, p.fOut, p.xtc }) seldom = std::gcd(seldom, int64_t(std::max(0, n)));
        for (int64_t d : { often, int64_t(search) })
            for (int64_t m = d; m <= kLongest && base_ == 0; m += d)
                if (seldom % (kLongest / d * d + d - m) == 0) base_ = int(kLongest / d * d + d - m); // the longest one first
        if (base_ == 0) base_ = int(kLongest / often * often);
    }

    int64_t first() const { return p_.initStep; }
    int64_t last() const { return std::min(end_, p_.nsteps < 0 ? INT64_MAX / 4 : p_.initStep + p_.nsteps); }
    void    endAt(int64_t last) { end_ = last; } // earlier than the run input says
    int     base() const { return base_; }

    static bool due(int64_t step, int every) { return every > 0 && step % every == 0; }
    bool        recorded(int64_t step) const
    {
        return step >= first() && step <= last()
               && ((fresh_ && step == first()) || step == last() || due(step, p_.energyCalc) || due(step, p_.energyOut) || due(step, p_.log));
    }

    // checkpoint: a checkpoint will be written in front of this step. Stock's holds the kinetic energies of the half step before it.
    // energies: this step needs them, whether it is a step of the energy file or not.
    Step at(int64_t step, int64_t checkpoint = -1, bool energies = false) const
    {
        const bool         now    = energies || recorded(step);
        const CouplingStep before = couplingStep(c_, step - 1, false, false);
        Step               k;
        k.couple   = couplingStep(c_, step, now, recorded(step + 1) || step + 1 == checkpoint);
        k.search   = due(step, search_);
        k.renew    = due(step, renew_);
        k.renewCharges = (step % search_) % renewCharges_ == 0; // counted from the last search, by the step alone: launches from the memory of a graph pass no code of the host
        k.energies = now;
        k.scaleV   = before.thermostat;
        k.friction = before.boxSpeed;
        return k;
    }

    // Steps from `step` on that go into one graph
    int epoch(int64_t step, int64_t stop) const { return int(std::min<int64_t>(base_ - step % base_, stop - step)); }

    // Two epochs with the same key consist of the same launches with the same arguments.
    std::string key(int64_t step, int n, int64_t checkpoint) const
    {
        std::string s;
        s.reserve(std::size_t(n) * 2);
        for (int64_t t = step; t < step + n; ++t)
        {
            const Step          k = at(t, checkpoint);
            const CouplingStep& c = k.couple;
            s.push_back(char(k.search | k.renew << 1 | k.energies << 2 | k.scaleV << 3 | k.friction << 4 | c.kinetic << 5 | c.pressure << 6 | k.renewCharges << 7));
            s.push_back(char(c.stopCom | c.scaleBox << 1 | c.thermostat << 2 | c.boxSpeed << 3 | c.record << 4 | c.planar << 5));
        }
        return s;
    }

private:
    Periods          p_{};
    CouplingSettings c_{};
    int              renew_ = 1, renewCharges_ = 1, search_ = 1, base_ = 0;
    int64_t          end_   = INT64_MAX;
    bool             fresh_ = true;
};

// ============================================================================================================ stopping
inline std::string flagText(uint32_t flags)
{
    static const struct
    {
        uint32_t    bit;
        const char* text;
    } names[] = {
        { kNonFinite, "a position, force or energy is no number: the system has blown up" },
        { kConstraint, "a constraint can't be held" },
        { kGeometry, "a virtual site has no defined position, pull groups are further apart than 0.49 of the box, the reference of a pull coordinate has left its range (a distance below zero), or a FENE bond is longer than it can be" },
        { kBoxJump, "the pressure coupling would change the box by more than 10 % in one step" },
        { kFaultyCard, "this card makes errors" },
        { kOrder, "the order of the beads or charges on the card is damaged, or constraints have let go of a pair of charges, or the random numbers of the coupling belong to another step" },
        { kRoomLists, "the Lennard-Jones lists are full" },
        { kRoomCharges, "the charge lists are full" },
        { kRoomBox, "the box has become too small or too large for the lists or the mesh" },
        { kRoomOther, "a buffer is full" },
        { kLaunchOrder, "a block has waited in vain for others of the same launch" },
        { kWarnScaling, "a coupling step changed the box by more than 1 %" },
        { kWarnExcluded, "an excluded pair of charges is further apart than the cutoff" },
        { kWarnConstraint, "a constraint has turned by more than lincs-warnangle" },
        { kWarnFault, "the card has made a short fault" },
    };
    std::string s;
    for (const auto& n : names)
        if (flags & n.bit) s += (s.empty() ? "" : "; ") + std::string(n.text);
    return s.empty() ? "unknown flags " + std::to_string(flags) : s;
}

// The state in front of a step, on the host, in input order
struct HostState
{
    int64_t             step = 0;
    std::vector<float4> x, v; // w: bead word and 1 / mass
    CouplingState       coupling{};
    std::vector<std::array<double, 3>> pullCentres; // of the step before, one per pull group: pull_com_prev_step of a checkpoint. Empty unless the input asks for it
    std::vector<int64_t>               plans; // for the run that starts from this state, see orion_v79_plans.hpp. May be empty
};

inline float wordAsFloat(uint32_t w)
{
    float f;
    std::memcpy(&f, &w, 4);
    return f;
}

#ifdef __CUDACC__

#    define V79_CHECK(call)                                                                                              \
        do                                                                                                               \
        {                                                                                                                \
            const cudaError_t v79Err_ = (call);                                                                          \
            if (v79Err_ != cudaSuccess) throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(v79Err_)); \
        } while (0)

inline Card thisCard() // the active one: mdrun has chosen it (-gpu_id), otherwise the first
{
    int            device = 0;
    cudaDeviceProp p{};
    V79_CHECK(cudaGetDevice(&device));
    V79_CHECK(cudaGetDeviceProperties(&p, device));
    Card c;
    c.sms         = p.multiProcessorCount;
    c.arch        = 10 * p.major + p.minor;
    c.sharedBytes = int(p.sharedMemPerBlockOptin);
    std::size_t total = 0;
    V79_CHECK(cudaMemGetInfo(&c.memory, &total));
    return c;
}
// The turns that this process takes with the other runs with PLUMED on its card, see orion_v79_turns.hpp
inline Turns& turnsHere()
{
    static const std::string name = [] {
        const char *      set = std::getenv("GMX5X_TURNS"), *seen = std::getenv("CUDA_VISIBLE_DEVICES");
        const std::string way = set ? set : "1";
        if (way == "0") return std::string();
        if (way != "1") return way;
        if (seen && std::strncmp(seen, "MIG", 3) == 0) return std::string(); // a part of a card doesn't share its time with the other parts
#    ifdef CUDA_ON_CPU
        return std::string(); // only with a name: tests that run at the same time have nothing in common
#    else
        int            device = 0;
        cudaDeviceProp p{};
        if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&p, device) != cudaSuccess || std::strstr(p.name, "MIG")) return std::string();
        std::string id;
        for (const char c : p.uuid.bytes) id += "0123456789abcdef"[(c >> 4) & 15], id += "0123456789abcdef"[c & 15];
        return id;
#    endif
    }();
    static Turns turns(name);
    return turns;
}

// ============================================================================================================== kernels
constexpr int kMoveThreads = 256;

struct LoopState
{
    int64_t epochStart = 0; // number of the first step of the graph that runs
    int64_t records    = 0; // written since the start of the program
};
struct Kept // what belongs to x and v of the last search step without a flag
{
    CouplingState coupling;
    int64_t       step;
    int64_t       records; // written before this step
    uint32_t      flags;   // warnings
    int           constraintWarnings;
};

// The bead in slot i, or -1 if the two tables of the order don't agree there. If they agree in all slots, every bead has exactly one.
__device__ __forceinline__ int beadIn(const State& st, int i)
{
    const int bead = st.inputOfSlot[i];
    return bead >= 0 && bead < st.n && st.slotOfInput[bead] == i ? bead : -1;
}
// For a slot without a bead; not if a flag is up that would explain it
__device__ __forceinline__ void wrongOrder(const State& st)
{
    if (!(st.acc->flags & (kFlagsStop | kFlagsRoom))) atomicOr(&st.acc->flags, uint32_t(kOrder));
}
// The largest component of a force as the bits of a float: larger numbers have larger bits. Only while steps are repeated, see largestForce()
template<int = 0>
__global__ void __launch_bounds__(kMoveThreads) largestForceKernel(const State st, unsigned* __restrict__ largest)
{
    const int i = blockIdx.x * kMoveThreads + threadIdx.x;
    float     m = 0.0f;
    if (i < st.n)
    {
        const float4 f = st.f[i];
        const float  x = fabsf(f.x), y = fabsf(f.y), z = fabsf(f.z);
        m = x + y + z < FLT_MAX ? fmaxf(x, fmaxf(y, z)) : FLT_MAX;
    }
    for (int o = 16; o; o /= 2) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    if (threadIdx.x % 32 == 0) atomicMax(largest, __float_as_uint(m));
}
// Is every bead near the box, and is the order still right? In front of scatterKernel, which overwrites the state that the loop goes back to, so all flags have to
// be up before it, and in front of whatever the host reads.
template<int = 0>
__global__ void __launch_bounds__(kMoveThreads) checkKernel(const State st)
{
    const int i = blockIdx.x * kMoveThreads + threadIdx.x;
    if (i >= st.n || (st.acc->flags & (kFlagsStop | kFlagsRoom))) return;
    const float4 x     = st.x[i];
    float3       q     = make_float3(x.x, x.y, x.z);
    uint32_t     wrong = intoBox(q, edges(st.box), st.tilt) ? 0u : uint32_t(kNonFinite);
    if (beadIn(st, i) < 0) wrong |= kOrder;
    if (wrong) atomicOr(&st.acc->flags, wrong);
}
// Slot order to input order, with every bead put into the box. This copy is also the state that the loop goes back to, so it stays as it is once a flag is up.
template<bool Tilted>
__global__ void __launch_bounds__(kMoveThreads) scatterKernel(const State st, float4* __restrict__ xIn, float4* __restrict__ vIn, uint4* __restrict__ pIn)
{
    const int i = blockIdx.x * kMoveThreads + threadIdx.x;
    if (i >= st.n || (st.acc->flags & (kFlagsStop | kFlagsRoom))) return;
    const float4 x = st.x[i];
    float3       q = make_float3(x.x, x.y, x.z);
    if (!intoBox(q, edges(st.box), st.tilt)) return; // checkKernel has seen to it
    const int    to = st.inputOfSlot[i];
    const float4 y  = make_float4(q.x, q.y, q.z, x.w);
    xIn[to]         = y;
    vIn[to]         = st.v[i];
    pIn[to]         = pack<Tilted>(y, makePacker(st.box, st.tilt));
}
template<int = 0>
__global__ void keepKernel(const Accumulators* acc, const CouplingState* coupling, const LoopState* loop, Kept* kept, const int offset)
{
    if (threadIdx.x || (acc->flags & (kFlagsStop | kFlagsRoom))) return;
    kept->coupling = *coupling;
    kept->step     = loop->epochStart + offset;
    kept->records  = loop->records;
    kept->flags    = acc->flags;
    kept->constraintWarnings = acc->constraintWarnings;
}
// Input order to the new slot order. Also with a flag up: it's the last good state then, and the steps until the host looks go on from there. If the beads stayed where they
// were, they wouldn't fit the new tables, and everything that finds beads by them would raise flags of its own.
template<int = 0>
__global__ void __launch_bounds__(kMoveThreads) gatherKernel(const State st, const float4* __restrict__ xIn, const float4* __restrict__ vIn, const uint4* __restrict__ pIn)
{
    const int i = blockIdx.x * kMoveThreads + threadIdx.x;
    if (i >= st.n) return;
    const int from = beadIn(st, i);
    if (from < 0) return wrongOrder(st);
    st.x[i] = xIn[from];
    st.v[i] = vIn[from];
    st.p[i] = pIn[from];
}
template<int = 0>
__global__ void frameKernel(const State st, float3* __restrict__ x, float3* __restrict__ v, float3* __restrict__ f)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= st.n) return;
    const int to = beadIn(st, i);
    if (to < 0) return wrongOrder(st);
    x[to] = make_float3(st.x[i].x, st.x[i].y, st.x[i].z);
    if (v) v[to] = make_float3(st.v[i].x, st.v[i].y, st.v[i].z);
    if (f) f[to] = make_float3(st.f[i].x, st.f[i].y, st.f[i].z);
}
template<int = 0>
__global__ void advanceKernel(LoopState* loop, const int n)
{
    if (threadIdx.x == 0) loop->epochStart += n;
}

// SOLIS's launch calls this with the 32 threads of one warp (point 5 there).
struct WriteRecord
{
    Record*             ring;
    LoopState*          loop;
    const Accumulators* acc;
    double              tailE, tailEperV;
    int                 size, offset;

    __device__ void operator()(int lane, const CouplingShared& now) const
    {
        Record& r = ring[loop->records % size];
        for (int n = lane; n < kEnergies; n += 32) r.energy[n] = n == kEnDispCorr ? tailE + tailEperV / (now.box[0] * now.box[1] * now.box[2]) : acc->energy[n];
        for (int n = lane; n < kMaxTcGroups * 6; n += 32) r.kinetic[n / 6][n % 6] = 0.5 * (now.half[n] + now.halfOld[n]);
        if (lane < 9) r.virial[lane] = now.virial[lane], r.pressure[lane] = now.pressure[lane];
        if (lane < 6) r.virialConstraints[lane] = acc->sums.virialConstraints[lane];
        if (lane < kMaxTcGroups) r.thermostatWork[lane] = now.thermostatWork[lane], r.lambda[lane] = now.lambda[lane];
        if (lane < 3) r.box[lane] = now.box[lane], r.nextBox[lane] = now.nextBox[lane], r.boxVelocity[lane] = now.boxVelocity[lane];
        if (lane < 2) r.constraintSum[lane] = acc->constraintSum[lane];
        if (lane == 0)
        {
            r.step         = loop->epochStart + offset;
            r.barostatWork = now.barostatWork;
        }
        __syncwarp();
        if (lane == 0) loop->records += 1;
    }
};

// ================================================================================================================= loop
// True if a part can put work that shares a launch with other work into launches of its own: apart(), from then on, see kLaunchOrder
template<class T, class = void>
struct CanPart : std::false_type
{
};
template<class T>
struct CanPart<T, std::void_t<decltype(std::declval<T&>().apart())>> : std::true_type
{
};
// True if most of the mesh can run inside the launch of the forces between the charges, see MeshPhases. The stand-ins of the tests can't do that.
template<class P, class M, class = void>
struct CanJoin : std::false_type
{
};
// True if the forces between few charges without a mesh can be small work in the launch of the bonded terms, see Pairs::inPieces()
template<class P, class = void>
struct HasPieces : std::false_type
{
};
template<class P>
struct HasPieces<P, std::void_t<decltype(std::declval<const P&>().chargeWork(std::declval<const State&>()))>> : std::true_type
{
};
template<class P, class M>
struct CanJoin<P, M, std::void_t<decltype(std::declval<const P&>().chargeBlocks()), decltype(std::declval<const M&>().inside(std::declval<const Step&>()))>> : std::true_type
{
};
// True if a direct Ewald sum can be small work as a whole: its waves (SOLIS), and the forces between the charges with the excluded pairs (HalfWork). See Loop::sumsInPieces()
template<class P, class M, class = void>
struct CanSum : std::false_type
{
};
template<class P, class M>
struct CanSum<P, M, std::void_t<decltype(std::declval<const P&>().halfWork(std::declval<const State&>())), decltype(std::declval<const M&>().wavePieces(std::declval<const State&>()))>> : std::true_type
{
};
// Small work of several parts in one launch: blocks of kMoreBlock threads that only read positions and add forces with atomics. A part gives an object with blocks(), shared(), the
// bytes of shared memory for a block, and run(block). It runs in the first blocks of the launch of the bonded terms, or, without any, in a launch for it alone.
constexpr int kMoreBlock = 128;
template<class A, class B>
struct Both
{
    A a;
    B b;
    __host__ __device__ int         blocks() const { return a.blocks() + b.blocks(); }
    __host__ __device__ std::size_t shared() const { return a.shared() > b.shared() ? a.shared() : b.shared(); }
    __device__ __forceinline__ void run(int n) const
    {
        if (n < a.blocks()) a.run(n);
        else b.run(n - a.blocks());
    }
};
template<class More>
__global__ void __launch_bounds__(kMoreBlock, 4) moreKernel(const More more) // four blocks at a time on every multiprocessor: at most 128 registers
{
    more.run(blockIdx.x);
}
// Can the update take forces on groups of beads along, see GroupForces? The stand-in of the tests can't (KIRA)
template<class U, class = void>
struct TakesForces : std::false_type
{
};
template<class U>
struct TakesForces<U, std::void_t<decltype(std::declval<const U&>().carries(std::declval<const Step&>()))>> : std::true_type
{
};
// Does the update take the forces of State::handed and leave zeros there? Without that they would be lost, see Loop::handsOver() (SOLIS)
template<class U, class = void>
struct TakesHanded : std::false_type
{
};
template<class U>
struct TakesHanded<U, std::enable_if_t<U::kTakesHanded>> : std::true_type
{
};
// True if the parts can say whether lists that were made for a slightly different box are right for this one, too, see Loop::stays(). The stand-ins of the tests can't do that.
template<class P, class = void>
struct CanHold : std::false_type
{
};
template<class P>
struct CanHold<P, std::void_t<decltype(P::planHolds(std::declval<const System&>(), std::declval<const Frame&>(), std::declval<const typename P::PairPlan&>(), std::declval<const Card&>(), std::declval<const Room&>()))>>
    : std::true_type
{
};
// True if the launch for the beads can begin with other work: see SumsInFront
template<class Pairs, class = void>
struct CanCarry : std::false_type
{
};
template<class Pairs>
struct CanCarry<Pairs, std::void_t<decltype(std::declval<const Pairs&>().canCarry())>> : std::true_type
{
};
// True if all pair forces can share a launch, and if the update leaves zeros in f, so that this launch may come behind that of the terms: see Loop::gathers()
template<class P, class U, class = void>
struct CanGather : std::false_type
{
};
template<class P, class U>
struct CanGather<P, U, std::void_t<decltype(std::declval<const P&>().beadBlocks()), std::enable_if_t<U::kClears>>> : std::true_type
{
};
template<class T, class = void>
struct TakesMore : std::false_type
{
};
template<class T>
struct TakesMore<T, std::enable_if_t<T::kThreads == kMoreBlock>> : std::true_type
{
};
template<class Parts>
class Loop
{
public:
    using PairPlan = typename Parts::PairPlan;
    using Pairs    = typename Parts::Pairs;
    using Mesh     = typename Parts::Mesh;
    using Terms    = typename Parts::Terms;
    using Update   = typename Parts::Update;

    static constexpr int kRing = 1024;      // records on the card
    static constexpr int kPullTable = 1024; // rows of Terms::pullRows(): that of step s is s % kPullTable

    bool                                    graphs = true; // false: every launch by itself, for tests
    std::function<void(const std::string&)> log;           // one line each: new plans and why

    Loop(const System& s, const Card& card) : s_(s), card_(card), mark_(markOf(s, card, __DATE__ " " __TIME__))
    {
        try
        {
            allocate();
        }
        catch (...)
        {
            release();
            throw;
        }
    }
    Loop(const Loop&) = delete;
    Loop& operator=(const Loop&) = delete;
    ~Loop() { release(); }

    int64_t         step() const { return step_; } // the next one; everything before it is done and good
    const Schedule& schedule() const { return schedule_; }
    const PairPlan& pairPlan() const { return plans_.pairs; }
    const ChargePlan& chargePlan() const { return plans_.charges; }
    const Room&     room() const { return room_; }
    int             newPlans() const { return newPlans_; } // because a buffer was full
    int             newBoxes() const { return newBoxes_; } // new plans because the box had changed
    int             keptPlans() const { return keptPlans_; } // the box had changed, but the plans were right for the new one, too
    std::size_t     graphCount() const { return graphs_.size(); }
    std::size_t     longestChain() const { return chain_; } // nodes of the largest graph so far
    int64_t         searches() const { return searches_; }
    int             cardFaults() const { return faults_; } // that a repeat of the steps has cured
    int64_t         provenSteps() const { return proven_; } // done twice with the same bits, see twice()
    const Turns&    turns() const { return turns_; } // on a card with other runs with PLUMED
    std::string     plumedBack() const { return cards_ ? cards_->back() : std::string(); } // the way of PLUMED's forces so far
    std::size_t     bytes() const
    {
        return bytes_ + (pairs_ ? pairs_->bytes() : 0) + (update_ ? update_->bytes() : 0) + (mover_ ? mover_->bytes() : 0) + (terms_ ? terms_->bytes() : 0) + (mesh_ ? mesh_->bytes() : 0) + (device_ ? device_->bytes() : 0)
               + (cards_ ? cards_->bytes() : 0);
    }
    std::string path() const
    {
        const int now = searchEvery(plans_.pairs.search, plans_.pairs.renew);
        const std::string pairs = pairs_ ? pairs_->path() : std::string("pairs=none");
        // With lists of the charges only their excluded pairs are in the launch of the terms
        return pairs + (st_.clear ? ",together " : !chargesWithTerms(Step{}) ? " " : pairs.find("chargebricks=none") != std::string::npos ? ",with-terms " : ",excluded-with-terms ") + (mesh_ ? mesh_->path() : std::string("mesh=none")) + " " + (terms_ ? terms_->path() : std::string("terms=none")) + " "
               + (update_ ? update_->path() : std::string("update=none")) + (mover_ ? mover_->path() : std::string())
               + (s_.of(Kind::Constraint).empty() ? std::string() : " lincs=" + std::to_string(s_.lincs.order) + "/" + std::to_string(s_.lincs.iterations)) // what runs: more than the input asks for if it replaces SETTLE or SHAKE
               + (now != plans_.pairs.search ? " GMX5X_SEARCH=" + std::to_string(now) : std::string()) + (twiceEvery() ? " GMX5X_TWICE=" + std::to_string(twiceEvery()) : std::string());
    }
    std::vector<Limit> limits() const
    {
        std::vector<Limit> all = pairs_->limits();
        for (const std::vector<Limit>& more : { mesh_ ? mesh_->limits() : std::vector<Limit>(), terms_ ? terms_->limits() : std::vector<Limit>(), update_->limits() })
            all.insert(all.end(), more.begin(), more.end());
        return all;
    }

    // PLUMED, set up and with its input read (see PlumedCommand). Call it before start().
    void usePlumed(PlumedCommand cmd)
    {
        plumed_.reset(new PlumedHost(std::move(cmd), s_));
        device_.reset(new BiasDevice(st_.n, stream_));
        const CardBoard& board = plumed_->board();
        if (board.empty())
            return note(!plumed_->knowsCard() ? "PLUMED calculates all its variables on the CPU: this one can't leave centres and contacts to the card"
                                              : "PLUMED calculates all its variables on the CPU" + std::string(CardBoard::wanted() ? "" : ": GMX5X_PLUMED_CARD=0"));
        cards_.reset(new CardSums(s_, plumed_->board(), stream_));
        std::size_t beads = 0;
        for (const CardCentre& c : board.centres) beads += c.beads.size();
        note("PLUMED leaves to the card: " + std::to_string(board.centres.size()) + " centres or gyration tensors of " + std::to_string(beads) + " beads together, " + std::to_string(board.contacts.size())
             + " sums over contacts. The first time it calculates each one itself, too, and compares (GMX5X_PLUMED_CARD=0: all on the CPU)");
    }
    // The run ends with step `last`, which comes later than step(): with energies, a frame and a checkpoint like the last one of the run input. PLUMED can wish
    // for it, too (COMMITTOR): then the next step is the last one, and schedule().last() says so.
    void endAt(int64_t last)
    {
        if (last >= schedule_.last()) return;
        if (last <= step_) throw std::logic_error("the run can't end with a step that it is about to do");
        schedule_.endAt(end_ = last);
    }
    bool endedByPlumed() const { return plumedEnds_; } // its last step then counts like the last one of the run input

    // Puts a state onto the card, with the plans that came with it or with new ones. fresh: a new run, not one from a checkpoint.
    void start(const HostState& h, bool fresh)
    {
        fresh_    = fresh;
        end_      = INT64_MAX;
        room_     = Room{};
        rows_     = PullRows{};
        pulled_   = h.step;
        biases_.clear();
        settle();
        Plans      kept;
        const bool known = unpack(h.plans, kept);
        remember(kept.past);
        try
        {
            if (!known) planFor(h, true);
            else if (h.step == kept.step || h.step - kept.step < planLife()) note("goes on with the plans of step " + std::to_string(kept.step)), use(std::move(kept), h, true);
            else
            {
                try
                {
                    planFor(h, true);
                }
                catch (const NoRoom& e)
                {
                    keep(std::move(kept), h, e.what());
                }
            }
        }
        catch (const NoRoom& e)
        {
            throw Refusal("room", std::string("no plan for this box and card: ") + e.what());
        }
        // lambda and friction of the first update are decided by the same code as in every other step
        const CouplingStep before = couplingStep(s_.coupling, h.step - 1, false, false);
        Step               k;
        k.offset            = -1;
        k.couple.thermostat = before.thermostat;
        k.couple.boxSpeed   = before.boxSpeed;
        launchTail(k);
        const uint32_t flags = settle();
        if (flags & kFlagsStop) throw Stop(flags, h.step, flagText(flags & kFlagsStop));
    }

    // Runs all steps in front of `to`, but not the last one of the run. If a buffer was full or the box has left the range of the plans, it plans anew and goes
    // on; the caller sees nothing of it. Say if a checkpoint will be taken there.
    void advance(int64_t to, bool checkpointThere = false)
    {
        checkpoint_ = checkpointThere ? to : -1;
        while (step_ < std::min(to, schedule_.last()))
        {
            // Steps that are repeated because of a flag end where they did the first time. Then finish() decides, and the run goes on as usual
            const int64_t end = chunk(std::min(doubt_ ? std::min(to, std::max(doubtEnd_, step_ + 1)) : to, schedule_.last()));
            if (!doubt_ && !plumed_ && twiceEvery() && stretches_++ % twiceEvery() == 0) twice(end);
            else run(end);
            finish(false);
            collect();
        }
        if (plumed_) handOn(true);
    }

    // Runs the next step and gives back positions, velocities and forces as they were in front of its update: what mdrun writes for that step.
    // The lists are new then. For tests, GMX5X_OUTPUT_KEEPS_LISTS=1 leaves them as they are: a run that writes every step is then, bit for bit, the run that writes nothing (LYRA),
    // unless the box needs new plans: here they come one step after it has left their range, there at the end of an epoch.
    HostFrame output(bool withV, bool withF)
    {
        static const bool keep = std::getenv("GMX5X_OUTPUT_KEEPS_LISTS") != nullptr;
        const int64_t     want = step_;
        if (boxLeft_) finish(false); // the step before was written, too, so nobody has planned anew
        for (;;)
        {
            bool good = repeat(want); // if the loop has gone back
            if (good)
            {
                Step k   = single(nextBias(want) == want);
                k.output = true;
                if (!keep) k.search = k.renew = k.renewCharges = true;
                good = forcesOf(k, true);
                if (good) launchFrame(withV, withF), endOf(k), (void)fine(want);
            }
            if (finish(true) && good)
            {
                collect();
                return takeFrame(want, withV, withF);
            }
        }
    }

    // The state in front of the next step, as a checkpoint has it. The run then goes on like one that starts from this checkpoint: both have the plans in it.
    HostState checkpoint()
    {
        if (checkpoint_ != step_) throw std::logic_error("a checkpoint without announcing it to advance()");
        settle();
        HostState h = fetch(false);
        h.step      = step_;
        fresh_      = false;
        if (old())
        {
            Plans was = plans_;
            room_     = Room{};
            try
            {
                planFor(h, false);
            }
            catch (const NoRoom& e)
            {
                if (boxLeft_) throw;
                keep(std::move(was), h, e.what());
            }
        }
        else if (boxLeft_) planFor(h, false);
        else use(Plans(plans_), h, false);
        boxLeft_ = false;
        h.plans  = packed();
        return h;
    }

    // The state in front of the next step, without consequences for the run
    HostState look()
    {
        settle();
        HostState h = fetch(false);
        if (!boxLeft_) h.plans = packed(); // also old ones: the run that starts from here makes new ones, and has these if there are none
        return h;
    }

    // After a Stop: positions and velocities as the last search step without a flag has used them. A run from there shows what happened. Empty if there was no such step
    HostFrame lastGood()
    {
        HostFrame f;
        if (!kept_) return f;
        const HostState h = fetch(true);
        if (!(h.coupling.box[0] > 0.0)) return f;
        f.step     = h.step;
        f.box.edge = { h.coupling.box[0], h.coupling.box[1], h.coupling.box[2] };
        f.box.tilt = s_.box.tilt;
        for (const float4& x : h.x) f.x.push_back({ x.x, x.y, x.z });
        for (std::size_t i = 0; i < h.v.size(); ++i) // virtual sites get velocities only in steps that are written
        {
            const float4 v = s_.mass[i] > 0.0f ? h.v[i] : float4{};
            f.v.push_back({ v.x, v.y, v.z });
        }
        return f;
    }

    // Records of all steps that are done and haven't been handed out yet
    std::vector<Record> records()
    {
        std::vector<Record> out;
        out.swap(records_);
        return out;
    }
    // Rows of pulling of all steps that are done and haven't been handed out yet
    PullRows pullRows()
    {
        PullRows out;
        std::swap(out, rows_);
        return out;
    }
    // Flags and constraint warnings of the whole run so far
    Accumulators counters() const
    {
        Accumulators a;
        download(&a, st_.acc, 1);
        a.flags |= warned_;
        return a;
    }

private:
    static constexpr int         kAhead     = 4;  // graphs in flight
    static constexpr std::size_t kMaxGraphs = 64; // further variants run launch by launch
    static constexpr int         kMostFaults = 2; // of the card in one run
    static constexpr int         kOften = 20, kCalm = 1000; // steps between two looks at a box that changes fast, and how long it has to be quiet until the loop trusts it again
    static constexpr int         kFewBeads = 32768; // up to so many share one launch with the other pair forces, see gathers()
    static constexpr int64_t     kAged = 20000; // steps between two full lists after which the second one may only mean that beads have crowded together since

    // --------------------------------------------------------------------------------------------------------- launches
    // The order here is the chain of the contract, section 6.
    int  blocks(int threads) const { return (st_.n + threads - 1) / threads; }
    void launchCheck() { checkKernel<><<<blocks(kMoveThreads), kMoveThreads, 0, stream_>>>(st_); }
    template<class Go>
    void withPhases(const Step& k, const Go& go, int beads = 0) // beads: their blocks, if they are in this launch, too. They come before those of the charges
    {
        const int others = beads + pairs_->chargeBlocks();
        if (mesh_->byWaves()) // the excluded pairs come along: a launch less if no bonded terms need one
        {
            auto excluded = pairs_->excludedWork(st_, Mesh::kMoreThreads);
            if (!mesh_->small()) excluded.n = 0; // forces() launches them by themselves
            auto waves     = mesh_->wavesAnd(st_, pairs_->chargeBlocks(), excluded); // the same division with and without the beads, and so the same bits
            waves.w.others = others;
            go(waves);
        }
        else if (mesh_->tilted()) go(mesh_->template phases<true>(st_, k, others, card_.sms));
        else go(mesh_->template phases<false>(st_, k, others, card_.sms));
    }
    // The bonded terms with small work of other parts in the first blocks. GMX5X_PIECES=apart: that work in a launch of its own, for measurements: with it the kernel of the terms needs more registers,
    // so fewer of its blocks run at a time (KIRA)
    // Virial: `more` adds its virial. GMX5X_VIRIAL_TERMS=apart: then in a launch of its own, as in state 42, for measurements
    template<bool Virial = false, class More>
    void launchTerms(const Step& k, const More& more)
    {
        if constexpr (TakesMore<Terms>::value) // without any terms the small kernel: it needs a third of the registers, so more blocks run at a time
            if (terms_ && !terms_->nothing(k) && !piecesApart_ && (!Virial || (!virialApart_ && terms_->sharesVirial()))) return terms_->template forces<Virial>(stream_, st_, k, more);
        if (terms_) terms_->forces(stream_, st_, k);
        if (more.blocks() == 0) return;
        allowShared(moreKernel<More>, more.shared());
        moreKernel<More><<<more.blocks(), kMoreBlock, more.shared(), stream_>>>(more);
    }
    // A direct Ewald sum in small pieces, all of it in the launch of the terms, on steps without energies. On steps with the virial that's one launch instead of three (pairs, excluded pairs, waves)
    // or four (the terms, which seldom ride in the update then, see kira::besidePieces()). GMX5X_PIECES=plain: those launches, for measurements.
    // Lists of the charges still get a launch of their own behind it.
    bool sumsInPieces(const Step& k) const
    {
        if constexpr (CanSum<Pairs, Mesh>::value) return mesh_ && mesh_->byWaves() && mesh_->inPieces(k);
        else return false;
    }
    // Does the update take the forces on the charges from the table of the pieces? Not if somebody else needs all forces before
    bool handsOver(const Step& k) const
    {
        if constexpr (CanSum<Pairs, Mesh>::value && TakesHanded<Update>::value) return sumsInPieces(k) && !k.output && !k.bias && !k.scaled && !s_.pull && mesh_->canHandOver();
        else return false;
    }
    State forUpdate(const Step& k) const
    {
        if constexpr (CanSum<Pairs, Mesh>::value)
            if (handsOver(k)) return mesh_->handed(st_);
        return st_;
    }
    template<int M>
    void launchSum(const Step& k) // M: 0 without the virial, 1 with what an isotropic or a semi-isotropic barostat reads of it, 2 with all of it; the same numbers as in atlas_v79_nb.cuh
    {
        auto waves = mesh_->template wavePieces<M != 0>(st_);
        auto pairs = pairs_->template halfWork<M>(st_);
        shareSums(waves, pairs);
        waves.w.to.leave = pairs.sums.leave = handsOver(k);
        launchTerms<M != 0>(k, Both<std::decay_t<decltype(waves)>, std::decay_t<decltype(pairs)>>{ waves, pairs });
    }
    // On steps without virial and energies, with a reaction field. Also if there are no terms or all of them ride in the update: one launch for all pieces is as fast as two.
    bool chargesWithTerms(const Step& k) const
    {
        if constexpr (HasPieces<Pairs>::value) return fieldJoint_ && !mesh_ && pairs_ && pairs_->inPieces(k); // with a direct sum see sumsInPieces()
        else return false;
    }
    // All pair forces in one launch, with the mesh or the waves in it, behind that of the terms: one launch less than with the beads in front, which overwrite f. The
    // update has to leave zeros there. Only for few beads: in a large box atomics for each of them take longer than a launch. With a reaction field only if the terms need
    // no launch, or else the charges ride there as well.
    // Not with a direct sum that can be divided into pieces: with the forces handed over to the update that was 2.6 to 12.8 us per step faster on an RTX 4080, also where all terms ride in the update.
    // GMX5X_TOGETHER=0: never, 1: also for many beads and with such a sum; for measurements.
    bool canGather() const
    {
        if constexpr (CanGather<Pairs, Update>::value && CanJoin<Pairs, Mesh>::value)
        {
            const char* const e = std::getenv("GMX5X_TOGETHER");
            const int         wish = e ? std::atoi(e) : -1;
            if (wish == 0 || !pairs_->canGather(mesh_ != nullptr) || (wish != 1 && st_.n > kFewBeads)) return false;
            if constexpr (CanSum<Pairs, Mesh>::value)
                if (wish != 1 && mesh_ && mesh_->byWaves() && mesh_->piecesPossible() && piecesPay(s_, card_)) return false; // a direct sum in pieces with the hand-over is faster, also where all terms ride in the update
            return mesh_ ? mesh_->inside(Step{}) && mesh_->small() && !mesh_->tilted() : fieldJoint_ && (!terms_ || terms_->nothing(Step{}));
        }
        else return false;
    }
    bool gathers(const Step& k) const { return st_.clear && !k.energies && !k.couple.pressure && (!mesh_ || mesh_->inside(k)); }
    template<class Go>
    void withGuest(const Step& k, const Go& go)
    {
        // no kernels for the mesh in a tilted box, see canGather()
        const auto some = [&](const auto& guest) {
            if constexpr (std::is_same_v<std::decay_t<decltype(guest)>, std::decay_t<decltype(mesh_->template phases<true>(st_, k, 0, 0))>>) throw std::logic_error("no common launch in a tilted box");
            else go(guest);
        };
        if (mesh_) withPhases(k, some, pairs_->beadBlocks());
        else go(pairs_->fieldGuest(st_));
    }
    void launchTogether(const Step& k)
    {
        if (mesh_)
        {
            auto excluded = pairs_->excludedWork(st_, kMoreBlock);
            if (mesh_->byWaves()) excluded.n = 0; // they are in the launch of the waves
            launchTerms(k, Both<decltype(mesh_->locateWork(st_)), decltype(excluded)>{ mesh_->locateWork(st_), excluded });
        }
        else if (terms_) terms_->forces(stream_, st_, k);
        withGuest(k, [&](const auto& guest) { pairs_->together(stream_, st_, k, guest); });
        if (mesh_) mesh_->join(stream_, st_, k);
        if (s_.pull) terms_->pull(stream_, st_, k);
    }
    // Can the sums for PLUMED be the first blocks of the pair forces of this step? Not where all pair forces share a launch: one launch less has been saved there already. And not while steps are
    // repeated because of a flag: the numbers come before this step has ended, and the flags with them
    bool carriesSums(const Step& k) const
    {
        if constexpr (CanCarry<Pairs>::value)
        {
            if constexpr (CanGather<Pairs, Update>::value && CanJoin<Pairs, Mesh>::value)
                if (gathers(k)) return false;
            return k.bias && !k.search && !k.energies && !k.couple.pressure && !doubt_ && pairs_->canCarry();
        }
        else return false;
    }
    template<class... More>
    void pairForces(const Step& k, const More&... more)
    {
        if constexpr (CanCarry<Pairs>::value)
            if (const SumsInFront* const front = k.bias && cards_ ? cards_->front() : nullptr) return pairs_->forcesBehind(*front, stream_, st_, k, more...);
        pairs_->forces(stream_, st_, k, more...);
    }
    void launchForces(const Step& k)
    {
        if (std::exchange(open_, true)) throw std::logic_error("the forces of step " + std::to_string(step_) + " would count twice");
        if (k.search)
        {
            launchCheck();
            if (st_.tilted) scatterKernel<true><<<blocks(kMoveThreads), kMoveThreads, 0, stream_>>>(st_, xIn_, vIn_, pIn_);
            else scatterKernel<false><<<blocks(kMoveThreads), kMoveThreads, 0, stream_>>>(st_, xIn_, vIn_, pIn_);
            keepKernel<><<<1, 1, 0, stream_>>>(st_.acc, coupling_, loop_, kept_, k.offset);
            pairs_->order(stream_, pIn_, st_);
            gatherKernel<><<<blocks(kMoveThreads), kMoveThreads, 0, stream_>>>(st_, xIn_, vIn_, pIn_);
            if (terms_) terms_->remap(stream_, st_);
            if (mesh_) mesh_->remap(stream_, st_);
            update_->remap(stream_, st_);
            if (mover_) mover_->remap(stream_, st_);
        }
        if (k.renew) pairs_->rows(stream_, st_, k);
        if constexpr (CanGather<Pairs, Update>::value && CanJoin<Pairs, Mesh>::value)
        {
            if (gathers(k)) return launchTogether(k);
        }
        bool inside = false, small = false;
        if constexpr (CanJoin<Pairs, Mesh>::value)
        {
            const bool pieces = sumsInPieces(k);
            inside = pieces || (mesh_ && mesh_->inside(k));
            small  = pieces || (inside && mesh_->small());
            if (pieces)
            {
                if constexpr (CanSum<Pairs, Mesh>::value)
                    pairForces(k, pairs_->noGuest(), [&] {
                        if (!k.couple.pressure) launchSum<0>(k);
                        else if (k.couple.planar) launchSum<1>(k);
                        else launchSum<2>(k);
                    });
            }
            else if (small)
            {
                // the first launch writes the forces of the beads; the terms, the lists of the mesh and the excluded pairs come next; the mesh and the other charges last
                const auto launch = [&] {
                    auto excluded = pairs_->excludedWork(st_, kMoreBlock);
                    if (mesh_->byWaves()) excluded.n = 0; // they are in the launch of the waves
                    launchTerms(k, Both<decltype(mesh_->locateWork(st_)), decltype(excluded)>{ mesh_->locateWork(st_), excluded });
                };
                withPhases(k, [&](const auto& phases) { pairForces(k, phases, launch); });
            }
            else if (inside)
            {
                mesh_->locate(stream_, st_);
                withPhases(k, [&](const auto& phases) { pairForces(k, phases); });
            }
        }
        if constexpr (HasPieces<Pairs>::value)
        {
            if (chargesWithTerms(k)) // two launches: the beads; the terms, the charges and their excluded pairs
            {
                small = true;
                pairForces(k, pairs_->noGuest(), [&] { launchTerms(k, pairs_->chargeWork(st_)); });
            }
        }
        if (!inside && !small) pairForces(k);
        if (terms_ && !small) terms_->forces(stream_, st_, k);
        if constexpr (CanJoin<Pairs, Mesh>::value)
        {
            if (inside) mesh_->join(stream_, st_, k);
        }
        if (mesh_ && !inside) mesh_->forces(stream_, st_, k);
        if (s_.pull) terms_->pull(stream_, st_, k);
    }
    void launchSpread(const Step& k)
    {
        if (hasSites_) terms_->spread(stream_, st_, k);
    }
    void launchUpdate(const Step& k)
    {
        open_ = false;
        if constexpr (TakesForces<Update>::value) update_->step(stream_, forUpdate(k), k, coupling_->lambda, coupling_->friction, std::exchange(forUpdate_, GroupForces{}));
        else update_->step(stream_, forUpdate(k), k, coupling_->lambda, coupling_->friction);
        if (k.couple.any()) launchTail(k);
        if (k.couple.moves())
        {
            if (mover_ && k.couple.scaleBox) return mover_->move(stream_, st_, move_); // with the nonlinear sites
            if (st_.tilted) moveKernel<true><<<blocks(kMoveThreads), kMoveThreads, 0, stream_>>>(k, st_, move_);
            else moveKernel<false><<<blocks(kMoveThreads), kMoveThreads, 0, stream_>>>(k, st_, move_);
            if (k.couple.scaleBox && update_->hasNonlinearSites()) update_->sites(stream_, st_, k);
        }
    }
    void launchTail(const Step& k)
    {
        const WriteRecord w{ ring_, loop_, st_.acc, s_.lj.tail ? s_.lj.tailE : 0.0, s_.lj.tail ? s_.lj.tailEperV : 0.0, kRing, k.offset };
        couplingKernel<WriteRecord><<<1, coupling::kThreads, 0, stream_>>>(k, s_.coupling, st_, coupling_, move_, numbers_->table(), w);
    }
    void launchFrame(bool withV, bool withF)
    {
        const std::size_t n = std::size_t(st_.n);
        if (!frame_) frame_ = make<float3>(3 * n);
        frameKernel<><<<blocks(kMoveThreads), kMoveThreads, 0, stream_>>>(st_, frame_, withV ? frame_ + n : nullptr, withF ? frame_ + 2 * n : nullptr);
        if (!hostFrame_) V79_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&hostFrame_), 3 * n * sizeof(float3), cudaHostAllocDefault));
        V79_CHECK(cudaMemcpyAsync(hostFrame_, frame_, (withF ? 3 : withV ? 2 : 1) * n * sizeof(float3), cudaMemcpyDeviceToHost, stream_));
        V79_CHECK(cudaMemcpyAsync(hostBox_ + 3 * kAhead, coupling_->box, 3 * sizeof(double), cudaMemcpyDeviceToHost, stream_)); // before the barostat moves it
    }

    // ------------------------------------------------------------------------------------------------- epochs and graphs
    Step inEpoch(int64_t first, int i) const
    {
        Step k = schedule_.at(first + i, checkpoint_);
        if (i == 0) k.search = k.renew = k.renewCharges = true;
        k.offset = i;
        return k;
    }
    bool launchEpoch(int64_t first, int n) // false: see fine()
    {
        for (int i = 0; i < n; ++i)
        {
            const Step k = inEpoch(first, i);
            launchForces(k);
            launchSpread(k);
            launchUpdate(k);
            if (!fine(first + i)) return false;
        }
        advanceKernel<><<<1, 1, 0, stream_>>>(loop_, n);
        V79_CHECK(cudaGetLastError()); // a refused launch would otherwise be missing from a graph without a word
        return true;
    }
    // Steps that are done again because of a flag run one by one, with a look after each. The first time they went on until somebody looked, with forces missing, and
    // that raises other flags. So now the loop learns the step and the reason. False: a flag again
    bool careful(int64_t step) const { return step < doubtEnd_; }
    bool fine(int64_t step)
    {
        if (!careful(step)) return true;
        noteForces();
        launchCheck();
        if (!bad(settle())) return true;
        failedIn_ = step;
        return false;
    }
    static cudaError_t edgesOf(cudaGraph_t g, cudaGraphNode_t* from, cudaGraphNode_t* to, std::size_t& n)
    {
#    if CUDART_VERSION >= 13000
        return cudaGraphGetEdges(g, from, to, nullptr, &n);
#    else
        return cudaGraphGetEdges(g, from, to, &n);
#    endif
    }
    cudaGraphExec_t graph(int64_t first, int n)
    {
        const std::string key = schedule_.key(first, n, checkpoint_);
        const auto        old = graphs_.find(key);
        if (old != graphs_.end()) return old->second;
        if (!graphs || graphs_.size() >= kMaxGraphs) return nullptr;
        cudaGraph_t     g{};
        cudaGraphExec_t e{};
        V79_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
        launchEpoch(first, n);
        V79_CHECK(cudaStreamEndCapture(stream_, &g));
        // Drivers of the 580 series crash on graphs with branches: exactly one chain
        std::size_t nodes = 0, edges = 0, roots = 0;
        V79_CHECK(cudaGraphGetNodes(g, nullptr, &nodes));
        V79_CHECK(edgesOf(g, nullptr, nullptr, edges));
        V79_CHECK(cudaGraphGetRootNodes(g, nullptr, &roots));
        std::vector<cudaGraphNode_t> from(edges), to(edges);
        if (edges) V79_CHECK(edgesOf(g, from.data(), to.data(), edges));
        if (roots != 1 || !oneChain(nodes, from, to))
            throw std::logic_error("the captured graph is not one chain: " + std::to_string(nodes) + " nodes, " + std::to_string(edges) + " edges, " + std::to_string(roots) + " roots");
        chain_ = std::max(chain_, nodes);
        V79_CHECK(cudaGraphInstantiate(&e, g, 0));
        V79_CHECK(cudaGraphDestroy(g));
        graphs_.emplace(key, e);
        return e;
    }
    // As far as the card can keep the records of the steps, and the rows of pulling together with those since the last search step
    int64_t chunk(int64_t to) const
    {
        if (stride_) to = std::min(to, (step_ / stride_ + 1) * stride_); // at multiples, because each look brings a new order of the beads: a checkpoint in between doesn't move them
        int64_t s = step_;
        for (int records = 0; s < to && s < step_ + (s_.pull ? kPullTable - 3 * Schedule::kLongest : 20000);)
        {
            const int n = schedule_.epoch(s, to);
            for (int i = 0; i < n; ++i) records += schedule_.at(s + i).couple.record;
            if (records > kRing / 2 && s > step_) break;
            s += n;
        }
        return s;
    }
    void run(int64_t end)
    {
        for (bool good = true; good && step_ < std::min(end, schedule_.last());)
        {
            if (plumed_) takeTurn();
            const int64_t biased = nextBias(end - 1);
            good                 = biased == step_ ? biasedStep() : queue(biased < 0 ? end : biased);
            if (plumed_) handOn(false);
        }
    }
    void takeTurn()
    {
        const bool alone = turns_.got() == 0;
        turns_.take();
        if (alone && turns_.got() > 0) note("another run with PLUMED uses this card. They take turns of 50 ms, which makes all of them faster (GMX5X_TURNS=0: all at the same time)");
    }
    // leaving: what the run does next may take a while and doesn't need the card
    void handOn(bool leaving)
    {
        if (turns_.over(leaving))
        {
            V79_CHECK(cudaDeviceSynchronize()); // the card shouldn't have to change between two processes
            turns_.pass();
        }
        else if (leaving) turns_.leave();
    }
    // Queues epochs up to `to`. False: it has stopped earlier because of a flag or the size of the box
    bool queue(int64_t to)
    {
        for (int queued = 0; step_ < to; ++queued)
        {
            const int n = schedule_.epoch(step_, to), slot = queued % kAhead;
            if (queued >= kAhead)
            {
                V79_CHECK(cudaEventSynchronize(passed_[slot]));
                if (bad(hostFlags_[slot]) || outside(hostBox_ + 3 * slot)) return false;
            }
            numbers_->reach(stream_, settings_, step_);
            upToDate();
            if (cudaGraphExec_t g = careful(step_) ? nullptr : graph(step_, n)) V79_CHECK(cudaGraphLaunch(g, stream_));
            else if (!launchEpoch(step_, n)) return tried_ = step_ + n, false;
            lastSearch_ = step_, newOrder_ = false, ++searches_; // an epoch starts with a search
            for (int i = 1; i < n; ++i) searches_ += schedule_.at(step_ + i).search;
            step_ += n;
            V79_CHECK(cudaMemcpyAsync(hostFlags_ + slot, &st_.acc->flags, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream_));
            V79_CHECK(cudaMemcpyAsync(hostBox_ + 3 * slot, coupling_->box, 3 * sizeof(double), cudaMemcpyDeviceToHost, stream_));
            V79_CHECK(cudaEventRecord(passed_[slot], stream_));
        }
        return true;
    }

    // ------------------------------------------------------------------------------------------------- a test of the card
    // GMX5X_TWICE=N: one of N stretches of steps, the first one included, runs twice. The loop adds in integers and every launch waits for the one before, so both
    // times end with the same bits. If they don't, the card has made an error that no flag shows, and a third time decides which of the two was right.
    // A stretch has 20,000 steps at most, fewer if a frame is due. Not with PLUMED, which can't take back what it has done.
    static int twiceEvery()
    {
        static const char* set = std::getenv("GMX5X_TWICE");
        return set ? std::max(0, std::atoi(set)) : 0;
    }
    struct End // of a stretch: all that the next steps depend on, and the records of its own steps
    {
        HostState           state;
        std::vector<Record> records;
        bool                operator==(const End& o) const
        {
            const auto same = [](const auto& a, const auto& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0; };
            return state.step == o.state.step && same(state.x, o.state.x) && same(state.v, o.state.v) && same(records, o.records)
                   && std::memcmp(&state.coupling, &o.state.coupling, offsetof(CouplingState, friction) + sizeof(CouplingState::friction)) == 0;
        }
    };
    void twice(int64_t end)
    {
        collect();
        const HostState from     = fetch(false);
        const int64_t   records  = taken_;
        const int       warnings = counters().constraintWarnings;
        std::vector<End> ends;
        while (ends.size() < 3)
        {
            if (!ends.empty()) backTo_ = records, backWarnings_ = warnings, load(from);
            run(end);
            launchCheck();
            const uint32_t flags = settle();
            if (bad(flags)) return; // finish() does these steps again anyway
            warn(flags);
            LoopState now;
            download(&now, loop_, 1);
            End e{ fetch(false), {} };
            read(e.records, records, now.records);
            ends.push_back(std::move(e));
            if (ends.size() == 2 && ends[0] == ends[1]) return void(proven_ += step_ - from.step);
        }
        const std::string steps = "steps " + std::to_string(from.step) + " to " + std::to_string(ends[0].state.step) + " have run twice, with different numbers at the end (" + difference(ends[0], ends[1]) + ") and no flag. ";
        const bool        first = ends[2] == ends[0];
        if (!first && !(ends[2] == ends[1])) throw Stop(kFaultyCard, from.step, "this card makes errors: " + steps + "The third time gave yet another result");
        if (++faults_ > kMostFaults) throw Stop(kFaultyCard, from.step, "this card makes errors: " + std::to_string(faults_) + " times in this run, the last time " + steps + "Go on from the last checkpoint on another card");
        warned_ |= kWarnFault;
        note("CARD FAULT " + std::to_string(faults_) + " of at most " + std::to_string(kMostFaults) + " in one run: " + steps + "The third time gave the same as the " + (first ? "first" : "second")
             + ", and the run goes on with that. If you see this on several cards, please send us the log: then the mistake may be in the program");
    }
    static std::string difference(const End& a, const End& b)
    {
        std::size_t beads = 0;
        double      most  = 0.0;
        for (std::size_t i = 0; i < a.state.x.size() && i < b.state.x.size(); ++i)
        {
            const float4 &p = a.state.x[i], &q = b.state.x[i];
            beads += std::memcmp(&p, &q, sizeof p) != 0 || std::memcmp(&a.state.v[i], &b.state.v[i], sizeof p) != 0;
            most = std::max(most, std::sqrt(double((p.x - q.x) * (p.x - q.x) + (p.y - q.y) * (p.y - q.y) + (p.z - q.z) * (p.z - q.z))));
        }
        return std::to_string(beads) + " beads, up to " + std::to_string(most) + " nm";
    }

    // --------------------------------------------------------------------------------------------- steps by themselves, PLUMED
    // PLUMED gets the positions of a step while the card computes its forces, launches 1 to 6. Then launch 7 adds the bias.
    Step single(bool biased) const
    {
        const bool energy = biased && (oldBias() ? oldBias()->energy : plumed_->energy()); // also in steps that are repeated: with energies the pair forces round in another way
        Step       k      = schedule_.at(step_, checkpoint_, energy);
        k.bias = biased, k.scaled = energy;
        if (newOrder_) k.search = k.renew = k.renewCharges = true;
        return k;
    }
    bool biasedStep()
    {
        Step k = single(true);
        if (!forcesOf(k, false)) return false;
        endOf(k);
        return fine(step_ - 1);
    }
    // The steps up to `to` once more, as they were the first time: no epoch has started since the kept step, so a new order only where one is due. False: a flag again
    bool repeat(int64_t to)
    {
        while (step_ < to)
        {
            Step k = single(nextBias(step_) == step_);
            if (!forcesOf(k, true)) return false;
            endOf(k);
            if (!fine(step_ - 1)) return false;
        }
        return true;
    }
    // Launches 1 to 8. False if the loop has to go back or, unless `stay`, to plan anew for another size of the box. Then PLUMED has seen nothing of this step.
    bool forcesOf(Step& k, bool stay)
    {
        if (k.search) upToDate();
        k.offset = behind_;
        const std::vector<int>* const single = !k.bias ? nullptr : !oldBias() ? &plumed_->beads() : doubt_ ? &oldBias()->beads : nullptr;
        const bool carried = cards_ && carriesSums(k); // then the numbers are there before the pair forces are
        if (k.bias && cards_)
        {
            cards_->ask(st_, oldBias() ? oldBias()->needs : plumed_->needs(), step_, k.search, k.couple.pressure, device_->give(st_, single, k.search), carried);
            if (!cards_->front()) device_->asked(cards_->stream());
        }
        else if (k.bias) device_->ask(st_, single, k.search);
        numbers_->reach(stream_, settings_, step_);
        launchForces(k);
        if (k.search) newOrder_ = false, ++searches_;
        if (k.bias)
        {
            const bool early = cards_ && cards_->front();
            if (early) cards_->arrive();
            if (bad(early ? device_->flags() : device_->wait())) return begun_ = early, false; // flags of the steps before, or already of this one: then it has to be repeated as well
            if (!stay && outside(device_->box())) return gaveUp_ = step_, false;
            if (k.search) lastSearch_ = step_;
            while (!biases_.empty() && biases_.front().step < lastSearch_) biases_.pop_front(); // the loop never goes back further than to this step
            if (cards_) cards_->good(lastSearch_), cards_->settle(st_);
            const Box box{ { device_->box()[0], device_->box()[1], device_->box()[2] }, s_.box.tilt };
            if (const Bias* b = doubt_ ? oldBias() : nullptr; b && b->seen != seenOf(device_->positions(), b->beads.size(), box, cards_ ? cards_->numbers() : std::vector<double>()))
            {
                if (const float most = largestForce(); !(most < kExactForce))
                    throw Stop(doubt_ & kFlagsStop ? doubt_ & kFlagsStop : uint32_t(kNonFinite), step_, flagText(doubt_ & (kFlagsStop | kFlagsRoom)) + where() + ". The system comes apart, with " + forceText(most)
                                                      + ": look at the bias, the time step and the start");
                throw Stop(kFaultyCard, step_, "the card has made a short fault (" + flagText(doubt_) + "), and PLUMED had already used wrong positions when it was found"); // it can't take back what it has done
            }
            if (!oldBias())
            {
                double potential = 0.0;
                if (plumed_->energy())
                {
                    if (bad(settle())) return begun_ = true, failedIn_ = step_, false; // flags of this step
                    potential = potentialNow();
                }
                const Turns::Clock::time_point from = Turns::Clock::now();
                biases_.push_back(plumed_->calculate(device_->positions(), box, potential, step_ == checkpoint_));
                turns_.hostTime(Turns::Clock::now() - from);
            }
            device_->add(st_, *oldBias(), k.couple.pressure);
            bool rides = false;
            if constexpr (TakesForces<Update>::value) rides = update_->carries(k);
            if (cards_) forUpdate_ = cards_->push(st_, oldBias()->needs, oldBias()->on, rides);
        }
        launchSpread(k);
        return true;
    }
    // The card's number of the step. Steps that run one by one don't launch a kernel for it: it stays behind, and Step::offset holds the difference. Search steps and epochs bring it up to date.
    void upToDate()
    {
        if (behind_) advanceKernel<><<<1, 1, 0, stream_>>>(loop_, behind_);
        behind_ = 0;
    }
    void endOf(Step k)
    {
        if (k.bias && plumed_->wantsToStop(step_) && step_ + 1 < schedule_.last())
        {
            endAt(checkpoint_ = step_ + 1);
            plumedEnds_ = true;
            note("PLUMED wants to stop: step " + std::to_string(checkpoint_) + " is the last one");
            k.couple = schedule_.at(step_, checkpoint_, k.energies).couple; // the last step needs the kinetic energies of this one
        }
        launchUpdate(k);
        ++behind_, ++step_;
        if (behind_ == Schedule::kLongest || !late_) upToDate();
        V79_CHECK(cudaGetLastError());
    }
    // The next step at or after this one, up to `last`, that has a bias; -1 if there is none
    int64_t nextBias(int64_t last)
    {
        if (!plumed_) return -1;
        for (const Bias& b : biases_)
            if (b.step >= step_) return b.step <= last ? b.step : -1;
        return plumed_->next(step_, last);
    }
    const Bias* oldBias() const // of this step, if PLUMED has calculated it already
    {
        for (const Bias& b : biases_)
            if (b.step == step_) return &b;
        return nullptr;
    }
    double potentialNow() const
    {
        Accumulators a;
        double       box[3], sum = 0.0;
        download(&a, st_.acc, 1);
        download(box, coupling_->box, 3);
        for (int n = 0; n < kEnergies; ++n) sum += n == kEnDispCorr ? 0.0 : a.energy[n];
        return s_.lj.tail ? sum + s_.lj.tailE + s_.lj.tailEperV / (box[0] * box[1] * box[2]) : sum;
    }

    void collect() // the records of steps that are done and good
    {
        LoopState now;
        download(&now, loop_, 1);
        collect(step_, now.records);
    }
    void read(std::vector<Record>& to, int64_t from, int64_t end) const
    {
        if (end - from > kRing) throw std::logic_error("more energy records than the card keeps");
        while (from < end)
        {
            const std::size_t first = std::size_t(from % kRing), n = std::min(std::size_t(end - from), kRing - first), old = to.size();
            to.resize(old + n);
            download(to.data() + old, ring_ + first, n);
            from += int64_t(n);
        }
    }
    void collect(int64_t end, int64_t records) // of all steps in front of `end`
    {
        read(records_, taken_, records);
        taken_ = std::max(taken_, records);
        // PLUMED may have asked for energies of other steps
        records_.erase(std::remove_if(records_.begin(), records_.end(), [&](const Record& r) { return !schedule_.recorded(r.step); }), records_.end());
        if (!s_.pull) return;
        if (end - pulled_ > kPullTable) throw std::logic_error("more rows of pulling than the card keeps");
        const std::size_t values = std::size_t(terms_->pullValues());
        if (rows_.data.empty()) rows_.first = pulled_, rows_.values = int(values);
        while (pulled_ < end)
        {
            const std::size_t first = std::size_t(pulled_ % kPullTable), n = std::min(std::size_t(end - pulled_), kPullTable - first), old = rows_.data.size();
            rows_.data.resize(old + n * values);
            download(rows_.data.data() + old, terms_->pullRows() + first * values, n * values);
            pulled_ += int64_t(n);
        }
    }

    // ------------------------------------------------------------------------------------------ going back, planning anew
    // Waits for everything that is queued. True if it was good; false if the loop had to go back to the last good search step. `oneStep`: don't plan anew for a
    // changed box now, the caller still wants the frame.
    // After a flag the same steps run once more with the same plans, which gives the same bits. So a flag with a reason comes again. One that doesn't was a short
    // fault of the card, its memory or the driver, and the run goes on as if it hadn't happened. Two launches that don't wait for each other would look the same,
    // so every test demands that nothing was repeated, and the message asks for the log if it happens on several cards.
    // If it comes again, a table on the card may be damaged that has been there since the start. So all parts are made anew, and the same steps run a third time.
    // Only then it is real.
    bool finish(bool oneStep)
    {
        launchCheck(); // the steps since the last search have none behind them
        const uint32_t flags = settle();
        const int64_t  reached = std::max(step_ + int64_t(begun_), std::exchange(tried_, 0)); // the same steps again, up to the same end: a flag that has a reason comes again in one of them
        const int64_t  gaveUp  = std::exchange(gaveUp_, -1);
        Kept           k{};
        begun_ = false;
        if (bad(flags)) // everything up to the last search without a flag was good
        {
            download(&k, kept_, 1);
            collect(k.step, k.records);
        }
        warn(bad(flags) ? k.flags : flags);
        if (doubt_ && (bad(flags) ? k.step != doubtAt_ : step_ >= doubtEnd_)) passed();
        if (flags & kLaunchOrder) // other flags of these steps may come from forces that were missing. A real one comes again
        {
            if (apart_) throw Stop(flags, k.step, flagText(flags & (kFlagsStop | kFlagsRoom)) + " (after step " + std::to_string(k.step) + "), although the work of the mesh has separate launches already");
            apart_ = true;
            apart();
            note("step " + std::to_string(k.step) + ": " + flagText(kLaunchOrder) + ". This card or driver may start them in another order than all others so far. The same steps again, and the mesh gets separate launches from here on");
            load(fetch(true));
            return false;
        }
        if (bad(flags) && k.step != doubtAt_)
        {
            doubt_ = flags, doubtAt_ = k.step, doubtEnd_ = reached, failedIn_ = -1, excuse_ = gaveUp;
            const unsigned none = 0;
            upload(largest_, &none, 1);
            note("step " + std::to_string(k.step) + ": " + flagText(flags & (kFlagsStop | kFlagsRoom)) + usage() + "; the same steps once more, to see whether it comes again");
            load(fetch(true));
            return false;
        }
        if (bad(flags) && k.step != renewedAt_)
        {
            renewedAt_ = k.step;
            note("step " + std::to_string(k.step) + ": it has come again" + where() + ": " + flagText(flags & (kFlagsStop | kFlagsRoom)) + usage() + "; the same steps with all tables copied to the card anew");
            failedIn_ = -1;
            const HostState h = fetch(true);
            pairs_.reset(), mesh_.reset(), terms_.reset(), update_.reset(), mover_.reset();
            if (device_) device_->renew();
            if (cards_) cards_->renew();
            try
            {
                use(Plans(plans_), h, true);
            }
            catch (const NoRoom& e)
            {
                throw Stop(flags, k.step, flagText(flags & (kFlagsStop | kFlagsRoom)) + " (after step " + std::to_string(k.step) + "), and the tables don't fit the card a second time: " + e.what());
            }
            return false;
        }
        if (bad(flags)) doubt_ = 0; // it is real
        if (flags & kFlagsRoom) // whatever else has happened may come from a list that wasn't complete: the same steps again with more room
        {
            HostState h = fetch(true);
            // Beads and charges crowd together in the course of a run. Then a plan for the positions of now will do. More room is for lists that are full again soon after, and if the plan
            // for now would be the one of before.
            const bool usual = !(flags & kRoomOther) && h.step != plans_.step && (failedAt_ < 0 || h.step - failedAt_ >= kAged);
            tries_           = h.step == failedAt_ ? tries_ + 1 : 1;
            failedAt_       = h.step;
            const std::string after = "step " + std::to_string(h.step), room = flagText(flags & kFlagsRoom) + usage(), also = flags & kFlagsStop ? flagText(flags & kFlagsStop) : "";
            const auto        stop  = [&](const std::string& why) { // a system that blows up fills the lists, too
                if (!also.empty()) throw Stop(flags, h.step, also + where() + " (after " + after + "; the lists were full then, too, " + why + ")");
                throw Stop(flags, h.step, room + where() + ", " + why + " (after " + after + ")");
            };
            if (tries_ > 4) stop("also with more room");
            const Room before = room_;
            const auto more   = [&] {
                if (flags & (kRoomLists | kRoomOther)) room_.lists *= 1.5f;
                if (flags & (kRoomCharges | kRoomOther)) room_.charges *= 1.5f;
            };
            if (!usual) more();
            if (flags & (kRoomBox | kRoomOther)) room_.box *= 1.5f;
            if (flags & kRoomBox)
            {
                stride_ = stride_ ? std::max(1, stride_ / 2) : kOften, changedAt_ = h.step;
                if (failedIn_ > h.step) stride_ = int(std::min<int64_t>(stride_, failedIn_ - h.step)); // up to there the plan was good
            }
            note(after + ":" + where() + " " + room + (also.empty() ? "" : "; " + also) + "; back to this step with new plans"
                 + (flags & kRoomBox ? ", and from here on a look at the box " + (stride_ == 1 ? "after every step" : "every " + std::to_string(stride_) + " steps") : ""));
            const Plans              was  = plans_;
            const std::vector<Limit> full = limits();
            drop();
            const std::vector<Limit> asks = asksOfNow(h, full);
            bool wider = !usual; // these plans have more room than those that were full
            try
            {
                planFor(h, false);
                if (usual && (flags & (kRoomLists | kRoomCharges)) && plans_.pairs == was.pairs && plans_.charges == was.charges) wider = true, more(), drop(), planFor(h, false);
            }
            catch (const NoRoom& e)
            {
                const std::string none = std::string("and no ") + (wider ? "plan with more room" : "new plan") + " fits this card: " + e.what();
                if (usual || h.step == was.step || (flags & (kRoomBox | kRoomOther))) stop(none);
                note(after + ": " + none + ". The full lists were made for the positions of step " + std::to_string(was.step) + ", so now some for those of this step, with the room of before");
                room_ = before;
                try
                {
                    planFor(h, false);
                }
                catch (const NoRoom& last)
                {
                    stop(none + "; and no other one: " + last.what());
                }
            }
            ++newPlans_;
            tellPlans(h, was, full, asks);
            failedIn_ = -1;
            return false;
        }
        if (flags & kFlagsStop) throw Stop(flags, k.step, flagText(flags & kFlagsStop) + where() + " (after step " + std::to_string(k.step) + ")");
        double box[3];
        download(box, coupling_->box, 3);
        boxLeft_ = oneStep && outside(box);
        const bool calm = stride_ && !doubt_ && step_ - changedAt_ >= kCalm; // then plans like those at the start of a run
        if (!oneStep && (calm || outside(box)))
        {
            HostState h = fetch(false);
            h.step      = step_;
            if (!calm && stays(h))
            {
                if (open_) load(h); // forcesOf() has given up a step behind its forces. They are in f, and its energies and virials in the sums (LYRA, SOLIS)
                return true;
            }
            changedAt_ = step_;
            Plans was = plans_;
            if (outside(box)) drop();
            if (calm) stride_ = 0, room_ = Room{};
            const std::string size = std::to_string(box[0]) + " x " + std::to_string(box[1]) + " x " + std::to_string(box[2]) + " nm";
            try
            {
                planFor(h, false);
            }
            catch (const NoRoom& e)
            {
                if (outside(box)) throw Stop(0, step_, "no plan for a box of " + size + ": " + e.what());
                keep(std::move(was), h, e.what());
                return true;
            }
            note("step " + std::to_string(step_) + ": new plans for a box of " + size + (calm ? ", which hardly changes any more" : ""));
            ++newBoxes_;
        }
        return true;
    }
    // The box has left the range that the plans were made for. Would the planner be content with them if they had been made for the box of now? Then nothing has to be made anew, neither
    // lists nor graphs, and the range counts from here. A function of the state and the plans alone, and both are in a checkpoint: a restarted run decides the same.
    bool stays(const HostState& h)
    {
        if constexpr (CanHold<Parts>::value)
        {
            if (!hold_) return false;
            std::vector<std::array<float, 3>> x;
            const Frame                       frame = frameOf(h, x);
            try
            {
                if (!Parts::chargesHold(s_, frame, plans_.charges, card_) || !Parts::planHolds(s_, frame, plans_.pairs, card_, room_)) return false;
            }
            catch (const NoRoom&) // the way to new plans says it better
            {
                return false;
            }
            plans_.heights = frame.box.heights();
            ++keptPlans_;
            note("step " + std::to_string(step_) + ": the box has changed to " + std::to_string(plans_.heights[0]) + " x " + std::to_string(plans_.heights[1]) + " x " + std::to_string(plans_.heights[2])
                 + " nm (heights), and the plans are right for it, too");
            return true;
        }
        return false;
    }
    void apart()
    {
        if constexpr (CanPart<Mesh>::value)
            if (mesh_) mesh_->apart();
        for (auto& g : graphs_) cudaGraphExecDestroy(g.second);
        graphs_.clear();
    }
    std::string where() const { return failedIn_ < 0 ? "" : " in step " + std::to_string(failedIn_); }
    void warn(uint32_t flags) // once for each
    {
        const uint32_t now = flags & kFlagsWarn & ~warned_;
        warned_ |= now;
        if (now) note(flagText(now));
    }
    // Sums of forces are exact up to 2^13 kJ/(mol nm), see onGrid(). Beyond that the order of the atomics changes last bits, and nobody can repeat a step exactly: a system that comes
    // apart would look like a card that makes errors. So the loop asks for the largest force of the steps that it has repeated before it blames the card
    static constexpr float kExactForce = 8192.0f;
    static std::string     forceText(float most) { return most < 1e15f ? "forces of up to " + std::to_string(int64_t(most)) + " kJ/(mol nm)" : std::string("forces that are too large for a number"); }
    void                   noteForces() { largestForceKernel<><<<blocks(kMoveThreads), kMoveThreads, 0, stream_>>>(st_, largest_); }
    float                  largestForce()
    {
        noteForces();
        float most = 0.0f;
        download(&most, largest_, 1);
        return most;
    }
    void passed() // the steps that were in doubt
    {
        const std::string what   = flagText(doubt_ & (kFlagsStop | kFlagsRoom));
        if (excuse_ >= 0 && renewedAt_ != doubtAt_)
        {
            note("step " + std::to_string(doubtAt_) + ": \"" + what + "\" didn't come again. It came up when step " + std::to_string(excuse_) + " had begun in a box that the plans weren't made for. That step begins again now, and this says nothing about the card");
            doubt_ = 0, doubtAt_ = renewedAt_ = excuse_ = -1;
            return;
        }
        if (const float most = largestForce(); !(most < kExactForce))
        {
            note("step " + std::to_string(doubtAt_) + ": \"" + what + "\" didn't come again when the same steps were repeated, but there are " + forceText(most) + ". Steps with such forces can't be repeated exactly, so this says nothing about the card. The run goes on");
            doubt_ = 0, doubtAt_ = renewedAt_ = -1;
            return;
        }
        const bool        tables = renewedAt_ == doubtAt_;
        if (++faults_ > kMostFaults)
            throw Stop(kFaultyCard, doubtAt_, "this card makes errors: " + std::to_string(faults_) + " times in this run a flag didn't come again when the same steps were repeated, the last time after step "
                                                  + std::to_string(doubtAt_) + " (" + what + "). Go on from the last checkpoint on another card. If it happens there, too, the mistake may be in the program: please send us the log");
        warned_ |= kWarnFault;
        note("CARD FAULT " + std::to_string(faults_) + " of at most " + std::to_string(kMostFaults) + " in one run, after step " + std::to_string(doubtAt_) + ": \"" + what
             + (tables ? "\" came again when the same steps were repeated, but not with all tables copied to the card anew. So one of them was damaged, at an unknown time after step " + std::to_string(suspectFrom_)
                             + ": the steps from there to step " + std::to_string(doubtAt_) + " may be wrong. The run goes on with good tables. "
                       : "\" didn't come again when the same steps were repeated. Most likely the card, its memory or the driver has made a short error. The run goes on with the numbers it would have had without it. ")
             + "If you see this on several cards, please send us the log: then the mistake may be in the program");
        doubt_ = 0, doubtAt_ = renewedAt_ = -1;
    }
    static bool bad(uint32_t flags) { return (flags & (kFlagsStop | kFlagsRoom)) != 0; }
    // Has the box left the range that the plans were made for? While steps are repeated nobody asks: with other plans they would be other steps, and a flag that
    // doesn't come again would say nothing about the card.
    bool outside(const double* edge) const
    {
        if (doubt_) return false;
        // The thickness of a small membrane often falls by 1 %, hardly ever by 2 % (KIRA). The planner of the lists knows. The waves of a direct sum are for a box that is up to 3 % larger (SOLIS)
        const double least = stride_ ? 0.995 : 0.98, most = std::min(stride_ ? 1.02 : 1.05, Parts::growthOf(plans_.charges));
        const double images = 2.0 * std::max(double(s_.lj.rc), plans_.charges.form == Coulomb::None ? 0.0 : double(plans_.charges.rc)); // below it a pair has two images within the cutoff, and no list would notice (ATLAS)
        const Box    now{ { edge[0], edge[1], edge[2] }, s_.box.tilt };
        for (int d = 0; d < 3; ++d) // the ratios of the box are constant, so its heights change like its edges only if all change alike: look at the heights
        {
            const double h = now.heights()[std::size_t(d)];
            if (!(h > least * plans_.heights[std::size_t(d)] && h < most * plans_.heights[std::size_t(d)] && h >= images)) return true;
        }
        return !Parts::chargesReach(plans_.charges, now); // the waves of a direct sum need the edges instead: in a tilted box one can grow by more than all heights do (SOLIS)
    }
    std::string usage() const
    {
        std::string s;
        for (const Limit& l : limits())
            if (l.fill > l.limit) s += std::string(s.empty() ? " (" : ", ") + l.name + " " + std::to_string(l.fill) + " of " + std::to_string(l.limit);
        return s.empty() ? s : s + ")";
    }
    void note(const std::string& text) const
    {
        if (log) log(text);
    }

    struct Plans // and what they were made for
    {
        int64_t               step = 0;
        std::array<double, 3> heights{}; // of the box
        Room                  room{};
        ChargePlan            charges{};
        PairPlan              pairs{};
        std::array<int, 2>    partners{}; // the most partners of a bead and of a charge within the radius of these lists, see tellPlans()
        std::array<int64_t, 3> past{ { 0, 0, -1 } }; // stride_, changedAt_ and failedAt_ at the checkpoint: when the loop looks at the box, and which plans it makes after a full list
    };
    static void all(Numbers& to, Plans& p) { to(p.step, p.heights, p.room, p.charges, p.pairs, p.partners, p.past); }
    void        remember(const std::array<int64_t, 3>& past) { stride_ = int(past[0]), changedAt_ = past[1], failedAt_ = past[2], tries_ = 0; }
    bool        unpack(const std::vector<int64_t>& kept, Plans& p) const
    {
        if (kept.empty() || kept.front() != mark_) return false;
        int64_t mark = 0;
        Numbers from(kept);
        try
        {
            from(mark), all(from, p);
        }
        catch (const std::out_of_range&)
        {
            return false;
        }
        return from.atEnd();
    }
    std::vector<int64_t> packed() const
    {
        int64_t mark = mark_;
        Plans   p = plans_, back;
        p.past    = { stride_, changedAt_, failedAt_ };
        Numbers to;
        to(mark), all(to, p);
        if (!unpack(to.all(), back) || !(back.pairs == p.pairs && back.charges == p.charges && back.room == p.room && back.heights == p.heights && back.partners == p.partners && back.past == p.past)) throw std::logic_error("these plans can't be kept");
        return to.all();
    }
    bool old() const { return step_ - plans_.step >= planLife(); }

    // The positions of a state for the planners. x: takes them, and has to live as long as the frame
    Frame frameOf(const HostState& h, std::vector<std::array<float, 3>>& x) const
    {
        const std::size_t n = h.x.size();
        Frame             frame;
        frame.box.edge = { h.coupling.box[0], h.coupling.box[1], h.coupling.box[2] };
        frame.box.tilt = s_.box.tilt;
        const float3 len = edges(h.coupling.box);
        x.resize(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            float3 q = make_float3(h.x[i].x, h.x[i].y, h.x[i].z);
            if (!intoBox(q, len, s_.box.tilt)) throw Stop(kNonFinite, h.step, "bead " + std::to_string(i + 1) + " has no usable position");
            x[i] = { q.x, q.y, q.z };
        }
        frame.x = &x;
        return frame;
    }
    // What the planner would want today for those lists that are full. To be asked before it makes new ones: the kernel of the lists may take as much shared memory as
    // the last builder has said, and that has to be one of the new lists.
    std::vector<Limit> asksOfNow(const HostState& h, const std::vector<Limit>& full) const
    {
        std::vector<Limit>                all;
        std::vector<std::array<float, 3>> x;
        const Frame                       frame = frameOf(h, x);
        for (const bool charges : { false, true })
        {
            if (std::none_of(full.begin(), full.end(), [charges](const Limit& l) { return l.fill > l.limit && (std::strstr(l.name, "charge") != nullptr) == charges; })) continue;
            try
            {
                for (const Limit& l : Parts::asks(s_, frame, plans_.pairs, charges)) all.push_back(l);
            }
            catch (const std::exception&) // no memory for the trials. A line in the log may not end a run, and an error that lasts meets the planner, too
            {
                (void)cudaGetLastError();
            }
        }
        return all;
    }
    // One line for each list that was full: what the card needed, what the old and the new plan have, what the planner would want today for the lists of the old one
    // (left out if the card has no memory for that), and the most partners that a bead has within their radius, now and when the old plan was made. The host counts
    // those from the positions alone, so a mistake of the card can't look like beads that have crowded together (VERA).
    void tellPlans(const HostState& h, const Plans& was, const std::vector<Limit>& full, const std::vector<Limit>& want)
    {
        std::vector<std::array<float, 3>> x;
        const Frame                       frame = frameOf(h, x);
        for (const Limit& l : full)
        {
            if (l.fill <= l.limit) continue;
            const std::string name    = l.name;
            const bool        charges = name.find("charge") != std::string::npos;
            const std::string code    = std::string(charges ? "charge_" : "lj_") + (name.find("rows") == 0 ? "rows" : name.find("slots") == 0 ? "slots" : name.find("groups") == 0 ? "groups" : name.find("beads") == 0 ? "columns" : "other");
            std::string       now     = "none", asks; // none: no lists of this kind any more
            for (const Limit& m : limits())
                if (name == m.name) now = std::to_string(m.limit);
            for (const Limit& m : want)
                if (name == m.name) asks = " asks=" + std::to_string(m.limit);
            const double radius = Parts::radii(was.pairs)[charges];
            char         text[320];
            std::snprintf(text, sizeof text, "GMX5X_NEW_PLAN step=%lld full=%s used=%d old=%d new=%s%s room=%g rc_old=%.3f rc=%.3f radius_old=%.3f partners=%d partners_old=%d", static_cast<long long>(h.step), code.c_str(),
                          l.fill, l.limit, now.c_str(), asks.c_str(), double(charges ? plans_.room.charges : plans_.room.lists), was.charges.rc, plans_.charges.rc, radius,
                          Parts::partners(s_, frame, radius, charges), was.partners[charges]);
            note(text);
        }
    }

    void planFor(const HostState& h, bool always)
    {
        std::vector<std::array<float, 3>> x;
        const Frame                       frame = frameOf(h, x);
        Plans                             p;
        p.step = h.step, p.heights = frame.box.heights(), p.room = room_;
        for (double below = std::numeric_limits<double>::infinity();;)
        {
            p.charges = Parts::planCharges(s_, frame, card_, below); // throws if no cutoff is left
            try
            {
                p.pairs = Parts::planPairs(s_, frame, p.charges, card_, room_);
                break;
            }
            catch (const NoRoomForCharges& e)
            {
                if (p.charges.form != Coulomb::Ewald || !(p.charges.rc < below)) throw; // the cutoff of a reaction field is physics
                below = p.charges.rc;
                char rc[32];
                std::snprintf(rc, sizeof rc, "%.2f", below);
                note(std::string("cutoff ") + rc + " nm: " + e.what() + ". Now with a shorter one");
            }
        }
        p.partners = { Parts::partners(s_, frame, Parts::radii(p.pairs)[0], false), Parts::partners(s_, frame, Parts::radii(p.pairs)[1], true) };
        use(std::move(p), h, always);
    }
    // The old plans can't go on: their lists make room on the card for the trials of the planner
    void drop()
    {
        for (auto& g : graphs_) cudaGraphExecDestroy(g.second);
        graphs_.clear();
        mesh_.reset(), pairs_.reset();
        knowCharges();
    }
    // The table of the charged beads belongs to the direct sum, and all launches that move beads write it: on every step, whoever takes the forces
    void knowCharges()
    {
        static_assert(Update::kPlacesCharges, "an update that doesn't write State::pointOfCharge would leave the direct sum with old positions");
        st_.chargeOfSlot = nullptr, st_.pointOfCharge = nullptr;
        if constexpr (CanSum<Pairs, Mesh>::value)
            if (mesh_) st_ = mesh_->withCharges(st_);
    }
    // New plans would only have been better: those of before go on. use() may have taken their parts apart already
    void keep(Plans p, const HostState& h, const std::string& why)
    {
        note("step " + std::to_string(h.step) + ": the plans of step " + std::to_string(p.step) + " stay, because there are no new ones: " + why);
        use(std::move(p), h, true);
    }
    void use(Plans p, const HostState& h, bool always) // always: also if they are the present ones
    {
        const bool sameQ = pairs_ && p.charges == plans_.charges && p.room.charges == plans_.room.charges; // the lists of the mesh grow with this room
        const bool same  = !always && sameQ && p.pairs == plans_.pairs;
        const bool later = update_ != nullptr; // the first ones are in the line GMX5X_PATH
        if (!same)
        {
            for (auto& g : graphs_) cudaGraphExecDestroy(g.second);
            graphs_.clear();
            if (!sameQ) mesh_.reset(); // first give the memory back
            pairs_.reset();
            pairs_.reset(new Pairs(s_, p.pairs));
            if (!mesh_ && p.charges.form == Coulomb::Ewald) mesh_.reset(new Mesh(s_, p.charges, card_, p.room));
            knowCharges();
            if constexpr (CanJoin<Pairs, Mesh>::value)
            {
                if (mesh_ && mesh_->inside(Step{})) withPhases(Step{}, [&](const auto& phases) { pairs_->prepare(phases); });
            }
            if (apart_) apart(); // also the new one
            if (!update_)
            {
                bool any = false;
                for (int k = 0; k < kKinds; ++k) any = any || (Kind(k) != Kind::Constraint && !s_.of(Kind(k)).empty());
                for (Kind k : { Kind::Site2, Kind::Site2FD, Kind::Site3, Kind::Site3FD, Kind::Site3FAD, Kind::Site3Out, Kind::Site4FDN, Kind::SiteN }) hasSites_ = hasSites_ || !s_.of(k).empty();
                if (any || s_.pull) terms_.reset(new Terms(s_, card_));
                update_.reset(new Update(s_, card_));
                mover_.reset(moving::Mover::make(s_, update_->hasNonlinearSites(), s_.coupling.nstpcouple > 0));
                if constexpr (TakesForces<Update>::value)
                    if (cards_) cards_->carriedBy(update_->places());
                upload(settings_, &s_.coupling, 1);
                numbers_.reset(new CouplingNumbers(s_.coupling, stream_));
                suspectFrom_ = tablesOf_, tablesOf_ = h.step;
            }
            st_.clear = canGather();
            if constexpr (CanGather<Pairs, Update>::value && CanJoin<Pairs, Mesh>::value)
            {
                if (st_.clear) withGuest(Step{}, [&](const auto& guest) { pairs_->prepareTogether(guest); });
            }
            if constexpr (CanSum<Pairs, Mesh>::value)
            {
                Step pressure;
                pressure.couple.pressure = true;
                if (mesh_) mesh_->sumInPieces(!st_.clear, !piecesPlain_); // on plain steps the waves may be in the launch of all pair forces
                pairs_->sumInPieces(sumsInPieces(Step{}), sumsInPieces(pressure));
            }
            if (later) note("GMX5X_PLANS step=" + std::to_string(h.step) + " " + pairs_->path() + " " + (mesh_ ? mesh_->path() : std::string("mesh=none")));
        }
        plans_    = std::move(p);
        room_     = plans_.room;
        schedule_ = Schedule(s_.periods, s_.coupling, plans_.pairs.renew, plans_.pairs.renewCharges, searchEvery(plans_.pairs.search, plans_.pairs.renew), fresh_);
        schedule_.endAt(end_);
        load(h, always);
    }

    // Everything of a state onto the card, in input order; the first step after it makes a new order anyway. own: words and masses of the beads come from the input
    // and not with the state. That may be one of a run with other words (then beads could be left that nobody moves), or it comes from memory that is in doubt.
    void load(const HostState& h, bool own = false)
    {
        const std::size_t   n = h.x.size();
        std::vector<float4> x, v;
        if (own)
        {
            x = h.x, v = h.v;
            for (std::size_t i = 0; i < n; ++i) x[i].w = wordAsFloat(s_.word[i]), v[i].w = s_.mass[i] > 0.0f ? 1.0f / s_.mass[i] : 0.0f;
        }
        upload(st_.x, own ? x.data() : h.x.data(), n);
        upload(st_.v, own ? v.data() : h.v.data(), n);
        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        upload(st_.inputOfSlot, order.data(), n);
        upload(st_.slotOfInput, order.data(), n);
        upload(coupling_, &h.coupling, 1);
        if (st_.clear) V79_CHECK(cudaMemsetAsync(st_.f, 0, n * sizeof(float4), stream_)); // the last step may have ended between its forces and its update
        if constexpr (CanSum<Pairs, Mesh>::value)
            if (mesh_) mesh_->clearSums(stream_);
        LoopState    now;
        Accumulators old, acc{}; // the constraint warnings count for the whole run, see kWarnConstraint
        download(&now, loop_, 1);
        download(&old, st_.acc, 1);
        acc.constraintWarnings = old.constraintWarnings;
        if (backTo_ >= 0) now.records = backTo_, acc.constraintWarnings = backWarnings_, backTo_ = -1;
        now.epochStart = h.step, behind_ = 0;
        upload(loop_, &now, 1);
        upload(st_.acc, &acc, 1);
        step_ = lastSearch_ = h.step, open_ = false;
        if (cards_) cards_->back(h.step);
        newOrder_ = true;
        numbers_->reach(stream_, settings_, h.step, true);
        if (s_.pull) terms_->startPull(h.step, h.pullCentres);
    }
    // The state on the host: of the last good search step, or of now
    HostState fetch(bool kept)
    {
        const std::size_t n = std::size_t(st_.n);
        HostState         h;
        h.x.resize(n), h.v.resize(n);
        if (kept)
        {
            Kept k;
            download(&k, kept_, 1);
            download(h.x.data(), xIn_, n);
            download(h.v.data(), vIn_, n);
            h.coupling = k.coupling;
            h.step     = k.step;
            backTo_    = k.records, backWarnings_ = k.constraintWarnings;
            if (s_.pull) h.pullCentres = terms_->pullCentres(h.step);
            return h;
        }
        std::vector<float4> x(n), v(n);
        std::vector<int>    order(n);
        download(x.data(), st_.x, n);
        download(v.data(), st_.v, n);
        download(order.data(), st_.inputOfSlot, n);
        std::vector<char> has(n);
        for (int bead : order)
            if (bead < 0 || std::size_t(bead) >= n || has[std::size_t(bead)]++) throw Stop(kOrder, lastSearch_, flagText(kOrder) + " (after step " + std::to_string(lastSearch_) + ")");
        for (std::size_t i = 0; i < n; ++i) h.x[std::size_t(order[i])] = x[i], h.v[std::size_t(order[i])] = v[i];
        download(&h.coupling, coupling_, 1);
        h.step           = step_;
        const float3 len = edges(h.coupling.box);
        for (std::size_t i = 0; i < n; ++i) // into the box, as the next search step would do it: a checkpoint and the frame of its step hold the same numbers
        {
            float3 q = make_float3(h.x[i].x, h.x[i].y, h.x[i].z);
            if (!intoBox(q, len, s_.box.tilt)) throw Stop(kNonFinite, h.step, "bead " + std::to_string(i + 1) + " has no usable position");
            h.x[i].x = q.x, h.x[i].y = q.y, h.x[i].z = q.z;
        }
        if (s_.pull) h.pullCentres = terms_->pullCentres(h.step);
        return h;
    }
    HostFrame takeFrame(int64_t step, bool withV, bool withF) const
    {
        const std::size_t n = std::size_t(st_.n);
        HostFrame         f;
        f.step     = step;
        f.box.edge = { hostBox_[3 * kAhead], hostBox_[3 * kAhead + 1], hostBox_[3 * kAhead + 2] };
        f.box.tilt = s_.box.tilt;
        const auto take = [&](std::vector<std::array<float, 3>>& to, int part) {
            to.resize(n);
            std::memcpy(to.data(), hostFrame_ + std::size_t(part) * n, n * sizeof(float3));
        };
        take(f.x, 0);
        if (withV) take(f.v, 1);
        if (withF) take(f.f, 2);
        return f;
    }

    // ----------------------------------------------------------------------------------------------------------- memory
    uint32_t settle() // waits for the card and reads the flags
    {
        V79_CHECK(cudaStreamSynchronize(stream_));
        V79_CHECK(cudaGetLastError());
        uint32_t flags = 0;
        download(&flags, &st_.acc->flags, 1);
        return flags;
    }
    // Copies go through the stream and are waited for: others could still be under way when the next kernel starts.
    template<class T, class U>
    void upload(T* to, const U* from, std::size_t n)
    {
        static_assert(sizeof(T) == sizeof(U), "different types");
        if (n) V79_CHECK(cudaMemcpyAsync(const_cast<void*>(static_cast<const void*>(to)), from, n * sizeof(T), cudaMemcpyHostToDevice, stream_));
        V79_CHECK(cudaStreamSynchronize(stream_));
    }
    template<class T, class U>
    void download(T* to, const U* from, std::size_t n) const
    {
        static_assert(sizeof(T) == sizeof(U), "different types");
        if (n) V79_CHECK(cudaMemcpyAsync(to, from, n * sizeof(T), cudaMemcpyDeviceToHost, stream_));
        V79_CHECK(cudaStreamSynchronize(stream_));
    }
    template<class T>
    T* make(std::size_t n)
    {
        void* p = nullptr;
        if (cudaMalloc(&p, indexable(n) * sizeof(T)) != cudaSuccess) throw Refusal("memory", "not enough memory on the card, " + std::to_string((bytes_ + n * sizeof(T)) >> 20) + " MB asked for so far");
        owned_.push_back(p);
        bytes_ += n * sizeof(T);
        V79_CHECK(cudaMemsetAsync(p, 0, n * sizeof(T), stream_));
        return static_cast<T*>(p);
    }
    void allocate()
    {
        const std::size_t n = std::size_t(s_.size());
        demand(n > 0 && n <= std::size_t(kMaxBeads), "size", std::to_string(n) + " beads, 1 to " + std::to_string(kMaxBeads) + " are possible");
        V79_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        st_.n = int(n);
        st_.x = make<float4>(n), st_.v = make<float4>(n), st_.f = make<float4>(n), st_.p = make<uint4>(n);
        st_.inputOfSlot = make<int>(n), st_.slotOfInput = make<int>(n);
        st_.acc = make<Accumulators>(1);
        xIn_ = make<float4>(n), vIn_ = make<float4>(n), pIn_ = make<uint4>(n);
        coupling_ = make<CouplingState>(1), settings_ = make<CouplingSettings>(1), move_ = make<Move>(1);
        loop_ = make<LoopState>(1), kept_ = make<Kept>(1), ring_ = make<Record>(kRing), largest_ = make<unsigned>(1);
        st_.box = coupling_->box, st_.epochStart = &loop_->epochStart;
        st_.tilt = s_.box.tilt, st_.tilted = s_.box.tilted();
        checkCoupling(s_.coupling);
        for (cudaEvent_t& e : passed_) V79_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming | cudaEventBlockingSync));
        V79_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&hostFlags_), kAhead * sizeof(uint32_t), cudaHostAllocDefault));
        V79_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&hostBox_), 3 * (kAhead + 1) * sizeof(double), cudaHostAllocDefault));
    }
    void release()
    {
        if (!stream_) return;
        cudaStreamSynchronize(stream_);
        for (auto& g : graphs_) cudaGraphExecDestroy(g.second);
        graphs_.clear();
        cards_.reset(); // first: the sums for PLUMED can have a stream of their own, and what they write to goes with the others
        pairs_.reset(), mesh_.reset(), terms_.reset(), update_.reset(), mover_.reset(), numbers_.reset(), device_.reset();
        for (void* p : owned_) cudaFree(p);
        owned_.clear();
        for (cudaEvent_t& e : passed_)
            if (e) cudaEventDestroy(e), e = nullptr;
        for (void* p : { static_cast<void*>(hostFlags_), static_cast<void*>(hostBox_), static_cast<void*>(hostFrame_) })
            if (p) cudaFreeHost(p);
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }

    const System& s_;
    Card          card_;
    const int64_t mark_; // see markOf()
    cudaStream_t  stream_ = nullptr;
    State         st_{};
    bool          hasSites_ = false, fresh_ = true;

    std::unique_ptr<Pairs>  pairs_;
    const bool              late_ = [] { const char* e = std::getenv("GMX5X_STEP_NUMBER"); return !e || std::string(e) != "now"; }(); // now, for measurements: a launch in every single step brings it up to date
    const bool              hold_ = [] { const char* e = std::getenv("GMX5X_PLAN_HOLDS"); return !e || std::string(e) != "0"; }(); // 0, a test: always new plans when the box has left its range
    const bool              fieldJoint_ = [] { const char* e = std::getenv("GMX5X_FIELD_JOINT"); return !e || std::string(e) != "0"; }(); // 0, for measurements: few charges in launches of their own
    const bool              virialApart_ = [] { const char* e = std::getenv("GMX5X_VIRIAL_TERMS"); return e && std::string(e) == "apart"; }(); // see launchTerms()
    static bool             pieces(const char* how) { const char* e = std::getenv("GMX5X_PIECES"); return e && std::string(e) == how; }
    const bool              piecesApart_ = pieces("apart"), piecesPlain_ = pieces("plain"); // see launchTerms() and sumsInPieces()
    std::unique_ptr<Mesh>   mesh_;
    std::unique_ptr<Terms>  terms_;
    std::unique_ptr<Update> update_;
    std::unique_ptr<moving::Mover> mover_; // null: two launches for the scaling and the sites
    std::unique_ptr<CouplingNumbers> numbers_; // made anew together with update_
    static_assert(CouplingNumbers::kSteps >= Schedule::kLongest, "one graph needs more random numbers");
    std::unique_ptr<PlumedHost> plumed_;
    std::unique_ptr<BiasDevice> device_;
    std::unique_ptr<CardSums>   cards_; // what PLUMED leaves to the card, if anything
    std::deque<Bias>        biases_; // of the steps since the last search step that is known to be good
    Turns&                  turns_ = turnsHere();
    GroupForces             forUpdate_; // forces of PLUMED on centres that launch 10 of this step takes along (KIRA)
    Plans                   plans_{};
    Room                    room_{}; // for the next plans
    Schedule                schedule_;

    float4 *           xIn_ = nullptr, *vIn_ = nullptr;
    uint4*             pIn_      = nullptr;
    CouplingSettings*  settings_ = nullptr;
    CouplingState*     coupling_ = nullptr;
    Move*              move_     = nullptr;
    LoopState*         loop_     = nullptr;
    Kept*              kept_     = nullptr;
    unsigned*          largest_  = nullptr; // force, see largestForce()
    Record*            ring_     = nullptr;
    float3 *           frame_ = nullptr, *hostFrame_ = nullptr;
    uint32_t*          hostFlags_ = nullptr;
    double*            hostBox_   = nullptr;

    std::map<std::string, cudaGraphExec_t> graphs_;
    std::array<cudaEvent_t, kAhead>        passed_{};
    std::vector<void*>                     owned_;
    std::vector<Record>                    records_;
    PullRows                               rows_;
    int64_t                                pulled_ = 0; // the first step whose row isn't in rows_ yet
    std::size_t                            bytes_ = 0;
    int64_t                                step_ = 0, taken_ = 0, failedAt_ = -1, backTo_ = -1, checkpoint_ = -1, lastSearch_ = 0, end_ = INT64_MAX;
    int                                    tries_ = 0, newPlans_ = 0, newBoxes_ = 0, keptPlans_ = 0, backWarnings_ = 0;
    int64_t                                doubtAt_ = -1, doubtEnd_ = 0; // the kept step and the end of the steps that are repeated because of the flags doubt_
    int64_t                                renewedAt_ = -1;              // the kept step from where they are repeated with new tables
    int64_t                                failedIn_  = -1;              // the step in which a flag has come again
    int64_t                                gaveUp_    = -1, excuse_ = -1; // the step that forcesOf() has just given up for its box, and the same if the flags doubt_ came up then: the repeat ends in front of that step, so they may well not come again
    int64_t                                tried_     = 0;               // the end of an epoch of steps that run one by one, if a flag has stopped it. step_ is still at its start
    bool                                   apart_     = false;           // the mesh has to work in launches of its own, see kLaunchOrder
    bool                                   begun_     = false;           // the forces of the step that comes next have been calculated already, and one of them has raised a flag
    bool                                   open_      = false;           // the forces of a step have been launched, but not its update. Only load() may end such a step: it clears all that the next launches add to
    int                                    stride_    = 0;               // > 0: the box changes so fast that it leaves the range of any plan within an epoch, so the loop looks after so many steps
    int64_t                                changedAt_ = 0;               // the step of the last new plans for another size of the box
    int64_t                                tablesOf_ = 0, suspectFrom_ = 0; // the step at which the tables were copied to the card, and the time before that
    uint32_t                               doubt_  = 0;
    int                                    faults_ = 0;
    std::size_t                            chain_ = 0;
    int64_t                                searches_ = 0; // those of steps that were done again count twice
    int64_t                                stretches_ = 0, proven_ = 0; // see twice()
    bool                                   newOrder_ = true; // the slots have no order yet
    bool                                   boxLeft_  = false; // the box has left the range of the plans in a step that was written, see output(): the plans are made before the next one
    bool                                   plumedEnds_ = false;
    int                                    behind_ = 0; // steps by which the step number on the card is behind step_, see upToDate()
    uint32_t                               warned_ = 0;
};

#endif // __CUDACC__

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_LOOP_CUH
