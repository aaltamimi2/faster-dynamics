// CG-V79: PLUMED in the step loop (ORION, contract section 9). PLUMED runs on the CPU while the card computes the forces of the same step. It gets the
// positions of the beads that it asks for and nothing else, and its forces and virial go back before the forces of virtual sites are spread.
//
//   PlumedHost   what has to be said to PLUMED 2.9 for one step, through its C interface                       host
//   CardBoard    centres and contacts that PLUMED leaves to the card, see orion_v79_cv.hpp                      host
//   BiasDevice   lists, positions and forces between host and card. The kernels write and read them in the host's  nvcc
//                pinned memory: a copy between two launches would take longer than the numbers of a few beads do
//
// PLUMED takes a shorter list of beads as if it were one of several ranks (setAtomsNlocal, setAtomsGatindex), so bias, forces and files are the same as with all
// positions. It is asked once per step: after a step back the loop uses the bias that the step had.
// The interface: https://www.plumed.org/doc-v2.9/developer-doc/html/_how_to_plumed_your_m_d.html and stock's plumedforceprovider.cpp.
#ifndef GMX5X_ORION_V79_BIAS_CUH
#define GMX5X_ORION_V79_BIAS_CUH

#include "orion_v79_cv.hpp"
#include "orion_v79_state.cuh"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cstdint>
#include <cstring>

namespace gmx5x
{
namespace v79
{

struct Bias // of one step
{
    int64_t             step = -1;
    std::vector<int>    beads;           // input order numbers, rising
    std::vector<float3> force;           // of the same beads
    float               virial[9] = {};  // half of PLUMED's: -1/2 sum x f, the row is the axis of the position
    float               scale     = 1.0f; // of all other forces and virials: 1 unless a bias acts on the potential energy
    bool                energy    = false; // PLUMED has asked for the potential energy
    std::array<uint64_t, 2> seen{};       // of the positions and the box that it was calculated from, see seenOf()
    std::vector<CardNeed>              needs; // what the card has calculated for it
    std::vector<std::array<double, 9>> on;    // and the forces on these variables, see CardBoard::forces
};
// Two sums over the bits. If a step is repeated, they tell whether PLUMED has had the same numbers before.
inline std::array<uint64_t, 2> seenOf(const float3* x, std::size_t n, const Box& box, const std::vector<double>& fromCard)
{
    std::array<uint64_t, 2> s{};
    const auto              add = [&s](float v) {
        uint32_t bits;
        std::memcpy(&bits, &v, sizeof bits);
        s[0] += bits, s[1] += s[0];
    };
    for (std::size_t k = 0; k < n; ++k) add(x[k].x), add(x[k].y), add(x[k].z);
    for (double e : box.edge) add(float(e)), add(float(e - double(float(e))));
    for (double v : fromCard)
    {
        uint64_t bits;
        std::memcpy(&bits, &v, sizeof bits);
        s[0] += bits, s[1] += s[0];
    }
    return s;
}

class PlumedHost
{
public:
    PlumedHost(PlumedCommand cmd, const System& s) : cmd_(std::move(cmd)), s_(s), board_(s)
    {
        int api = 0;
        cmd_("getApiVersion", &api);
        demand(api >= 10, "plumed-version", "PLUMED 2.9 or later is needed, this library has interface version " + std::to_string(api));
        show(s.box);
        // Can it leave sums over many beads to the card? An unknown command would be an error in its log file, the name of an unknown action isn't
        cmd_("checkAction GMX5X_CARD", &knowsCard_);
        if (knowsCard_ && CardBoard::wanted() && !s.box.tilted()) cmd_("setCardVariables", board_.table());
    }
    CardBoard& board() { return board_; }
    bool       knowsCard() const { return knowsCard_ != 0; }

    // The next step from `step` on, at most `last`, that PLUMED takes part in; -1 if there is none. Its needs are then in beads() and energy(). PLUMED may be
    // asked only once per step, so the answer is kept until calculate() has used it.
    int64_t next(int64_t step, int64_t last)
    {
        if (asked_ >= step && active_) return asked_ <= last ? asked_ : -1;
        for (int64_t s = std::max(step, asked_ + 1); s <= last; ++s)
        {
            ask(s);
            if (active_) return s;
        }
        return -1;
    }
    int64_t                 asked() const { return asked_; }
    const std::vector<int>& beads() const { return beads_; }
    const std::vector<CardNeed>& needs() const { return board_.needs; }
    bool                    energy() const { return energy_; }

    // x: positions of beads(), in this order; the values of needs() are on the board. The potential energy counts only with energy(). checkpoint: PLUMED writes
    // its files out completely.
    Bias calculate(const float3* x, const Box& box, double potential, bool checkpoint)
    {
        Bias b;
        b.step              = asked_;
        b.beads             = beads_;
        b.needs             = board_.needs;
        b.energy            = energy_;
        b.seen              = seenOf(x, beads_.size(), box, board_.numbers(b.needs));
        std::vector<int>& index = b.beads;
        const bool        none  = index.empty(); // a bias on the potential energy alone; one entry is needed all the same to see its factor
        const float3      zero  = make_float3(0.0f, 0.0f, 0.0f);
        if (none) index.push_back(0), x = &zero;
        const std::size_t n = index.size();
        b.force.assign(n, zero), m_.resize(n), q_.resize(n);
        for (std::size_t k = 0; k < n; ++k) m_[k] = s_.mass[std::size_t(index[k])], q_[k] = s_.charge.empty() ? 0.0f : s_.charge[std::size_t(index[k])];

        int   local = int(n), stop = 0, now = checkpoint ? 1 : 0;
        float virial[9], energy = float(potential);
        std::fill(virial, virial + 9, -0.0f); // see hasWork()
        show(box);
        give(&local, index.data(), x, m_.data(), q_.data(), &stop, b.force.data(), virial);
        cmd_("doCheckPoint", &now);
        if (energy_)
        {
            // PLUMED multiplies the forces and the virial that it finds by 1 - dV/dE. A trial with one huge force shows this factor. A bead that nobody has asked
            // for can't show it: PLUMED may add the force of an earlier step to it.
            constexpr float kHuge = 1e30f;
            cmd_("setEnergy", &energy);
            b.force[0].x = kHuge;
            cmd_("shareData", nullptr), cmd_("performCalcNoUpdate", nullptr);
            b.scale = b.force[0].x / kHuge;
            std::fill(b.force.begin(), b.force.end(), zero), std::fill(virial, virial + 9, -0.0f);
        }
        board_.noForces();
        cmd_("shareData", nullptr);
        cmd_("performCalc", nullptr);
        if (touched(virial)) tells_ = Tells::Yes;
        else if (seen_ && (!none || energy_)) tells_ = Tells::No; // at the very first step PLUMED takes all beads for their masses, also without work
        seen_ = true;
        if (none) b.beads.clear(), b.force.clear();
        for (const CardNeed& k : b.needs) b.on.push_back(board_.forces[std::size_t(k.number)]);
        for (std::size_t k = 0; k < 9; ++k) b.virial[k] = 0.5f * virial[k];
        if (stop != 0 && stop_ < 0) stop_ = asked_;
        active_ = false;
        return b;
    }
    bool wantsToStop(int64_t step) const { return stop_ == step; } // the wish came in this step; steps before it can be repeated later

private:
    enum class Tells
    {
        Unknown,
        Yes,
        No
    };
    static bool touched(const float (&virial)[9])
    {
        return std::any_of(virial, virial + 9, [](float v) { return v != 0.0f || !std::signbit(v); });
    }
    void show(const Box& box)
    {
        const auto h = box.matrix();
        for (std::size_t k = 0; k < 9; ++k) cell_[k] = float(h[k / 3][k % 3]);
    }
    void give(const int* local, const int* index, const float3* x, const float* mass, const float* charge, int* stop, float3* force, float* virial)
    {
        // PLUMED keeps a copy of the list, and with every new one it clears a table over all beads of the system: 50 us per 100,000 beads (found by SOLIS)
        if (given_.size() != std::size_t(*local) || !std::equal(given_.begin(), given_.end(), index))
        {
            cmd_("setAtomsNlocal", local);
            cmd_("setAtomsGatindex", index);
            given_.assign(index, index + *local);
        }
        cmd_("setPositions", x), cmd_("setMasses", mass), cmd_("setCharges", charge), cmd_("setBox", cell_);
        cmd_("setStopFlag", stop), cmd_("setForces", force), cmd_("setVirial", virial);
    }
    // Has a step without beads work for PLUMED, such as a bias on the volume or PRINT of the time? There is no command that tells. But performCalcNoUpdate, which
    // writes and remembers nothing, adds to the virial if there is work and leaves the memory alone if not, and -0 + 0 = +0. The box is the last one here, so a
    // step with work is calculated again with its own. If a version of PLUMED doesn't show it in this way, every step counts as one with work: slow, but right.
    bool hasWork(const long& step)
    {
        const int   one = 1, none = 0;
        int         stop = 0;
        float3      x = make_float3(0.0f, 0.0f, 0.0f), f = x;
        const float nothing = 0.0f;
        float       virial[9];
        std::fill(virial, virial + 9, -0.0f);
        give(&one, &none, &x, &nothing, &nothing, &stop, &f, virial);
        cmd_("shareData", nullptr), cmd_("performCalcNoUpdate", nullptr);
        if (touched(virial)) tells_ = Tells::Yes;
        else if (tells_ == Tells::Yes) return false;
        cmd_("setStepLong", &step); // a calculation locks the data of its step, this opens them again
        return true;
    }
    void ask(int64_t step)
    {
        const long now = long(step);
        int        n = 0, needed = 0;
        const int* list = nullptr;
        board_.needs.clear();
        cmd_("setStepLong", &now);
        cmd_("prepareDependencies", nullptr);
        cmd_("createFullList", &n);
        cmd_("getFullList", &list);
        beads_.assign(list, list + n);
        cmd_("clearFullList", nullptr);
        cmd_("isEnergyNeeded", &needed);
        if (!std::is_sorted(beads_.begin(), beads_.end())) std::sort(beads_.begin(), beads_.end());
        energy_ = needed != 0;
        active_ = n > 0 || energy_ || !board_.needs.empty() || hasWork(now);
        asked_  = step;
    }

    PlumedCommand      cmd_;
    const System&      s_;
    CardBoard          board_;
    int                knowsCard_ = 0;
    std::vector<int>   beads_, given_;
    std::vector<float> m_, q_;
    float              cell_[9];
    int64_t            asked_ = INT64_MIN, stop_ = -1;
    Tells              tells_ = Tells::Unknown;
    bool               active_ = false, energy_ = false, seen_ = false;
};

#ifdef __CUDACC__

constexpr int kBiasThreads = 256;

struct BiasHead
{
    double   box[3];
    uint32_t flags; // of all steps before
};
// Positions for PLUMED, in front of launch 1 of a step, the box and the flags. If this step makes a new order, the beads go into the box first, as stock does.
// Work for blocks of 128 threads: it rides in the launch for the sums, if the card calculates some, see orion_v79_cards.cuh
struct GivePositions
{
    State      st;
    const int* list;
    int        n;
    bool       wrap;
    float3*    out; // both in the memory of the host. out: with room for whole blocks
    BiasHead*  head;
    V79_HD int blocks() const { return n > 128 ? (n + 127) / 128 : 1; }
    union Room // in shared memory: the positions go to the host in whole lines of 128 bytes. Single numbers would take much longer
    {
        float3 one[128];
        uint4  line[96];
    };
    __device__ __forceinline__ void run(int block) const
    {
        __shared__ Room to;
        piece(block, threadIdx.x, to);
    }
    // The work of a block for any 128 threads, t: which of them. Beyond the last piece it only takes part in __syncthreads()
    __device__ __forceinline__ void piece(int block, const int t, Room& to) const
    {
        const int k = block * 128 + t, words = (3 * min(n - block * 128, 128) + 31) / 32 * 8;
        if (k == 0)
        {
            for (int d = 0; d < 3; ++d) head->box[d] = st.box[d];
            head->flags = st.acc->flags;
        }
        float3 q = make_float3(0.0f, 0.0f, 0.0f);
        if (k < n)
        {
            const float4 x = st.x[st.slotOfInput[list[k]]];
            q              = make_float3(x.x, x.y, x.z);
            if (wrap) intoBox(q, edges(st.box), st.tilt); // a lost bead sets a flag when the step makes its order
        }
        to.one[t] = q;
        __syncthreads();
        if (t < words) reinterpret_cast<uint4*>(out)[96 * block + t] = to.line[t];
    }
};
template<int = 0>
__global__ void __launch_bounds__(128) giveKernel(const GivePositions work)
{
    work.run(blockIdx.x);
}
template<int = 0>
__global__ void __launch_bounds__(kBiasThreads) takeKernel(const State st, const int* __restrict__ list, const float3* __restrict__ force, const int n)
{
    const int k = blockIdx.x * kBiasThreads + threadIdx.x;
    if (k >= n) return;
    float4&      f = st.f[st.slotOfInput[list[k]]];
    const float3 b = force[k];
    if (!(fabsf(b.x) < FLT_MAX && fabsf(b.y) < FLT_MAX && fabsf(b.z) < FLT_MAX)) atomicOr(&st.acc->flags, uint32_t(kNonFinite));
    f.x += b.x, f.y += b.y, f.z += b.z;
}
struct BiasVirial
{
    float w[9];
};
// The virial of the bias. With a bias on the potential energy all other virials of the step so far get PLUMED's factor, like the forces (scaleKernel).
template<int = 0>
__global__ void biasVirialKernel(const State st, const BiasVirial v, const float scale)
{
    const int k = threadIdx.x;
    if (k < 6) st.acc->sums.virialForces[k] *= scale, st.acc->sums.virialMesh[k] *= scale;
    if (k < 9) st.acc->sums.virialPull[k] *= scale, st.acc->sums.virialBias[k] += v.w[k];
}
template<int = 0>
__global__ void __launch_bounds__(kBiasThreads) scaleKernel(const State st, const float scale)
{
    const int i = blockIdx.x * kBiasThreads + threadIdx.x;
    if (i >= st.n) return;
    st.f[i].x *= scale, st.f[i].y *= scale, st.f[i].z *= scale;
}

class BiasDevice
{
public:
    explicit BiasDevice(int beads, cudaStream_t q) : n_(std::size_t(beads)), q_(q)
    {
        const auto check = [](cudaError_t e, const char* what) {
            if (e != cudaSuccess) throw std::runtime_error(std::string("PLUMED bridge, ") + what + ": " + cudaGetErrorString(e));
        };
        check(cudaMalloc(&list_, n_ * sizeof(int)), "memory on the card");
        check(cudaHostAlloc(reinterpret_cast<void**>(&hostList_), n_ * sizeof(int), cudaHostAllocDefault), "pinned memory");
        check(cudaHostAlloc(reinterpret_cast<void**>(&hostForce_), n_ * sizeof(float3), cudaHostAllocDefault), "pinned memory");
        check(cudaHostAlloc(reinterpret_cast<void**>(&hostPosition_), (n_ + 127) / 128 * 128 * sizeof(float3), cudaHostAllocDefault), "pinned memory"); // see GivePositions
        check(cudaHostAlloc(reinterpret_cast<void**>(&head_), sizeof(BiasHead), cudaHostAllocDefault), "pinned memory");
        check(cudaEventCreateWithFlags(&arrived_, cudaEventDisableTiming), "event");
        check(cudaEventCreateWithFlags(&read_, cudaEventDisableTiming), "event");
    }
    BiasDevice(const BiasDevice&) = delete;
    BiasDevice& operator=(const BiasDevice&) = delete;
    ~BiasDevice()
    {
        cudaFree(list_);
        for (void* p : { static_cast<void*>(hostList_), static_cast<void*>(hostForce_), static_cast<void*>(hostPosition_), static_cast<void*>(head_) }) cudaFreeHost(p);
        if (arrived_) cudaEventDestroy(arrived_);
        if (read_) cudaEventDestroy(read_);
    }
    std::size_t bytes() const { return n_ * sizeof(int); }
    void        renew() { shown_.clear(); } // the list goes to the card again

    // Queues: the positions of these beads (none if null), the box and the flags go to the host. wrap: the coming step makes a new order.
    void ask(const State& st, const std::vector<int>* beads, bool wrap)
    {
        const GivePositions work = give(st, beads, wrap);
        giveKernel<><<<work.blocks(), 128, 0, q_>>>(work);
        asked();
    }
    GivePositions give(const State& st, const std::vector<int>* beads, bool wrap) // the same for a launch that somebody else makes; asked() behind it
    {
        const std::size_t n = beads ? beads->size() : 0;
        if (n) show(*beads);
        return { st, list_, int(n), wrap, hostPosition_, head_ };
    }
    void asked() { asked(q_); }
    void asked(cudaStream_t q) { cudaEventRecord(arrived_, q); } // the launch went into this stream
    // Waits for them. Returns the flags of all steps before.
    uint32_t wait()
    {
        if (cudaEventSynchronize(arrived_) != cudaSuccess) throw std::runtime_error("PLUMED bridge: the card has stopped");
        return head_->flags;
    }
    uint32_t flags() const { return head_->flags; } // when somebody else has waited for them, see Contacts::arrive(). They may already have some of this step
    const float3* positions() const { return hostPosition_; }
    const double* box() const { return head_->box; }

    // Queues the bias: launch 7 of the contract. Everything before it in the stream has added its forces.
    void add(const State& st, const Bias& b, bool pressure)
    {
        const std::size_t n = b.beads.size();
        if (b.scale != 1.0f) scaleKernel<><<<(st.n + kBiasThreads - 1) / kBiasThreads, kBiasThreads, 0, q_>>>(st, b.scale);
        if (n)
        {
            show(b.beads);
            cudaEventSynchronize(read_); // the card has read what this memory had for an earlier step
            std::copy(b.force.begin(), b.force.end(), hostForce_);
            takeKernel<><<<(int(n) + kBiasThreads - 1) / kBiasThreads, kBiasThreads, 0, q_>>>(st, list_, hostForce_, int(n));
            cudaEventRecord(read_, q_);
        }
        if (!pressure) return;
        BiasVirial v;
        std::copy(b.virial, b.virial + 9, v.w);
        biasVirialKernel<><<<1, 9, 0, q_>>>(st, v, b.scale);
    }

private:
    void show(const std::vector<int>& beads) // the list goes to the card, unless it is there already
    {
        if (beads == shown_) return;
        cudaEventSynchronize(read_);
        std::copy(beads.begin(), beads.end(), hostList_);
        if (cudaMemcpyAsync(list_, hostList_, beads.size() * sizeof(int), cudaMemcpyHostToDevice, q_) != cudaSuccess) throw std::runtime_error("PLUMED bridge: a copy failed");
        cudaEventRecord(read_, q_);
        shown_ = beads;
    }

    std::size_t      n_;
    cudaStream_t     q_;
    int *            list_ = nullptr, *hostList_ = nullptr;
    float3 *         hostForce_ = nullptr, *hostPosition_ = nullptr;
    BiasHead*        head_ = nullptr;
    cudaEvent_t      arrived_ = nullptr, read_ = nullptr; // the card has written positions and head; it has read list and forces
    std::vector<int> shown_; // the list that is on the card
};

#endif // __CUDACC__

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_BIAS_CUH
