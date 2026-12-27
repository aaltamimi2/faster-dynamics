// CG-V79: the variables that PLUMED leaves to the card, for the loop (ORION): Centres of KIRA and Contacts of ORION behind the numbers of the CardBoard.
// All that PLUMED needs from the card in a step comes from one launch, and its forces go back in one (KIRA, SOLIS): a small launch takes some microseconds, whatever it does.
#ifndef GMX5X_ORION_V79_CARDS_CUH
#define GMX5X_ORION_V79_CARDS_CUH

#include "atlas_v79_nb.cuh"
#include "kira_v79_centres.cuh"
#include "orion_v79_bias.cuh"
#include "orion_v79_contacts.cuh"
#include "orion_v79_cv.hpp"

#include <optional>

namespace gmx5x
{
namespace v79
{

#ifdef __CUDACC__

struct SumsAndPositions // two pieces of work for blocks of 128 threads as one
{
    kira::CentreSums sums;
    GivePositions    give;
    V79_HD int       blocks() const { return sums.blocks() + give.blocks(); }
    __device__ __forceinline__ void run(int block) const
    {
        const int first = sums.blocks(); // the sums first: with an offset in their block number they need one register too many on sm_70
        if (block < first) sums.run(block);
        else give.run(block - first);
    }
};
// A piece of kira::CentreSums in which each of the 128 threads has one bead at most (CentreList::perChunk), t: which of them. Nothing has to be kept from round to round, so it gets by with the few
// registers of a launch of pair forces. The operations and their order are those of CentreSums::run(), and so are the bits. Beyond the last piece it only takes part in __syncthreads()
struct CentreRoom // in shared memory
{
    float shifts[4][3], origin[3], enter[3];
    Two   part[9][4];
};
__device__ __forceinline__ void centrePiece(const kira::CentreSums& of, const int piece, const int t, CentreRoom& room)
{
    using namespace kira;
    static_assert(kCentreBlock == 128 && kContactThreads == 128, "four warps");
    const int  lane = t & 31, warp = t >> 5;
    const bool any  = piece < of.blocks();
    int        which = 0;
    while (any && piece >= of.asked.end[which]) ++which;
    const CentreList list = of.asked.list[which];
    const int        from = (piece - (which ? of.asked.end[which - 1] : 0)) * kCentreBlock, i = from + t;
    const bool       mine = any && i < list.n, second = any && list.place >= 0;
    const float3     len = edges(of.st.box), inv = inverse(len);
    const float      edge[3] = { len.x, len.y, len.z }, one[3] = { inv.x, inv.y, inv.z };
    float            x[3] = { 0.0f, 0.0f, 0.0f }, shift[3] = { 0.0f, 0.0f, 0.0f };
    Two              w{ 0.0f, 0.0f };
    if (mine)
    {
        const CentreBead b = of.beads[list.first + i];
        const float4     p = of.st.x[of.st.slotOfInput[b.before]], q = of.st.x[of.st.slotOfInput[b.bead]];
        const float      a[3] = { p.x, p.y, p.z };
        x[0] = q.x, x[1] = q.y, x[2] = q.z, w = b.weight;
        KIRA_UNROLL
        for (int k = 0; k < 3; ++k) shift[k] = edgesToAdd(a[k], x[k], edge[k], one[k]);
    }
    if (t == 0)
    {
        KIRA_UNROLL
        for (int k = 0; k < 3; ++k) room.origin[k] = x[k], room.enter[k] = shift[k], shift[k] = 0.0f;
    }
    KIRA_UNROLL
    for (int k = 0; k < 3; ++k) // sum of the shifts up to this bead
    {
        KIRA_UNROLL
        for (int o = 1; o < 32; o <<= 1)
        {
            const float v = __shfl_up_sync(0xffffffffU, shift[k], o);
            if (lane >= o) shift[k] += v;
        }
        if (lane == 31) room.shifts[warp][k] = shift[k];
    }
    __syncthreads();
    Two        y[3];
    const auto add = [&](int k, Two v) __attribute__((always_inline)) {
        v = sumOfWarp(Two{ 0.0f, 0.0f } + v);
        if (lane == 0) room.part[k][warp] = v;
    };
    KIRA_UNROLL
    for (int k = 0; k < 3; ++k)
    {
        KIRA_UNROLL
        for (int o = 0; o < 3; ++o)
            if (o < warp) shift[k] += room.shifts[o][k];
        y[k] = sumOf(x[k], -room.origin[k]);
        if (shift[k] != 0.0f)
        {
            const float p = product(shift[k], edge[k]);
            y[k]          = y[k] + Two{ p, fmaf(shift[k], edge[k], -p) };
        }
        add(k, w * y[k]);
    }
    if (second)
    {
        if (mine) of.places[list.place + i] = { make_float4(y[0].hi, y[1].hi, y[2].hi, 0.0f), make_float4(y[0].lo, y[1].lo, y[2].lo, 0.0f) };
        add(3, w * y[0] * y[0]), add(4, w * y[1] * y[1]), add(5, w * y[2] * y[2]);
        add(6, w * y[0] * y[1]), add(7, w * y[0] * y[2]), add(8, w * y[1] * y[2]);
    }
    __syncthreads();
    const int words = second ? kAllSums : kFirstSums;
    if (!any || t >= words) return;
    Two v; // one thread for each number
    if (t < 3) v = Two{ room.origin[t], room.enter[t] };
    else if (t < 6)
    {
        const int k = t - 3;
        v           = Two{ 0.0f + room.shifts[0][k] + room.shifts[1][k] + room.shifts[2][k] + room.shifts[3][k], k == 0 ? len.x : k == 1 ? len.y : len.z }; // 0 + : never -0
    }
    else
    {
        v = room.part[t - 6][0];
        KIRA_UNROLL
        for (int o = 1; o < 4; ++o) v = v + room.part[t - 6][o];
    }
    of.out[list.out + from / kCentreBlock * words + t] = v;
}
// All that PLUMED needs, as the first blocks of the launch of the beads' pair forces: eight pieces of 128 threads next to each other in a block. The host gets the numbers while the rest of this launch
// still runs. So the card has work until PLUMED is ready, and there is one launch less. Only on steps without a new order, energies and pressure: their sums have a launch of their own, as before
struct SumsInFront
{
    static constexpr int      kSide = nb::kThreads / kContactThreads;
    kira::CentreSums          centres;
    GivePositions             give;
    ContactSums<false, false> contacts;
    Parcel                    parcel;
    int                       end[3]; // blocks with centres; with positions, too; all

    union Room // in shared memory, for a piece
    {
        CentreRoom                      centres;
        GivePositions::Room             give;
        ContactSums<false, false>::Room contacts;
    };
    void count()
    {
        const auto up = [](int pieces) { return (pieces + kSide - 1) / kSide; };
        end[0] = up(centres.blocks()), end[1] = end[0] + up(give.blocks()), end[2] = end[1] + up(contacts.blocks());
    }
    V79_HD int         blocks() const { return end[2]; }
    V79_HD std::size_t shared() const { return kSide * sizeof(Room) + 16; }
    // Every block of the launch comes here first. The number of the block among the pair forces, or -1: it had something else to do, which is done now
    __device__ __forceinline__ int place() const
    {
        const int b = int(blockIdx.x);
        if (b >= end[2]) return b - end[2];
        const int beside = int(threadIdx.x) / kContactThreads, t = int(threadIdx.x) % kContactThreads;
        Room&     room = reinterpret_cast<Room*>(nb::forceMem + 1)[beside];
        // All pieces of a block are of the same kind: they wait for each other
        if (b < end[0]) centrePiece(centres, b * kSide + beside, t, room.centres);
        else if (b < end[1]) give.piece((b - end[0]) * kSide + beside, t, room.give), __threadfence_system(); // straight into the memory of the host
        else contacts.piece((b - end[1]) * kSide + beside, t, room.contacts);
        parcel.send<nb::kThreads, true>(end[2], *reinterpret_cast<int*>(nb::forceMem));
        return -1;
    }
};
static_assert(sizeof(nb::DirectArgs) + sizeof(SumsInFront) <= 4096 && sizeof(nb::Args) + sizeof(SumsInFront) <= 4096, "too much for the arguments of a launch");
class CardSums
{
public:
    // GMX5X_PLUMED_BACK=apart: a test. The slopes of the contacts come after PLUMED, and the forces on centres and contacts in a launch each. =launch: forces on centres never ride in the update.
    // All bits are the same
    CardSums(const System& s, CardBoard& board, cudaStream_t q)
        : board_(board), apart_(asked() == "apart"), centres_(s, board.centres, board.contacts, q), contacts_(s, board.contacts, q, !apart_)
    {
        if (contacts_.together()) numbers_ = arrays_.make<Two>(centres_.numbers());
    }
    std::size_t bytes() const { return centres_.bytes() + contacts_.bytes() + arrays_.bytes(); }
    cudaStream_t stream() const { return contacts_.stream(); }           // where the last ask() went
    void        renew() { centres_.renew(), contacts_.renew(); }          // all lists of beads go to the card again
    void        good(int64_t step) { contacts_.good(step); }              // the loop never goes back further than to this step
    void        carriedBy(const std::vector<int>& places) { centres_.carriedBy(asked().empty() ? places : std::vector<int>()); } // a new update, see Update::places()
    void        back(int64_t step) { contacts_.back(step); }              // and now it goes on from this one again

    // Queues all that PLUMED needs, in front of launch 1 of a step. wrap: this step makes a new order; box: it calculates a pressure. give: BiasDevice::give(), for the same launch.
    // carried: the pair forces of this step can take it along. Then nothing has been queued if front() isn't null: the next launch of pair forces has to begin with that, and arrive() waits for the numbers
    void ask(const State& st, const std::vector<CardNeed>& needs, int64_t step, bool wrap, bool box, const GivePositions& give, bool carried = false)
    {
        needs_ = needs, front_.reset();
        std::vector<int>      which;
        std::vector<CardNeed> pairs;
        for (const CardNeed& n : needs)
        {
            if (board_.kindOf(n.number) == 0) which.push_back(board_.indexOf(n.number));
            else pairs.push_back({ board_.indexOf(n.number), n.fresh });
        }
        std::sort(which.begin(), which.end());
        which.erase(std::unique(which.begin(), which.end()), which.end());
        kira::CentreSums sums = centres_.sums(st, which, wrap);
        Parcel::Part     numbers;
        if (sums.asked.n && numbers_)
        {
            const kira::CentreList &a = sums.asked.list[0], &z = sums.asked.list[sums.asked.n - 1];
            numbers  = Parcel::part(numbers_, sums.out, std::size_t(a.out), std::size_t(z.out) + std::size_t(z.chunks) * std::size_t(z.place < 0 ? kira::kFirstSums : kira::kAllSums));
            sums.out = numbers_;
        }
        for (int i = 0; i < sums.asked.n; ++i) carried = carried && sums.asked.list[i].perChunk == kira::kCentreBlock; // see centrePiece()
        contacts_.ask(st, pairs, step, wrap, box, SumsAndPositions{ sums, give }, numbers, [&](const SumsAndPositions& o, const auto& c, const Parcel& p) {
            if (!carried || inFront_ == 0) return false;
            front_.emplace(SumsInFront{ o.sums, o.give, c, p, {} }), front_->count(), ++carried_;
            return true;
        });
    }
    const SumsInFront* front() const { return front_ ? &*front_ : nullptr; }
    void               arrive() { contacts_.arrive(); }
    // When the stream has passed ask(), in front of launch 10 of the same step: the values go onto the board
    void settle(const State& st)
    {
        contacts_.settle(st);
        for (const CardNeed& n : needs_)
        {
            std::array<double, 10>& to = board_.values[std::size_t(n.number)];
            if (board_.kindOf(n.number) == 0) to = centres_.value(board_.indexOf(n.number));
            else
            {
                const std::array<double, 7> v = contacts_.value(board_.indexOf(n.number));
                to.fill(0.0), std::copy(v.begin(), v.end(), to.begin());
            }
        }
    }
    std::vector<double> numbers() const { return board_.numbers(needs_); }
    std::string back() const // for the log
    {
        const auto n = contacts_.counts();
        return (apart_ ? "launches of their own (GMX5X_PLUMED_BACK=apart), " : "one launch, ") + std::to_string(n.first) + " forces on contacts with the pairs of the sums, "
               + std::to_string(n.second) + " with the pairs once more, " + std::to_string(rode_) + " times forces on centres in the update, " + std::to_string(carried_)
               + " times the sums in front of the pair forces";
    }
    // Queues PLUMED's forces on these variables, with launch 7: one launch, unless a contact has no slopes yet. rides: launch 10 can take forces on centres along. Then they come back for it
    GroupForces push(const State& st, const std::vector<CardNeed>& needs, const std::vector<std::array<double, 9>>& on, bool rides)
    {
        std::vector<std::pair<int, std::array<double, 9>>> centres;
        std::vector<std::pair<int, double>>                contacts;
        for (std::size_t k = 0; k < needs.size(); ++k)
        {
            if (std::all_of(on[k].begin(), on[k].end(), [](double f) { return f == 0.0; })) continue;
            const int index = board_.indexOf(needs[k].number);
            if (board_.kindOf(needs[k].number) == 0)
            {
                auto same = std::find_if(centres.begin(), centres.end(), [&](const auto& c) { return c.first == index; });
                if (same == centres.end()) centres.emplace_back(index, on[k]);
                else
                    for (std::size_t i = 0; i < 9; ++i) same->second[i] += on[k][i];
            }
            else contacts.emplace_back(index, on[k][0]);
        }
        std::sort(contacts.begin(), contacts.end());
        GroupForces riding;
        if (rides && !centres.empty() && contacts.empty() && centres_.ride(centres, riding)) return rode_ += riding.shares != nullptr, riding;
        if (apart_)
        {
            if (!centres.empty()) centres_.push(st, centres, {}, nullptr);
            contacts_.push(st, contacts);
            return riding;
        }
        contacts_.slopesFor(st, contacts);
        if (!centres.empty() || !contacts.empty()) centres_.push(st, centres, contacts, contacts_.slopes());
        return riding;
    }

private:
    static std::string asked()
    {
        const char* set = std::getenv("GMX5X_PLUMED_BACK");
        return set ? set : "";
    }
    CardBoard&            board_;
    bool                  apart_;
    Centres               centres_;
    Contacts              contacts_;
    kira::Arrays          arrays_;
    Two*                  numbers_ = nullptr; // what the sums of the centres leave on the card for the host, see Parcel
    std::vector<CardNeed> needs_;
    int64_t               rode_ = 0, carried_ = 0; // steps with forces on centres in the update, and with the sums in the launch of the pair forces
    std::optional<SumsInFront> front_;             // for the pair forces of this step
    const int             inFront_ = [] { const char* e = std::getenv("GMX5X_PLUMED_SUMS"); return !e || std::string(e) != "apart"; }(); // apart, a test: always in a launch of their own. The same bits
};

#endif // __CUDACC__

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_CARDS_CUH
