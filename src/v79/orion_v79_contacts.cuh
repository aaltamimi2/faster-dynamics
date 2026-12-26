// CG-V79: PLUMED's numbers of contacts on the card (ORION), see orion_v79_cv.hpp.
//
//   pairsKernel   all pairs of two groups closer than the cutoff of the list, in the steps in which PLUMED would make a new list. No cells: 495 beads against 16,500
//                 are 8 million distances, some microseconds every 10 or 20 steps
//   ContactSums   the sums over the lists, and in steps with a pressure their derivatives by the box. Each block writes its share straight into the memory of the host.
//                 Work for blocks of 128 threads, for up to kMostContacts variables: it shares a launch with the sums of the centres, see orion_v79_cards.cuh
//   slopes        for the way back every bead has a sum, too: s'(r) d / r of all its pairs. PLUMED's force on the variable times this sum is the force on the bead, so nobody has
//                 to go over the pairs again. ContactSums adds them up for each variable that had a force the last time; slopesKernel does it after PLUMED for one that hadn't
//   addKernel     the forces from the slopes, which it sets to zero. The kernel for the forces on the centres (kira_v79_centres.cuh) does the same, so that both need one launch
//
// All sums are sums of whole numbers, so the order of the pairs doesn't matter, and a step that is repeated gives PLUMED the same bits.
#ifndef GMX5X_ORION_V79_CONTACTS_CUH
#define GMX5X_ORION_V79_CONTACTS_CUH

#include "orion_v79_cv.hpp"

#include <cfloat>
#include <stdexcept>
#include <string>

namespace gmx5x
{
namespace v79
{

// v as a whole number of units of 2^-Bits, |v| < 2^(62 - Bits). 64-bit arithmetic in floating point is slow on many cards, so it is only there for |v| of 2^(51 - Bits) and more
template<int Bits>
V79_HD int64_t whole(Two v)
{
    constexpr float up = float(1ull << (Bits - 20)), down = 1.0f / up, all = float(1ull << Bits);
    if (!(fabsf(v.hi) < 2147483648.0f * down)) return int64_t(rint(double(v.hi) * double(all))) + int64_t(rint(double(v.lo) * double(all)));
    const float a = rintf(v.hi * up), rest = fmaf(-a, down, v.hi); // exact, at most half of `down`
    return (int64_t(int(a)) << 20) + int64_t(int(rintf((rest + v.lo) * all)));
}
constexpr int kSumBits = 40, kBoxBits = 36, kSlopeBits = 40;

#ifdef __CUDACC__

constexpr int kPairThreads = 256, kContactRow = 64;       // of pairsKernel
constexpr int kContactThreads = 128, kContactBlocks = 512; // of sums and forces: at most so many blocks for a variable
constexpr int kMostContacts = 8;                           // variables of one launch, whose arguments may take 4,096 bytes

struct PairRule
{
    float  sure, maybe; // squares: below the first a pair is in the list, above the second it isn't, in between the double decides as PLUMED does
    double cut2;
};
struct Place
{
    float x, y, z;
    int   bead;
};
__device__ __forceinline__ float3 placeOf(const State& st, int bead, float3 len, bool wrap)
{
    const float4 x = st.x[st.slotOfInput[bead]];
    float3       q = make_float3(x.x, x.y, x.z);
    if (wrap) intoBox(q, len, st.tilt); // PLUMED gets the beads so if this step makes a new order
    return q;
}
// One block: 64 beads of the first group against 256 of the second, one bit per pair
template<int = 0>
__global__ void __launch_bounds__(kPairThreads) pairsKernel(const State st, const int* __restrict__ a, const int na, const int* __restrict__ b, const int nb, const PairRule rule,
                                                               const bool wrap, int2* __restrict__ list, const unsigned room, unsigned* __restrict__ count)
{
    __shared__ Place    row[kContactRow];
    __shared__ unsigned before[kPairThreads / 32 + 1];
    const int           rows = (na + kContactRow - 1) / kContactRow, t = threadIdx.x;
    const int           firstA = (blockIdx.x % rows) * kContactRow, k = (blockIdx.x / rows) * kPairThreads + t, here = min(na - firstA, kContactRow);
    const bool          one = nb == 0; // pairs i < j of a single group
    if (one && firstA >= (blockIdx.x / rows + 1) * kPairThreads) return;
    const float3 len = edges(st.box), inv = inverse(len);
    if (t < here)
    {
        const float3 p = placeOf(st, a[firstA + t], len, wrap);
        row[t].x = p.x, row[t].y = p.y, row[t].z = p.z, row[t].bead = a[firstA + t];
    }
    __syncthreads();
    unsigned long long hits = 0;
    int                bead = -1;
    if (k < (one ? na : nb))
    {
        bead           = one ? a[k] : b[k];
        const float3 q = placeOf(st, bead, len, wrap);
        for (int i = 0; i < here; ++i)
        {
            const Place p = row[i];
            float        x = q.x - p.x, y = q.y - p.y, z = q.z - p.z;
            x = fmaf(-len.x, rintf(x * inv.x), x), y = fmaf(-len.y, rintf(y * inv.y), y), z = fmaf(-len.z, rintf(z * inv.z), z);
            const float r2 = fmaf(x, x, fmaf(y, y, z * z));
            if (!(r2 < rule.maybe) || (one ? firstA + i >= k : p.bead == bead)) continue;
            if (r2 >= rule.sure)
            {
                const double X = apart(p.x, q.x, double(len.x)), Y = apart(p.y, q.y, double(len.y)), Z = apart(p.z, q.z, double(len.z));
                if (!(X * X + Y * Y + Z * Z <= rule.cut2)) continue;
            }
            hits |= 1ull << i;
        }
    }
    // places in the list: one atomic per block
    unsigned at = unsigned(__popcll(hits)), mine = at;
    for (int o = 1; o < 32; o *= 2)
    {
        const unsigned left = __shfl_up_sync(~0u, at, o);
        if ((t & 31) >= o) at += left;
    }
    if ((t & 31) == 31) before[t / 32] = at;
    __syncthreads();
    if (t == 0)
    {
        unsigned sum = 0;
        for (int w = 0; w < kPairThreads / 32; ++w)
        {
            const unsigned n = before[w];
            before[w]        = sum, sum += n;
        }
        before[kPairThreads / 32] = sum ? atomicAdd(count, sum) : 0u;
    }
    __syncthreads();
    at += before[t / 32] + before[kPairThreads / 32] - mine;
    for (; hits; hits &= hits - 1, ++at)
        if (at < room) list[at] = make_int2(row[__ffsll(hits) - 1].bead, bead);
}

struct PairSpan // the pairs of one contact variable
{
    const int2*     list;
    const unsigned* count;
    unsigned        room;
    int             perThread;
};
struct ContactPart // one variable in a launch
{
    Contact    c;
    PairSpan   span;
    long long* out;         // in the memory of the host: a number per block for the sum, then for each derivative
    unsigned*  countOut;    // there, too: length of the list
    int        blocks, end; // its blocks, and the blocks up to its end
    float      shrink;      // its slopes are whole numbers of 2^-kSlopeBits / shrink
    unsigned long long* slopes; // [3 * beads], by the number of the bead in the input; null: nobody wants them
};
struct ContactParts
{
    int         n;
    ContactPart part[kMostContacts];
    V79_HD int  blocks() const { return n ? part[n - 1].end : 0; }
    V79_HD int  find(int& block) const // the variable of a block, which then counts from the beginning of this variable
    {
        int i = 0;
        while (i + 1 < n && block >= part[i].end) ++i;
        block -= part[i].end - part[i].blocks;
        return i;
    }
};
__device__ __forceinline__ void separation(const State& st, int2 pair, float3 len, float3 inv, bool wrap, Two (&d)[3], Two& r2)
{
    const float3 p = placeOf(st, pair.x, len, wrap), q = placeOf(st, pair.y, len, wrap);
    d[0] = apart(p.x, q.x, len.x, inv.x), d[1] = apart(p.y, q.y, len.y, inv.y), d[2] = apart(p.z, q.z, len.z, inv.z);
    r2   = square(d[0]) + square(d[1]) + square(d[2]);
}
__device__ __forceinline__ void addSlopes(const State& st, const ContactPart& p, int2 pair, const Two (&d)[3], float ds)
{
    for (int i = 0; i < 3; ++i)
    {
        const float f = product(ds, d[i].hi) * p.shrink;
        if (!(fabsf(f) < 4194304.0f)) // 2^(62 - kSlopeBits); shrink keeps even the sum of all pairs below
        {
            atomicOr(&st.acc->flags, uint32_t(kNonFinite));
            continue;
        }
        const long long w = whole<kSlopeBits>(Two{ f, 0.0f });
        if (w == 0) continue;
        atomicAdd(p.slopes + 3 * std::size_t(pair.y) + i, (unsigned long long)(w));
        atomicAdd(p.slopes + 3 * std::size_t(pair.x) + i, (unsigned long long)(-w));
    }
}
template<bool Slow> // Slow: some functions of this launch need FP64
__device__ __forceinline__ void valueOf(const Contact& c, Two r2, Two& s, float& ds)
{
    if (!Slow || c.fast) return contact(c, r2, s, ds);
    double       slope;
    const double v = contact(c, double(r2.hi) + double(r2.lo), slope);
    s = two(v), ds = float(slope);
}
template<int N>
__device__ __forceinline__ void sumOfBlock(int64_t (&v)[N], long long* __restrict__ shared) // the sums are in v of thread 0 afterwards
{
    const int t = threadIdx.x;
    for (int n = 0; n < N; ++n)
    {
        long long s = v[n];
        for (int o = 16; o; o /= 2) s += __shfl_down_sync(~0u, s, o); // lanes beyond 31 get their own value, but nobody reads those
        if ((t & 31) == 0) shared[n * (kContactThreads / 32) + t / 32] = s;
    }
    __syncthreads();
    if (t < N)
    {
        long long s = 0;
        for (int w = 0; w < kContactThreads / 32; ++w) s += shared[t * (kContactThreads / 32) + w];
        v[0] = s; // thread n has sum n
    }
}
template<bool Slow, bool Box>
struct ContactSums
{
    State        st;
    ContactParts of;
    bool         wrap;
    V79_HD int   blocks() const { return of.blocks(); }
    __device__ __forceinline__ void run(int block) const
    {
        constexpr int        N = Box ? 7 : 1;
        __shared__ long long shared[N * (kContactThreads / 32)];
        const ContactPart&   p    = of.part[of.find(block)];
        const PairSpan       span = p.span;
        const unsigned       all = *span.count, n = min(all, span.room);
        const float3         len = edges(st.box), inv = inverse(len);
        int64_t              v[N];
        for (int i = 0; i < N; ++i) v[i] = 0;
        for (int j = 0; j < span.perThread; ++j)
        {
            const unsigned k = (unsigned(block) * span.perThread + j) * kContactThreads + threadIdx.x;
            if (k >= n) break;
            const int2 pair = span.list[k];
            Two        d[3], r2, s;
            float      ds;
            separation(st, pair, len, inv, wrap, d, r2);
            valueOf<Slow>(p.c, r2, s, ds);
            v[0] += whole<kSumBits>(s);
            if (p.slopes) addSlopes(st, p, pair, d, ds);
            if (Box)
            {
                const float x = d[0].hi, y = d[1].hi, z = d[2].hi;
                const float w[6] = { x * x, y * y, z * z, x * y, x * z, y * z };
                for (int i = 0; i < 6; ++i) v[Box ? 1 + i : 0] += whole<kBoxBits>(Two{ product(-ds, w[i]), 0.0f });
            }
        }
        sumOfBlock(v, shared);
        if (threadIdx.x < N) p.out[threadIdx.x * p.blocks + block] = v[0];
        if (block == 0 && threadIdx.x == 0) *p.countOut = all;
    }
};
template<class Other, class Contacts_> // Other: the sums of the centres, or nothing
// At least 6 blocks at a time for each processor: without the number the compiler wants 7 on sm_70 and puts a register into memory for that
__global__ void __launch_bounds__(kContactThreads, 6) cardSumsKernel(const Other other, const Contacts_ contacts)
{
    const int first = other.blocks(), block = blockIdx.x;
    if (block < first) other.run(block);
    else contacts.run(block - first);
}
struct NoSums
{
    V79_HD int blocks() const { return 0; }
    __device__ __forceinline__ void run(int) const {}
};
template<bool Slow>
__global__ void __launch_bounds__(kContactThreads) slopesKernel(const State st, const ContactParts of) // the slopes alone
{
    int                block = blockIdx.x;
    const ContactPart& p     = of.part[of.find(block)];
    const PairSpan     span  = p.span;
    const unsigned     n     = min(*span.count, span.room);
    const float3       len = edges(st.box), inv = inverse(len);
    for (int j = 0; j < span.perThread; ++j)
    {
        const unsigned k = (unsigned(block) * span.perThread + j) * kContactThreads + threadIdx.x;
        if (k >= n) break;
        const int2 pair = span.list[k];
        Two        d[3], r2, s;
        float      ds;
        separation(st, pair, len, inv, false, d, r2); // launch 1 of the step has put the beads into the box
        valueOf<Slow>(p.c, r2, s, ds);
        addSlopes(st, p, pair, d, ds);
    }
}
struct ContactForces // PLUMED's forces on the variables, each on one unit of its slopes
{
    int n, number[CardBoard::kMostContactSums];
    Two force[CardBoard::kMostContactSums];
};
template<int = 0>
__global__ void __launch_bounds__(kContactThreads) addKernel(const State st, const int* __restrict__ beads, const int n, const ContactForces g, unsigned long long* __restrict__ slopes)
{
    const int k = blockIdx.x * kContactThreads + threadIdx.x;
    if (k >= n) return;
    const int bead = beads[k];
    Two       sum[3] = { { 0.0f, 0.0f }, { 0.0f, 0.0f }, { 0.0f, 0.0f } };
    bool      any    = false;
    for (int c = 0; c < g.n; ++c)
    {
        unsigned long long* p = slopes + 3 * (std::size_t(st.n) * g.number[c] + std::size_t(bead));
        for (int d = 0; d < 3; ++d)
        {
            const long long w = (long long)(p[d]);
            if (w == 0) continue;
            sum[d] = sum[d] + g.force[c] * twoOf(w), any = true, p[d] = 0;
        }
    }
    if (!any) return;
    const float3 add = make_float3(sum[0].hi, sum[1].hi, sum[2].hi);
    if (!(fabsf(add.x) < FLT_MAX && fabsf(add.y) < FLT_MAX && fabsf(add.z) < FLT_MAX)) atomicOr(&st.acc->flags, uint32_t(kNonFinite));
    float4& f = st.f[st.slotOfInput[bead]];
    f.x += add.x, f.y += add.y, f.z += add.z;
}

class Contacts
{
public:
    // ahead: the slopes of variables that had a force the last time come along with the sums
    Contacts(const System& s, const std::vector<CardPairs>& pairs, cudaStream_t q, bool ahead = false) : s_(s), q_(q), ahead_(ahead)
    {
        if (pairs.size() > std::size_t(CardBoard::kMostContactSums)) throw std::logic_error("contacts on the card: too many");
        for (const CardPairs& p : pairs)
        {
            Variable v;
            v.na = int(p.a.size()), v.nb = int(p.b.size());
            v.c   = makeContact(p.function, p.cutoff);
            v.beads.assign(p.a.begin(), p.a.end());
            v.beads.insert(v.beads.end(), p.b.begin(), p.b.end());
            v.onCard      = make<int>(v.beads.size());
            const auto ends = std::minmax_element(v.beads.begin(), v.beads.end());
            v.from = 3 * std::size_t(*ends.first), v.size = 3 * std::size_t(*ends.second + 1) - v.from;
            beads_.insert(beads_.end(), v.beads.begin(), v.beads.end());
            const double n = double(v.na) * double(v.nb ? v.nb : 0.5 * v.na), even = n * std::min(1.0, 4.2 * p.cutoff * p.cutoff * p.cutoff / s.box.volume());
            v.room        = unsigned(std::min(n, 4.0 * even) + 4096.0);
            const double most = double(v.c.steepest) * double(v.na + v.nb); // no slope of a bead can be larger
            if (most > 2097152.0 && most < 1e30) v.shrink = std::ldexp(1.0f, 20 - std::ilogb(most));
            variables_.push_back(std::move(v));
        }
        if (variables_.empty()) return;
        std::sort(beads_.begin(), beads_.end());
        beads_.erase(std::unique(beads_.begin(), beads_.end()), beads_.end());
        onCard_ = make<int>(beads_.size());
        slopes_ = make<unsigned long long>(ofEach() * variables_.size());
        counts_ = make<unsigned>(kLists * variables_.size());
        check(cudaHostAlloc(reinterpret_cast<void**>(&host_), variables_.size() * sizeof(Host), cudaHostAllocDefault), "pinned memory");
        renew();
    }
    Contacts(const Contacts&) = delete;
    Contacts& operator=(const Contacts&) = delete;
    ~Contacts()
    {
        for (void* p : owned_) cudaFree(p);
        for (Variable& v : variables_)
            for (List& l : v.lists) cudaFree(l.pairs);
        if (host_) cudaFreeHost(host_);
    }
    std::size_t bytes() const
    {
        std::size_t b = bytes_;
        for (const Variable& v : variables_)
            for (const List& l : v.lists) b += l.room * sizeof(int2);
        return b;
    }
    void renew() // the numbers of the beads go to the card again
    {
        if (variables_.empty()) return;
        for (Variable& v : variables_) check(cudaMemcpy(v.onCard, v.beads.data(), v.beads.size() * sizeof(int), cudaMemcpyHostToDevice), "copy"), v.there = Variable::kAnything;
        check(cudaMemcpy(onCard_, beads_.data(), beads_.size() * sizeof(int), cudaMemcpyHostToDevice), "copy");
        check(cudaStreamSynchronize(nullptr), "wait"); // our stream doesn't wait for the default one, and these copies may still be on their way
    }

    // In front of launch 1 of a step: lists for those that PLUMED wants fresh, and the sums. box: their derivatives by the box, too. The work of `other` rides in the same launch
    template<class Other>
    void ask(const State& st, const std::vector<CardNeed>& needs, int64_t step, bool wrap, bool box, const Other& other)
    {
        asked_ = needs, step_ = step, box_ = box;
        for (const CardNeed& n : needs)
            if (n.fresh) fresh(st, variables_[std::size_t(n.number)], n.number, wrap);
        sums(st, needs, wrap, other);
    }
    void ask(const State& st, const std::vector<CardNeed>& needs, int64_t step, bool wrap, bool box) { ask(st, needs, step, wrap, box, NoSums{}); }
    // When the stream has passed ask(): makes room for lists that were too long. In front of launch 10 of the same step.
    void settle(const State& st)
    {
        for (const CardNeed& n : asked_)
        {
            Variable& v = variables_[std::size_t(n.number)];
            List&     l = v.lists[std::size_t(v.valid(step_))];
            l.count     = host_[n.number].count;
            while (l.count > l.room)
            {
                v.room = unsigned(std::min(4294967295.0, 1.25 * double(l.count) + 4096.0));
                if (n.fresh) fresh(st, v, n.number, false); // the beads are in the box by now if they have to be
                sums(st, { n }, false, NoSums{});
                check(cudaStreamSynchronize(q_), "wait");
                l.count = host_[n.number].count;
            }
        }
    }
    std::array<double, 7> value(int number) const
    {
        const Variable&       v = variables_[std::size_t(number)];
        std::array<double, 7> r{};
        for (int k = 0; k < (box_ ? 7 : 1); ++k)
        {
            // The share of a block fits, see CardBoard::pairs. All together may be more than 63 bits, so the host adds two halves, both of them exact
            constexpr int kLow = 24;
            const int     bits = k ? kBoxBits : kSumBits;
            long long     high = 0, low = 0;
            for (int b = 0; b < v.blocks; ++b)
            {
                const long long part = host_[number].parts[k * v.blocks + b];
                high += part >> kLow, low += part & ((1ll << kLow) - 1);
            }
            r[std::size_t(k)] = std::ldexp(double(high), kLow - bits) + std::ldexp(double(low), -bits);
        }
        return r;
    }
    // After launch 6 of the step. forces: PLUMED's on the sums of this step, by number, none of them 0. Queues the slopes that aren't there yet, and turns the forces into those on one
    // unit of the slopes. The next launch has to be the one that takes these slopes and sets them to zero.
    void slopesFor(const State& st, std::vector<std::pair<int, double>>& forces)
    {
        for (const CardNeed& n : asked_) variables_[std::size_t(n.number)].forced = false;
        ContactParts of{};
        bool         slow = false;
        const auto   go   = [&] {
            if (of.n && slow) slopesKernel<true><<<of.blocks(), kContactThreads, 0, q_>>>(st, of);
            else if (of.n) slopesKernel<false><<<of.blocks(), kContactThreads, 0, q_>>>(st, of);
            of = ContactParts{}, slow = false;
        };
        for (auto& f : forces)
        {
            Variable& v = variables_[std::size_t(f.first)];
            ++(v.slopesOf == step_ ? before_ : after_);
            if (v.slopesOf != step_)
            {
                add(of, f.first, true), slow = slow || !v.c.fast;
                if (of.n == kMostContacts) go();
            }
            v.forced = true, v.there = Variable::kZeros, v.slopesOf = kNever;
            f.second = std::ldexp(f.second / double(v.shrink), -kSlopeBits);
        }
        go();
    }
    unsigned long long* slopes() const { return slopes_; } // [3 * ((beads of the system) * variable + bead) + axis]
    // The same with a launch for the forces from the slopes, for contacts alone
    void push(const State& st, std::vector<std::pair<int, double>> forces)
    {
        if (forces.empty()) return;
        slopesFor(st, forces);
        ContactForces g{};
        for (const auto& f : forces) g.number[g.n] = f.first, g.force[g.n] = two(f.second), ++g.n;
        addKernel<><<<(int(beads_.size()) + kContactThreads - 1) / kContactThreads, kContactThreads, 0, q_>>>(st, onCard_, int(beads_.size()), g, slopes_);
    }
    // How many forces found their slopes on the card, and how many had to wait for them
    std::pair<int64_t, int64_t> counts() const { return { before_, after_ }; }

    // Lists live longer than one step, and the loop can go back to its last good search step. Then the list of that time has to be there.
    void good(int64_t step) { safe_ = step; } // it never goes back further than to this step
    void back(int64_t step)                   // and now it does
    {
        for (Variable& v : variables_)
        {
            for (List& l : v.lists)
                if (l.made >= step) l.made = kNever;
            v.there = Variable::kAnything, v.slopesOf = kNever;
        }
    }

private:
    static constexpr int     kLists = 3; // the one for the step that the loop may go back to, the one in use, the new one
    static constexpr int64_t kNever = INT64_MIN;
    struct List
    {
        int2*    pairs = nullptr;
        unsigned room = 0, count = 0;
        int64_t  made = kNever;
    };
    struct Variable
    {
        int              na = 0, nb = 0, blocks = 0, perThread = 0;
        Contact          c{};
        std::vector<int> beads;
        int*             onCard = nullptr;
        unsigned         room = 0; // for the next list
        List             lists[kLists];
        float            shrink   = 1.0f;   // see ContactPart
        bool             forced   = false;  // PLUMED had a force for it the last time, so the next sums take the slopes along
        std::size_t      from = 0, size = 0; // the part of its slopes that its beads can reach
        enum { kAnything, kOwn, kZeros } there = kAnything; // in the memory of its slopes: nobody knows; sums of its own beads, and else 0; 0
        int64_t          slopesOf = kNever; // the step of these sums
        int              valid(int64_t step) const // the newest list up to this step
        {
            int best = -1;
            for (int i = 0; i < kLists; ++i)
                if (lists[i].made != kNever && lists[i].made <= step && (best < 0 || lists[i].made > lists[best].made)) best = i;
            return best;
        }
    };
    struct Host
    {
        long long parts[7 * kContactBlocks];
        unsigned  count;
    };

    PairSpan spanOf(const Variable& v, int number) const
    {
        const int i = v.valid(step_);
        return { v.lists[i].pairs, counts_ + kLists * number + i, v.lists[i].room, v.perThread };
    }
    std::size_t ofEach() const { return 3 * std::size_t(s_.size()); }
    void        add(ContactParts& to, int number, bool withSlopes) // the variable with the list that is valid in this step, with the blocks of its sum
    {
        Variable&           v = variables_[std::size_t(number)];
        unsigned long long* p = withSlopes ? slopes_ + ofEach() * std::size_t(number) : nullptr;
        if (p)
        {
            // Slopes that nobody has taken: the sums had to be made again, or PLUMED had no force for them this time. After the loop has gone back nobody knows what is there
            const bool own = v.there == Variable::kOwn;
            if (v.there != Variable::kZeros) check(cudaMemsetAsync(p + (own ? v.from : 0), 0, (own ? v.size : ofEach()) * sizeof *p, q_), "clear");
            v.there = Variable::kOwn, v.slopesOf = step_;
        }
        to.part[to.n] = { v.c, spanOf(v, number), host_[number].parts, &host_[number].count, v.blocks, to.blocks() + v.blocks, v.shrink, p };
        ++to.n;
    }
    template<class Other>
    void sums(const State& st, const std::vector<CardNeed>& needs, bool wrap, const Other& other)
    {
        for (const CardNeed& n : needs)
        {
            Variable& v = variables_[std::size_t(n.number)];
            const int i = v.valid(step_);
            if (i < 0) throw std::logic_error("PLUMED wants a sum over pairs without ever having asked for the list");
            const double pairs = n.fresh ? v.lists[i].room : v.lists[i].count;
            v.perThread        = std::max(1, int(std::ceil(pairs / (double(kContactBlocks) * kContactThreads))));
            v.blocks           = std::max(1, int(std::ceil(pairs / (double(v.perThread) * kContactThreads))));
        }
        std::size_t from = 0;
        do // the first launch takes the other work along, also if there is no contact at all
        {
            ContactParts of{};
            bool         slow = false;
            for (; from < needs.size() && of.n < kMostContacts; ++from)
                add(of, needs[from].number, ahead_ && variables_[std::size_t(needs[from].number)].forced), slow = slow || !of.part[of.n - 1].c.fast;
            if (from <= kMostContacts) launch(st, of, wrap, slow, other);
            else launch(st, of, wrap, slow, NoSums{});
        } while (from < needs.size());
    }
    template<class Other>
    void launch(const State& st, const ContactParts& of, bool wrap, bool slow, const Other& other)
    {
        const auto go = [&](auto isSlow, auto withBox) {
            using Sums = ContactSums<decltype(isSlow)::value, decltype(withBox)::value>;
            static_assert(sizeof(Other) + sizeof(Sums) <= 4096, "too much for the arguments of a launch");
            const int blocks = other.blocks() + of.blocks();
            if (blocks) cardSumsKernel<Other, Sums><<<blocks, kContactThreads, 0, q_>>>(other, Sums{ st, of, wrap });
        };
        const bool box = box_ && of.n;
        if (slow) box ? go(std::true_type(), std::true_type()) : go(std::true_type(), std::false_type());
        else box ? go(std::false_type(), std::true_type()) : go(std::false_type(), std::false_type());
    }
    void fresh(const State& st, Variable& v, int number, bool wrap)
    {
        const int again = v.valid(step_); // the same list once more, with more room
        int       to    = again >= 0 && v.lists[again].made == step_ ? again : -1;
        for (int i = 0; to < 0 && i < kLists; ++i)
            if (i != v.valid(step_) && i != v.valid(safe_ - 1)) to = i;
        List& l = v.lists[to];
        if (l.room < v.room)
        {
            check(cudaStreamSynchronize(q_), "wait");
            cudaFree(l.pairs), l.pairs = nullptr, l.room = 0;
            if (cudaMalloc(&l.pairs, std::size_t(v.room) * sizeof(int2)) != cudaSuccess)
                throw std::runtime_error("no memory left on the card for " + std::to_string(v.room) + " pairs of a COORDINATION of PLUMED. GMX5X_PLUMED_CARD=0 leaves them to the CPU");
            l.room = v.room;
        }
        l.made = step_;
        unsigned* count = counts_ + kLists * number + to;
        check(cudaMemsetAsync(count, 0, sizeof *count, q_), "clear");
        PairRule     rule;
        const double cut = std::sqrt(v.c.cut2), edge = *std::max_element(s_.box.edge.begin(), s_.box.edge.end()), margin = 2.0 * (cut + 1e-3) * 1e-6 * (4.0 * edge + 1.0);
        rule.cut2  = v.c.cut2;
        rule.sure  = float(v.c.cut2 - margin), rule.maybe = float(v.c.cut2 + margin);
        const int nb = v.nb ? v.nb : v.na, blocks = ((v.na + kContactRow - 1) / kContactRow) * ((nb + kPairThreads - 1) / kPairThreads);
        pairsKernel<><<<blocks, kPairThreads, 0, q_>>>(st, v.onCard, v.na, v.onCard + v.na, v.nb, rule, wrap, l.pairs, l.room, count);
    }
    template<class T>
    T* make(std::size_t n)
    {
        void* p = nullptr;
        check(cudaMalloc(&p, n * sizeof(T)), "memory on the card");
        owned_.push_back(p), bytes_ += n * sizeof(T);
        return static_cast<T*>(p);
    }
    static void check(cudaError_t e, const char* what)
    {
        if (e != cudaSuccess) throw std::runtime_error(std::string("contacts for PLUMED, ") + what + ": " + cudaGetErrorString(e));
    }

    const System&         s_;
    cudaStream_t          q_;
    std::vector<Variable> variables_;
    std::vector<int>      beads_; // of all of them, each one once
    int*                  onCard_ = nullptr;
    unsigned long long*   slopes_ = nullptr;
    unsigned*             counts_ = nullptr;
    Host*                 host_   = nullptr;
    std::vector<void*>    owned_;
    std::size_t           bytes_ = 0;
    std::vector<CardNeed> asked_;
    int64_t               step_ = 0, safe_ = INT64_MIN + 1, before_ = 0, after_ = 0;
    bool                  box_ = false, ahead_;
};

#endif // __CUDACC__

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_CONTACTS_CUH
