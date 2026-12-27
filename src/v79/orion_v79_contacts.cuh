// CG-V79: PLUMED's numbers of contacts on the card (ORION), see orion_v79_cv.hpp.
//
//   pairsKernel   all pairs of two groups closer than the cutoff of the list, in the steps in which PLUMED would make a new list. No cells: 495 beads against 16,500
//                 are 8 million distances, some microseconds every 10 or 20 steps
//   ContactSums   the sums over the lists, and in steps with a pressure their derivatives by the box. The block that is ready last sends them to the host, see Parcel.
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
#include <cstdlib>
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
// One block: 64 beads of the first group against 256 of the second, one bit per pair. The 64 are measured from the middle of the box around them, and most beads of a large second
// group are too far away from that box to look at any of the 64: neighbours in the input are neighbours in space, so whole warps have nothing to do.
template<int = 0>
__global__ void __launch_bounds__(kPairThreads) pairsKernel(const State st, const int* __restrict__ a, const int na, const int* __restrict__ b, const int nb, const PairRule rule,
                                                               const bool wrap, int2* __restrict__ list, const unsigned room, unsigned* __restrict__ count)
{
    __shared__ Place    row[kContactRow]; // from the first of them, its nearest image
    __shared__ float    low[3][kContactRow / 32], high[3][kContactRow / 32];
    __shared__ unsigned before[kPairThreads / 32 + 1];
    const int           rows = (na + kContactRow - 1) / kContactRow, t = threadIdx.x, lane = t & 31;
    const int           firstA = (blockIdx.x % rows) * kContactRow, k = (blockIdx.x / rows) * kPairThreads + t, here = min(na - firstA, kContactRow);
    const bool          one = nb == 0; // pairs i < j of a single group
    if (one && firstA >= (blockIdx.x / rows + 1) * kPairThreads) return;
    const float3 len = edges(st.box), inv = inverse(len), first = placeOf(st, a[firstA], len, wrap);
    const auto   image = [&](float3 d) { return make_float3(fmaf(-len.x, rintf(d.x * inv.x), d.x), fmaf(-len.y, rintf(d.y * inv.y), d.y), fmaf(-len.z, rintf(d.z * inv.z), d.z)); };
    if (t < kContactRow)
    {
        float3 d = make_float3(0.0f, 0.0f, 0.0f); // the first bead itself
        if (t < here)
        {
            const float3 p = placeOf(st, a[firstA + t], len, wrap);
            d              = image(make_float3(p.x - first.x, p.y - first.y, p.z - first.z));
            row[t].x = d.x, row[t].y = d.y, row[t].z = d.z, row[t].bead = a[firstA + t];
        }
        const float v[3] = { d.x, d.y, d.z };
        for (int i = 0; i < 3; ++i)
        {
            float l = v[i], h = v[i];
            for (int o = 16; o; o /= 2) l = fminf(l, __shfl_xor_sync(~0u, l, o)), h = fmaxf(h, __shfl_xor_sync(~0u, h, o));
            if (lane == 0) low[i][t / 32] = l, high[i][t / 32] = h;
        }
    }
    __syncthreads();
    const float3 lo = make_float3(fminf(low[0][0], low[0][1]), fminf(low[1][0], low[1][1]), fminf(low[2][0], low[2][1]));
    const float3 hi = make_float3(fmaxf(high[0][0], high[0][1]), fmaxf(high[1][0], high[1][1]), fmaxf(high[2][0], high[2][1]));
    const float3 mid = make_float3(0.5f * (lo.x + hi.x), 0.5f * (lo.y + hi.y), 0.5f * (lo.z + hi.z)), half = make_float3(0.5f * (hi.x - lo.x), 0.5f * (hi.y - lo.y), 0.5f * (hi.z - lo.z));
    // Is the image nearest to the middle of the row also the nearest one of each of the 64, as far as they are near enough to count? Otherwise each pair looks for its own
    const float reach = sqrtf(rule.maybe) + 1e-3f;
    const bool  same  = half.x + reach < 0.5f * len.x && half.y + reach < 0.5f * len.y && half.z + reach < 0.5f * len.z;
    unsigned long long hits = 0;
    int                bead = -1;
    if (k < (one ? na : nb))
    {
        bead           = one ? a[k] : b[k];
        const float3 q = placeOf(st, bead, len, wrap);
        float3       e = image(make_float3(q.x - first.x - mid.x, q.y - first.y - mid.y, q.z - first.z - mid.z));
        const float3 g = make_float3(fmaxf(fabsf(e.x) - half.x, 0.0f), fmaxf(fabsf(e.y) - half.y, 0.0f), fmaxf(fabsf(e.z) - half.z, 0.0f));
        if (!same || fmaf(g.x, g.x, fmaf(g.y, g.y, g.z * g.z)) < rule.maybe)
        {
            e = make_float3(e.x + mid.x, e.y + mid.y, e.z + mid.z);
            for (int i = 0; i < here; ++i)
            {
                const Place p = row[i];
                float3      d = make_float3(e.x - p.x, e.y - p.y, e.z - p.z);
                if (!same) d = image(d);
                const float r2 = fmaf(d.x, d.x, fmaf(d.y, d.y, d.z * d.z));
                if (!(r2 < rule.maybe) || (one ? firstA + i >= k : p.bead == bead)) continue;
                if (r2 >= rule.sure)
                {
                    const float3 o = placeOf(st, p.bead, len, wrap);
                    const double X = apart(o.x, q.x, double(len.x)), Y = apart(o.y, q.y, double(len.y)), Z = apart(o.z, q.z, double(len.z));
                    if (!(X * X + Y * Y + Z * Z <= rule.cut2)) continue;
                }
                hits |= 1ull << i;
            }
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
    long long* out;         // length of the list, then a number per block for the sum, and for each derivative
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
// The slopes of a pair, as whole numbers: in every order their sums have the same bits
__device__ __forceinline__ void slopesOf(const State& st, const ContactPart& p, const Two (&d)[3], float ds, long long (&w)[3])
{
    for (int i = 0; i < 3; ++i)
    {
        const float f = product(ds, d[i].hi) * p.shrink;
        if (fabsf(f) < 4194304.0f) w[i] = whole<kSlopeBits>(Two{ f, 0.0f }); // 2^(62 - kSlopeBits); shrink keeps even the sum of all pairs below
        else atomicOr(&st.acc->flags, uint32_t(kNonFinite));
    }
}
// Adds the slopes of the pairs that a warp has; all its lanes come here, those without a pair with zeros and bead -1. The list has the pairs of a bead of the smaller group one behind the other, and
// all blocks want these few beads. So each such run of pairs is added up first: one atomic for up to 32 pairs
__device__ __forceinline__ void addSlopes(const ContactPart& p, int2 pair, const long long (&w)[3])
{
    const unsigned lane  = threadIdx.x & 31;
    const int      above = __shfl_up_sync(~0u, pair.y, 1);
    const unsigned heads = __ballot_sync(~0u, lane == 0 || above != pair.y);
    const unsigned later = heads & (0xfffffffeu << lane), last = later ? unsigned(__ffs(int(later))) - 2u : 31u; // of my run
    for (int i = 0; i < 3; ++i)
    {
        if (w[i]) atomicAdd(p.slopes + 3 * std::size_t(pair.x) + i, (unsigned long long)(-w[i]));
        long long sum = w[i]; // from my lane to the end of the run
        for (unsigned o = 1; o < 32; o *= 2)
        {
            const long long more = __shfl_down_sync(~0u, sum, o);
            if (lane + o <= last) sum += more;
        }
        if ((heads >> lane & 1) && sum) atomicAdd(p.slopes + 3 * std::size_t(pair.y) + i, (unsigned long long)(sum));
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
__device__ __forceinline__ void sumOfBlock(int64_t (&v)[N], long long* __restrict__ shared, const int t) // of 128 threads, t: which of them. Sum n is in v[0] of thread n afterwards
{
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
    static constexpr int kNumbers = Box ? 7 : 1;
    struct Room // in shared memory, for a piece
    {
        long long sums[kNumbers * (kContactThreads / 32)];
    };
    __device__ __forceinline__ void run(int block) const
    {
        __shared__ Room room;
        piece(block, threadIdx.x, room);
    }
    // The work of a block for any 128 threads, t: which of them. Beyond the last piece it only takes part in __syncthreads(), as the others in the same block need it
    __device__ __forceinline__ void piece(int block, const int t, Room& room) const
    {
        constexpr int        N = kNumbers;
        const ContactPart&   p    = of.part[of.find(block)];
        const PairSpan       span = p.span;
        const unsigned       all = *span.count, n = min(all, span.room), lane = t & 31;
        const float3         len = edges(st.box), inv = inverse(len);
        int64_t              v[N];
        for (int i = 0; i < N; ++i) v[i] = 0;
        for (int j = 0; j < span.perThread; ++j)
        {
            const unsigned k = (unsigned(block) * span.perThread + j) * kContactThreads + t;
            if (k - lane >= n) break; // a warp together, see addSlopes()
            int2      pair = make_int2(-1, -1);
            long long w[3] = { 0, 0, 0 };
            if (k < n)
            {
                pair = span.list[k];
                Two   d[3], r2, s;
                float ds;
                separation(st, pair, len, inv, wrap, d, r2);
                valueOf<Slow>(p.c, r2, s, ds);
                v[0] += whole<kSumBits>(s);
                if (p.slopes) slopesOf(st, p, d, ds, w);
                if (Box)
                {
                    const float x = d[0].hi, y = d[1].hi, z = d[2].hi;
                    const float q[6] = { x * x, y * y, z * z, x * y, x * z, y * z };
                    for (int i = 0; i < 6; ++i) v[Box ? 1 + i : 0] += whole<kBoxBits>(Two{ product(-ds, q[i]), 0.0f });
                }
            }
            if (p.slopes) addSlopes(p, pair, w);
        }
        sumOfBlock(v, room.sums, t);
        if (block >= p.blocks) return;
        if (t < N) p.out[1 + t * p.blocks + block] = v[0];
        if (block == 0 && t == 0) p.out[0] = all;
    }
};
// What a launch has found out for the host. Its blocks leave their numbers in the memory of the card, and the one that is ready last sends all of them, in whole lines of 128 bytes. If each
// block writes its few numbers into the memory of the host by itself, that takes longer than all the sums: 12 us instead of 4 behind an RTX 4080 in a PC, 60 us in a server (measured)
struct Parcel
{
    static constexpr int kLine = 8; // numbers of 16 bytes in a line
    struct Part
    {
        const uint4* from = nullptr; // on the card
        uint4*       to   = nullptr; // in the memory of the host
        int          n    = 0;       // a multiple of kLine
    };
    Part      first, second;
    int*      ready   = nullptr; // on the card: blocks that have left their numbers, 0 again afterwards. Null: there is nothing to send, each block has done it by itself
    unsigned* arrived = nullptr; // for the host: the number of the last launch whose parcel is there
    unsigned  launch  = 0;       // the number of this one

    // The numbers from..to-1 of two arrays, one on the card and one of the host, both with room for whole lines
    template<class T>
    static Part part(const T* card, T* host, std::size_t from, std::size_t to)
    {
        constexpr std::size_t each = std::size_t(kLine) * sizeof(uint4) / sizeof(T);
        from = from / each * each, to = (to + each - 1) / each * each;
        return { reinterpret_cast<const uint4*>(card + from), reinterpret_cast<uint4*>(host + from), int((to - from) / each) * kLine };
    }
    __device__ __forceinline__ void send(int blocks) const // blocks: of this launch. All kContactThreads threads of a block come here
    {
        __shared__ int last;
        send<kContactThreads, false>(blocks, last);
    }
    // blocks: so many leave numbers. Threads: of a block, all of them come here. last: in shared memory. Early: the host doesn't wait for the end of the launch, it looks for the number of the launch.
    // So all that this launch writes into the memory of the host has to be there first. A block that writes there by itself needs __threadfence_system() in each thread before it comes here
    template<int Threads, bool Early>
    __device__ __forceinline__ void send(int blocks, int& last) const
    {
        constexpr int kAtOnce = 4;
        if (!ready) return;
        const int t = threadIdx.x, n = first.n + second.n;
        __syncthreads(); // the numbers of this block are written
        if (t == 0)
        {
            __threadfence(); // for everybody, before the count goes up
            last = atomicAdd(ready, 1) == blocks - 1;
            if (last) atomicAdd(ready, -blocks); // for the next launch
            __threadfence(); // and those of the others, before this block reads them
        }
        __syncthreads();
        if (!last) return;
        for (int i = t; i < n; i += kAtOnce * Threads)
        {
            uint4      v[kAtOnce];
            const auto each = [&](auto&& f) { f(0), f(1), f(2), f(3); };
            each([&](int k) {
                const int j = i + k * Threads;
                if (j < n) v[k] = j < first.n ? first.from[j] : second.from[j - first.n];
            });
            each([&](int k) {
                const int j = i + k * Threads;
                if (j < first.n) first.to[j] = v[k];
                else if (j < n) second.to[j - first.n] = v[k];
            });
        }
        if constexpr (Early)
        {
            __threadfence_system(); // each thread for its own numbers
            __syncthreads();
            if (t == 0) __threadfence_system();
        }
        if (t == 0) *arrived = launch;
    }
};
template<class Other, class Contacts_> // Other: the sums of the centres, or nothing
// At least 6 blocks at a time for each processor: without the number the compiler wants 7 on sm_70 and puts a register into memory for that
__global__ void __launch_bounds__(kContactThreads, 6) cardSumsKernel(const Other other, const Contacts_ contacts, const Parcel parcel)
{
    const int first = other.blocks(), block = blockIdx.x;
    if (block < first) other.run(block);
    else contacts.run(block - first);
    parcel.send(gridDim.x);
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
    const unsigned     n     = min(*span.count, span.room), lane = threadIdx.x & 31;
    const float3       len = edges(st.box), inv = inverse(len);
    for (int j = 0; j < span.perThread; ++j)
    {
        const unsigned k = (unsigned(block) * span.perThread + j) * kContactThreads + threadIdx.x;
        if (k - lane >= n) break;
        int2      pair = make_int2(-1, -1);
        long long w[3] = { 0, 0, 0 };
        if (k < n)
        {
            pair = span.list[k];
            Two   d[3], r2, s;
            float ds;
            separation(st, pair, len, inv, false, d, r2); // launch 1 of the step has put the beads into the box
            valueOf<Slow>(p.c, r2, s, ds);
            slopesOf(st, p, d, ds, w);
        }
        addSlopes(p, pair, w);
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

struct Nobody // takes the sums along, see Contacts::ask()
{
    template<class... T>
    bool operator()(const T&...) const
    {
        return false;
    }
};
class Contacts
{
public:
    // ahead: the slopes of variables that had a force the last time come along with the sums
    // GMX5X_PLUMED_SEND=apart: a test, each block sends its numbers by itself. The same bits
    // GMX5X_PLUMED_STREAM=own: the lists and sums run beside the pair forces, in a stream of their own, except in steps that make a new order: there the beads move behind them. The same bits,
    // and 2.7 of 80 us less per step in w1d070 on an RTX 4000 Ada. Not the usual way yet: with driver 580 and several processes on one card, V73 to V76 stopped where kernels overlapped
    Contacts(const System& s, const std::vector<CardPairs>& pairs, cudaStream_t q, bool ahead = false) : s_(s), q_(q), ahead_(ahead)
    {
        const char* set = std::getenv("GMX5X_PLUMED_SEND");
        together_       = !set || std::string(set) != "apart";
        now_            = q_;
        if (const char* way = std::getenv("GMX5X_PLUMED_STREAM"); way && std::string(way) == "own")
        {
            int least = 0, greatest = 0;
            check(cudaDeviceGetStreamPriorityRange(&least, &greatest), "priority");
            check(cudaStreamCreateWithPriority(&own_, cudaStreamNonBlocking, greatest), "stream");
            check(cudaEventCreateWithFlags(&moved_, cudaEventDisableTiming), "event");
        }
        if (pairs.size() > std::size_t(CardBoard::kMostContactSums)) throw std::logic_error("contacts on the card: too many");
        ready_ = make<int>(1);
        check(cudaHostAlloc(reinterpret_cast<void**>(&arrived_), sizeof *arrived_, cudaHostAllocDefault), "pinned memory");
        *arrived_ = 0;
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
        if (variables_.empty())
        {
            renew();
            return;
        }
        std::sort(beads_.begin(), beads_.end());
        beads_.erase(std::unique(beads_.begin(), beads_.end()), beads_.end());
        onCard_ = make<int>(beads_.size());
        slopes_ = make<unsigned long long>(ofEach() * variables_.size());
        counts_ = make<unsigned>(kLists * variables_.size());
        room_   = (2 * variables_.size() * (1 + 7 * std::size_t(kContactBlocks)) + 15) / 16 * 16; // twice, see settle()
        numbers_ = make<long long>(room_);
        check(cudaHostAlloc(reinterpret_cast<void**>(&host_), room_ * sizeof *host_, cudaHostAllocDefault), "pinned memory");
        renew();
    }
    Contacts(const Contacts&) = delete;
    Contacts& operator=(const Contacts&) = delete;
    ~Contacts()
    {
        if (own_) cudaStreamSynchronize(own_), cudaStreamDestroy(own_);
        if (moved_) cudaEventDestroy(moved_);
        for (void* p : owned_) cudaFree(p);
        for (Variable& v : variables_)
            for (List& l : v.lists) cudaFree(l.pairs);
        if (host_) cudaFreeHost(host_);
        if (arrived_) cudaFreeHost(arrived_);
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
        check(cudaMemset(ready_, 0, sizeof *ready_), "clear");
        for (Variable& v : variables_) check(cudaMemcpy(v.onCard, v.beads.data(), v.beads.size() * sizeof(int), cudaMemcpyHostToDevice), "copy"), v.there = Variable::kAnything;
        if (!beads_.empty()) check(cudaMemcpy(onCard_, beads_.data(), beads_.size() * sizeof(int), cudaMemcpyHostToDevice), "copy");
        check(cudaStreamSynchronize(nullptr), "wait"); // our stream doesn't wait for the default one, and these copies may still be on their way
    }

    bool together() const { return together_; } // one block sends the numbers of all
    // In front of launch 1 of a step: lists for those that PLUMED wants fresh, and the sums. box: their derivatives by the box, too. The work of `other` rides in the same launch.
    // numbers: what `other` leaves on the card for the host
    // take(other, contacts, parcel), if everything fits into one launch without FP64 and pressure: true if somebody else is going to launch it. Then arrive() has to come before settle()
    template<class Other, class Take>
    void ask(const State& st, const std::vector<CardNeed>& needs, int64_t step, bool wrap, bool box, const Other& other, const Parcel::Part& numbers, const Take& take)
    {
        asked_ = needs, step_ = step, box_ = box, place_ = 0;
        now_ = own_ && !wrap ? own_ : q_;
        if (now_ != q_) check(cudaEventRecord(moved_, q_), "event"), check(cudaStreamWaitEvent(now_, moved_, 0), "event"); // the update of the step before is in the loop's stream
        for (const CardNeed& n : needs)
            if (n.fresh) fresh(st, variables_[std::size_t(n.number)], n.number, wrap);
        sums(st, needs, wrap, other, numbers, take);
    }
    void ask(const State& st, const std::vector<CardNeed>& needs, int64_t step, bool wrap, bool box) { ask(st, needs, step, wrap, box, NoSums{}, Parcel::Part{}, Nobody{}); }
    // Waits for the numbers of a launch that goes on after it has sent them. The loop's stream may have more work behind it
    void arrive() const
    {
        for (unsigned n = 1; __atomic_load_n(arrived_, __ATOMIC_ACQUIRE) != launches_; ++n)
        {
            if (n % 1024) // some microseconds
            {
#    if defined(__x86_64__)
                __builtin_ia32_pause();
#    endif
                continue;
            }
            const cudaError_t e = cudaStreamQuery(q_);
            if (e == cudaErrorNotReady) continue;
            check(e, "the card has stopped"), check(cudaGetLastError(), "the sums");
            there(); // all launches have ended: now or never
        }
    }
    cudaStream_t stream() const { return now_; } // where the last ask() went. The next update has to wait until the host has seen its numbers: this launch reads the positions
    // When the stream has passed ask(): makes room for lists that were too long. In front of launch 10 of the same step.
    void settle(const State& st)
    {
        there();
        for (const CardNeed& n : asked_)
        {
            Variable& v = variables_[std::size_t(n.number)];
            List&     l = v.lists[std::size_t(v.valid(step_))];
            l.count     = unsigned(host_[v.out]);
            const std::size_t place = place_;
            while (l.count > l.room)
            {
                place_ = place; // each try in the same place, behind the numbers of the others
                v.room = unsigned(std::min(4294967295.0, 1.25 * double(l.count) + 4096.0));
                if (n.fresh) fresh(st, v, n.number, false); // the beads are in the box by now if they have to be
                sums(st, { n }, false, NoSums{}, Parcel::Part{}, Nobody{});
                check(cudaStreamSynchronize(now_), "wait");
                there();
                l.count = unsigned(host_[v.out]);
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
                const long long part = host_[v.out + 1 + std::size_t(k * v.blocks + b)];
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
                add(of, f.first, true, q_), slow = slow || !v.c.fast;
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
        std::size_t      out = 0; // where its numbers of this step begin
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
    std::size_t numbersOf(const Variable& v) const { return 1 + std::size_t(v.blocks) * (box_ ? 7 : 1); }
    void        there() const // when the stream has passed a launch
    {
        if (together_ && *arrived_ != launches_) throw std::runtime_error("the card hasn't sent the sums for PLUMED");
    }
    PairSpan spanOf(const Variable& v, int number) const
    {
        const int i = v.valid(step_);
        return { v.lists[i].pairs, counts_ + kLists * number + i, v.lists[i].room, v.perThread };
    }
    std::size_t ofEach() const { return 3 * std::size_t(s_.size()); }
    void        add(ContactParts& to, int number, bool withSlopes, cudaStream_t q) // the variable with the list that is valid in this step, with the blocks of its sum, for a launch in this stream
    {
        Variable&           v = variables_[std::size_t(number)];
        unsigned long long* p = withSlopes ? slopes_ + ofEach() * std::size_t(number) : nullptr;
        if (p)
        {
            // Slopes that nobody has taken: the sums had to be made again, or PLUMED had no force for them this time. After the loop has gone back nobody knows what is there
            const bool own = v.there == Variable::kOwn;
            if (v.there != Variable::kZeros) check(cudaMemsetAsync(p + (own ? v.from : 0), 0, (own ? v.size : ofEach()) * sizeof *p, q), "clear");
            v.there = Variable::kOwn, v.slopesOf = step_;
        }
        to.part[to.n] = { v.c, spanOf(v, number), (together_ ? numbers_ : host_) + v.out, v.blocks, to.blocks() + v.blocks, v.shrink, p };
        ++to.n;
    }
    template<class Other, class Take>
    void sums(const State& st, const std::vector<CardNeed>& needs, bool wrap, const Other& other, const Parcel::Part& numbers, const Take& take)
    {
        for (const CardNeed& n : needs)
        {
            Variable& v = variables_[std::size_t(n.number)];
            const int i = v.valid(step_);
            if (i < 0) throw std::logic_error("PLUMED wants a sum over pairs without ever having asked for the list");
            const double pairs = n.fresh ? v.lists[i].room : v.lists[i].count;
            v.perThread        = std::max(1, int(std::ceil(pairs / (double(kContactBlocks) * kContactThreads))));
            v.blocks           = std::max(1, int(std::ceil(pairs / (double(v.perThread) * kContactThreads))));
            v.out              = place_, place_ += numbersOf(v);
        }
        if (place_ > room_) throw std::logic_error("contacts on the card: no room for their numbers");
        std::size_t from = 0;
        do // the first launch takes the other work along, also if there is no contact at all
        {
            ContactParts      of{};
            Parcel            parcel;
            bool              slow = false;
            const std::size_t begin = from;
            for (; from < needs.size() && of.n < kMostContacts; ++from)
                add(of, needs[from].number, ahead_ && variables_[std::size_t(needs[from].number)].forced, now_), slow = slow || !of.part[of.n - 1].c.fast;
            if (from > begin)
            {
                const Variable &a = variables_[std::size_t(needs[begin].number)], &z = variables_[std::size_t(needs[from - 1].number)];
                parcel.second     = Parcel::part(numbers_, host_, a.out, z.out + numbersOf(z));
            }
            if (begin == 0) parcel.first = numbers;
            if (begin == 0 && from == needs.size() && now_ == q_) launch(st, of, parcel, wrap, slow, other, take);
            else if (begin == 0) launch(st, of, parcel, wrap, slow, other, Nobody{});
            else launch(st, of, parcel, wrap, slow, NoSums{}, Nobody{});
        } while (from < needs.size());
    }
    template<class Other, class Take>
    void launch(const State& st, const ContactParts& of, Parcel parcel, bool wrap, bool slow, const Other& other, const Take& take)
    {
        const int blocks = other.blocks() + of.blocks();
        if (!blocks) return;
        if (together_) parcel.ready = ready_, parcel.arrived = arrived_, parcel.launch = ++launches_;
        const auto go = [&](auto isSlow, auto withBox) {
            using Sums = ContactSums<decltype(isSlow)::value, decltype(withBox)::value>;
            static_assert(sizeof(Other) + sizeof(Sums) + sizeof(Parcel) <= 4096, "too much for the arguments of a launch");
            cardSumsKernel<Other, Sums><<<blocks, kContactThreads, 0, now_>>>(other, Sums{ st, of, wrap }, parcel);
        };
        const bool box = box_ && of.n;
        if (together_ && !slow && !box && take(other, ContactSums<false, false>{ st, of, wrap }, parcel)) return;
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
            check(cudaStreamSynchronize(q_), "wait"), check(cudaStreamSynchronize(now_), "wait");
            cudaFree(l.pairs), l.pairs = nullptr, l.room = 0;
            if (cudaMalloc(&l.pairs, std::size_t(v.room) * sizeof(int2)) != cudaSuccess)
                throw std::runtime_error("no memory left on the card for " + std::to_string(v.room) + " pairs of a COORDINATION of PLUMED. GMX5X_PLUMED_CARD=0 leaves them to the CPU");
            l.room = v.room;
        }
        l.made = step_;
        unsigned* count = counts_ + kLists * number + to;
        check(cudaMemsetAsync(count, 0, sizeof *count, now_), "clear");
        PairRule     rule;
        const double cut = std::sqrt(v.c.cut2), edge = *std::max_element(s_.box.edge.begin(), s_.box.edge.end()), margin = 2.0 * (cut + 1e-3) * 1e-6 * (4.0 * edge + 1.0);
        rule.cut2  = v.c.cut2;
        rule.sure  = float(v.c.cut2 - margin), rule.maybe = float(v.c.cut2 + margin);
        // The rows come from the larger group: 64 neighbours of it fill a small box, and for most of them the whole other group is too far away. And the smaller group gives the runs that
        // addSlopes() adds up. Which bead of a pair comes first changes no bit of the sums and slopes
        const bool turned = v.nb > v.na;
        const int *a = turned ? v.onCard + v.na : v.onCard, *b = turned ? v.onCard : v.onCard + v.na;
        const int  na = turned ? v.nb : v.na, nb = turned ? v.na : v.nb, blocks = ((na + kContactRow - 1) / kContactRow) * (((nb ? nb : na) + kPairThreads - 1) / kPairThreads);
        pairsKernel<><<<blocks, kPairThreads, 0, now_>>>(st, a, na, b, nb, rule, wrap, l.pairs, l.room, count);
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
    cudaStream_t          q_, own_ = nullptr, now_ = nullptr; // the loop's; one for the sums, if wished; the one of this step
    cudaEvent_t           moved_ = nullptr;                    // the beads are where they are in this step
    std::vector<Variable> variables_;
    std::vector<int>      beads_; // of all of them, each one once
    int*                  onCard_ = nullptr;
    unsigned long long*   slopes_ = nullptr;
    unsigned*             counts_ = nullptr;
    long long *           numbers_ = nullptr, *host_ = nullptr; // what the launches of a step find out, on the card and in the memory of the host
    std::size_t           room_ = 0, place_ = 0;                 // for so many; the first free one
    int*                  ready_    = nullptr;                   // see Parcel
    unsigned*             arrived_  = nullptr;
    unsigned              launches_ = 0;
    std::vector<void*>    owned_;
    std::size_t           bytes_ = 0;
    std::vector<CardNeed> asked_;
    int64_t               step_ = 0, safe_ = INT64_MIN + 1, before_ = 0, after_ = 0;
    bool                  box_ = false, ahead_, together_ = true;
};

#endif // __CUDACC__

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_CONTACTS_CUH
