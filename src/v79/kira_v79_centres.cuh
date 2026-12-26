// CG-V79: centres of mass and gyration tensors for PLUMED, calculated on the card, and the way back of all forces of PLUMED on centres and contacts (KIRA).
// orion_v79_cv.hpp has the whole picture; this is its class Centres.
//
// A list of beads is made whole in its own order: each bead is the image nearest to the one before it, by PLUMED's rule (Tools::pbc):
//     d_0 = 0,   d_i = x_i - x_0 + L (s_1 + ... + s_i)        s: whole numbers, L: edge of the box
// So a block can sum its part of a list, a chunk, without knowing the others: it measures from its own first bead. The host adds up the shifts of the chunks and moves
// their sums to the common centre.
//   ask()    one launch    for each chunk the sums of w y and, if wanted, of w y y, straight into the memory of the host. y: from the chunk's first bead
//   value()  the host      sum of w, centre, sums of w d d about the centre
//   push()   one launch    each bead gets w (a + b d) of all its centres, and F s of all its contacts. s: the sum over its pairs, made by orion_v79_contacts.cuh
//   ride()   no launch     forces on centres alone, without b, go along with the update, which adds w a (GroupForces, kira_v79_common.cuh). The bits are the same
// All of it in numbers of 48 bits (Two), added in an order that depends on the list only: the same positions give the same bits, a bead gets the same force as from PLUMED
// down to the last bit (but for one in many thousands), and no card needs its slow FP64 unit.
#ifndef GMX5X_KIRA_V79_CENTRES_CUH
#define GMX5X_KIRA_V79_CENTRES_CUH

#include "kira_v79_common.cuh"
#include "orion_v79_cv.hpp"

#include <cfloat>
#include <memory>
#include <utility>

namespace gmx5x
{
namespace v79
{
namespace kira
{

constexpr int kCentreBlock = 128; // threads of ask(); each one takes a bead at a time
constexpr int kMostCentres = CardBoard::kMostCentres;
constexpr int kMostChunks  = 256; // of one list
constexpr int kMostBent    = 64;  // of all lists with second sums together
constexpr int kMostVectors = 80, kMostMatrices = 24; // of one launch of push(), which gets all its numbers as arguments, 4,096 bytes at most: one launch for all in most cases
constexpr int kMostPairSums = CardBoard::kMostContactSums, kNoCentre = 63; // variables with contacts, a bit each in CentreRow::contacts; the number of no centre

struct CentreBead
{
    int bead, before; // numbers in input order. before: the bead in front of it in the list, for the first one itself
    Two weight;
};
struct alignas(16) CentreRow // one bead in one centre
{
    int      bead, place;   // place: of its y, -1 if this centre has no second sums
    int      centre, chunk; // kNoCentre: the only row of a bead that just has contacts
    Two      weight;
    unsigned contacts;      // in the first row of a bead: bit c if it is in variable c with contacts
};
struct CentrePlace // y of a bead, for push()
{
    float4 hi, lo;
};
struct CentreList
{
    int first, n;         // its beads
    int perChunk, chunks; // beads per chunk
    int out, place;       // where its results and its y begin; place -1: no second sums
};
struct Asked // the lists of one launch
{
    int        n;
    int        end[kMostCentres]; // blocks up to the end of this list
    CentreList list[kMostCentres];
};
struct CentreForces // of one launch of push(): each bead gets w (v + m y)
{
    unsigned long long some, bent;                                 // bit c: this launch has the force on centre c, and that has a matrix
    unsigned char      vector[kMostCentres], matrix[kMostCentres]; // numbers of its first v (one for each chunk if there is a matrix, otherwise just one) and of its m
    Two                v[kMostVectors][3], m[kMostMatrices][6];    // xx yy zz xy xz yz
};
struct PairForces // of the same launch: each bead gets F s for each of these variables that it is in
{
    unsigned long long* sums; // s: [3 * beads * variable + 3 * bead + axis], signed whole numbers, beads in input order. 0 again afterwards
    int                 n;    // so many of them have a force
    unsigned char       variable[kMostPairSums];
    Two                 force[kMostPairSums];
};
struct CentrePlanes // rows of the beads: plane 0 has every bead once, plane 1 the second centre of all beads that have two, and so on
{
    int n, first[kMostCentres], rows[kMostCentres];
};

// The results of a chunk, per axis: [0] place of the first bead and its shift against the bead before, [3] sum of all later shifts and the edge of the box, [6] sum of w y.
// Then the six sums of w y y.
constexpr int kFirstSums = 9, kAllSums = 15;

// ------------------------------------------------------------------------------------------------------------- the card
// How many edges PLUMED adds to b - a to get the nearest image. Exactly half an edge becomes -1/2 there. Close to that FP64 decides, as in PLUMED.
V79_HD float edgesToAdd(float a, float b, float edge, float inv)
{
    const float s = (b - a) * inv, n = rintf(s);
    if (fabsf(s - n) < 0.49999f) return -n;
    return float(100 - int((double(b) - double(a)) / double(edge) + 100.0 + 0.5));
}
__device__ __forceinline__ Two sumOfWarp(Two v) // for lane 0
{
    KIRA_UNROLL
    for (int o = 16; o > 0; o >>= 1) v = v + Two{ __shfl_down_sync(0xffffffffU, v.hi, o), __shfl_down_sync(0xffffffffU, v.lo, o) };
    return v;
}
// The sums of ask() as a piece of work for blocks of 128 threads, so that they can share a launch, see moreKernel in orion_v79_loop.cuh
struct CentreSums
{
    State             st;
    const CentreBead* beads;
    CentrePlace*      places;
    Two*              out; // in the memory of the host
    bool              wrap;
    Asked             asked;
    V79_HD int        blocks() const { return asked.n ? asked.end[asked.n - 1] : 0; }
    __device__ __forceinline__ void run(const int block) const
    {
        constexpr int    kWarps = kCentreBlock / 32;
        __shared__ float shifts[kWarps][3], origin[3], enter[3];
        __shared__ Two   part[9][kWarps];
        const int        t = threadIdx.x, lane = t & 31, warp = t >> 5;
        int              which = 0;
        while (block >= asked.end[which]) ++which;
        const CentreList list   = asked.list[which];
        const int        from   = (block - (which ? asked.end[which - 1] : 0)) * list.perChunk, to = min(from + list.perChunk, list.n);
        const bool       second = list.place >= 0;
        const float3     len = edges(st.box), inv = inverse(len);
        const float      edge[3] = { len.x, len.y, len.z }, one[3] = { inv.x, inv.y, inv.z };
        float            passed[3] = { 0.0f, 0.0f, 0.0f }; // shifts of all beads before this round
        Two              m[3], s[6];
        KIRA_UNROLL
        for (int k = 0; k < 3; ++k) m[k] = Two{ 0.0f, 0.0f };
        KIRA_UNROLL
        for (int k = 0; k < 6; ++k) s[k] = Two{ 0.0f, 0.0f };
        for (int round = from; round < to; round += kCentreBlock)
        {
            const int i = round + t;
            float     x[3] = { 0.0f, 0.0f, 0.0f }, shift[3] = { 0.0f, 0.0f, 0.0f };
            Two       w{ 0.0f, 0.0f };
            if (i < to)
            {
                const CentreBead b      = beads[list.first + i];
                const int        before = st.slotOfInput[b.before], here = st.slotOfInput[b.bead];
                const float4     p = st.x[before], q = st.x[here];
                float3           u = make_float3(p.x, p.y, p.z), v = make_float3(q.x, q.y, q.z);
                if (wrap) intoBox(u, len, st.tilt), intoBox(v, len, st.tilt); // as launch 1 is going to do it. A lost bead sets its flag there
                const float a[3] = { u.x, u.y, u.z };
                x[0] = v.x, x[1] = v.y, x[2] = v.z, w = b.weight;
                KIRA_UNROLL
                for (int k = 0; k < 3; ++k) shift[k] = edgesToAdd(a[k], x[k], edge[k], one[k]);
            }
            if (i == from)
            {
                KIRA_UNROLL
                for (int k = 0; k < 3; ++k) origin[k] = x[k], enter[k] = shift[k], shift[k] = 0.0f;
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
                if (lane == 31) shifts[warp][k] = shift[k];
            }
            __syncthreads();
            Two y[3], wy[3];
            KIRA_UNROLL
            for (int k = 0; k < 3; ++k)
            {
                shift[k] += passed[k];
                KIRA_UNROLL
                for (int o = 0; o < kWarps; ++o)
                {
                    const float v = shifts[o][k];
                    if (o < warp) shift[k] += v;
                    passed[k] += v;
                }
                y[k] = sumOf(x[k], -origin[k]);
                if (shift[k] != 0.0f)
                {
                    const float p = product(shift[k], edge[k]);
                    y[k]          = y[k] + Two{ p, fmaf(shift[k], edge[k], -p) };
                }
                wy[k] = w * y[k], m[k] = m[k] + wy[k];
            }
            if (second)
            {
                if (i < to) places[list.place + i] = { make_float4(y[0].hi, y[1].hi, y[2].hi, 0.0f), make_float4(y[0].lo, y[1].lo, y[2].lo, 0.0f) };
                s[0] = s[0] + wy[0] * y[0], s[1] = s[1] + wy[1] * y[1], s[2] = s[2] + wy[2] * y[2];
                s[3] = s[3] + wy[0] * y[1], s[4] = s[4] + wy[0] * y[2], s[5] = s[5] + wy[1] * y[2];
            }
            __syncthreads();
        }
        KIRA_UNROLL
        for (int k = 0; k < 3; ++k)
        {
            const Two v = sumOfWarp(m[k]);
            if (lane == 0) part[k][warp] = v;
        }
        if (second)
        {
            KIRA_UNROLL
            for (int k = 0; k < 6; ++k)
            {
                const Two v = sumOfWarp(s[k]);
                if (lane == 0) part[3 + k][warp] = v;
            }
        }
        __syncthreads();
        const int words = second ? kAllSums : kFirstSums;
        if (t >= words) return;
        Two v; // one thread for each number, so that a chunk needs one store only
        if (t < 3) v = Two{ origin[t], enter[t] };
        else if (t < 6) v = t == 3 ? Two{ passed[0], edge[0] } : t == 4 ? Two{ passed[1], edge[1] } : Two{ passed[2], edge[2] };
        else
        {
            v = part[t - 6][0];
            KIRA_UNROLL
            for (int o = 1; o < kWarps; ++o) v = v + part[t - 6][o];
        }
        out[list.out + from / list.perChunk * words + t] = v;
    }
};
template<int = 0>
__global__ void __launch_bounds__(kCentreBlock) centresKernel(const CentreSums work)
{
    work.run(blockIdx.x);
}

// One thread takes a bead with all its centres and contacts, so nobody else writes this force, and the order of the sums is always the same. The centres are added first,
// then the contacts, if any of their sums isn't 0: so one launch for both gives the same bits as one after the other. Everything is loaded by two, so that few loads have to wait
// for others.
template<int = 0>
__global__ void __launch_bounds__(256) centreForcesKernel(const State st, const CentreRow* __restrict__ rows, const CentrePlace* __restrict__ places, const CentrePlanes planes,
                                                          const CentreForces g, const PairForces c)
{
    constexpr int kAtOnce = 2;
    static_assert(kMostCentres % kAtOnce == 0 && kMostPairSums % kAtOnce == 0, "loops over pairs");
    const int k = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (k >= planes.rows[0]) return;
    Two                 sum[3] = { { 0.0f, 0.0f }, { 0.0f, 0.0f }, { 0.0f, 0.0f } }, pull[3] = { { 0.0f, 0.0f }, { 0.0f, 0.0f }, { 0.0f, 0.0f } };
    int                 slot   = 0;
    unsigned            mine   = 0; // the variables with contacts that this bead is in
    bool                any    = false, pulled = false;
    unsigned long long* from   = nullptr;
    float4              f;
    long long           s[kAtOnce][3];
    const auto          load   = [&](int i) {
        KIRA_UNROLL
        for (int j = 0; j < kAtOnce; ++j)
        {
            const bool                has = i + j < c.n && (mine >> c.variable[i + j] & 1U);
            const unsigned long long* p   = from + 3 * std::size_t(st.n) * c.variable[i + j];
            KIRA_UNROLL
            for (int d = 0; d < 3; ++d) s[j][d] = has ? (long long)(p[d]) : 0LL;
        }
    };
    for (int p = 0; p < planes.n && k < planes.rows[p]; p += kAtOnce)
    {
        CentreRow   r[kAtOnce];
        CentrePlace q[kAtOnce];
        bool        some[kAtOnce], bent[kAtOnce];
        KIRA_UNROLL
        for (int j = 0; j < kAtOnce; ++j)
        {
            r[j].centre = kNoCentre;
            if (k < planes.rows[p + j]) r[j] = rows[planes.first[p + j] + k];
        }
        if (p == 0) slot = st.slotOfInput[r[0].bead], mine = r[0].contacts, from = c.sums + 3 * std::size_t(r[0].bead);
        KIRA_UNROLL
        for (int j = 0; j < kAtOnce; ++j)
        {
            some[j] = g.some >> r[j].centre & 1ULL, bent[j] = g.bent >> r[j].centre & 1ULL;
            if (bent[j]) q[j] = places[r[j].place];
        }
        if (p == 0)
        {
            load(0);
            f = st.f[slot];
        }
        KIRA_UNROLL
        for (int j = 0; j < kAtOnce; ++j)
        {
            if (!some[j]) continue;
            const int v    = g.vector[r[j].centre] + (bent[j] ? r[j].chunk : 0);
            Two       h[3] = { g.v[v][0], g.v[v][1], g.v[v][2] };
            if (bent[j])
            {
                const int m = g.matrix[r[j].centre];
                const Two x{ q[j].hi.x, q[j].lo.x }, y{ q[j].hi.y, q[j].lo.y }, z{ q[j].hi.z, q[j].lo.z };
                h[0] = h[0] + g.m[m][0] * x + g.m[m][3] * y + g.m[m][4] * z;
                h[1] = h[1] + g.m[m][3] * x + g.m[m][1] * y + g.m[m][5] * z;
                h[2] = h[2] + g.m[m][4] * x + g.m[m][5] * y + g.m[m][2] * z;
            }
            KIRA_UNROLL
            for (int d = 0; d < 3; ++d) sum[d] = sum[d] + r[j].weight * h[d];
            any = true;
        }
    }
    for (int i = 0; i < c.n; i += kAtOnce)
    {
        if (i) load(i);
        KIRA_UNROLL
        for (int j = 0; j < kAtOnce; ++j)
        {
            if ((s[j][0] | s[j][1] | s[j][2]) == 0LL) continue; // as for most beads: too far away from all others of this variable
            unsigned long long* p = from + 3 * std::size_t(st.n) * c.variable[i + j];
            KIRA_UNROLL
            for (int d = 0; d < 3; ++d) pull[d] = pull[d] + c.force[i + j] * twoOf(s[j][d]), p[d] = 0ULL;
            pulled = true;
        }
    }
    if (!any && !pulled) return;
    if (any) f.x += sum[0].hi, f.y += sum[1].hi, f.z += sum[2].hi;
    if (pulled) f.x += pull[0].hi, f.y += pull[1].hi, f.z += pull[2].hi;
    bool good = true;
    KIRA_UNROLL
    for (int d = 0; d < 3; ++d) good = good && fabsf(sum[d].hi) < FLT_MAX && fabsf(pull[d].hi) < FLT_MAX;
    if (!good) atomicOr(&st.acc->flags, uint32_t(kNonFinite));
    st.f[slot] = f;
}
static_assert(sizeof(State) + 2 * sizeof(void*) + sizeof(CentrePlanes) + sizeof(CentreForces) + sizeof(PairForces) <= 4096, "too much for the arguments of a launch");

} // namespace kira

// ------------------------------------------------------------------------------------------------------------- the host
class Centres
{
public:
    // contacts: who has forces from which variable with contacts. Only push() needs that
    Centres(const System& s, const std::vector<CardCentre>& centres, const std::vector<CardPairs>& contacts, cudaStream_t q) : centres_(centres), q_(q)
    {
        if (s.box.tilted()) throw std::logic_error("centres on the card: only for rectangular boxes");
        if (centres.size() > std::size_t(kira::kMostCentres)) throw std::logic_error("centres on the card: too many");
        if (contacts.size() > std::size_t(kira::kMostPairSums)) throw std::logic_error("contacts on the card: too many variables");
        std::size_t beads = 0, places = 0, out = 0;
        const int   bent = int(std::count_if(centres.begin(), centres.end(), [](const CardCentre& c) { return c.second; }));
        for (const CardCentre& c : centres)
        {
            kira::CentreList l;
            const int        n = int(c.beads.size()), most = c.second ? std::max(1, kira::kMostBent / bent) : kira::kMostChunks;
            l.first = int(beads), l.n = n, l.perChunk = kira::kCentreBlock;
            while ((n + l.perChunk - 1) / l.perChunk > most) l.perChunk += kira::kCentreBlock;
            l.chunks = (n + l.perChunk - 1) / l.perChunk;
            l.out    = int(out), l.place = c.second ? int(places) : -1;
            beads += std::size_t(n), out += std::size_t(l.chunks) * stride(l);
            if (c.second) places += std::size_t(n);
            weights_.emplace_back(std::size_t(l.chunks), 0.0);
            for (int i = 0; i < n; ++i) weights_.back()[std::size_t(i / l.perChunk)] += c.weight[std::size_t(i)];
            lists_.push_back(l);
        }
        // Rows of the forces. Beads with many centres come first, so every plane is the beginning of the one before.
        std::vector<int> times(std::size_t(s.size()), 0);
        for (const CardCentre& c : centres)
            for (std::size_t i = 0; i < c.beads.size(); ++i) times[std::size_t(c.beads[i])] += c.weight[i] != 0.0;
        nContacts_ = int(contacts.size()), contactsOf_.assign(std::size_t(s.size()), 0U);
        for (int c = 0; c < nContacts_; ++c)
            for (const std::vector<int>* group : { &contacts[std::size_t(c)].a, &contacts[std::size_t(c)].b })
                for (int b : *group) contactsOf_[std::size_t(b)] |= 1U << c;
        for (std::size_t i = 0; i < times.size(); ++i)
            if (contactsOf_[i]) times[i] = std::max(times[i], 1);
        planes_ = {};
        for (int t : times)
            for (int p = 0; p < t; ++p) planes_.rows[p]++;
        std::vector<int> next(std::size_t(kira::kMostCentres) + 1, 0);
        for (int p = 0; p < kira::kMostCentres; ++p)
        {
            planes_.first[p] = int(rows_), rows_ += std::size_t(planes_.rows[p]);
            if (planes_.rows[p]) planes_.n = p + 1;
            next[std::size_t(p) + 1] = p + 1 < kira::kMostCentres ? planes_.rows[p + 1] : 0; // beads with exactly p + 1 centres stand behind those with more
        }
        rowOf_.assign(std::size_t(s.size()), -1);
        for (std::size_t i = 0; i < rowOf_.size(); ++i)
            if (times[i]) rowOf_[i] = next[std::size_t(times[i])]++;
        nBeads_ = indexable(beads);
        beads_  = arrays_.make<kira::CentreBead>(nBeads_);
        rowsOnCard_ = arrays_.make<kira::CentreRow>(indexable(rows_));
        places_ = arrays_.make<kira::CentrePlace>(places);
        void* p = nullptr;
        numbers_ = (out + 15) / 16 * 16; // whole lines of 128 bytes
        if (out && cudaHostAlloc(&p, numbers_ * sizeof(Two), cudaHostAllocDefault) != cudaSuccess) throw std::runtime_error("centres on the card: no pinned memory");
        result_ = static_cast<Two*>(p);
        renew();
    }
    Centres(const Centres&) = delete;
    Centres& operator=(const Centres&) = delete;
    ~Centres()
    {
        if (result_) cudaFreeHost(result_);
    }
    std::size_t bytes() const { return arrays_.bytes() + (onUpdate_ ? onUpdate_->bytes() : 0); }
    std::size_t numbers() const { return numbers_; } // in the memory of the results, CentreSums::out, for a launch that leaves them on the card at first (orion_v79_cards.cuh)

    // Queues the sums of these centres (rising numbers), in front of launch 1 of a step. wrap: this step makes a new order.
    void ask(const State& st, const std::vector<int>& which, bool wrap)
    {
        const kira::CentreSums work = sums(st, which, wrap);
        if (work.blocks()) kira::centresKernel<><<<work.blocks(), kira::kCentreBlock, 0, q_>>>(work);
    }
    kira::CentreSums sums(const State& st, const std::vector<int>& which, bool wrap) const // the same for a launch that somebody else makes
    {
        kira::CentreSums w{ st, beads_, places_, result_, wrap, {} };
        for (int c : which)
        {
            const kira::CentreList& l = lists_[std::size_t(c)];
            w.asked.list[w.asked.n] = l, w.asked.end[w.asked.n] = w.blocks() + l.chunks, ++w.asked.n;
        }
        return w;
    }
    // As soon as the stream has passed ask(): sum of w, centre (3), sums of w d d about it (xx yy zz xy xz yz)
    std::array<double, 10> value(int centre) const
    {
        const kira::CentreList& l = lists_[std::size_t(centre)];
        std::array<double, 10>  v{};
        chunks(centre, [&](int j, const double (&at)[3], const Two* r) {
            const double w = weights_[std::size_t(centre)][std::size_t(j)];
            v[0] += w;
            for (int k = 0; k < 3; ++k) v[std::size_t(1 + k)] += w * (at[k] - double(result_[l.out + k].hi)) + wide(r[6 + k]);
        });
        for (int k = 0; k < 3; ++k) v[std::size_t(1 + k)] = double(result_[l.out + k].hi) + v[std::size_t(1 + k)] / v[0];
        if (l.place < 0) return v;
        chunks(centre, [&](int j, const double (&at)[3], const Two* r) {
            const double w = weights_[std::size_t(centre)][std::size_t(j)], g[3] = { at[0] - v[1], at[1] - v[2], at[2] - v[3] }, m[3] = { wide(r[6]), wide(r[7]), wide(r[8]) };
            constexpr int a[6] = { 0, 1, 2, 0, 0, 1 }, b[6] = { 0, 1, 2, 1, 2, 2 };
            for (int k = 0; k < 6; ++k) v[std::size_t(4 + k)] += wide(r[9 + k]) + m[a[k]] * g[b[k]] + m[b[k]] * g[a[k]] + w * g[a[k]] * g[b[k]];
        });
        return v;
    }
    // Queues the forces on these centres (each one once), a (3) and b (xx yy zz xy xz yz): w (a + b d) for each bead, d from the centre that value() has given for the last ask().
    // contacts: number of the variable (rising) and the force per unit of its sums. sums: [3 * beads * variable + 3 * bead + axis], signed whole numbers, beads in input
    // order; the launch sets those that it has used to 0.
    // After launch 6 of the same step. The order of the beads may be another one by now.
    void push(const State& st, const std::vector<std::pair<int, std::array<double, 9>>>& forces, const std::vector<std::pair<int, double>>& contacts = {},
              unsigned long long* sums = nullptr)
    {
        kira::CentreForces  g{};
        kira::PairForces    p{};
        int                 vectors = 0, matrices = 0;
        const auto          launch  = [&] {
            if ((g.some || p.n) && planes_.rows[0]) kira::centreForcesKernel<><<<(planes_.rows[0] + 255) / 256, 256, 0, q_>>>(st, rowsOnCard_, places_, planes_, g, p);
            g = kira::CentreForces{}, vectors = matrices = 0;
        };
        for (const auto& force : forces)
        {
            const int                    c    = force.first;
            const std::array<double, 9>& f    = force.second;
            const bool                   bent = std::any_of(f.begin() + 3, f.end(), [](double b) { return b != 0.0; });
            if (!bent && f[0] == 0.0 && f[1] == 0.0 && f[2] == 0.0) continue;
            const int need = bent ? lists_[std::size_t(c)].chunks : 1;
            if (bent && lists_[std::size_t(c)].place < 0) throw std::logic_error("centres on the card: a matrix for a centre without second sums");
            if (vectors + need > kira::kMostVectors || matrices + bent > kira::kMostMatrices) launch();
            g.some |= 1ULL << c, g.vector[c] = (unsigned char)(vectors), g.matrix[c] = (unsigned char)(matrices);
            if (!bent)
                for (int k = 0; k < 3; ++k) g.v[vectors][k] = two(f[std::size_t(k)]);
            else
            {
                g.bent |= 1ULL << c;
                const std::array<double, 10> v = value(c);
                for (int k = 0; k < 6; ++k) g.m[matrices][k] = two(f[std::size_t(3 + k)]);
                chunks(c, [&](int j, const double (&at)[3], const Two*) { // a + b d = (a + b (first bead of the chunk - centre)) + b y
                    const double d[3] = { at[0] - v[1], at[1] - v[2], at[2] - v[3] };
                    g.v[vectors + j][0] = two(f[0] + f[3] * d[0] + f[6] * d[1] + f[7] * d[2]);
                    g.v[vectors + j][1] = two(f[1] + f[6] * d[0] + f[4] * d[1] + f[8] * d[2]);
                    g.v[vectors + j][2] = two(f[2] + f[7] * d[0] + f[8] * d[1] + f[5] * d[2]);
                });
            }
            vectors += need, matrices += bent;
        }
        for (const auto& force : contacts) // all of them with the last launch
        {
            const int c = force.first;
            if (c < (p.n ? p.variable[p.n - 1] + 1 : 0) || c >= nContacts_ || !sums) throw std::logic_error("contacts on the card: forces on unknown variables, or in a wrong order");
            p.variable[p.n] = (unsigned char)(c), p.force[p.n] = two(force.second), ++p.n;
        }
        p.sums = sums;
        launch();
    }
    // Which centres can ride in the update, see Update::places(): those whose beads all have a place there, and none of them in another one that rides. Centres that never get a b come first
    void carriedBy(const std::vector<int>& places)
    {
        rideAs_.assign(centres_.size(), -1), shares_ = nullptr, onUpdate_.reset();
        std::vector<int> placeOf(rowOf_.size(), -1);
        for (std::size_t p = 0; p < places.size(); ++p)
            if (places[p] >= 0) placeOf[std::size_t(places[p])] = int(p);
        std::vector<kira::GroupShare> shares(places.size(), kira::GroupShare{ { 0.0f, 0.0f }, -1 });
        int                           groups = 0;
        for (const bool second : { false, true })
            for (std::size_t c = 0; c < centres_.size() && groups < kira::kMostGroups; ++c)
            {
                const CardCentre& o    = centres_[c];
                const auto        each = [&](auto&& f) {
                    for (std::size_t i = 0; i < o.beads.size(); ++i)
                        if (o.weight[i] != 0.0 && !f(placeOf[std::size_t(o.beads[i])], o.weight[i])) return false;
                    return true;
                };
                if (o.second != second || !each([&](int p, double) { return p >= 0 && shares[std::size_t(p)].group < 0; })) continue;
                each([&](int p, double w) { return shares[std::size_t(p)] = { two(w), groups }, true; });
                rideAs_[c] = groups++;
            }
        if (!groups) return;
        onUpdate_.reset(new kira::Arrays);
        shares_ = onUpdate_->make<kira::GroupShare>(shares.size());
        send(shares_, shares);
        if (cudaStreamSynchronize(q_) != cudaSuccess) throw std::runtime_error("centres on the card: the shares don't get there");
    }
    // The same forces as in push(), for launch 10 of this step instead. False: not all of them can ride, and `to` is as it was
    bool ride(const std::vector<std::pair<int, std::array<double, 9>>>& forces, GroupForces& to) const
    {
        GroupForces g;
        for (const auto& force : forces)
        {
            const std::array<double, 9>& f = force.second;
            if (std::all_of(f.begin(), f.end(), [](double a) { return a == 0.0; })) continue;
            const int as = shares_ ? rideAs_[std::size_t(force.first)] : -1;
            if (as < 0 || std::any_of(f.begin() + 3, f.end(), [](double b) { return b != 0.0; })) return false;
            g.some |= 1U << as;
            for (std::size_t k = 0; k < 3; ++k) g.force[as][k] = two(f[k]);
        }
        if (g.some) g.shares = shares_, to = g;
        return true;
    }
    // The lists go to the card again
    void renew()
    {
        std::vector<kira::CentreBead> beads;
        std::vector<kira::CentreRow>  rows(rows_);
        std::vector<int>              plane(rowOf_.size(), 0);
        beads.reserve(nBeads_);
        for (std::size_t c = 0; c < centres_.size(); ++c)
        {
            const CardCentre&       o = centres_[c];
            const kira::CentreList& l = lists_[c];
            for (std::size_t i = 0; i < o.beads.size(); ++i)
            {
                const int b = o.beads[i];
                beads.push_back({ b, o.beads[i ? i - 1 : 0], two(o.weight[i]) });
                if (o.weight[i] == 0.0) continue;
                rows[std::size_t(planes_.first[plane[std::size_t(b)]++] + rowOf_[std::size_t(b)])] = { b, l.place < 0 ? -1 : l.place + int(i), int(c), int(i) / l.perChunk, two(o.weight[i]), 0U };
            }
        }
        for (std::size_t b = 0; b < contactsOf_.size(); ++b)
        {
            if (!contactsOf_[b]) continue;
            kira::CentreRow& r = rows[std::size_t(rowOf_[b])];
            if (!plane[b]) r = { int(b), -1, kira::kNoCentre, 0, { 0.0f, 0.0f }, 0U };
            r.contacts = contactsOf_[b];
        }
        send(beads_, beads), send(rowsOnCard_, rows);
        if (cudaStreamSynchronize(q_) != cudaSuccess) throw std::runtime_error("centres on the card: the lists don't get there");
    }

private:
    static std::size_t stride(const kira::CentreList& l) { return std::size_t(l.place < 0 ? kira::kFirstSums : kira::kAllSums); }
    static double      wide(Two v) { return double(v.hi) + double(v.lo); }
    template<class F>
    void chunks(int centre, F&& f) const // f(number of the chunk, place of its first bead in the list made whole, its results)
    {
        const kira::CentreList& l        = lists_[std::size_t(centre)];
        double                  shift[3] = {}, at[3];
        for (int j = 0; j < l.chunks; ++j)
        {
            const Two* r = result_ + l.out + std::size_t(j) * stride(l);
            for (int k = 0; k < 3; ++k) shift[k] += double(r[k].lo), at[k] = double(r[k].hi) + shift[k] * double(r[3 + k].lo), shift[k] += double(r[3 + k].hi);
            f(j, at, r);
        }
    }
    template<class T>
    void send(T* to, const std::vector<T>& v)
    {
        if (!v.empty() && cudaMemcpyAsync(to, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, q_) != cudaSuccess) throw std::runtime_error("centres on the card: a copy failed");
    }

    const std::vector<CardCentre>&   centres_;
    cudaStream_t                     q_;
    kira::Arrays                     arrays_;
    std::vector<kira::CentreList>    lists_;
    std::vector<int>                 rowOf_;
    std::vector<unsigned>            contactsOf_; // of each bead: bit c if it is in variable c with contacts
    int                              nContacts_ = 0;
    std::vector<std::vector<double>> weights_; // of each chunk
    kira::CentrePlanes               planes_{};
    std::size_t                      nBeads_ = 0, rows_ = 0, numbers_ = 0;
    kira::CentreBead*                beads_ = nullptr;
    kira::CentreRow*                 rowsOnCard_ = nullptr;
    kira::CentrePlace*               places_ = nullptr;
    Two*                             result_ = nullptr; // memory of the host that the card writes to
    std::vector<int>                 rideAs_;           // the number of each centre in GroupForces, -1: it can't ride
    kira::GroupShare*                shares_ = nullptr;
    std::unique_ptr<kira::Arrays>    onUpdate_;
};

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_KIRA_V79_CENTRES_CUH
