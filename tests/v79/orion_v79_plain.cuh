// CG-V79: slow, plain stand-ins for the parts of the other lanes (ORION), so that the loop runs before they exist, and each lane can test its part in the
// real loop. All pairs by brute force in FP64. No physics is missing without a refusal.
#ifndef GMX5X_ORION_V79_PLAIN_CUH
#define GMX5X_ORION_V79_PLAIN_CUH

#include "orion_v79_loop.cuh"

namespace gmx5x
{
namespace v79
{
namespace plain
{

struct Memory // arrays of a part
{
    std::vector<void*> all;
    std::size_t        bytes = 0;
    Memory() = default;
    Memory(const Memory&) = delete;
    Memory& operator=(const Memory&) = delete;
    ~Memory()
    {
        for (void* p : all) cudaFree(p);
    }
    template<class T>
    T* put(const std::vector<T>& v)
    {
        T* p = nullptr;
        V79_CHECK(cudaMalloc(&p, std::max<std::size_t>(v.size(), 1) * sizeof(T)));
        all.push_back(p);
        bytes += v.size() * sizeof(T);
        if (!v.empty()) V79_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
};

// ---------------------------------------------------------------------------------------------------------------- pairs
struct PairPlan
{
    int        renew = 1, renewCharges = 0, search = 1;
    Room       room{};
    ChargePlan charges{};
    bool       operator==(const PairPlan& o) const { return renew == o.renew && search == o.search && room == o.room && charges == o.charges; }
};
inline void fields(Numbers& to, PairPlan& p) { to(p.renew, p.renewCharges, p.search, p.room, p.charges); }
struct PairData
{
    const float2* table;
    const float * charge;
    const int *   exclStart, *exclBead;
    int           nTypes, turn;
    Vdw           form;
    Coulomb       coulomb;
    double        rc2, rSwitch, shift6, shift12, c26, c36, c212, c312, rcQ2, epsfac, kRf, cRf, beta, shiftQ;
};
// Another order at every search, a function of the positions alone: whoever keeps slot numbers over a search step gives wrong forces.
template<int = 0>
__global__ void orderKernel(const uint4* __restrict__ pIn, const State st, const int turn)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= st.n) return;
    const int slot     = int((int64_t(i) * turn + int64_t((pIn[0].x >> 3) % uint32_t(st.n))) % st.n);
    st.slotOfInput[i]  = slot;
    st.inputOfSlot[slot] = i;
}
template<bool Energy>
__global__ void pairKernel(const State st, const PairData d, const bool virial)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= st.n) return;
    const uint4  mine = st.p[i];
    const int    me = st.inputOfSlot[i], type = bead::type(mine.w), *first = d.exclBead + d.exclStart[me], *last = d.exclBead + d.exclStart[me + 1];
    const double sx = st.box[0] / 4294967296.0, sy = st.box[1] / 4294967296.0, sz = st.box[2] / 4294967296.0;
    const double q = d.coulomb == Coulomb::None ? 0.0 : double(d.charge[me]) * d.epsfac;
    double       f[3] = {}, eLj = 0.0, eQ = 0.0, w[6] = {};
    for (int j = 0; j < st.n; ++j)
    {
        const uint4  other = st.p[j];
        const double a = double(int32_t(mine.x - other.x)), b = double(int32_t(mine.y - other.y)), c = double(int32_t(mine.z - other.z));
        const double x = (a + double(st.tilt.xy) * b + double(st.tilt.xz) * c) * sx, y = (b + double(st.tilt.yz) * c) * sy, z = c * sz, d2 = x * x + y * y + z * z;
        if (j == i || (d2 >= d.rc2 && d2 >= d.rcQ2)) continue;
        const double r2 = d2 > 3.82e-7 ? d2 : 3.82e-7; // stock's limit: a site can sit exactly on its parent
        const int  you      = st.inputOfSlot[j];
        const int* place    = first;
        while (place < last && *place < you) ++place;
        const bool excluded = place < last && *place == you;
        const double r = sqrt(r2), i2 = 1.0 / r2, i6 = i2 * i2 * i2;
        double       fr = 0.0;
        if (!excluded && r2 < d.rc2)
        {
            const float2 k = d.table[type * d.nTypes + bead::type(other.w)];
            const double c6 = double(k.x), c12 = double(k.y);
            fr += i6 * (c12 * i6 - c6) * i2;
            if (Energy) eLj += c12 * (i6 * i6 + d.shift12) / 12.0 - c6 * (i6 + d.shift6) / 6.0;
            if (d.form == Vdw::ForceSwitch && r > d.rSwitch)
            {
                const double s = r - d.rSwitch;
                fr += (c12 * (d.c212 + d.c312 * s) - c6 * (d.c26 + d.c36 * s)) * s * s / r;
                if (Energy) eLj += (c6 * (d.c26 / 3.0 + d.c36 / 4.0 * s) - c12 * (d.c212 / 3.0 + d.c312 / 4.0 * s)) * s * s * s;
            }
        }
        const double qq = d.coulomb == Coulomb::None || r2 >= d.rcQ2 ? 0.0 : q * double(d.charge[you]);
        if (qq != 0.0)
        {
            const double there = excluded ? 0.0 : 1.0;
            if (d.coulomb == Coulomb::ReactionField)
            {
                fr += qq * (there * i2 / r - 2.0 * d.kRf);
                if (Energy) eQ += qq * (there / r + d.kRf * r2 - d.cRf);
            }
            else
            {
                const double br = d.beta * r, gone = erf(br);
                fr += qq * (there - gone + 1.12837916709551257390 * br * exp(-br * br)) * i2 / r;
                if (Energy) eQ += qq * ((there - gone) / r - there * d.shiftQ);
            }
        }
        f[0] += fr * x, f[1] += fr * y, f[2] += fr * z;
        if (virial) w[0] += x * fr * x, w[1] += y * fr * y, w[2] += z * fr * z, w[3] += x * fr * y, w[4] += x * fr * z, w[5] += y * fr * z;
    }
    st.f[i] = make_float4(onGrid(float(f[0])), onGrid(float(f[1])), onGrid(float(f[2])), 0.0f);
    if (virial)
        for (int c = 0; c < 6; ++c) addExactly(&st.acc->sums.virialForces[c], -0.25 * w[c]);
    if (Energy)
    {
        if (d.coulomb != Coulomb::None) eQ -= q * double(d.charge[me]) * (d.coulomb == Coulomb::ReactionField ? d.cRf : 1.12837916709551257390 * d.beta); // with itself
        addExactly(&st.acc->energy[kEnLjSr], 0.5 * eLj);
        addExactly(&st.acc->energy[kEnCoulSr], 0.5 * eQ);
    }
}
// Pretends that a list was full, so that the loop has to go back
template<int = 0>
__global__ void failKernel(const State st, const int offset, const int64_t when, const uint32_t what)
{
    if (threadIdx.x == 0 && *st.epochStart + offset == when) atomicOr(&st.acc->flags, what);
}

// Short faults of the card, each of them only once: 32 beads get wrong positions and velocities, and `late` steps later a flag comes up. The next one is `every`
// steps later. The numbers are only a little wrong if the flag comes late: otherwise the real checks would find them first.
struct Faults
{
    int64_t  first = -1;
    int      most = 1, every = 100, late = 0;
    uint32_t flag = kRoomLists;
};
__device__ int gFaults[2]; // damaged, flagged
template<int = 0>
__global__ void faultKernel(const State st, const int offset, const Faults f)
{
    const int64_t at = *st.epochStart + offset - f.first;
    const int     damaged = gFaults[0], flagged = gFaults[1];
    __syncthreads();
    if (damaged < f.most && at == int64_t(damaged) * f.every)
    {
        const int i = threadIdx.x;
        if (f.flag == kOrder) // nobody raises a flag for it here
        {
            if (i == 0) st.inputOfSlot[0] = st.inputOfSlot[1];
        }
        else if (i < st.n && (f.late > 0 || !f.flag)) st.x[i].x += 0.0005f * float(f.flag ? 1 : damaged + 1);
        else if (i < st.n) st.x[i].x += 0.3f, st.v[i].y = 9.0f, st.p[i].z ^= 1u << 28;
        if (i == 0) gFaults[0] = damaged + 1;
    }
    __syncthreads();
    if (threadIdx.x == 0 && f.flag != kOrder && flagged < gFaults[0] && at == int64_t(flagged) * f.every + f.late) gFaults[1] = flagged + 1, atomicOr(&st.acc->flags, f.flag);
}

struct Tests // switches for tests of the loop
{
    Faults   faults;
    int64_t  failAt = -1;       // this step raises `failFlag` as long as the plan has less than `failRoom` for it
    float    failRoom = 1.4f;
    uint32_t failFlag = kRoomLists;
    int      renew = 0, search = 0; // 0: as the .tpr says
    int      plans = 0, noPlansFrom = 0, noPlansTo = 0; // so many so far; the first and last one that finds no room
};
inline Tests& tests()
{
    static Tests t;
    return t;
}
inline void countPlan()
{
    Tests& t = tests();
    if (++t.plans >= t.noPlansFrom && t.plans <= t.noPlansTo) throw NoRoom("a test: no plan number " + std::to_string(t.plans));
}

inline void fail(cudaStream_t q, const State& st, const Step& k, const Room& room)
{
    const Tests& t   = tests();
    const float  has = t.failFlag == kRoomCharges ? room.charges : t.failFlag == kRoomBox ? room.box : room.lists;
    if (t.failAt >= 0 && has < t.failRoom) failKernel<><<<1, 1, 0, q>>>(st, k.offset, t.failAt, t.failFlag);
    if (t.faults.first >= 0) faultKernel<><<<1, 32, 0, q>>>(st, k.offset, t.faults);
}

class Pairs
{
public:
    Pairs(const System& s, const PairPlan& plan) : plan_(plan)
    {
        const ChargePlan&   charges = plan.charges;
        std::vector<float2> table(s.lj.table.size());
        for (std::size_t k = 0; k < table.size(); ++k) table[k] = make_float2(s.lj.table[k][0], s.lj.table[k][1]);
        int turn = 7919; // has no common factor with the number of beads
        while (std::gcd(turn, s.size()) != 1) ++turn;
        d_ = PairData{ m_.put(table), m_.put(s.charge), m_.put(s.exclStart), m_.put(s.exclBead), s.lj.nTypes, turn, s.lj.form, charges.form, double(s.lj.rc) * double(s.lj.rc), double(s.lj.rSwitch),
                       double(s.lj.shift6), double(s.lj.shift12), double(s.lj.switch6[0]), double(s.lj.switch6[1]), double(s.lj.switch12[0]), double(s.lj.switch12[1]), charges.rc * charges.rc, s.el.epsfac,
                       s.el.kRf, s.el.cRf, charges.beta, s.el.shift };
        if (charges.form == Coulomb::None) d_.rcQ2 = 0.0;
        demand(charges.form != Coulomb::Ewald || charges.rc == s.el.rc, "stand-in", "the plain pairs know the Ewald shift of the run input only");
    }
    void order(cudaStream_t q, const uint4* pInput, const State& st) { orderKernel<><<<(st.n + 255) / 256, 256, 0, q>>>(pInput, st, d_.turn); }
    void rows(cudaStream_t, const State&, const Step&) {}
    void forces(cudaStream_t q, const State& st, const Step& k)
    {
        if (k.energies) pairKernel<true><<<(st.n + 63) / 64, 64, 0, q>>>(st, d_, k.couple.pressure);
        else pairKernel<false><<<(st.n + 63) / 64, 64, 0, q>>>(st, d_, k.couple.pressure);
        fail(q, st, k, plan_.room);
    }
    std::size_t        bytes() const { return m_.bytes; }
    std::string        path() const { return "pairs=plain"; }
    std::vector<Limit> limits() const { return {}; }

private:
    PairPlan plan_;
    Memory   m_;
    PairData d_{};
};

// --------------------------------------------------------------------------------------------------------------- update
template<int = 0>
__global__ void updateKernel(const State st, const Step k, const double dt, const float* __restrict__ lambda, const float* __restrict__ friction)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= st.n) return;
    float4         x = st.x[i], v = st.v[i];
    const float4   f = st.f[i];
    const uint32_t w = st.p[i].w;
    const int      g = bead::tcGroup(w), com = bead::comGroup(w);
    const double   old[3] = { double(v.x), double(v.y), double(v.z) }, push[3] = { double(f.x), double(f.y), double(f.z) };
    double         now[3];
    for (int d = 0; d < 3; ++d)
    {
        const bool frozen = w & (bead::kFrozenX << d);
        now[d] = frozen ? 0.0 : (k.scaleV ? double(lambda[g]) : 1.0) * old[d] - (k.friction ? double(friction[d]) : 0.0) * old[d] + dt * push[d] * double(v.w);
    }
    v = make_float4(float(now[0]), float(now[1]), float(now[2]), v.w);
    x = make_float4(float(double(x.x) + dt * double(v.x)), float(double(x.y) + dt * double(v.y)), float(double(x.z) + dt * double(v.z)), x.w);
    st.x[i] = x, st.v[i] = v;
    const uint4 p = st.tilted ? pack<true>(x, makePacker(st.box, st.tilt)) : pack<false>(x, makePacker(st.box, st.tilt));
    st.p[i] = p;
    placeCharge(st, uint32_t(i), p);
    if (!(fabsf(x.x) < 1.0e6f && fabsf(x.y) < 1.0e6f && fabsf(x.z) < 1.0e6f)) atomicOr(&st.acc->flags, uint32_t(kNonFinite));
    const double m = 1.0 / double(v.w), u[3] = { double(v.x), double(v.y), double(v.z) };
    if (k.couple.kinetic)
    {
        const double e[6] = { u[0] * u[0], u[1] * u[1], u[2] * u[2], u[0] * u[1], u[0] * u[2], u[1] * u[2] };
        for (int c = 0; c < 6; ++c) addExactly(&st.acc->sums.kinetic[g][c], 0.5 * m * e[c]);
    }
    if (k.couple.stopCom && com < kMaxComGroups)
    {
        for (int d = 0; d < 3; ++d) addExactly(&st.acc->sums.com[com][d], m * u[d]);
        addExactly(&st.acc->sums.com[com][3], m);
    }
}
class Update
{
public:
    Update(const System& s, const Card&) : dt_(s.periods.dt) { demand(s.of(Kind::Constraint).empty(), "stand-in", "the plain update knows no constraints"); }
    static constexpr bool kPlacesCharges = true; // calls placeCharge() with every new position: State::pointOfCharge
    void               remap(cudaStream_t, const State&) {}
    void               step(cudaStream_t q, const State& st, const Step& k, const float* lambda, const float* friction) { updateKernel<><<<(st.n + 255) / 256, 256, 0, q>>>(st, k, dt_, lambda, friction); }
    bool               hasNonlinearSites() const { return false; }
    void               sites(cudaStream_t, const State&, const Step&) {}
    std::size_t        bytes() const { return 0; }
    std::string        path() const { return "update=plain"; }
    std::vector<Limit> limits() const { return {}; }

private:
    double dt_;
};

// ------------------------------------------------------------------------------------------------- parts without a stand-in
class Mesh
{
public:
    Mesh(const System&, const ChargePlan&, const Card&, const Room&) { throw Refusal("stand-in", "there is no plain mesh"); }
    void               remap(cudaStream_t, const State&) {}
    void               forces(cudaStream_t, const State&, const Step&) {}
    std::size_t        bytes() const { return 0; }
    std::string        path() const { return "mesh=none"; }
    std::vector<Limit> limits() const { return {}; }
};
class Terms
{
public:
    Terms(const System&, const Card&) { throw Refusal("stand-in", "there are no plain bonded terms"); }
    void               remap(cudaStream_t, const State&) {}
    void               forces(cudaStream_t, const State&, const Step&) {}
    void               pull(cudaStream_t, const State&, const Step&) {}
    void               spread(cudaStream_t, const State&, const Step&) {}
    const double*      pullRows() const { return nullptr; }
    int                pullValues() const { return 0; }
    void               startPull(int64_t, const std::vector<std::array<double, 3>>&) {}
    std::vector<std::array<double, 3>> pullCentres(int64_t) const { return {}; }
    std::size_t        bytes() const { return 0; }
    std::string        path() const { return "terms=none"; }
    std::vector<Limit> limits() const { return {}; }
};

struct Parts
{
    using PairPlan = plain::PairPlan;
    using Pairs    = plain::Pairs;
    using Mesh     = plain::Mesh;
    using Terms    = plain::Terms;
    using Update   = plain::Update;

    static void sortTypes(System&) {}
    static void tailCorrection(System&) { throw Refusal("stand-in", "there is no plain tail correction"); }
    static void markBeads(System&) {}
    static std::shared_ptr<const PullSetup> pull(const raw::Input&, const System&) { throw Refusal("stand-in", "there is no plain pulling"); }
    static int                   partners(const System&, const Frame&, double, bool) { return 0; }
    static std::array<double, 2> radii(const PairPlan&) { return {}; }
    static std::vector<Limit>    asks(const System&, const Frame&, const PairPlan&, bool) { return {}; }
    static ChargePlan planCharges(const System& s, const Frame&, const Card&, double = 0.0)
    {
        ChargePlan p;
        p.form = s.el.form, p.rc = s.el.rc, p.beta = s.el.beta;
        return p;
    }
    static double growthOf(const ChargePlan&) { return 1.05; }
    static bool   chargesReach(const ChargePlan&, const Box&) { return true; }
    static bool   chargesHold(const System& s, const Frame& f, const ChargePlan& p, const Card& card) { return planCharges(s, f, card) == p; }
    static PairPlan planPairs(const System& s, const Frame& f, const ChargePlan& charges, const Card&, const Room& room)
    {
        const std::array<double, 3> h = f.box.heights();
        const double                r = std::max(double(s.lj.rc), charges.form == Coulomb::None ? 0.0 : charges.rc);
        if (!(std::min({ h[0], h[1], h[2] }) > 2.0 * r)) throw NoRoom("the box is narrower than twice the cutoff"); // as the real planner says it
        countPlan();
        const Tests& t = tests();
        PairPlan     p;
        p.search = t.search ? t.search : std::min(s.periods.search, Schedule::kLongest);
        p.renew  = t.renew ? t.renew : p.search;
        p.room    = room;
        p.charges = charges;
        return p;
    }
};

} // namespace plain
} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_PLAIN_CUH
