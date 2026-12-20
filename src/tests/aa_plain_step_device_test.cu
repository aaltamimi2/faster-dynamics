// VERA (0.3) M3 device check, VM only (never run locally): AaMdIntegrator::enqueueStepAuto (enqueueStepPlain where
// plainStepOk) against enqueueStep on every step. Three integrators step in lockstep from one start state with the
// same forces each step: A always full, B auto, C naive (plain whenever flags[rel] is all zero: the guard without
// the rel-1 and device-TC terms). Schedule: V-rescale nsttcouple 10, C-rescale nstpcouple 10, nstcalcenergy =
// nstcomm = nstenergy 100, initStep 1000, 400 steps; 343 TIP3P waters + a 6-atom solute with 4 X-H constraints.
// After every step B must equal A bitwise in x, v, fNb, fPme, CouplingState, box and accumulators; at the end in
// every energy record. C must differ from A somewhere (the test sees what the rel-1 terms protect).
// M5 Pillar 1 (VERA 0910 / NOVA 0911): B runs the default plain path (plainBlock 64, serial); ten more runs step in
// the same lockstep with every enqueueStepPlain option (plainBlock 0 = the M3/M4 path, 32 / 64 / 128; the solute
// kernel concurrent on an aux stream; zeroWaterNb false; plain steps captured into CUDA graphs) and must equal A
// bitwise the same way, except that with zeroWaterNb false the water fNb rows keep the forces the step was given
// (checked, and required to differ from A's zeroed rows somewhere). enqueueStepPlain's refusals are checked too.
// One JSON line; exit 0 iff it passes.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../aa_md_gpu.hpp"

using namespace gmx5x::aa;

#define CK(call)                                                                               \
    do                                                                                         \
    {                                                                                          \
        const cudaError_t e_ = (call);                                                         \
        if (e_ != cudaSuccess)                                                                 \
        {                                                                                      \
            std::printf("{\"error\": \"%s at line %d\"}\n", cudaGetErrorString(e_), __LINE__); \
            std::exit(3);                                                                      \
        }                                                                                      \
    } while (0)

namespace
{
struct Con
{
    int   i, j;
    float r0;
};

constexpr int    c_side = 7, c_nw = c_side * c_side * c_side, c_ns = 6;
constexpr double c_dOH = 0.09572, c_dHH = 0.15139, c_mO = 16.0, c_mH = 1.008;

struct Start
{
    std::vector<float4> x[3], v[3];  // waters O, H1, H2
    std::vector<float4> sx, sv;      // solute
    std::vector<Con>    cons;
    std::vector<float>  smass;
    float               L = 0;
};

float4 f4(double x, double y, double z, float w = 0.0F)
{
    return make_float4(float(x), float(y), float(z), w);
}

Start makeStart(uint64_t seed)
{
    std::mt19937_64                        rng(seed);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::normal_distribution<double>       nd(0.0, 1.0);
    Start                                  s;
    const double                           a = 0.3107;
    s.L                                    = float(c_side * a);
    const double th                        = 2.0 * std::asin(c_dHH / (2.0 * c_dOH));
    for (int k = 0; k < 3; ++k)
    {
        s.x[k].resize(c_nw);
        s.v[k].resize(c_nw);
    }
    for (int w = 0; w < c_nw; ++w)
    {
        const int ix = w % c_side, iy = (w / c_side) % c_side, iz = w / (c_side * c_side);
        double    q[4] = { nd(rng), nd(rng), nd(rng), nd(rng) };
        const double qn = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        for (double& c : q)
        {
            c /= qn;
        }
        const double R[3][3] = { { 1 - 2 * (q[2] * q[2] + q[3] * q[3]), 2 * (q[1] * q[2] - q[0] * q[3]), 2 * (q[1] * q[3] + q[0] * q[2]) },
                                 { 2 * (q[1] * q[2] + q[0] * q[3]), 1 - 2 * (q[1] * q[1] + q[3] * q[3]), 2 * (q[2] * q[3] - q[0] * q[1]) },
                                 { 2 * (q[1] * q[3] - q[0] * q[2]), 2 * (q[2] * q[3] + q[0] * q[1]), 1 - 2 * (q[1] * q[1] + q[2] * q[2]) } };
        const double o[3]    = { (ix + 0.5) * a, (iy + 0.5) * a, (iz + 0.5) * a };
        const double m1[3]   = { c_dOH, 0, 0 }, m2[3] = { c_dOH * std::cos(th), c_dOH * std::sin(th), 0 };
        double       h1[3], h2[3];
        for (int r = 0; r < 3; ++r)
        {
            h1[r] = o[r] + R[r][0] * m1[0] + R[r][1] * m1[1] + R[r][2] * m1[2];
            h2[r] = o[r] + R[r][0] * m2[0] + R[r][1] * m2[1] + R[r][2] * m2[2];
        }
        s.x[0][size_t(w)] = f4(o[0], o[1], o[2]);
        s.x[1][size_t(w)] = f4(h1[0], h1[1], h1[2]);
        s.x[2][size_t(w)] = f4(h2[0], h2[1], h2[2]);
        for (int k = 0; k < 3; ++k)
        {
            s.v[k][size_t(w)] = f4(0.3 * u(rng), 0.3 * u(rng), 0.3 * u(rng));
        }
    }
    // C(0) H(1) H(2) H(3) O(4) H(5): 4 X-H constraints at the built lengths
    const double c[3] = { 0.5 * s.L + 0.05, 0.5 * s.L + 0.05, 0.5 * s.L + 0.05 };
    const double dirs[3][3] = { { -0.3333, 0.9428, 0.0 }, { -0.3333, -0.4714, 0.8165 }, { -0.3333, -0.4714, -0.8165 } };
    const double mC = 12.011, mOs = 15.999;
    s.sx.push_back(f4(c[0], c[1], c[2]));
    for (const auto& d : dirs)
    {
        const double n = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        s.sx.push_back(f4(c[0] + 0.109 * d[0] / n, c[1] + 0.109 * d[1] / n, c[2] + 0.109 * d[2] / n));
    }
    const double o[3] = { c[0] + 0.143, c[1], c[2] };
    s.sx.push_back(f4(o[0], o[1], o[2]));
    s.sx.push_back(f4(o[0] + 0.0945 * 0.3333, o[1] + 0.0945 * 0.9428, o[2]));
    s.smass = { float(mC), float(c_mH), float(c_mH), float(c_mH), float(mOs), float(c_mH) };
    const int pairs[4][2] = { { 0, 1 }, { 0, 2 }, { 0, 3 }, { 4, 5 } };
    for (const auto& pr : pairs)
    {
        const float4 xa = s.sx[size_t(pr[0])], xb = s.sx[size_t(pr[1])];
        const double dx = double(xa.x) - xb.x, dy = double(xa.y) - xb.y, dz = double(xa.z) - xb.z;
        s.cons.push_back({ pr[0], pr[1], float(std::sqrt(dx * dx + dy * dy + dz * dz)) });
    }
    for (int k = 0; k < c_ns; ++k)
    {
        s.sv.push_back(f4(0.3 * u(rng), 0.3 * u(rng), 0.3 * u(rng), float(1.0 / double(s.smass[size_t(k)]))));
    }
    return s;
}

template<typename T>
T* dup(const std::vector<T>& h)
{
    T* d = nullptr;
    CK(cudaMalloc(&d, h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template<typename T>
std::vector<T> down(const T* d, size_t n)
{
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

struct Run
{
    AaWaterArrays   W{};
    AaSoluteArrays  S{};
    AaBoxState*     box = nullptr;
    AaAccumulators* acc = nullptr;
    AaMdIntegrator  integ;

    void init(const Start& s, const AaMdConfig& cfg, cudaStream_t st)
    {
        const std::vector<float4> zw(c_nw, make_float4(0, 0, 0, 0)), zs(c_ns, make_float4(0, 0, 0, 0));
        W.nWaters = c_nw;
        W.wO = dup(s.x[0]), W.wH1 = dup(s.x[1]), W.wH2 = dup(s.x[2]);
        W.vO = dup(s.v[0]), W.vH1 = dup(s.v[1]), W.vH2 = dup(s.v[2]);
        W.fNbO = dup(zw), W.fNbH1 = dup(zw), W.fNbH2 = dup(zw), W.fPmeO = dup(zw), W.fPmeH1 = dup(zw), W.fPmeH2 = dup(zw);
        std::vector<int> idx(c_nw);
        for (int w = 0; w < c_nw; ++w)
        {
            idx[size_t(w)] = w;
        }
        W.origIdx = dup(idx);
        S.nSolute = c_ns;
        S.xq = dup(s.sx), S.vm = dup(s.sv), S.fNb = dup(zs), S.fPme = dup(zs);
        box = dup(std::vector<AaBoxState>{ makeAaBoxState(s.L, s.L, s.L) });
        AaAccumulators a0;
        std::memset(&a0, 0, sizeof(a0));
        acc = dup(std::vector<AaAccumulators>{ a0 });
        AaPhysicsParams ph;
        std::memset(&ph, 0, sizeof(ph));
        ph.dt = float(cfg.dt), ph.mO = float(c_mO), ph.mH = float(c_mH), ph.dOH = float(c_dOH), ph.dHH = float(c_dHH);
        const double b[3] = { s.L, s.L, s.L };
        integ.init(cfg, ph, W, S, b, 64, st);
        integ.initSolute(s.cons, s.smass, 4, 1, 30.0F, st);
        integ.initialKinetic(st);
    }

    void forces(const std::vector<float4> (&fw)[6], const std::vector<float4>& fs, cudaStream_t st) const
    {
        float4* dst[6] = { W.fNbO, W.fNbH1, W.fNbH2, W.fPmeO, W.fPmeH1, W.fPmeH2 };
        for (int k = 0; k < 6; ++k)
        {
            CK(cudaMemcpyAsync(dst[k], fw[k].data(), fw[k].size() * sizeof(float4), cudaMemcpyHostToDevice, st));
        }
        CK(cudaMemcpyAsync(S.fNb, fs.data(), fs.size() * sizeof(float4), cudaMemcpyHostToDevice, st));
    }

    // every device byte a step may touch, in one buffer
    std::vector<unsigned char> snapshot() const
    {
        std::vector<unsigned char> out;
        auto add = [&out](const void* p, size_t n) {
            const auto* c = static_cast<const unsigned char*>(p);
            out.insert(out.end(), c, c + n);
        };
        const float4* wa[12] = { W.wO, W.wH1, W.wH2, W.vO, W.vH1, W.vH2, W.fNbO, W.fNbH1, W.fNbH2, W.fPmeO, W.fPmeH1, W.fPmeH2 };
        for (const float4* p : wa)
        {
            const auto h = down(p, c_nw);
            add(h.data(), h.size() * sizeof(float4));
        }
        const float4* sa[4] = { S.xq, S.vm, S.fNb, S.fPme };
        for (const float4* p : sa)
        {
            const auto h = down(p, c_ns);
            add(h.data(), h.size() * sizeof(float4));
        }
        const auto cs = down(integ.state(), 1);
        add(cs.data(), sizeof(gmx5x::CouplingState));
        const auto bx = down(box, 1);
        add(bx.data(), sizeof(AaBoxState));
        const auto ac = down(acc, 1);
        add(ac.data(), sizeof(AaAccumulators));
        return out;
    }
};

std::string where(size_t byte)
{
    const size_t wb = size_t(c_nw) * sizeof(float4), sb = size_t(c_ns) * sizeof(float4);
    static const char* wn[12] = { "wO", "wH1", "wH2", "vO", "vH1", "vH2", "fNbO", "fNbH1", "fNbH2", "fPmeO", "fPmeH1", "fPmeH2" };
    static const char* sn[4]  = { "sxq", "svm", "sfNb", "sfPme" };
    if (byte < 12 * wb)
    {
        return wn[byte / wb];
    }
    byte -= 12 * wb;
    if (byte < 4 * sb)
    {
        return sn[byte / sb];
    }
    byte -= 4 * sb;
    if (byte < sizeof(gmx5x::CouplingState))
    {
        return "CouplingState+" + std::to_string(byte);
    }
    byte -= sizeof(gmx5x::CouplingState);
    return byte < sizeof(AaBoxState) ? std::string("box") : std::string("accumulators");
}

size_t firstDiff(const std::vector<unsigned char>& a, const std::vector<unsigned char>& b)
{
    for (size_t k = 0; k < a.size() && k < b.size(); ++k)
    {
        if (a[k] != b[k])
        {
            return k;
        }
    }
    return a.size() == b.size() ? size_t(-1) : std::min(a.size(), b.size());
}
} // namespace

struct Variant
{
    const char* name;
    int         block;   // enqueueStepPlain plainBlock
    bool        zeroNb;  // zeroWaterNb
    bool        conc;    // the solute plain kernel on the aux stream
    bool        graph;   // each plain step captured into a CUDA graph and launched
};

int main()
{
    AaMdConfig cfg;
    cfg.dt                          = 0.002;
    cfg.initStep                    = 1000;
    cfg.nsteps                      = 400;
    cfg.sched.nstlist               = 25;
    cfg.sched.nstlistPrune          = 5;
    cfg.sched.nsttcouple            = 10;
    cfg.sched.nstpcouple            = 10;
    cfg.sched.nstcomm               = 100;
    cfg.sched.nstcalcenergy         = 100;
    cfg.sched.nstenergy             = 100;
    cfg.sched.nstlog                = 1000;
    cfg.sched.nstxoutCompressed     = 1000;
    cfg.vrescale                    = true;
    cfg.refT                        = 300.0;
    cfg.tauT                        = 0.1;
    cfg.nrdf                        = 6.0 * c_nw + 14.0 - 3.0;
    cfg.ldSeed                      = 20261220;
    cfg.crescale                    = true;
    cfg.tauP                        = 5.0;
    cfg.compress                    = 4.5e-5;
    cfg.refP                        = 1.0;
    const Start  s0                 = makeStart(7);
    cudaStream_t st, stAux;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&stAux, cudaStreamNonBlocking));
    cudaEvent_t evFork, evJoin;
    CK(cudaEventCreateWithFlags(&evFork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&evJoin, cudaEventDisableTiming));
    const std::vector<Variant> vs = { { "legacy0", 0, true, false, false },  { "b32", 32, true, false, false },
                                      { "b128", 128, true, false, false },   { "b32c", 32, true, true, false },
                                      { "b64c", 64, true, true, false },     { "b128c", 128, true, true, false },
                                      { "b64z", 64, false, false, false },   { "b64zc", 64, false, true, false },
                                      { "b64cg", 64, true, true, true },     { "b64zcg", 64, false, true, true } };
    Run A, B, C;
    A.init(s0, cfg, st);
    B.init(s0, cfg, st);
    C.init(s0, cfg, st);
    std::vector<std::unique_ptr<Run>> R;
    for (size_t i = 0; i < vs.size(); ++i)
    {
        R.push_back(std::make_unique<Run>());
        R.back()->init(s0, cfg, st);
    }
    std::vector<long long>   vMis(vs.size(), -1);
    std::vector<std::string> vWhat(vs.size());
    std::vector<int>         vKeptNb(vs.size(), 0);
    CK(cudaStreamSynchronize(st));
    const auto&                       fl = A.integ.flags();
    std::mt19937_64                   rng(11);
    std::uniform_real_distribution<float> uf(-60.0F, 60.0F);
    int                               plain = 0, naivePlain = 0, negDiff = 0;
    long long                         mismatchStep = -1;
    std::string                       mismatchWhat;
    bool                              b0 = false;
    {
        const auto a0 = A.snapshot(), bb = B.snapshot();
        b0            = firstDiff(a0, bb) == size_t(-1);
    }
    for (int64_t rel = 0; rel <= cfg.nsteps; ++rel)
    {
        std::vector<float4> fw[6];
        for (auto& f : fw)
        {
            f.resize(c_nw);
            for (auto& x : f)
            {
                x = make_float4(uf(rng), uf(rng), uf(rng), 0.0F);
            }
        }
        std::vector<float4> fs(c_ns);
        for (auto& x : fs)
        {
            x = make_float4(uf(rng), uf(rng), uf(rng), 0.0F);
        }
        const AaStepFlags& f = fl[size_t(rel)];
        std::vector<Run*> all = { &A, &B, &C };
        for (auto& r : R)
        {
            all.push_back(r.get());
        }
        for (Run* r : all)
        {
            r->forces(fw, fs, st);
            if (f.calcVir)  // the CLI zeroes the energy/virial accumulators before calcEV steps
            {
                CK(cudaMemsetAsync(r->acc, 0, offsetof(AaAccumulators, overflowFlags), st));
            }
        }
        A.integ.enqueueStep(st, A.box, A.acc);
        B.integ.enqueueStepAuto(st, B.box, B.acc, rel);
        const bool naive = rel > 0 && !(f.doTC || f.needKE || f.stopCM || f.calcVir || f.doEne || f.doPC);
        if (naive)
        {
            C.integ.enqueueStepPlain(st, C.box, C.acc);
        }
        else
        {
            C.integ.enqueueStep(st, C.box, C.acc);
        }
        for (size_t i = 0; i < vs.size(); ++i)
        {
            const Variant& v   = vs[i];
            Run&           r   = *R[i];
            cudaStream_t   aux = v.conc ? stAux : nullptr;
            if (!r.integ.plainStepOk(rel))
            {
                r.integ.enqueueStep(st, r.box, r.acc);
            }
            else if (!v.graph)
            {
                r.integ.enqueueStepAuto(st, r.box, r.acc, rel, v.zeroNb, v.block, aux, evFork, evJoin);
            }
            else
            {
                cudaGraph_t     g  = nullptr;
                cudaGraphExec_t ge = nullptr;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                r.integ.enqueueStepPlain(st, r.box, r.acc, v.zeroNb, v.block, aux, evFork, evJoin);
                CK(cudaStreamEndCapture(st, &g));
#if CUDART_VERSION >= 12000
                CK(cudaGraphInstantiate(&ge, g, 0));
#else
                CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
#endif
                CK(cudaGraphLaunch(ge, st));
                CK(cudaStreamSynchronize(st));
                CK(cudaGraphExecDestroy(ge));
                CK(cudaGraphDestroy(g));
            }
        }
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(st));
        plain += B.integ.plainStepOk(rel) ? 1 : 0;
        naivePlain += naive ? 1 : 0;
        const auto sa = A.snapshot(), sb = B.snapshot(), sc = C.snapshot();
        const size_t d = firstDiff(sa, sb);
        if (d != size_t(-1) && mismatchStep < 0)
        {
            mismatchStep = cfg.initStep + rel;
            mismatchWhat = where(d);
        }
        negDiff += firstDiff(sa, sc) != size_t(-1) ? 1 : 0;
        const size_t wb = size_t(c_nw) * sizeof(float4);
        for (size_t i = 0; i < vs.size(); ++i)
        {
            const auto sv     = R[i]->snapshot();
            auto       expect = sa;
            if (!vs[i].zeroNb && R[i]->integ.plainStepOk(rel))  // the water fNb rows keep this step's forces
            {
                for (int k = 0; k < 3; ++k)
                {
                    std::memcpy(expect.data() + (6 + k) * wb, fw[k].data(), wb);
                }
                vKeptNb[i] += std::memcmp(sv.data() + 6 * wb, sa.data() + 6 * wb, 3 * wb) != 0 ? 1 : 0;
            }
            const size_t dv = firstDiff(expect, sv);
            if (dv != size_t(-1) && vMis[i] < 0)
            {
                vMis[i]  = cfg.initStep + rel;
                vWhat[i] = where(dv);
            }
        }
    }
    const auto ra = A.integ.drainEnergy(st), rb = B.integ.drainEnergy(st);
    bool       recEq = ra.size() == rb.size() && !ra.empty();
    for (size_t k = 0; recEq && k < ra.size(); ++k)
    {
        recEq = std::memcmp(&ra[k], &rb[k], sizeof(AaEnergyRecord)) == 0;
    }
    std::vector<int> vRecEq(vs.size(), 0);
    bool             vOk = true;
    for (size_t i = 0; i < vs.size(); ++i)
    {
        const auto rv = R[i]->integ.drainEnergy(st);
        bool       eq = rv.size() == ra.size() && !rv.empty();
        for (size_t k = 0; eq && k < rv.size(); ++k)
        {
            eq = std::memcmp(&ra[k], &rv[k], sizeof(AaEnergyRecord)) == 0;
        }
        vRecEq[i] = eq ? 1 : 0;
        vOk       = vOk && eq && vMis[i] < 0 && (vs[i].zeroNb || vKeptNb[i] > 0);
    }
    // enqueueStepPlain refuses bad options before it launches anything (on a run that is not compared afterwards)
    int refusals = 0;
    {
        Run X;
        X.init(s0, cfg, st);
        CK(cudaStreamSynchronize(st));
        const auto x0 = X.snapshot();
        auto refused = [&](auto&& call) {
            try
            {
                call();
            }
            catch (const std::runtime_error&)
            {
                return 1;
            }
            return 0;
        };
        refusals += refused([&] { X.integ.enqueueStepPlain(st, X.box, X.acc, true, 48); });
        refusals += refused([&] { X.integ.enqueueStepPlain(st, X.box, X.acc, false, 0); });
        refusals += refused([&] { X.integ.enqueueStepPlain(st, X.box, X.acc, true, 0, stAux, evFork, evJoin); });
        refusals += refused([&] { X.integ.enqueueStepPlain(st, X.box, X.acc, true, 64, stAux, nullptr, evJoin); });
        refusals += refused([&] { X.integ.enqueueStepPlain(st, X.box, X.acc, true, 64, stAux, evFork, nullptr); });
        CK(cudaStreamSynchronize(st));
        refusals += firstDiff(x0, X.snapshot()) == size_t(-1) ? 1 : 0;  // nothing was launched
    }
    const bool refusalsOk = refusals == 6;
    bool finite = true;
    for (const float4& x : down(A.W.wO, c_nw))
    {
        finite = finite && std::isfinite(x.x) && std::isfinite(x.y) && std::isfinite(x.z);
    }
    bool refuses65 = false;
    try
    {
        (void)B.integ.plainMask(0, 65);
    }
    catch (const std::runtime_error&)
    {
        refuses65 = true;
    }
    uint64_t maskOr = 0;
    for (int64_t base = 0; base <= cfg.nsteps; base += 25)
    {
        const int len = int(std::min<int64_t>(25, cfg.nsteps + 1 - base));
        const uint64_t m = B.integ.plainMask(base, len);
        for (int k = 0; k < len; ++k)
        {
            maskOr |= (((m >> k) & 1U) != (B.integ.plainStepOk(base + k) ? 1U : 0U)) ? 1U : 0U;
        }
    }
    const bool pass = b0 && mismatchStep < 0 && recEq && finite && refuses65 && maskOr == 0 && plain >= 100
                      && negDiff > 0 && naivePlain > plain && vOk && refusalsOk;
    std::string vj = "[";
    for (size_t i = 0; i < vs.size(); ++i)
    {
        vj += std::string(i ? ", " : "") + "{\"name\": \"" + vs[i].name + "\", \"block\": " + std::to_string(vs[i].block)
              + ", \"zero_water_nb\": " + (vs[i].zeroNb ? "true" : "false") + ", \"concurrent\": "
              + (vs[i].conc ? "true" : "false") + ", \"graph\": " + (vs[i].graph ? "true" : "false")
              + ", \"first_mismatch_step\": " + std::to_string(vMis[i]) + ", \"first_mismatch\": \"" + vWhat[i]
              + "\", \"records_equal\": " + (vRecEq[i] ? "true" : "false") + ", \"kept_nb_steps\": "
              + std::to_string(vKeptNb[i]) + "}";
    }
    vj += "]";
    std::printf("{\"waters\": %d, \"solute\": %d, \"steps\": %lld, \"plain_steps\": %d, \"naive_plain_steps\": %d, "
                "\"first_mismatch_step\": %lld, \"first_mismatch\": \"%s\", \"records\": %zu, \"records_equal\": %s, "
                "\"neg_control_differing_steps\": %d, \"mask_ok\": %s, \"refuses_len_65\": %s, \"finite\": %s, "
                "\"start_equal\": %s, \"m5_variants\": %s, \"refusals_ok\": %s, \"pass\": %s}\n",
                c_nw, c_ns, (long long)(cfg.nsteps + 1), plain, naivePlain, mismatchStep, mismatchWhat.c_str(),
                ra.size(), recEq ? "true" : "false", negDiff, maskOr == 0 ? "true" : "false",
                refuses65 ? "true" : "false", finite ? "true" : "false", b0 ? "true" : "false", vj.c_str(),
                refusalsOk ? "true" : "false", pass ? "true" : "false");
    return pass ? 0 : 1;
}
