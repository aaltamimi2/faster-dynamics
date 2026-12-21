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
// M5-1b fix (m5p: start_equal false and rel-0 mismatches on all 11 paths, legacy0 included, before any plain step):
// the update's KE / COM / virial reductions add c_block-128 block partials with FP64 atomicAdd (3+ partials here),
// so two runs of the same general step need not agree in the last bits; and the legacy pageable cudaMemcpy uploads
// could race the non-blocking stream. Now one device sync follows the uploads (before initialKinetic), and before
// every step B, C and each variant get a device copy of A's whole pre-step state (the snapshot set). After the step
// the snapshot must equal A's bitwise on every plain step (no path reduces anything there: Pillar 1's claim). On the
// other steps (the same general kernels in both) every byte must be equal except the FP64 accumulator fields
// (CouplingState doubles, AaAccumulators energies and virials: within 1e-9 of 1 + the field's largest magnitude)
// and the float coupling outputs lambda, mu, invMu and vcm (within 2 ulp); energy records likewise (step and ints
// bitwise). The start check is the same typed comparison of the independently initialised runs; the JSON names the
// first raw start mismatch and the largest relative deviation per field, so a large one (an upload race) stands
// apart from last-bit summation-order noise. C counts only the steps it runs plain where B may not.
// One JSON line; exit 0 iff it passes.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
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
        CK(cudaDeviceSynchronize());  // the legacy pageable uploads above land before st's kernels read them
        integ.init(cfg, ph, W, S, b, 64, st);
        integ.initSolute(s.cons, s.smass, 4, 1, 30.0F, st);
        integ.initialKinetic(st);
    }

    // B, C and the variants start every step from A's pre-step state: every device byte snapshot() covers
    void cloneFrom(const Run& a, cudaStream_t st)
    {
        const float4* src[12] = { a.W.wO,   a.W.wH1,   a.W.wH2,   a.W.vO,    a.W.vH1,    a.W.vH2,
                                  a.W.fNbO, a.W.fNbH1, a.W.fNbH2, a.W.fPmeO, a.W.fPmeH1, a.W.fPmeH2 };
        float4* dst[12] = { W.wO, W.wH1, W.wH2, W.vO, W.vH1, W.vH2, W.fNbO, W.fNbH1, W.fNbH2, W.fPmeO, W.fPmeH1, W.fPmeH2 };
        for (int k = 0; k < 12; ++k)
        {
            CK(cudaMemcpyAsync(dst[k], src[k], size_t(c_nw) * sizeof(float4), cudaMemcpyDeviceToDevice, st));
        }
        const float4* ssrc[4] = { a.S.xq, a.S.vm, a.S.fNb, a.S.fPme };
        float4*       sdst[4] = { S.xq, S.vm, S.fNb, S.fPme };
        for (int k = 0; k < 4; ++k)
        {
            CK(cudaMemcpyAsync(sdst[k], ssrc[k], size_t(c_ns) * sizeof(float4), cudaMemcpyDeviceToDevice, st));
        }
        CK(cudaMemcpyAsync(integ.state(), a.integ.state(), sizeof(gmx5x::CouplingState), cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(box, a.box, sizeof(AaBoxState), cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(acc, a.acc, sizeof(AaAccumulators), cudaMemcpyDeviceToDevice, st));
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

// Typed comparison for the steps every path runs with the general kernels, for the start and for the records:
// bytes outside the regions bitwise; a double region within c_relTol * (1 + its largest |value| in either run),
// which is >= 1e3 x the summation-order noise of a few FP64 partials and <= 1e-6 x a lost or doubled partial;
// a float region within c_ulpTol ulp.
struct TolRegion
{
    const char* name;
    size_t      off;      // byte offset in the compared buffer
    size_t      count;    // elements
    bool        isFloat;  // float (ulp limit) instead of double (relative limit)
};

constexpr double  c_relTol = 1e-9;
constexpr int64_t c_ulpTol = 2;

struct TypedCmp
{
    bool        ok       = true;
    size_t      firstBad = size_t(-1);  // lowest violating byte
    std::string what;                   // the region element, when the lowest violation is a typed one
    double      maxRel   = 0.0;
    int64_t     maxUlp   = 0;
};

const std::vector<TolRegion>& snapshotTolRegions()
{
    static const std::vector<TolRegion> r = [] {
        using CS         = gmx5x::CouplingState;
        const size_t cs0 = 12 * size_t(c_nw) * sizeof(float4) + 4 * size_t(c_ns) * sizeof(float4);
        const size_t ac0 = cs0 + sizeof(CS) + sizeof(AaBoxState);
        std::vector<TolRegion> v;
#define AA_TOL_CS(f, flt)                                                                                   \
    v.push_back({ "CouplingState." #f, cs0 + offsetof(CS, f), sizeof(CS::f) / ((flt) ? sizeof(float) : sizeof(double)), \
                  (flt) })
        AA_TOL_CS(ekinh, false);
        AA_TOL_CS(ekinhOld, false);
        AA_TOL_CS(ekinf, false);
        AA_TOL_CS(ekinTotal, false);
        AA_TOL_CS(ekinAccum, false);
        AA_TOL_CS(vcmAccum, false);
        AA_TOL_CS(lambda, true);
        AA_TOL_CS(thermIntegral, false);
        AA_TOL_CS(prevThermIntegral, false);
        AA_TOL_CS(box, false);
        AA_TOL_CS(lastBox, false);
        AA_TOL_CS(mu, true);
        AA_TOL_CS(invMu, true);
        AA_TOL_CS(pres, false);
        AA_TOL_CS(scalarPres, false);
        AA_TOL_CS(barosIntegral, false);
        AA_TOL_CS(tempFull, false);
        AA_TOL_CS(ekinFullScalar, false);
        AA_TOL_CS(vcm, true);
        AA_TOL_CS(cDrift, false);
        AA_TOL_CS(cRefP, false);
        AA_TOL_CS(cNoise, false);
        AA_TOL_CS(vFac, false);
        AA_TOL_CS(vC1, false);
        AA_TOL_CS(vC2, false);
#undef AA_TOL_CS
#define AA_TOL_AC(f) v.push_back({ "accumulators." #f, ac0 + offsetof(AaAccumulators, f), sizeof(AaAccumulators::f) / sizeof(double), false })
        AA_TOL_AC(energy);
        AA_TOL_AC(virialForce);
        AA_TOL_AC(virialPme);
        AA_TOL_AC(virialConstraint);
#undef AA_TOL_AC
        return v;
    }();
    return r;
}

const std::vector<TolRegion>& recordTolRegions()
{
    static const std::vector<TolRegion> r = [] {
        std::vector<TolRegion> v;
#define AA_TOL_REC(f) v.push_back({ "record." #f, offsetof(AaEnergyRecord, f), sizeof(AaEnergyRecord::f) / sizeof(double), false })
        AA_TOL_REC(energy);
        AA_TOL_REC(virialForce);
        AA_TOL_REC(virialPme);
        AA_TOL_REC(virialConstraint);
        AA_TOL_REC(ekinh);
        AA_TOL_REC(ekinhOld);
        AA_TOL_REC(thermIntegral);
        AA_TOL_REC(barosIntegral);
        AA_TOL_REC(box);
#undef AA_TOL_REC
        return v;
    }();
    return r;
}

int64_t floatKey(float f)  // monotonic in f; +0 and -0 share a key
{
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return (u & 0x80000000U) ? int64_t(0x80000000U) - int64_t(u & 0x7fffffffU) : int64_t(0x80000000U) + int64_t(u);
}

// by (optional): per region, the largest relative deviation (doubles) or ulp distance (floats, key + " ulp")
TypedCmp typedCompare(const unsigned char* a, const unsigned char* b, size_t n, const std::vector<TolRegion>& regs,
                      std::map<std::string, double>* by)
{
    TypedCmp          out;
    std::vector<char> tol(n, 0);
    for (const TolRegion& r : regs)
    {
        const size_t es = r.isFloat ? sizeof(float) : sizeof(double);
        std::fill(tol.begin() + long(r.off), tol.begin() + long(r.off + r.count * es), char(1));
    }
    for (size_t k = 0; k < n; ++k)
    {
        if (!tol[k] && a[k] != b[k])
        {
            out.ok       = false;
            out.firstBad = k;
            break;
        }
    }
    auto bad = [&out](size_t off, const std::string& what) {
        out.ok = false;
        if (off < out.firstBad)
        {
            out.firstBad = off;
            out.what     = what;
        }
    };
    for (const TolRegion& r : regs)
    {
        if (r.isFloat)
        {
            int64_t worst = 0;
            for (size_t e = 0; e < r.count; ++e)
            {
                float x = 0.0F, y = 0.0F;
                std::memcpy(&x, a + r.off + e * sizeof(float), sizeof(float));
                std::memcpy(&y, b + r.off + e * sizeof(float), sizeof(float));
                int64_t d = 0;
                if (std::isfinite(x) && std::isfinite(y))
                {
                    const int64_t kx = floatKey(x), ky = floatKey(y);
                    d                = kx > ky ? kx - ky : ky - kx;
                }
                else if (std::memcmp(&x, &y, sizeof(float)) != 0)
                {
                    d = std::numeric_limits<int64_t>::max();
                }
                worst = std::max(worst, d);
                if (d > c_ulpTol)
                {
                    bad(r.off + e * sizeof(float), std::string(r.name) + "[" + std::to_string(e) + "]");
                }
            }
            out.maxUlp = std::max(out.maxUlp, worst);
            if (by && worst > 0)
            {
                double& m = (*by)[std::string(r.name) + " ulp"];
                m         = std::max(m, double(worst));
            }
            continue;
        }
        double scale = 1.0;
        for (size_t e = 0; e < r.count; ++e)
        {
            double x = 0.0, y = 0.0;
            std::memcpy(&x, a + r.off + e * sizeof(double), sizeof(double));
            std::memcpy(&y, b + r.off + e * sizeof(double), sizeof(double));
            if (std::isfinite(x) && std::isfinite(y))
            {
                scale = std::max(scale, 1.0 + std::max(std::fabs(x), std::fabs(y)));
            }
        }
        double worst = 0.0;
        for (size_t e = 0; e < r.count; ++e)
        {
            double x = 0.0, y = 0.0;
            std::memcpy(&x, a + r.off + e * sizeof(double), sizeof(double));
            std::memcpy(&y, b + r.off + e * sizeof(double), sizeof(double));
            double rel = 0.0;
            if (std::isfinite(x) && std::isfinite(y))
            {
                rel = std::fabs(x - y) / scale;
            }
            else if (std::memcmp(&x, &y, sizeof(double)) != 0)
            {
                rel = std::numeric_limits<double>::infinity();
            }
            worst = std::max(worst, rel);
            if (!(rel <= c_relTol))
            {
                bad(r.off + e * sizeof(double), std::string(r.name) + "[" + std::to_string(e) + "]");
            }
        }
        out.maxRel = std::max(out.maxRel, worst);
        if (by && worst > 0.0)
        {
            double& m = (*by)[r.name];
            m         = std::max(m, worst);
        }
    }
    return out;
}

TypedCmp typedCompare(const std::vector<unsigned char>& a, const std::vector<unsigned char>& b,
                      std::map<std::string, double>* by)
{
    if (a.size() != b.size())
    {
        TypedCmp out;
        out.ok       = false;
        out.firstBad = std::min(a.size(), b.size());
        return out;
    }
    return typedCompare(a.data(), b.data(), a.size(), snapshotTolRegions(), by);
}

TypedCmp recordsCompare(const std::vector<AaEnergyRecord>& ra, const std::vector<AaEnergyRecord>& rb,
                        std::map<std::string, double>* by)
{
    TypedCmp out;
    if (ra.size() != rb.size() || ra.empty())
    {
        out.ok       = false;
        out.firstBad = 0;
        out.what     = "record count";
        return out;
    }
    for (size_t k = 0; k < ra.size(); ++k)
    {
        const TypedCmp c = typedCompare(reinterpret_cast<const unsigned char*>(&ra[k]),
                                        reinterpret_cast<const unsigned char*>(&rb[k]), sizeof(AaEnergyRecord),
                                        recordTolRegions(), by);
        out.maxRel = std::max(out.maxRel, c.maxRel);
        if (!c.ok && out.ok)
        {
            out.ok       = false;
            out.firstBad = k * sizeof(AaEnergyRecord) + c.firstBad;
            out.what     = "record " + std::to_string(k) + " " + (c.what.empty() ? "byte " + std::to_string(c.firstBad) : c.what);
        }
    }
    return out;
}

std::string jsonMap(const std::map<std::string, double>& m)
{
    std::string s = "{";
    for (const auto& kv : m)
    {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.3g", kv.second);
        s += std::string(s.size() > 1 ? ", " : "") + "\"" + kv.first + "\": " + buf;
    }
    return s + "}";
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
    std::vector<long long>   vMis(vs.size(), -1), vGen(vs.size(), -1);
    std::vector<std::string> vWhat(vs.size()), vGenWhat(vs.size());
    std::vector<int>         vKeptNb(vs.size(), 0);
    CK(cudaDeviceSynchronize());
    const auto&                       fl = A.integ.flags();
    std::mt19937_64                   rng(11);
    std::uniform_real_distribution<float> uf(-60.0F, 60.0F);
    int                               plain = 0, naivePlain = 0, negDiff = 0, negSteps = 0, genCompares = 0, genBitDiff = 0;
    long long                         mismatchStep = -1, genStep = -1;
    std::string                       mismatchWhat, genWhat;
    std::map<std::string, double>     startBy, genBy;
    double                            genMaxRel = 0.0;
    int64_t                           genMaxUlp = 0;
    bool                              b0 = false, startClose = true;
    std::string                       startWhere;
    double                            startMaxRel = 0.0;
    {
        const auto   a0 = A.snapshot(), bb = B.snapshot();
        const size_t d0 = firstDiff(a0, bb);
        b0              = d0 == size_t(-1);
        startWhere      = b0 ? std::string() : where(d0);
        std::vector<const Run*> others = { &B, &C };
        for (auto& r : R)
        {
            others.push_back(r.get());
        }
        for (const Run* r : others)
        {
            const TypedCmp c = typedCompare(a0, r->snapshot(), &startBy);
            startClose       = startClose && c.ok;
            startMaxRel      = std::max(startMaxRel, c.maxRel);
        }
    }
    // overflowFlags out of a snapshot (its AaAccumulators bytes come last): every run's flags after every step, read
    // before the next cloneFrom overwrites them (kFlagNonFinite must stay clear on all of these clean steps)
    auto snapFlags = [](const std::vector<unsigned char>& s) {
        int v = 0;
        std::memcpy(&v, s.data() + (s.size() - sizeof(AaAccumulators)) + offsetof(AaAccumulators, overflowFlags), sizeof v);
        return v;
    };
    int nfLoopOr = 0;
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
            if (r != &A)
            {
                r->cloneFrom(A, st);  // every path starts the step from A's state: reduction order cannot carry over
            }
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
        const bool bPlain = B.integ.plainStepOk(rel);
        plain += bPlain ? 1 : 0;
        naivePlain += naive ? 1 : 0;
        const auto sa = A.snapshot(), sb = B.snapshot(), sc = C.snapshot();
        nfLoopOr |= snapFlags(sa) | snapFlags(sb) | snapFlags(sc);
        // a general step (the same kernels in A and the path): typed; gated through genStep / vGen
        auto general = [&](const std::vector<unsigned char>& sx, long long& firstStep, std::string& firstWhat) {
            ++genCompares;
            genBitDiff += firstDiff(sa, sx) != size_t(-1) ? 1 : 0;
            const TypedCmp c = typedCompare(sa, sx, &genBy);
            genMaxRel        = std::max(genMaxRel, c.maxRel);
            genMaxUlp        = std::max(genMaxUlp, c.maxUlp);
            if (!c.ok && firstStep < 0)
            {
                firstStep = cfg.initStep + rel;
                firstWhat = c.what.empty() ? where(c.firstBad) : c.what;
            }
        };
        if (bPlain)  // Pillar 1's claim: bitwise
        {
            const size_t d = firstDiff(sa, sb);
            if (d != size_t(-1) && mismatchStep < 0)
            {
                mismatchStep = cfg.initStep + rel;
                mismatchWhat = where(d);
            }
        }
        else
        {
            general(sb, genStep, genWhat);
        }
        if (naive && !bPlain)  // C runs plain where the rel-1 / device-TC terms forbid it: it must differ somewhere
        {
            ++negSteps;
            negDiff += firstDiff(sa, sc) != size_t(-1) ? 1 : 0;
        }
        const size_t wb = size_t(c_nw) * sizeof(float4);
        for (size_t i = 0; i < vs.size(); ++i)
        {
            const auto sv = R[i]->snapshot();
            nfLoopOr |= snapFlags(sv);
            if (!R[i]->integ.plainStepOk(rel))
            {
                general(sv, vGen[i], vGenWhat[i]);
                continue;
            }
            auto expect = sa;
            if (!vs[i].zeroNb)  // the water fNb rows keep this step's forces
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
    std::map<std::string, double> recBy;
    const TypedCmp                recB     = recordsCompare(ra, rb, &recBy);
    const bool                    recClose = recB.ok;
    std::vector<int>              vRecEq(vs.size(), 0), vRecClose(vs.size(), 0);
    bool                          vOk = true;
    for (size_t i = 0; i < vs.size(); ++i)
    {
        const auto rv = R[i]->integ.drainEnergy(st);
        bool       eq = rv.size() == ra.size() && !rv.empty();
        for (size_t k = 0; eq && k < rv.size(); ++k)
        {
            eq = std::memcmp(&ra[k], &rv[k], sizeof(AaEnergyRecord)) == 0;
        }
        vRecEq[i]    = eq ? 1 : 0;
        vRecClose[i] = recordsCompare(ra, rv, &recBy).ok ? 1 : 0;
        vOk = vOk && vRecClose[i] && vMis[i] < 0 && vGen[i] < 0 && (vs[i].zeroNb || vKeptNb[i] > 0);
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
    // LYRA 1617 sec 5.6 / NEON 2026-12-20: kFlagNonFinite from the K5 water kernels and the solute update. No run of
    // the loop above may raise it (nfLoopOr: every run after every step). Each case then runs twice from the same
    // fresh start (zero forces, the accumulators zeroed before calcVir steps as above): clean, the flag must stay
    // clear; with a NaN put into one velocity just before the tested step, it must be raised. Cases: water or solute,
    // on the general step at rel 0 or on the first step with plainStepOk (enqueueStepPlain).
    auto flagsOf = [&](const Run& r) {
        AaAccumulators h{};
        CK(cudaMemcpyAsync(&h, r.acc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        return h.overflowFlags;
    };
    struct NfCase
    {
        const char* name;
        bool        solute;
        bool        plainStep;
        int         clean, nan;
        long long   step;
        bool        pathOk;
    };
    std::vector<NfCase> nf = { { "water_general", false, false, -1, -1, -1, false },
                               { "water_plain", false, true, -1, -1, -1, false },
                               { "solute_general", true, false, -1, -1, -1, false },
                               { "solute_plain", true, true, -1, -1, -1, false } };
    for (NfCase& c : nf)
    {
        for (int inject = 0; inject < 2; ++inject)
        {
            Run X;
            X.init(s0, cfg, st);
            auto zeroEv = [&](int64_t r) {
                if (X.integ.flags()[size_t(r)].calcVir)
                {
                    CK(cudaMemsetAsync(X.acc, 0, offsetof(AaAccumulators, overflowFlags), st));
                }
            };
            int64_t rel = 0;
            while (c.plainStep && rel < cfg.nsteps && !X.integ.plainStepOk(rel))
            {
                zeroEv(rel);
                X.integ.enqueueStep(st, X.box, X.acc);
                ++rel;
            }
            c.pathOk = !c.plainStep || X.integ.plainStepOk(rel);
            if (!c.pathOk)
            {
                break;  // no plain step to test: the case stays failed
            }
            zeroEv(rel);
            if (inject)
            {
                float4* p = c.solute ? X.S.vm + 3 : X.W.vO + 5;  // only .x: .w (the solute invMass) is kept
                float4  h;
                CK(cudaMemcpyAsync(&h, p, sizeof(float4), cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                h.x = std::numeric_limits<float>::quiet_NaN();
                CK(cudaMemcpyAsync(p, &h, sizeof(float4), cudaMemcpyHostToDevice, st));  // on st, before the step
                CK(cudaStreamSynchronize(st));
            }
            if (c.plainStep)
            {
                X.integ.enqueueStepPlain(st, X.box, X.acc);
            }
            else
            {
                X.integ.enqueueStep(st, X.box, X.acc);
            }
            CK(cudaGetLastError());
            (inject ? c.nan : c.clean) = flagsOf(X);
            c.step = cfg.initStep + rel;
        }
    }
    bool nfOk = (nfLoopOr & kFlagNonFinite) == 0;
    for (const NfCase& c : nf)
    {
        nfOk = nfOk && c.pathOk && c.clean >= 0 && (c.clean & kFlagNonFinite) == 0 && c.nan >= 0
               && (c.nan & kFlagNonFinite) != 0 && (!c.plainStep || c.step > cfg.initStep);
    }
    const bool pass = startClose && mismatchStep < 0 && genStep < 0 && recClose && finite && refuses65 && maskOr == 0
                      && plain >= 100 && negDiff > 0 && naivePlain > plain && vOk && refusalsOk && nfOk;
    auto tf = [](bool b) { return std::string(b ? "true" : "false"); };
    auto g3 = [](double x) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.3g", x);
        return std::string(buf);
    };
    std::string vj = "[";
    for (size_t i = 0; i < vs.size(); ++i)
    {
        vj += std::string(i ? ", " : "") + "{\"name\": \"" + vs[i].name + "\", \"block\": " + std::to_string(vs[i].block)
              + ", \"zero_water_nb\": " + tf(vs[i].zeroNb) + ", \"concurrent\": " + tf(vs[i].conc) + ", \"graph\": "
              + tf(vs[i].graph) + ", \"first_mismatch_step\": " + std::to_string(vMis[i]) + ", \"first_mismatch\": \""
              + vWhat[i] + "\", \"first_general_violation_step\": " + std::to_string(vGen[i])
              + ", \"first_general_violation\": \"" + vGenWhat[i] + "\", \"records_equal\": " + tf(vRecEq[i] != 0)
              + ", \"records_close\": " + tf(vRecClose[i] != 0) + ", \"kept_nb_steps\": " + std::to_string(vKeptNb[i]) + "}";
    }
    vj += "]";
    std::string nj = "{\"loop_flags_or\": " + std::to_string(nfLoopOr) + ", \"cases\": [";
    for (size_t i = 0; i < nf.size(); ++i)
    {
        nj += std::string(i ? ", " : "") + "{\"name\": \"" + nf[i].name + "\", \"step\": " + std::to_string(nf[i].step)
              + ", \"path_ok\": " + tf(nf[i].pathOk) + ", \"clean_flags\": " + std::to_string(nf[i].clean)
              + ", \"nan_flags\": " + std::to_string(nf[i].nan) + "}";
    }
    nj += "], \"ok\": " + tf(nfOk) + "}";
    std::string j = "{\"waters\": " + std::to_string(c_nw) + ", \"solute\": " + std::to_string(c_ns)
                    + ", \"steps\": " + std::to_string(cfg.nsteps + 1) + ", \"plain_steps\": " + std::to_string(plain)
                    + ", \"naive_plain_steps\": " + std::to_string(naivePlain)
                    + ", \"first_mismatch_step\": " + std::to_string(mismatchStep) + ", \"first_mismatch\": \"" + mismatchWhat
                    + "\", \"general_compares\": " + std::to_string(genCompares)
                    + ", \"general_bitwise_differing\": " + std::to_string(genBitDiff)
                    + ", \"first_general_violation_step\": " + std::to_string(genStep) + ", \"first_general_violation\": \""
                    + genWhat + "\", \"general_max_rel\": " + g3(genMaxRel) + ", \"general_max_float_ulp\": "
                    + std::to_string(genMaxUlp) + ", \"general_max_by_field\": " + jsonMap(genBy)
                    + ", \"records\": " + std::to_string(ra.size()) + ", \"records_equal\": " + tf(recEq)
                    + ", \"records_close\": " + tf(recClose) + ", \"records_first_violation\": \"" + recB.what
                    + "\", \"records_max_by_field\": " + jsonMap(recBy)
                    + ", \"neg_control_steps\": " + std::to_string(negSteps)
                    + ", \"neg_control_differing_steps\": " + std::to_string(negDiff) + ", \"mask_ok\": " + tf(maskOr == 0)
                    + ", \"refuses_len_65\": " + tf(refuses65) + ", \"finite\": " + tf(finite)
                    + ", \"start_equal\": " + tf(b0) + ", \"start_first_mismatch\": \"" + startWhere
                    + "\", \"start_close\": " + tf(startClose) + ", \"start_max_rel\": " + g3(startMaxRel)
                    + ", \"start_max_by_field\": " + jsonMap(startBy) + ", \"m5_variants\": " + vj
                    + ", \"refusals_ok\": " + tf(refusalsOk) + ", \"nonfinite_flag\": " + nj + ", \"pass\": " + tf(pass) + "}";
    std::printf("%s\n", j.c_str());
    return pass ? 0 : 1;
}
