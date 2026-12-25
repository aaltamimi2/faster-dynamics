// AA-v3 forces between two waters for the brick list of aa_v3_shd_list.cuh (ATLAS): three sites, three sites with Lennard-Jones on the hydrogens
// (TIP3P of CHARMM), or four sites (TIP4P-Ew, TIP4P-2005, OPC).
//
// The M site of a 4-site water is never stored (contract, section 3). Each pair computes it from O, H1 and H2 in shared memory, which costs nine
// additions, and moves its force to these three before anything is added up: four sites then need no more memory and no more atomic additions than three.
// Of the ten pairs of sites nine have charges (H1, H2, M) and one has Lennard-Jones (O).
//
// Pairs of oxygens far enough apart go through short polynomials without a square root, as in AA-V2 (AaShdSmoothFit); here they are made for every model.
#ifndef GMX5X_AA_V3_WATER4_SHD_CUH
#define GMX5X_AA_V3_WATER4_SHD_CUH

#include "aa_v2_water_half_nb.cuh"
#include "aa_v3_shd_list.cuh"

namespace gmx5x
{
namespace aa
{
namespace v3
{

enum AaNbWaterModel : int
{
    kNbThree   = 0, // O H1 H2, Lennard-Jones between oxygens only
    kNbThreeLj = 1, // O H1 H2, Lennard-Jones between all atoms
    kNbFour    = 2, // O H1 H2 M
};
inline int aaNbModel(const AaWaterModel& w) { return w.sites == 4 ? kNbFour : w.ljOnH ? kNbThreeLj : kNbThree; }

#ifdef __CUDACC__

// Lennard-Jones of one pair of types. Forces times kShdForceScale, energies not.
struct AaNbLj
{
    float lj12, lj6, swA, swB;     // 12 C12, 6 C6; (swA + swB d) d^2 / r with d = r - rSwitch, 0 below it
    float c12, c6, enA, enB, enC;  // C12 / r^12 - C6 / r^6 - (enA + enB d) d^3 - enC
};
inline AaNbLj aaNbMakeLj(const AaPhysicsParams& p, double c6, double c12)
{
    AaNbLj       c{};
    const double s = kShdForceScale;
    c.lj12 = float(12.0 * c12 * s), c.lj6 = float(6.0 * c6 * s), c.c12 = float(c12), c.c6 = float(c6);
    c.enC = float(c12 * p.fsC12 - c6 * p.fsC6);
    if (p.useForceSwitch)
    {
        c.swA = float((c12 * p.fsA12 - c6 * p.fsA6) * s), c.swB = float((c12 * p.fsB12 - c6 * p.fsB6) * s);
        c.enA = float((c12 * p.fsA12 - c6 * p.fsA6) / 3.0), c.enB = float((c12 * p.fsB12 - c6 * p.fsB6) / 4.0);
    }
    return c;
}

struct AaNbWaterFit // for sites at least r0 apart; F: the first charge of a water, O or M
{
    // The degrees are a balance: with more terms the polynomials begin nearer, and a middle pair costs less than a near one. Counted in instructions,
    // 9, 11 and 13 are best for a cutoff of 1.2 nm, and within 1 % of the best for 0.9 and 1.0 nm; one more for the oxygens, which would decide alone, so that
    // kNbInside is possible at 1.2 nm. A larger error than kShdSmoothError is no way to begin nearer: it adds up in the virial (with 5e-7 to 0.04 bar).
    float           r0; // 0: these parameters allow no such pairs
    AaShdSmooth<10> ff; // with three sites also the Lennard-Jones of the oxygens
    AaShdSmooth<11> fh;
    AaShdSmooth<13> hh;
    AaShdSmooth<5>  far; // two hydrogens of a far pair; degree 4 is enough for a cutoff of 1.2 nm, not for 1.0 nm
    AaShdSmooth<8>  oo;  // four sites: Lennard-Jones alone
};
constexpr int kNbInside = 8; // beside the kinds of AaNbKind: near pairs of waters whose atoms are all within the cutoff, however old the list is

struct AaNbWater // constants of the pair loops; charges times the Coulomb constant and kShdForceScale
{
    float        rc2, rSwitch, shift;
    float        qFF, qFH, qHH;
    float        a;      // of the M site
    AaNbLj       oo, oh, hh;
    AaShdFit     fit;    // Ewald
    AaNbWaterFit smooth;
};

// As aaShdMakeSmooth, for any two sites: qq with the Coulomb constant. The error counts as a share of the force between two charges of `unit`.
template<int Degree>
inline double aaNbMakeSmooth(AaShdSmooth<Degree>& fit, const AaPhysicsParams& p, double r0, double qq, double c6, double c12, double unit)
{
    const double rc2 = double(p.rc) * p.rc, x0 = r0 * r0, half = 0.5 * (rc2 - x0), beta = p.ewaldBeta;
    if (!(x0 < rc2)) // always beyond the cutoff
    {
        fit = AaShdSmooth<Degree>{float(rc2), -1.0f, {}};
        return 0.0;
    }
    double       c[Degree + 1];
    const double error = aaShdFitPolynomial(c, x0, rc2, [&](double x) {
        const double r = std::sqrt(x), x4 = 1.0 / (x * x * x * x), d = p.useForceSwitch ? std::max(r - double(p.rvdwSwitch), 0.0) : 0.0;
        return qq * (1.0 / (x * r) - aaShdErfForce(beta, x)) + c12 * (12.0 * x4 / (x * x * x) + (p.fsA12 + p.fsB12 * d) * d * d / r) - c6 * (6.0 * x4 + (p.fsA6 + p.fsB6 * d) * d * d / r);
    }, [&](double x) { return x * std::sqrt(x) / unit; });
    fit.at = float(x0 + half), fit.most = float(rc2 - double(fit.at));
    double z = kShdForceScale;
    for (int k = 0; k <= Degree; ++k, z /= half) fit.c[k] = float(c[k] * z);
    return error;
}

inline float aaNbSiteDistance(const AaWaterModel& w) // from O to its first charge
{
    return w.sites == 4 ? float(2.0 * w.a * std::sqrt(std::max(double(w.dOH) * w.dOH - 0.25 * double(w.dHH) * w.dHH, 0.0))) : 0.0f;
}

// Shortest distance r0 of two hydrogens from which the polynomials are good enough, and the polynomials.
inline AaNbWaterFit aaNbMakeWaterFit(const AaPhysicsParams& p, const AaWaterModel& w)
{
    AaNbWaterFit fit{};
    const double fc = p.fc, ff = fc * w.q0 * w.q0, fh = fc * w.q0 * w.qH, hh = fc * w.qH * w.qH, dOH = w.dOH, dOF = aaNbSiteDistance(w);
    const bool   four = w.sites == 4;
    if (!(hh > 0.0) || !(ff > 0.0)) return fit;
    const auto make = [&](double r0) {
        double e = aaNbMakeSmooth(fit.hh, p, r0, hh, w.c6HH, w.c12HH, hh);
        e = std::max(e, aaNbMakeSmooth(fit.fh, p, r0 + dOH - dOF, fh, w.c6OH, w.c12OH, std::fabs(fh)));
        e = std::max(e, aaNbMakeSmooth(fit.ff, p, r0 + 2.0 * (dOH - dOF), ff, four ? 0.0 : w.c6OO, four ? 0.0 : w.c12OO, ff));
        if (four) e = std::max(e, aaNbMakeSmooth(fit.oo, p, r0 + 2.0 * dOH, 0.0, w.c6OO, w.c12OO, ff));
        return e;
    };
    double low = 0.4 * p.rc, high = double(p.rc) - dOH;
    if (!(aaNbMakeSmooth(fit.far, p, high, hh, w.c6HH, w.c12HH, hh) < kShdSmoothError) || !(make(high) < kShdSmoothError)) return AaNbWaterFit{};
    for (int k = 0; k < 16; ++k)
    {
        const double r0 = 0.5 * (low + high);
        (make(r0) < kShdSmoothError ? high : low) = r0;
    }
    make(high);
    fit.r0 = float(high);
    return fit;
}

// May near pairs of waters go without the test of the cutoff and without the force switch? `most`: the longest distance of their oxygens.
inline bool aaNbAllInside(const AaPhysicsParams& p, const AaWaterModel& w, double most)
{
    if (!(most + 2.0 * w.dOH < p.rc)) return false;
    if (!p.useForceSwitch) return true;
    const auto left = [&](double c6, double c12, double r) { // force of the switch at r, kJ/mol/nm
        const double d = std::max(r - double(p.rvdwSwitch), 0.0);
        return std::fabs(c12 * (p.fsA12 + p.fsB12 * d) - c6 * (p.fsA6 + p.fsB6 * d)) * d * d;
    };
    return left(w.c6OO, w.c12OO, most) + left(w.c6OH, w.c12OH, most + w.dOH) + left(w.c6HH, w.c12HH, most + 2.0 * w.dOH) < 1.0e-4; // less than the rounding of a sum
}

inline AaNbWater aaNbMakeWater(const AaPhysicsParams& p, const AaWaterModel& w, const AaShdFit& fit, const AaNbWaterFit& smooth)
{
    AaNbWater    c{};
    const double s = double(p.fc) * kShdForceScale;
    c.rc2 = p.rc2, c.rSwitch = p.useForceSwitch ? p.rvdwSwitch : p.rc, c.shift = p.ewaldShift, c.a = w.sites == 4 ? w.a : 0.0f;
    c.qFF = float(s * w.q0 * w.q0), c.qFH = float(s * w.q0 * w.qH), c.qHH = float(s * w.qH * w.qH);
    c.oo = aaNbMakeLj(p, w.c6OO, w.c12OO), c.oh = aaNbMakeLj(p, w.c6OH, w.c12OH), c.hh = aaNbMakeLj(p, w.c6HH, w.c12HH);
    c.fit = fit, c.smooth = smooth;
    return c;
}

// Force over r of a pair of Lennard-Jones sites, and its energy. Inside: nearer than where the force switch begins.
template<bool EV, bool Inside>
AA_D float aaNbLjPair(const AaNbLj& c, float rSwitch, float r2, float ri, bool in, float& energy)
{
    const float ri2 = ri * ri, ri6 = ri2 * ri2 * ri2;
    if constexpr (Inside) return fmaf(c.lj12, ri6, -c.lj6) * (ri6 * ri2);
    const float d = fmaxf(r2 * ri - rSwitch, 0.0f);
    if (EV) energy += in ? fmaf(fmaf(c.c12, ri6, -c.c6), ri6, -fmaf(fmaf(c.enB, d, c.enA), d * d * d, c.enC)) : 0.0f;
    return fmaf(fmaf(c.lj12, ri6, -c.lj6), ri6 * ri2, fmaf(c.swB, d, c.swA) * (d * d * ri));
}

// Puts M in the place of O. The charges of a 4-site water are then where those of a 3-site water are.
AA_D void aaNbToSite(float a, float (&x)[9])
{
#pragma unroll
    for (int d = 0; d < 3; ++d) x[d] = fmaf(a, (x[3 + d] - x[d]) + (x[6 + d] - x[d]), x[d]);
}
// Moves a force on M, in the place of O, to O, H1 and H2 (aaSpreadM).
AA_D void aaNbFromSite(float a, float (&f)[9])
{
#pragma unroll
    for (int d = 0; d < 3; ++d)
    {
        const float h = a * f[d];
        f[3 + d] += h, f[6 + d] += h, f[d] -= 2.0f * h;
    }
}

// Pairs of one water i (positions x, forces f in integer units) with water j. `site(b)` returns the position of O, H1 or H2 of water j, `give(b, near, gx,
// gy, gz)` takes the force of i on it with the opposite sign; near: the oxygens are nearer than kShdNear. One site of j after the other: with all of them
// at once a thread needs more than the 64 registers that it has when two blocks of 512 threads share a multiprocessor.
// Four sites: x holds M in the place of O (aaNbToSite) and f the force on it; `oxygen()` returns the position of the oxygen of i, fo is the force on it.
template<bool EV, int Model, int Kind, class Oxygen, class Site, class Give>
AA_D void aaNbWaterPair(const AaNbWater& c, const float (&x)[9], float (&f)[9], float (&fo)[3], float (&e)[3], Oxygen&& oxygen, Site&& site, Give&& give)
{
    constexpr bool Smooth = (Kind == kNbMiddle || Kind == kNbFar) && !EV, Inside = Kind == kNbInside && !EV, Four = Model == kNbFour;
    constexpr int  from = Smooth && Kind == kNbFar ? 1 : 0; // far: only the hydrogens can be within the cutoff
    bool           near = false;
    float3         m = make_float3(0.0f, 0.0f, 0.0f), o = m, h = m; // position of M; forces on O and on each H from the one on M
    if (Four && from == 0)
    {
        const float3 xo = oxygen(), y0 = site(0), y1 = site(1), y2 = site(2);
        const float  dx = xo.x - y0.x, dy = xo.y - y0.y, dz = xo.z - y0.z;
        float        s;
        if constexpr (Smooth) s = aaShdSmoothForce(c.smooth.oo, dx, dy, dz);
        else
        {
            const float r2 = fmaf(dz, dz, fmaf(dy, dy, dx * dx));
            const bool  in = Inside || r2 < c.rc2;
            s = aaNbLjPair<EV, Inside>(c.oo, c.rSwitch, r2, aaShdRsqrt(r2), in, e[0]);
            s = in ? s : 0.0f, near = r2 < kShdNear * kShdNear;
        }
        fo[0] = fmaf(s, dx, fo[0]), fo[1] = fmaf(s, dy, fo[1]), fo[2] = fmaf(s, dz, fo[2]);
        o = make_float3(s * dx, s * dy, s * dz);
        m = make_float3(fmaf(c.a, (y1.x - y0.x) + (y2.x - y0.x), y0.x), fmaf(c.a, (y1.y - y0.y) + (y2.y - y0.y), y0.y), fmaf(c.a, (y1.z - y0.z) + (y2.z - y0.z), y0.z));
    }
#pragma unroll
    for (int b = from; b < 3; ++b)
    {
        const float3 y = Four && b == 0 ? m : site(b);
        float        gx = 0.0f, gy = 0.0f, gz = 0.0f;
#pragma unroll
        for (int a = from; a < 3; ++a)
        {
            const float dx = x[3 * a] - y.x, dy = x[3 * a + 1] - y.y, dz = x[3 * a + 2] - y.z;
            float       s;
            if constexpr (Smooth) s = Kind == kNbFar ? aaShdSmoothForce(c.smooth.far, dx, dy, dz) : a + b == 0 ? aaShdSmoothForce(c.smooth.ff, dx, dy, dz) : (a == 0 || b == 0) ? aaShdSmoothForce(c.smooth.fh, dx, dy, dz) : aaShdSmoothForce(c.smooth.hh, dx, dy, dz);
            else
            {
                const float r2 = fmaf(dz, dz, fmaf(dy, dy, dx * dx));
                const float ri = aaShdRsqrt(r2);
                const float t  = fmaf(r2, c.fit.scale, -1.0f);
                const float q  = a + b == 0 ? c.qFF : (a == 0 || b == 0) ? c.qFH : c.qHH;
                const bool  in = Inside || r2 < c.rc2;
                s = q * fmaf(ri, ri * ri, -aaShdPolynomial(c.fit.force, t));
                if (!Four && a + b == 0) near = r2 < kShdNear * kShdNear;
                if ((!Four && a + b == 0) || Model == kNbThreeLj) s += aaNbLjPair<EV, Inside>(a + b == 0 ? c.oo : (a == 0 || b == 0) ? c.oh : c.hh, c.rSwitch, r2, ri, in, e[0]);
                s = in ? s : 0.0f;
                if (EV) e[1] = fmaf(q * kShdForceUnit, in ? ri - aaShdPolynomial(c.fit.energy, t) - c.shift : 0.0f, e[1]);
            }
            f[3 * a] = fmaf(s, dx, f[3 * a]), f[3 * a + 1] = fmaf(s, dy, f[3 * a + 1]), f[3 * a + 2] = fmaf(s, dz, f[3 * a + 2]);
            gx = fmaf(s, dx, gx), gy = fmaf(s, dy, gy), gz = fmaf(s, dz, gz);
        }
        if (Four && from == 0)
        {
            if (b == 0) h = make_float3(c.a * gx, c.a * gy, c.a * gz), gx += o.x - 2.0f * h.x, gy += o.y - 2.0f * h.y, gz += o.z - 2.0f * h.z;
            else gx += h.x, gy += h.y, gz += h.z;
        }
        give(b, near, gx, gy, gz);
    }
}

// Takes the Ewald sum between the charges of one water out again (H1-H2 and the two of the first charge). Returns false if a force is not finite.
template<bool EV, int Model>
AA_D bool aaNbWaterExclusions(const AaNbWater& c, const AaPhysicsParams& p, float (&x)[9], float (&f)[9], AaShdSum& energy)
{
    if (Model == kNbFour) aaNbToSite(c.a, x);
    float most = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k)
    {
        const int   a = k == 2 ? 3 : 0, b = k == 0 ? 3 : 6;
        const float dx = x[a] - x[b], dy = x[a + 1] - x[b + 1], dz = x[a + 2] - x[b + 2], r2 = fmaf(dz, dz, fmaf(dy, dy, dx * dx)), q = k == 2 ? c.qHH : c.qFH;
        float       e = 0.0f;
        const float s = q * aaEwaldExclKernel<EV>(r2, aaRsqrtf(r2), p.ewaldBeta, p.ewaldBeta2, p.ewaldBeta3, e);
        f[a] = fmaf(s, dx, f[a]), f[a + 1] = fmaf(s, dy, f[a + 1]), f[a + 2] = fmaf(s, dz, f[a + 2]);
        f[b] = fmaf(-s, dx, f[b]), f[b + 1] = fmaf(-s, dy, f[b + 1]), f[b + 2] = fmaf(-s, dz, f[b + 2]);
        most += fabsf(s) * (fabsf(dx) + fabsf(dy) + fabsf(dz));
        if (EV) aaShdAdd(energy, q * kShdForceUnit * e);
    }
    if (Model == kNbFour) aaNbFromSite(c.a, f);
    return most < 1.0e30f;
}

#endif // __CUDACC__

} // namespace v3
} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V3_WATER4_SHD_CUH
