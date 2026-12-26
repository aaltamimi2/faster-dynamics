// CG-V79: formulas of bonded terms, pair terms, restraints and virtual sites (KIRA). Plain C++17: the kernels use them in FP32, tests and the host in FP64.
//
// Potentials, signs, parameters and the treatment of undefined geometries are those of GROMACS main 05a553da8a: listed_forces/bonded.cpp, restcbt.cpp, pairs.cpp,
// position_restraints.cpp and mdlib/vsite.cpp. The arithmetic isn't: sines come from cross products, so that FP32 stays good close to straight angles.
// p always means TermType::p, in the order of t_iparams (state A), angles in degrees.
#ifndef GMX5X_KIRA_V79_PHYSICS_HPP
#define GMX5X_KIRA_V79_PHYSICS_HPP

#include "orion_v79_system.hpp"

#include <cmath>

#ifdef __CUDACC__
#    define KIRA_HD __host__ __device__ __forceinline__
#else
#    define KIRA_HD inline
#endif
#ifdef __CUDA_ARCH__ // the host's compiler doesn't know this hint and warns
#    define KIRA_UNROLL _Pragma("unroll")
#    define KIRA_ROLL _Pragma("unroll 1") // code that runs once per launch comes from memory: the less of it, the better
#else
#    define KIRA_UNROLL
#    define KIRA_ROLL
#endif

namespace gmx5x
{
namespace v79
{
namespace kira
{

// ------------------------------------------------------------------------------------------------------------ vectors
template<class R>
struct Vec
{
    R x, y, z;
};
template<class R> KIRA_HD Vec<R> operator+(Vec<R> a, Vec<R> b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
template<class R> KIRA_HD Vec<R> operator-(Vec<R> a, Vec<R> b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
template<class R> KIRA_HD Vec<R> operator-(Vec<R> a) { return { -a.x, -a.y, -a.z }; }
// Sums with products. In a b + c d a compiler may fuse either product with the sum, and nvcc chooses anew in every kernel. So they are written out: fused() rounds once, a product
// from times() stays as it is. Then a term has the same bits wherever it is computed.
KIRA_HD float  fused(float s, float a, float b) { return fmaf(s, a, b); } // s a + b
KIRA_HD double fused(double s, double a, double b) { return fma(s, a, b); }
#if defined(__CUDA_ARCH__) && !defined(CUDA_ON_CPU)
KIRA_HD float  times(float a, float b) { return __fmul_rn(a, b); }
KIRA_HD double times(double a, double b) { return __dmul_rn(a, b); }
#else
KIRA_HD float  times(float a, float b) { return a * b; }
KIRA_HD double times(double a, double b) { return a * b; }
#endif
template<class R> KIRA_HD Vec<R> operator*(R s, Vec<R> a) { return { times(s, a.x), times(s, a.y), times(s, a.z) }; }
template<class R> KIRA_HD Vec<R> fused(R s, Vec<R> a, Vec<R> b) { return { fused(s, a.x, b.x), fused(s, a.y, b.y), fused(s, a.z, b.z) }; }
template<class R> KIRA_HD R      dot(Vec<R> a, Vec<R> b) { return fused(a.z, b.z, fused(a.y, b.y, times(a.x, b.x))); }
template<class R> KIRA_HD Vec<R> cross(Vec<R> a, Vec<R> b) { return { fused(a.y, b.z, -times(a.z, b.y)), fused(a.z, b.x, -times(a.x, b.z)), fused(a.x, b.y, -times(a.y, b.x)) }; }
template<class To, class R> KIRA_HD Vec<To> convert(Vec<R> a) { return { To(a.x), To(a.y), To(a.z) }; }

KIRA_HD float  root(float a) { return sqrtf(a); }
KIRA_HD double root(double a) { return sqrt(a); }
KIRA_HD float  inverseRoot(float a)
{
#ifdef __CUDA_ARCH__
    return rsqrtf(a);
#else
    return 1.0f / sqrtf(a);
#endif
}
KIRA_HD double inverseRoot(double a) { return 1.0 / sqrt(a); }
KIRA_HD float  arcTangent(float y, float x) { return atan2f(y, x); }
KIRA_HD double arcTangent(double y, double x) { return atan2(y, x); }
KIRA_HD float  sine(float a) { return sinf(a); }
KIRA_HD double sine(double a) { return sin(a); }
KIRA_HD float  cosine(float a) { return cosf(a); }
KIRA_HD double cosine(double a) { return cos(a); }
KIRA_HD float  nearestWhole(float a) { return rintf(a); }
KIRA_HD double nearestWhole(double a) { return rint(a); }
KIRA_HD float  smaller(float a, float b) { return fminf(a, b); }
KIRA_HD double smaller(double a, double b) { return fmin(a, b); }

template<class R> KIRA_HD R twoPi() { return R(6.283185307179586476925); }
template<class R> KIRA_HD R radians(float degrees) { return times(R(degrees), R(0.017453292519943295769)); }
template<class R> KIRA_HD R minusDegrees(R a, float degrees) { return fused(R(degrees), -R(0.017453292519943295769), a); } // a - radians(degrees)
template<class R> KIRA_HD R periodic(R a) { return fused(-twoPi<R>(), nearestWhole(a / twoPi<R>()), a); } // into [-pi, pi]

// ------------------------------------------------------------------------------------------------- box, tilted or not
template<class R>
struct Cell
{
    Vec<R> edge; // ax, by, cz
    R      xy = 0, xz = 0, yz = 0;
};
template<class R>
KIRA_HD Vec<R> fromFraction(Vec<R> s, const Cell<R>& c) // x = s.x a + s.y b + s.z c
{
    return { times(fused(c.xz, s.z, fused(c.xy, s.y, s.x)), c.edge.x), times(fused(c.yz, s.z, s.y), c.edge.y), times(s.z, c.edge.z) };
}
// k: whole box vectors to take away from d, so that it lies in the brick |z| <= cz / 2, |y| <= by / 2, |x| <= ax / 2. That is the nearest image of everything
// nearer than half of the smallest height of the box.
template<class R>
KIRA_HD Vec<R> imageOf(Vec<R> d, const Cell<R>& c)
{
    Vec<R> k;
    k.z = nearestWhole(d.z / c.edge.z);
    k.y = nearestWhole(fused(-k.z * c.yz, c.edge.y, d.y) / c.edge.y);
    k.x = nearestWhole(fused(-fused(k.y, c.xy, times(k.z, c.xz)), c.edge.x, d.x) / c.edge.x);
    return k;
}
template<class R>
KIRA_HD Vec<R> nearest(Vec<R> d, const Cell<R>& c)
{
    return d - fromFraction(imageOf(d, c), c);
}
// The same for distances of any length, as stock's pbc_dx: a longer one may still have a nearer neighbour.
template<class R>
KIRA_HD Vec<R> nearestOfAll(Vec<R> d, const Cell<R>& c)
{
    d = nearest(d, c);
    if (c.xy == R(0) && c.xz == R(0) && c.yz == R(0)) return d;
    Vec<R> best = d;
    R      min  = dot(d, d);
    for (int n = 0; n < 27; ++n)
    {
        const Vec<R> e = d + fromFraction(Vec<R>{ R(n % 3 - 1), R(n / 3 % 3 - 1), R(n / 9 - 1) }, c);
        const R      l = dot(e, e);
        if (l < min) min = l, best = e;
    }
    return best;
}

// ------------------------------------------------------------------------------------------------- sizes of the kinds
KIRA_HD constexpr int beadsOf(Kind k) // of one row of the kernel; a site itself counts, SiteN: site and one parent
{
    switch (k)
    {
        case Kind::PositionRestraint:
        case Kind::FlatBottomRestraint: return 1;
        case Kind::Angle:
        case Kind::G96Angle:
        case Kind::UreyBradley:
        case Kind::RestrictedAngle:
        case Kind::Site2:
        case Kind::Site2FD: return 3;
        case Kind::ProperDihedral:
        case Kind::RyckaertBellemans:
        case Kind::FourierDihedral:
        case Kind::CombinedBendingTorsion:
        case Kind::ImproperDihedral:
        case Kind::PeriodicImproper:
        case Kind::DihedralRestraint:
        case Kind::Site3:
        case Kind::Site3FD:
        case Kind::Site3FAD:
        case Kind::Site3Out: return 4;
        case Kind::Site4FDN: return 5;
        default: return 2;
    }
}
constexpr bool isSite(Kind k) { return k >= Kind::Site2 && k <= Kind::SiteN; }
constexpr bool isTerm(Kind k) { return k < Kind::Constraint; }
KIRA_HD constexpr bool isPowerSeries(Kind k) { return k == Kind::RyckaertBellemans || k == Kind::FourierDihedral; } // of the cosine
KIRA_HD constexpr bool isNonlinear(Kind k) { return k == Kind::Site2FD || k == Kind::Site3FD || k == Kind::Site3FAD || k == Kind::Site3Out || k == Kind::Site4FDN; }

inline Energy energyOf(Kind k) // of the terms; those of pairs have kEnCoul14, too
{
    switch (k)
    {
        case Kind::Bond: return kEnBond;
        case Kind::G96Bond: return kEnG96Bond;
        case Kind::HarmonicPotential: return kEnHarmonic;
        case Kind::FeneBond: return kEnFene;
        case Kind::RestraintPotential: return kEnRestraintPot;
        case Kind::Angle: return kEnAngle;
        case Kind::G96Angle: return kEnG96Angle;
        case Kind::UreyBradley: return kEnUreyBradley;
        case Kind::RestrictedAngle: return kEnRestrAngle;
        case Kind::ProperDihedral: return kEnProper;
        case Kind::RyckaertBellemans: return kEnRyckaert;
        case Kind::FourierDihedral: return kEnFourier;
        case Kind::CombinedBendingTorsion: return kEnCbt;
        case Kind::ImproperDihedral: return kEnImproper;
        case Kind::PeriodicImproper: return kEnPerImproper;
        case Kind::PositionRestraint: return kEnPosRes;
        case Kind::FlatBottomRestraint: return kEnFlatBottom;
        case Kind::DihedralRestraint: return kEnDihRes;
        default: return kEnLj14;
    }
}

// Which part of the update moves a bead, bead::owner()
enum Owner : int
{
    kOwnerPlain,  // by itself
    kOwnerSite,   // built from other beads afterwards
    kOwnerFamily  // with its molecule or the beads that constraints and sites tie to it, see kira_v79_motion.hpp
};
inline bool frozenWhole(uint32_t word) { return (word & 7u * bead::kFrozenX) == 7u * bead::kFrozenX; }
// Between two beads that can't move there is nothing to hold.
inline bool holds(const System& s, const Term& constraint) { return !(frozenWhole(s.word[std::size_t(constraint.a[0])]) && frozenWhole(s.word[std::size_t(constraint.a[1])])); }

// ---------------------------------------------------------------------------------------------- bonds and pairs, d = x0 - x1
// Energy v, and s with the forces s d on bead 0 and -s d on bead 1. False if the term has no value there (FENE).
template<class R>
KIRA_HD bool bond(Kind kind, const float* p, R r2, R& v, R& s)
{
    v = s = R(0);
    if (kind == Kind::G96Bond) // p[0] is the square of the length
    {
        const R d = r2 - R(p[0]);
        v = R(0.25) * R(p[1]) * d * d, s = -R(p[1]) * d;
        return true;
    }
    if (kind == Kind::FeneBond) // longest distance, k
    {
        const R bm2 = R(p[0]) * R(p[0]), rest = R(1) - r2 / bm2;
        if (!(rest > R(0))) return false;
        v = R(-0.5) * R(p[1]) * bm2 * R(log(rest)), s = -R(p[1]) / rest;
        return true;
    }
    if (!(r2 > R(0))) // no direction, so no force
    {
        if (kind == Kind::RestraintPotential) v = R(0.5) * R(p[3]) * R(p[0]) * R(p[0]);
        else v = R(0.5) * R(p[1]) * R(p[0]) * R(p[0]);
        return true;
    }
    const R r = root(r2);
    if (kind == Kind::RestraintPotential) // low, up1, up2, k
    {
        const R low = R(p[0]), up1 = R(p[1]), up2 = R(p[2]), k = R(p[3]);
        if (r < low) v = R(0.5) * k * (r - low) * (r - low), s = -k * (r - low) / r;
        else if (r > up2) v = k * (up2 - up1) * (R(0.5) * (up2 - up1) + r - up2), s = -k * (up2 - up1) / r;
        else if (r > up1) v = R(0.5) * k * (r - up1) * (r - up1), s = -k * (r - up1) / r;
        return true;
    }
    const R d = r - R(p[0]);
    v = R(0.5) * R(p[1]) * d * d, s = -R(p[1]) * d / r;
    return true;
}
// [ pairs ]: C6, C12 and qq = epsfac fudge qi qj. Plain Coulomb, no cutoff.
template<class R>
KIRA_HD void pair14(R c6, R c12, R qq, R r2, R& lj, R& coulomb, R& s)
{
    const R i2 = R(1) / r2, i6 = i2 * i2 * i2;
    lj      = fused(c12, i6, -c6) * i6;
    coulomb = times(qq, inverseRoot(r2));
    s       = fused(fused(R(12) * c12, i6, -times(R(6), c6)), i6, coulomb) * i2;
}

// ------------------------------------------------------------------------------ angles at bead 1, a = x0 - x1, b = x2 - x1
// Forces on beads 0 and 2, that on bead 1 is minus their sum.
template<class R>
KIRA_HD R angle(Kind kind, const float* p, Vec<R> a, Vec<R> b, Vec<R>& fa, Vec<R>& fb)
{
    const Vec<R> n  = cross(a, b);
    const R      aa = dot(a, a), bb = dot(b, b), ab = dot(a, b), nn = dot(n, n);
    if (kind == Kind::G96Angle || kind == Kind::RestrictedAngle)
    {
        const R len = inverseRoot(aa * bb), c = ab * len;
        R       v, slope; // dV / dcos
        if (kind == Kind::G96Angle) // p[0] is the cosine
        {
            const R d = fused(ab, len, -R(p[0]));
            v = R(0.5) * R(p[1]) * d * d, slope = R(p[1]) * d;
        }
        else // V = k / 2 (cos - cos0)^2 / sin^2
        {
            const R c0 = cosine(radians<R>(p[0])), d = fused(ab, len, -c0), s2 = nn * len * len;
            v = R(0.5) * R(p[1]) * d * d / s2, slope = R(p[1]) * d * fused(-c, c0, R(1)) / (s2 * s2);
        }
        // dcos/da is the part of b across a, over |a| |b|. Cross products lose nothing when the angle is nearly straight.
        fa = (-slope * len / aa) * cross(n, a), fb = (-slope * len / bb) * cross(b, n);
        return v;
    }
    const R s = root(nn), t = minusDegrees(arcTangent(s, ab), p[0]);
    R       v = times(R(0.5) * R(p[1]) * t, t);
    const R g = nn > R(0) ? -R(p[1]) * t / s : R(0); // stock: no force on a straight angle
    fa = (g / aa) * cross(a, n), fb = (g / bb) * cross(n, b);
    if (kind == Kind::UreyBradley) // r13, k
    {
        const Vec<R> d = a - b;
        const R      r = root(dot(d, d)), e = r - R(p[2]), f = r > R(0) ? -R(p[3]) * e / r : R(0);
        v = fused(R(0.5) * R(p[3]) * e, e, v), fa = fused(f, d, fa), fb = fused(-f, d, fb);
    }
    return v;
}

// ---------------------------------------------------------------- dihedrals, a = x0 - x1, b = x2 - x1, c = x2 - x3 (stock's r_ij, r_kj, r_kl)
// Combined bending and torsion: V = k sin^3 sin^3 (a0 + a1 u + ... + a4 u^4), u = cos phi; p = k, a0 ... a4. Fades out by itself when three beads come into line.
// FP32 is enough: from the same distances its forces are off by 3e-7 of their rms, also with coefficients of hundreds of kJ/mol that cancel near the minimum.
template<class R>
KIRA_HD R bendingTorsion(const float* p, Vec<R> xij, Vec<R> xkj, Vec<R> xkl, Vec<R> (&f)[4])
{
    const Vec<R> a = -xij, b = xkj, c = -xkl;
    const Vec<R> m = cross(a, b), n = cross(b, c);
    const R      mm = dot(m, m), nn = dot(n, n), s2 = mm * nn;
    f[0] = f[1] = f[2] = f[3] = { R(0), R(0), R(0) };
    if (!(s2 > R(0))) return R(0);
    const R invA = R(1) / dot(a, a), bb = dot(b, b), invB = R(1) / bb, invC = R(1) / dot(c, c), ab = dot(a, b), bc = dot(b, c);
    const R s = root(s2), u = dot(m, n) / s;
    R       value = R(p[5]), slope = R(0);
    KIRA_UNROLL
    for (int j = 4; j >= 1; --j) slope = fused(slope, u, value), value = fused(value, u, R(p[j]));
    const R r = invA * invB * invB * invC, w = R(p[0]) * r * root(r);
    const R g = w * dot(a, n) * slope, h = R(3) * w * s * value;
    const R gm = g * nn, gn = g * mm, hm = h * nn * ab, hn = h * mm * bc;
    const Vec<R> da = fused(-gm * bb, m, (hm * invA) * cross(a, m)), dc = fused(-gn * bb, n, (hn * invC) * cross(n, c));
    const Vec<R> db = fused(hn * invB, cross(b, n), fused(hm * invB, cross(m, b), fused(gm * ab, m, (gn * bc) * n)));
    f[0] = da, f[1] = db - da, f[2] = dc - db, f[3] = -dc;
    return w * s2 * s * value;
}
// When one of its two angles becomes straight, the force of a dihedral on the outer bead grows as 1 / distance from the axis, and at a long time step such a kick can tear a molecule
// apart. Stock has two rules for that, and V78 has the same ones:
//   soft  |m|^2 and |n|^2 count as at least 2 GMX_REAL_EPS |b|^2 (4.9e-4 nm from the axis), so that the force falls to zero again. Ordinary dihedrals (functions 1, 3, 4, 5, 9) in steps
//         without energies and virial, where stock runs its SIMD kernels.
//   hard  no force at all if one of them is below half of that (3.5e-4 nm), which lets through 1.4 times as much. All other steps, and harmonic impropers and dihedral restraints in every
//         step: stock has only plain C for these.
// true: soft always, for fewer stops. This departs from stock's forces within 4.9e-4 nm of the axis; the PI signed it for V79.1 on 2026-12-26. false: stock's two rules, tested as well.
constexpr bool kSoftAlways = true;
// withVirial: a step with energies or the virial (Step::couple.pressure)
template<class R>
KIRA_HD R dihedral(Kind kind, const float* p, Vec<R> a, Vec<R> b, Vec<R> c, Vec<R> (&f)[4], bool withVirial)
{
    if (kind == Kind::CombinedBendingTorsion) return bendingTorsion(p, a, b, c, f);
    const Vec<R> m = cross(a, b), n = cross(b, c), mn = cross(m, n);
    const R      mm = dot(m, m), nn = dot(n, n), bb = dot(b, b), across = root(dot(mn, mn)), along = dot(m, n);
    const R      sign = dot(a, n) < R(0) ? R(-1) : R(1);
    R            v, slope; // dV / dphi
    if (isPowerSeries(kind)) // in psi = phi - pi, so both sine and cosine change their signs
    {
        const R len2 = mm * nn, len = len2 > R(0) ? inverseRoot(len2) : R(0);
        const R u = len2 > R(0) ? -along * len : R(-1), sinPhi = sign * across * len; // stock takes phi = 0 if there is no plane
        R       value = R(p[5]), rise = R(0);
        KIRA_UNROLL
        for (int i = 4; i >= 0; --i) rise = fused(rise, u, value), value = fused(value, u, R(p[i]));
        v = value, slope = sinPhi * rise;
    }
    else
    {
        const R phi = times(sign, arcTangent(across, along));
        if (kind == Kind::ImproperDihedral) // xi0, k
        {
            const R d = periodic(minusDegrees(phi, p[0]));
            v = R(0.5) * R(p[1]) * d * d, slope = R(p[1]) * d;
        }
        else if (kind == Kind::DihedralRestraint) // phi0, dphi, k
        {
            const R d = periodic(minusDegrees(phi, p[0])), free = radians<R>(p[1]), e = d > free ? minusDegrees(d, p[1]) : d < -free ? minusDegrees(d, -p[1]) : R(0);
            v = R(0.5) * R(p[2]) * e * e, slope = R(p[2]) * e;
        }
        else // proper and periodic improper: phi_s, k, multiplicity
        {
            const R t = minusDegrees(times(R(p[2]), phi), p[0]);
            v = times(R(p[1]), R(1) + cosine(t)), slope = -R(p[1]) * R(p[2]) * sine(t);
        }
    }
    if (!(bb > R(0)))
    {
        f[0] = f[1] = f[2] = f[3] = { R(0), R(0), R(0) };
        return v;
    }
    const bool hard = !kSoftAlways && (withVirial || kind == Kind::ImproperDihedral || kind == Kind::DihedralRestraint);
    const R    lb = root(bb), least = bb * (hard ? R(1.1920929e-07) : R(2.3841858e-07));
    if (hard && !(mm > least && nn > least)) slope = R(0);
    const Vec<R> fi = (-slope * lb / (mm > least ? mm : least)) * m, fl = (slope * lb / (nn > least ? nn : least)) * n;
    const Vec<R> t  = fused(dot(a, b) / bb, fi, -((dot(c, b) / bb) * fl));
    f[0] = fi, f[1] = t - fi, f[2] = -(fl + t), f[3] = fl;
    return v;
}

// --------------------------------------------------------------------------------------------- restraints of positions
// The reference is x0 + frac of the box vectors (x0: what stays when the box changes, frac: what moves with it). d = x - reference, nearest image.
// Virial: -1/2 (d + x0) f, the diagonal only, as stock books it.
template<class R>
KIRA_HD Vec<R> referenceOf(const float* x0, const float* frac, const Cell<R>& c)
{
    return Vec<R>{ R(x0[0]), R(x0[1]), R(x0[2]) } + fromFraction(Vec<R>{ R(frac[0]), R(frac[1]), R(frac[2]) }, c);
}
template<class R>
KIRA_HD Vec<R> toReference(Vec<R> x, const float* x0, const float* frac, const Cell<R>& c)
{
    return nearest(x - referenceOf(x0, frac, c), c);
}
template<class R>
KIRA_HD R positionRestraint(const float* k, Vec<R> d, Vec<R>& f)
{
    f = { -R(k[0]) * d.x, -R(k[1]) * d.y, -R(k[2]) * d.z };
    return R(-0.5) * dot(f, d);
}
// Flat bottom. geometry is stock's number: 1 sphere, 2 and 8 cylinder along z, 3 to 5 layer in x, y, z, 6 and 7 cylinder along x, y. radius < 0: keeps the bead outside.
template<class R>
KIRA_HD R flatBottom(int geometry, R radius, R k, Vec<R> d, Vec<R>& f)
{
    const bool outside = radius < R(0);
    if (outside) radius = -radius;
    f = { R(0), R(0), R(0) };
    if (geometry >= 3 && geometry <= 5)
    {
        const R x = geometry == 3 ? d.x : geometry == 4 ? d.y : d.z, l = x < R(0) ? -x : x;
        if (!(outside ? l > R(0) && l < radius : l > radius)) return R(0);
        const R e = x < R(0) ? x + radius : x - radius, g = -k * e;
        f = { geometry == 3 ? g : R(0), geometry == 4 ? g : R(0), geometry == 5 ? g : R(0) };
        return R(0.5) * k * e * e;
    }
    if (geometry == 6) d.x = R(0);
    if (geometry == 7) d.y = R(0);
    if (geometry == 2 || geometry == 8) d.z = R(0);
    const R r2 = dot(d, d);
    if (!(r2 > R(0) && (outside ? r2 < radius * radius : r2 > radius * radius))) return R(0);
    const R r = root(r2), e = r - radius;
    f = (-k * e / r) * d;
    return R(0.5) * k * e * e;
}

// ----------------------------------------------------------------------------------------------------- virtual sites
// The place of a site is x1 + placeSite(...), where bead 0 is the site and beads 1 to 4 are its parents. a, b, c: vectors from parent 1 to parents 2, 3, 4.
// SiteN is a sum over its rows and has no function here: x1 + sum of weight (x - x1).
template<class R>
KIRA_HD Vec<R> placeSite(Kind kind, const float* p, Vec<R> a, Vec<R> b, Vec<R> c, bool& ok)
{
    const R u = R(p[0]), w = R(p[1]);
    if (kind == Kind::Site2) return u * a;
    if (kind == Kind::Site3) return fused(u, a, w * b);
    if (kind == Kind::Site3Out) return fused(R(p[2]), cross(a, b), fused(u, a, w * b));
    if (kind == Kind::Site2FD)
    {
        const R l = dot(a, a);
        ok = ok && l > R(0);
        return (u * inverseRoot(l)) * a;
    }
    if (kind == Kind::Site4FDN)
    {
        const Vec<R> m = cross(fused(u, b, -a), fused(w, c, -a));
        const R      l = dot(m, m);
        ok = ok && l > R(0);
        return (R(p[2]) * inverseRoot(l)) * m;
    }
    const Vec<R> jk = b - a;
    if (kind == Kind::Site3FD)
    {
        const Vec<R> t = fused(u, jk, a);
        const R      l = dot(t, t);
        ok = ok && l > R(0);
        return (w * inverseRoot(l)) * t;
    }
    // Site3FAD
    const R      l = dot(a, a);
    const Vec<R> q = fused(-(dot(a, jk) / l), a, jk);
    const R      m = dot(q, q);
    ok = ok && l > R(0) && m > R(0);
    return fused(u * inverseRoot(l), a, (w * inverseRoot(m)) * q);
}
// Force F on the site to forces on parents 1 to 4: the transposed derivative of placeSite. The sum of the four is F.
template<class R>
KIRA_HD void spreadSite(Kind kind, const float* p, Vec<R> a, Vec<R> b, Vec<R> c, Vec<R> F, Vec<R> (&f)[4])
{
    const R      u = R(p[0]), w = R(p[1]);
    const Vec<R> none{ R(0), R(0), R(0) };
    f[1] = f[2] = f[3] = none;
    if (kind == Kind::Site2) f[1] = u * F;
    else if (kind == Kind::Site3) f[1] = u * F, f[2] = w * F;
    else if (kind == Kind::Site3Out) f[1] = fused(u, F, R(p[2]) * cross(b, F)), f[2] = fused(w, F, R(p[2]) * cross(F, a));
    else if (kind == Kind::Site2FD)
    {
        const R l = dot(a, a);
        f[1] = (u * inverseRoot(l)) * fused(-(dot(F, a) / l), a, F);
    }
    else if (kind == Kind::Site4FDN)
    {
        const Vec<R> ra = fused(u, b, -a), rb = fused(w, c, -a), m = cross(ra, rb);
        const R      l = dot(m, m);
        const Vec<R> h = (R(p[2]) * inverseRoot(l)) * fused(-(dot(F, m) / l), m, F), ga = cross(rb, h), gb = cross(h, ra);
        f[2] = u * ga, f[3] = w * gb, f[1] = -(ga + gb);
    }
    else if (kind == Kind::Site3FD)
    {
        const Vec<R> t = fused(u, b - a, a);
        const R      l = dot(t, t);
        const Vec<R> h = (w * inverseRoot(l)) * fused(-(dot(F, t) / l), t, F);
        f[1] = (R(1) - u) * h, f[2] = u * h;
    }
    else // Site3FAD: s = u a / |a| + w q / |q|, q = jk - e a, e = a.jk / a.a
    {
        const Vec<R> jk = b - a;
        const R      l = dot(a, a), e = dot(a, jk) / l;
        const Vec<R> q = fused(-e, a, jk);
        const R      m = dot(q, q), along = dot(F, a) / l, g = w * inverseRoot(m);
        const Vec<R> G  = fused(-(dot(F, q) / m), q, F);
        const Vec<R> dA = fused(u * inverseRoot(l), fused(-along, a, F), -(g * fused(e, G, along * fused(-e, a, q)))), dJk = g * fused(-along, a, G);
        f[1] = dA - dJk, f[2] = dJk;
    }
    f[0] = F - f[1] - f[2] - f[3];
}
// Velocity of the site relative to parent 1; va, vb, vc: velocities of parents 2 to 4 relative to parent 1
template<class R>
KIRA_HD Vec<R> siteVelocity(Kind kind, const float* p, Vec<R> a, Vec<R> b, Vec<R> c, Vec<R> va, Vec<R> vb, Vec<R> vc)
{
    const R u = R(p[0]), w = R(p[1]);
    if (kind == Kind::Site2) return u * va;
    if (kind == Kind::Site3) return fused(u, va, w * vb);
    if (kind == Kind::Site3Out) return fused(R(p[2]), cross(va, b) + cross(a, vb), fused(u, va, w * vb));
    const auto turned = [](R length, Vec<R> t, Vec<R> vt) { // time derivative of length t / |t|
        const R l = dot(t, t);
        return (length * inverseRoot(l)) * fused(-(dot(t, vt) / l), t, vt);
    };
    if (kind == Kind::Site2FD) return turned(u, a, va);
    if (kind == Kind::Site3FD) return turned(w, fused(u, b - a, a), fused(u, vb - va, va));
    if (kind == Kind::Site4FDN)
    {
        const Vec<R> ra = fused(u, b, -a), rb = fused(w, c, -a), vra = fused(u, vb, -va), vrb = fused(w, vc, -va);
        return turned(R(p[2]), cross(ra, rb), cross(vra, rb) + cross(ra, vrb));
    }
    const Vec<R> jk = b - a, vjk = vb - va;
    const R      l = dot(a, a), e = dot(a, jk) / l, ve = (dot(va, jk) + dot(a, vjk)) / l - R(2) * e * dot(a, va) / l;
    return turned(u, a, va) + turned(w, fused(-e, a, jk), fused(-ve, a, fused(-e, va, vjk)));
}

} // namespace kira
} // namespace v79
} // namespace gmx5x

#endif // GMX5X_KIRA_V79_PHYSICS_HPP
