// AA-v3: all bonded terms of CHARMM, AMBER and OPLS (KIRA). Contract: docs/AA_V3_INTERFACE_CONTRACT.md, sections 4 to 6.
//
//   term                                    evaluator                                energy
//   bonds, type 1                           aaEvalHarmBond (sealed)                  kEnerBond
//   angles, type 1                          aaEvalHarmAngle (sealed)                 kEnerAngle
//   Urey-Bradley angles, type 5             aaEvalUreyBradley                        kExtraUreyBradley
//   periodic dihedrals, types 1, 9 and 4    aaEvalPeriodicDih (sealed), aaEvalTorsion    kEnerDihProp, kEnerDihImp
//   Ryckaert-Bellemans, types 3 and 5       aaEvalRyckaertBellemans, aaEvalTorsion   kExtraRyckaert
//   impropers, type 2                       aaEvalImproper                           kExtraImproper
//   dihedral restraints                     aaEvalImproper                           kExtraDihRes
//   CMAP                                    aaEvalCmap                               kExtraCmap
//   1-4 pairs                               aaEvalPair14 (sealed)                    kEnerLj14, kEnerCoul14
//   position restraints                     aaEvalPosRes                             kExtraPosRes
//
// What the kernel does differently from a loop over the lists of AaSystem, without changing a sum:
//   - Dihedrals on the same four atoms (CHARMM and AMBER have up to six) become one torsion: sum of A[n] cos(n phi) + B[n] sin(n phi).
//     A Ryckaert-Bellemans polynomial has this form too. phi itself isn't needed, cos(phi) and sin(phi) follow from the cross products.
//   - The 1-4 pair between the ends of a torsion is computed by the thread of that torsion. Both save atomic additions, which are the cost here.
#ifndef GMX5X_AA_V3_BONDED_FF_CUH
#define GMX5X_AA_V3_BONDED_FF_CUH

#include "aa_v3_block_sum.cuh"
#include "aa_v3_types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace gmx5x
{
namespace aa
{
namespace v3
{

// -------------------------------------------------------------------------------------------------------- evaluators
// Harmonic angle plus a spring between its ends: V = kt / 2 (theta - th0)^2 + kub / 2 (r_ik - r13)^2
template<bool CalcEV>
AA_HD void aaEvalUreyBradley(const AaUreyBradley& a,
                             float3               xi,
                             float3               xj,
                             float3               xk,
                             float3               box,
                             float3               invBox,
                             float3&              fi,
                             float3&              fj,
                             float3&              fk,
                             double&              eUreyBradley,
                             double               vir[6])
{
    const AaHarmAngle angle{ a.i, a.j, a.k, a.th0Rad, a.kt };
    aaEvalHarmAngle<CalcEV>(angle, xi, xj, xk, box, invBox, fi, fj, fk, eUreyBradley, vir);

    const float3 dr   = aaMinImage(xi, xk, box, invBox);
    const float  r2   = aaDot(dr, dr);
    const float  invR = aaRsqrtf(r2);
    const float  diff = r2 * invR - a.r13;
    const float  s    = -a.kub * diff * invR;
    const float3 f    = make_float3(s * dr.x, s * dr.y, s * dr.z);
    fi                = make_float3(fi.x + f.x, fi.y + f.y, fi.z + f.z);
    fk                = make_float3(fk.x - f.x, fk.y - f.y, fk.z - f.z);
    if (CalcEV)
    {
        eUreyBradley += 0.5 * double(a.kub) * double(diff) * double(diff);
        aaAccumVirPair(vir, dr, f);
    }
}

// cos(phi) and sin(phi) from the cross products. A straight dihedral has phi = 0, as in aaDihGeometry and in stock.
AA_HD void aaDihCosSin(const AaDihGeom& g, float& c, float& s)
{
    if (g.straight)
    {
        c = 1.0f;
        s = 0.0f;
        return;
    }
    const float inv = aaRsqrtf(g.m2) * aaRsqrtf(g.n2);
    c               = aaDot(g.m, g.n) * inv;
    s               = g.rkjLen * aaDot(g.rij, g.n) * inv;
}

// V = sum of c[n] cos^n(phi - 180 degrees), n = 0 to 5
template<bool CalcEV>
AA_HD void aaEvalRyckaertBellemans(const AaRyckaertBellemans& d,
                                   float3                     xi,
                                   float3                     xj,
                                   float3                     xk,
                                   float3                     xl,
                                   float3                     box,
                                   float3                     invBox,
                                   float3&                    fi,
                                   float3&                    fj,
                                   float3&                    fk,
                                   float3&                    fl,
                                   double&                    eRyckaert,
                                   double                     vir[6])
{
    const AaDihGeom g = aaDihGeometry(xi, xj, xk, xl, box, invBox);
    float           c, s;
    aaDihCosSin(g, c, s);
    const float x = -c; // cos(phi - 180 degrees), and d(x)/d(phi) = sin(phi)
    float       v = d.c[5], dv = 0.0f;
    for (int n = 4; n >= 0; --n)
    {
        dv = fmaf(dv, x, v);
        v  = fmaf(v, x, d.c[n]);
    }
    aaDihForces<CalcEV>(g, dv * s, fi, fj, fk, fl, vir);
    if (CalcEV) eRyckaert += double(v);
}

// All dihedrals on the same four atoms: V = v0 + sum over n = 1 to 6 of A[n] cos(n phi) + B[n] sin(n phi).
constexpr int kMaxMultiplicity = 6;
struct AaTorsionType
{
    float4 cosA; //  n A[n] for n = 1 to 4
    float4 cosB; //  n A[n] for n = 5 and 6 | v0 | 1: there are sine terms (phases other than 0 and 180 degrees)
    float4 sinA; //  n B[n] for n = 1 to 4
    float4 sinB; //  n B[n] for n = 5 and 6 | 0 | 0
};

// b1 and b2 of Clenshaw's recurrence for a[1..6]: sum of a[n] cos(n phi) = c b1 - b2 and sum of a[n] sin(n phi) = s b1.
AA_HD void aaClenshaw6(float a1, float a2, float a3, float a4, float a5, float a6, float c, float& b1, float& b2)
{
    const float c2 = c + c;
    const float b6 = a6;
    const float b5 = fmaf(c2, b6, a5);
    const float b4 = fmaf(c2, b5, a4 - b6);
    const float b3 = fmaf(c2, b4, a3 - b5);
    b2             = fmaf(c2, b3, a2 - b4);
    b1             = fmaf(c2, b2, a1 - b3);
}

template<bool CalcEV>
AA_HD void aaEvalTorsion(const AaTorsionType& t,
                         float3               xi,
                         float3               xj,
                         float3               xk,
                         float3               xl,
                         float3               box,
                         float3               invBox,
                         float3&              fi,
                         float3&              fj,
                         float3&              fk,
                         float3&              fl,
                         double&              energy,
                         double               vir[6])
{
    const AaDihGeom g = aaDihGeometry(xi, xj, xk, xl, box, invBox);
    float           c, s, b1, b2;
    aaDihCosSin(g, c, s);
    // dV/dphi = sum of -n A[n] sin(n phi) + n B[n] cos(n phi)
    aaClenshaw6(t.cosA.x, t.cosA.y, t.cosA.z, t.cosA.w, t.cosB.x, t.cosB.y, c, b1, b2);
    float      dVdphi = -s * b1;
    const bool sine   = t.cosB.w != 0.0f;
    if (sine)
    {
        aaClenshaw6(t.sinA.x, t.sinA.y, t.sinA.z, t.sinA.w, t.sinB.x, t.sinB.y, c, b1, b2);
        dVdphi += c * b1 - b2;
    }
    aaDihForces<CalcEV>(g, dVdphi, fi, fj, fk, fl, vir);
    if (CalcEV)
    {
        constexpr float third = 1.0f / 3.0f, sixth = 1.0f / 6.0f;
        aaClenshaw6(t.cosA.x, 0.5f * t.cosA.y, third * t.cosA.z, 0.25f * t.cosA.w, 0.2f * t.cosB.x, sixth * t.cosB.y, c, b1, b2);
        energy += double(t.cosB.z) + double(c * b1 - b2);
        if (sine)
        {
            aaClenshaw6(t.sinA.x, 0.5f * t.sinA.y, third * t.sinA.z, 0.25f * t.sinA.w, 0.2f * t.sinB.x, sixth * t.sinB.y, c, b1, b2);
            energy += double(s * b1);
        }
    }
}

// Cell of a CMAP table and the place inside it. phi and psi lie in [-pi, pi].
AA_HD int aaCmapCellOf(float phi, float psi, float& t, float& u)
{
    constexpr float pi     = 3.14159265358979f;
    constexpr float perRad = float(kCmapGrid / 6.28318530717958647692);
    const float     x = (phi + pi) * perRad, y = (psi + pi) * perRad;
    const int       p = x > 0.0f ? (x < float(kCmapGrid) ? int(x) : kCmapGrid - 1) : 0; // NaN gives 0
    const int       q = y > 0.0f ? (y < float(kCmapGrid) ? int(y) : kCmapGrid - 1) : 0;
    t                 = x - float(p);
    u                 = y - float(q);
    return p * kCmapGrid + q;
}

// V and its derivatives by t and u; row[m] holds the coefficients of t^m u^0 to t^m u^3.
AA_HD void aaCmapPolynomial(const float4 row[4], float t, float u, float& v, float& dvdt, float& dvdu)
{
    v = dvdt = dvdu = 0.0f;
#ifdef __CUDA_ARCH__
#    pragma unroll
#endif
    for (int m = 3; m >= 0; --m)
    {
        const float4 r  = row[m];
        const float  a  = fmaf(fmaf(fmaf(r.w, u, r.z), u, r.y), u, r.x);
        const float  da = fmaf(fmaf(3.0f * r.w, u, 2.0f * r.z), u, r.y);
        dvdt            = fmaf(dvdt, t, v);
        v               = fmaf(v, t, a);
        dvdu            = fmaf(dvdu, t, da);
    }
}

// Correction map over phi (atoms 0 to 3) and psi (atoms 1 to 4); `cells` starts at the first cell of the term's table.
template<bool CalcEV>
AA_HD void aaEvalCmap(const AaCmapCell* cells,
                      const float3      x[5],
                      float3            box,
                      float3            invBox,
                      float3            f[5],
                      double&           eCmap,
                      double            vir[6])
{
    const AaDihGeom g1 = aaDihGeometry(x[0], x[1], x[2], x[3], box, invBox);
    const AaDihGeom g2 = aaDihGeometry(x[1], x[2], x[3], x[4], box, invBox);
    float           t, u, v, dvdt, dvdu;
    const float*    c = cells[aaCmapCellOf(g1.phi, g2.phi, t, u)].c;
    const float4    row[4] = { make_float4(c[0], c[1], c[2], c[3]),
                               make_float4(c[4], c[5], c[6], c[7]),
                               make_float4(c[8], c[9], c[10], c[11]),
                               make_float4(c[12], c[13], c[14], c[15]) };
    aaCmapPolynomial(row, t, u, v, dvdt, dvdu);

    constexpr float perRad = float(kCmapGrid / 6.28318530717958647692);
    float3          a[4], b[4];
    aaDihForces<CalcEV>(g1, dvdt * perRad, a[0], a[1], a[2], a[3], vir);
    aaDihForces<CalcEV>(g2, dvdu * perRad, b[0], b[1], b[2], b[3], vir);
    f[0] = a[0];
    f[1] = make_float3(a[1].x + b[0].x, a[1].y + b[0].y, a[1].z + b[0].z);
    f[2] = make_float3(a[2].x + b[1].x, a[2].y + b[1].y, a[2].z + b[1].z);
    f[3] = make_float3(a[3].x + b[2].x, a[3].y + b[2].y, a[3].z + b[2].z);
    f[4] = b[3];
    if (CalcEV) eCmap += double(v);
}

// V = k / 2 (|d| - width)^2 for |d| > width and 0 inside, with d = phi - phi0 from -180 to 180 degrees. An improper of type 2 has width 0.
struct alignas(16) AaImproperRow
{
    int   i, j, k, l;
    float phi0, width, kd, unused; // rad, rad, kJ/(mol rad^2)
};
template<bool CalcEV>
AA_HD void aaEvalImproper(const AaImproperRow& d,
                          float3               xi,
                          float3               xj,
                          float3               xk,
                          float3               xl,
                          float3               box,
                          float3               invBox,
                          float3&              fi,
                          float3&              fj,
                          float3&              fk,
                          float3&              fl,
                          double&              energy,
                          double               vir[6])
{
    constexpr float twoPi = 6.2831853071795865f;
    const AaDihGeom g     = aaDihGeometry(xi, xj, xk, xl, box, invBox);
    float           dphi  = g.phi - d.phi0;
    dphi -= twoPi * aaRintf(dphi / twoPi);
    const float over = dphi > d.width ? dphi - d.width : dphi < -d.width ? dphi + d.width : 0.0f * dphi; // NaN stays NaN
    aaDihForces<CalcEV>(g, d.kd * over, fi, fj, fk, fl, vir);
    if (CalcEV) energy += 0.5 * double(d.kd) * double(over) * double(over);
}

// Brings two atoms at different edges of the box together: the one with the larger coordinate moves down by the length of the box, which FP32 does
// without rounding. aaMinImage moves the first one, whichever that is; just above 0 it is rounded like a number of the size of the box then, which is
// 0.3 kJ/(mol nm) for a C=O bond in a box of 8 nm. Found by OPUS. Only bonds are so stiff that it matters.
AA_HD void aaTogether(float3& a, float3& b, float3 box, float3 invBox)
{
    const float3 s = make_float3(aaRintf((a.x - b.x) * invBox.x) * box.x, aaRintf((a.y - b.y) * invBox.y) * box.y, aaRintf((a.z - b.z) * invBox.z) * box.z);
    a              = make_float3(a.x - fmaxf(s.x, 0.0f), a.y - fmaxf(s.y, 0.0f), a.z - fmaxf(s.z, 0.0f));
    b              = make_float3(b.x + fminf(s.x, 0.0f), b.y + fminf(s.y, 0.0f), b.z + fminf(s.z, 0.0f));
}

// V = sum over d of k[d] / 2 dx[d]^2 with dx = x - (x0 + frac * box), nearest image. x0 stays where it is when the box changes, so it counts in the
// virial as in stock: Xi_dd = -1/2 (dx + x0) f. The part frac * box moves with the box.
AA_HD float3 aaPosResShift(const AaPosRes& r, float3 x, float3 box, float3 invBox)
{
    return aaMinImage(x, make_float3(fmaf(r.frac[0], box.x, r.x0[0]), fmaf(r.frac[1], box.y, r.x0[1]), fmaf(r.frac[2], box.z, r.x0[2])), box, invBox);
}
template<bool CalcEV>
AA_HD void aaEvalPosRes(const AaPosRes& r, float3 x, float3 box, float3 invBox, float3& f, double& ePosRes, double vir[6])
{
    const float3 dx = aaPosResShift(r, x, box, invBox);
    f               = make_float3(-r.k[0] * dx.x, -r.k[1] * dx.y, -r.k[2] * dx.z);
    if (CalcEV)
    {
        ePosRes -= 0.5 * (double(f.x) * double(dx.x) + double(f.y) * double(dx.y) + double(f.z) * double(dx.z));
        vir[0] -= 0.5 * (double(dx.x) + double(r.x0[0])) * double(f.x);
        vir[1] -= 0.5 * (double(dx.y) + double(r.x0[1])) * double(f.y);
        vir[2] -= 0.5 * (double(dx.z) + double(r.x0[2])) * double(f.z);
    }
}

// ------------------------------------------------------------------------------------------- the terms as the kernel reads them
// Terms of one kind lie together and every kind starts with a new warp, so all lanes of a warp run the same evaluator.
enum BondedKind : int
{
    kKindBond          = 0,
    kKindAngle         = 1,
    kKindUreyBradley   = 2,
    kKindProper        = 3, // torsions, one kind per energy
    kKindPerImproper   = 4,
    kKindRyckaert      = 5,
    kKindHarmImproper  = 6,
    kKindDihRes        = 7,
    kKindCmap          = 8,
    kKindPair          = 9, // 1-4 pairs that are not the ends of a torsion
    kKindPosRes        = 10,
    kBondedKinds       = 11,
};
struct alignas(16) AaAngleRow
{
    int i, j, k, type; // type: th0 (rad), kt, r13, kub
};
struct alignas(16) AaTorsionRow
{
    int   i, j, k, l;
    int   type;
    float c6, c12, qq; // 1-4 pair of the atoms i and l, 0 if there is none
};
struct AaBondedRowsV3
{
    int first[kBondedKinds + 1]; // first row of a kind, multiples of 32; the last entry is the number of rows
    int count[kBondedKinds];
};

struct AaBondedPlan
{
    AaBondedRowsV3              rows{};
    std::vector<AaHarmBond>     bonds;
    std::vector<AaAngleRow>     angles;       // type 1, then Urey-Bradley
    std::vector<float4>         angleTypes;
    std::vector<AaTorsionRow>   torsions;     // proper, periodic improper, Ryckaert-Bellemans
    std::vector<AaTorsionType>  torsionTypes;
    std::vector<AaImproperRow>  impropers;    // type 2, then dihedral restraints
    std::vector<AaCmap>         cmaps;
    std::vector<AaCmapCell>     cmapCells;
    std::vector<AaPair14>       pairs;
    std::vector<AaPosRes>       posres;
};

// A[n] and B[n] of one or more dihedrals in FP64.
struct AaHarmonics
{
    double a[kMaxMultiplicity + 1] = {}, b[kMaxMultiplicity + 1] = {}; // [0]: constant, unused
    double size = 0.0;                                                 // sum of |k|, the scale for rounding

    // k (1 + cos(n phi - phase))
    void addPeriodic(int n, double phase, double k)
    {
        if (n < 0) n = -n, phase = -phase; // cos(-n phi - phase) = cos(n phi + phase)
        if (n > kMaxMultiplicity) throw std::runtime_error("dihedral with multiplicity " + std::to_string(n) + ": at most 6 is possible");
        a[0] += k;
        size += std::fabs(k);
        a[n] += k * std::cos(phase);
        if (n > 0) b[n] += k * std::sin(phase);
    }
    // sum of c[n] cos^n(phi - 180 degrees), with cos^n x = 2^-n sum over j of binomial(n, j) cos((n - 2 j) x)
    void addRyckaert(const float c[6])
    {
        for (int n = 0; n <= 5; ++n)
        {
            size += std::fabs(double(c[n]));
            double choose = 1.0;
            for (int j = 0; j <= n; ++j)
            {
                const double part = double(c[n]) * (n % 2 ? -1.0 : 1.0) * choose / double(1 << n);
                a[std::abs(n - 2 * j)] += part;
                choose = choose * double(n - j) / double(j + 1);
            }
        }
    }
    AaTorsionType pack() const
    {
        // A phase of 180 degrees in FP32 leaves a sine part of 1e-7, which is rounding.
        double sine = 0.0;
        for (int n = 1; n <= kMaxMultiplicity; ++n) sine = std::max(sine, std::fabs(b[n]));
        const bool   keep = sine > 4e-7 * size;
        const auto   A    = [&](int n) { return float(n * a[n]); };
        const auto   B    = [&](int n) { return keep ? float(n * b[n]) : 0.0f; };
        AaTorsionType t{};
        t.cosA = make_float4(A(1), A(2), A(3), A(4));
        t.cosB = make_float4(A(5), A(6), float(a[0]), keep ? 1.0f : 0.0f);
        t.sinA = make_float4(B(1), B(2), B(3), B(4));
        t.sinB = make_float4(B(5), B(6), 0.0f, 0.0f);
        return t;
    }
    bool flat() const // no force and no energy
    {
        double sum = std::fabs(a[0]);
        for (int n = 1; n <= kMaxMultiplicity; ++n) sum += std::fabs(a[n]) + std::fabs(b[n]);
        return sum == 0.0;
    }
};

inline AaBondedPlan aaPlanBonded(const AaSystem& s)
{
    AaBondedPlan p;
    p.bonds     = s.bonds;
    p.cmaps     = s.cmaps;
    p.cmapCells = s.cmapCells;
    p.posres    = s.posres;

    p.impropers.reserve(s.impropers.size() + s.dihres.size());
    for (const AaHarmImproper& d : s.impropers) p.impropers.push_back({ d.i, d.j, d.k, d.l, d.xi0Rad, 0.0f, d.kxi, 0.0f });
    for (const AaDihRes& d : s.dihres) p.impropers.push_back({ d.i, d.j, d.k, d.l, d.phi0Rad, d.dphiRad, d.kd, 0.0f });

    // angles with a table of their parameters
    std::map<std::array<float, 4>, int> angleTypes;
    const auto                          angleType = [&](float th0, float kt, float r13, float kub) {
        const auto [it, isNew] = angleTypes.try_emplace({ th0, kt, r13, kub }, int(p.angleTypes.size()));
        if (isNew) p.angleTypes.push_back(make_float4(th0, kt, r13, kub));
        return it->second;
    };
    p.angles.reserve(s.angles.size() + s.ureyBradleys.size());
    for (const AaHarmAngle& a : s.angles) p.angles.push_back({ a.i, a.j, a.k, angleType(a.th0Rad, a.kt, 0.0f, 0.0f) });
    for (const AaUreyBradley& a : s.ureyBradleys) p.angles.push_back({ a.i, a.j, a.k, angleType(a.th0Rad, a.kt, a.r13, a.kub) });

    // dihedrals, sorted by energy and atoms; i-j-k-l and l-k-j-i are the same angle
    struct Dih
    {
        int kind, i, j, k, l, source;
    };
    const auto turned = [](int kind, int i, int j, int k, int l, int source) {
        return i <= l ? Dih{ kind, i, j, k, l, source } : Dih{ kind, l, k, j, i, source };
    };
    std::vector<Dih> dihs;
    dihs.reserve(s.dihedrals.size() + s.ryckaerts.size());
    for (size_t n = 0; n < s.dihedrals.size(); ++n)
    {
        const AaPeriodicDih& d = s.dihedrals[n];
        dihs.push_back(turned(d.isImproper ? kKindPerImproper : kKindProper, d.i, d.j, d.k, d.l, int(n)));
    }
    for (size_t n = 0; n < s.ryckaerts.size(); ++n)
    {
        const AaRyckaertBellemans& d = s.ryckaerts[n];
        dihs.push_back(turned(kKindRyckaert, d.i, d.j, d.k, d.l, int(n)));
    }
    const auto same = [](const Dih& a, const Dih& b) {
        return a.kind == b.kind && a.i == b.i && a.j == b.j && a.k == b.k && a.l == b.l;
    };
    std::sort(dihs.begin(), dihs.end(), [](const Dih& a, const Dih& b) {
        return std::array<int, 6>{ a.kind, a.i, a.j, a.k, a.l, a.source } < std::array<int, 6>{ b.kind, b.i, b.j, b.k, b.l, b.source };
    });

    // 1-4 pairs by their ends
    struct Ends
    {
        int  i, l, source;
        bool taken;
    };
    std::vector<Ends> ends;
    ends.reserve(s.pairs14.size());
    for (size_t n = 0; n < s.pairs14.size(); ++n)
    {
        const AaPair14& q = s.pairs14[n];
        ends.push_back({ std::min(q.i, q.j), std::max(q.i, q.j), int(n), false });
    }
    const auto before = [](const Ends& a, const Ends& b) {
        return a.i != b.i ? a.i < b.i : a.l != b.l ? a.l < b.l : a.source < b.source;
    };
    std::sort(ends.begin(), ends.end(), before);

    int                                 perKind[kBondedKinds] = {};
    std::map<std::array<float, 16>, int> torsionTypes;
    for (size_t n = 0; n < dihs.size();)
    {
        const Dih&  d = dihs[n];
        AaHarmonics h;
        size_t      m = n;
        for (; m < dihs.size() && same(dihs[m], d); ++m)
        {
            if (d.kind == kKindRyckaert) h.addRyckaert(s.ryckaerts[dihs[m].source].c);
            else
            {
                const AaPeriodicDih& q = s.dihedrals[dihs[m].source];
                h.addPeriodic(q.mult, double(q.phi0Rad), double(q.kd));
            }
        }
        AaTorsionRow row{ d.i, d.j, d.k, d.l, 0, 0.0f, 0.0f, 0.0f };
        bool         paired = false;
        auto         it     = std::lower_bound(ends.begin(), ends.end(), Ends{ d.i, d.l, -1, false }, before);
        while (it != ends.end() && it->i == d.i && it->l == d.l && it->taken) ++it;
        if (it != ends.end() && it->i == d.i && it->l == d.l)
        {
            const AaPair14& q = s.pairs14[it->source];
            row.c6 = q.c6_14, row.c12 = q.c12_14, row.qq = q.qq_14;
            it->taken = paired = true;
        }
        if (paired || !h.flat())
        {
            const AaTorsionType   t = h.pack();
            std::array<float, 16> key{ t.cosA.x, t.cosA.y, t.cosA.z, t.cosA.w, t.cosB.x, t.cosB.y, t.cosB.z, t.cosB.w,
                                       t.sinA.x, t.sinA.y, t.sinA.z, t.sinA.w, t.sinB.x, t.sinB.y, t.sinB.z, t.sinB.w };
            const auto [type, isNew] = torsionTypes.try_emplace(key, int(p.torsionTypes.size()));
            if (isNew) p.torsionTypes.push_back(t);
            row.type = type->second;
            p.torsions.push_back(row);
            ++perKind[d.kind];
        }
        n = m;
    }
    for (const Ends& e : ends)
    {
        if (!e.taken) p.pairs.push_back(s.pairs14[e.source]);
    }

    perKind[kKindBond]         = int(p.bonds.size());
    perKind[kKindAngle]        = int(s.angles.size());
    perKind[kKindUreyBradley]  = int(s.ureyBradleys.size());
    perKind[kKindHarmImproper] = int(s.impropers.size());
    perKind[kKindDihRes]       = int(s.dihres.size());
    perKind[kKindCmap]         = int(p.cmaps.size());
    perKind[kKindPair]         = int(p.pairs.size());
    perKind[kKindPosRes]       = int(p.posres.size());
    for (int k = 0; k < kBondedKinds; ++k)
    {
        p.rows.count[k]     = perKind[k];
        p.rows.first[k + 1] = p.rows.first[k] + ((perKind[k] + 31) & ~31);
    }
    return p;
}

// Place of row n of a kind in AaBondedPlan::torsions, AaBondedPlan::angles and AaBondedPlan::impropers.
AA_HD int aaTorsionPlace(const AaBondedRowsV3& r, int kind, int n)
{
    return n + (kind > kKindProper ? r.count[kKindProper] : 0) + (kind > kKindPerImproper ? r.count[kKindPerImproper] : 0);
}
AA_HD int aaAnglePlace(const AaBondedRowsV3& r, int kind, int n) { return n + (kind == kKindUreyBradley ? r.count[kKindAngle] : 0); }
AA_HD int aaImproperPlace(const AaBondedRowsV3& r, int kind, int n) { return n + (kind == kKindDihRes ? r.count[kKindHarmImproper] : 0); }

// The plan on the host, as the kernel does it. For tests and as the reference of the device kernel.
inline void aaBondedOnHost(const AaBondedPlan&  p,
                           const float4*        xq,
                           const AaBoxState&    box,
                           bool                 calcEV,
                           std::vector<float4>& f,
                           AaAccumulatorsV3&    acc)
{
    const auto at  = [&](int a) { return make_float3(xq[a].x, xq[a].y, xq[a].z); };
    const auto add = [&](int a, float3 g) { f[a].x += g.x, f[a].y += g.y, f[a].z += g.z; };
    double*    vir = acc.base.virialForce;
    double     unused[6] = {};
    if (!calcEV) vir = unused;
    double       off       = 0.0;
    const auto   slot      = [&](double& e) -> double& { return calcEV ? e : off; };
    const float3 L = box.box, iL = box.invBox;
    float3       fi, fj, fk, fl;
    for (const AaHarmBond& b : p.bonds)
    {
        float3 xi = at(b.i), xj = at(b.j);
        aaTogether(xi, xj, L, iL);
        aaEvalHarmBond<true>(b, xi, xj, L, iL, fi, fj, slot(acc.base.energy[kEnerBond]), vir);
        add(b.i, fi), add(b.j, fj);
    }
    for (int kind = kKindAngle; kind <= kKindUreyBradley; ++kind)
    {
        for (int n = 0; n < p.rows.count[kind]; ++n)
        {
            const AaAngleRow    r = p.angles[aaAnglePlace(p.rows, kind, n)];
            const float4        t = p.angleTypes[r.type];
            const AaUreyBradley a{ r.i, r.j, r.k, t.x, t.y, t.z, t.w };
            if (kind == kKindAngle)
                aaEvalHarmAngle<true>({ r.i, r.j, r.k, t.x, t.y }, at(r.i), at(r.j), at(r.k), L, iL, fi, fj, fk, slot(acc.base.energy[kEnerAngle]), vir);
            else
                aaEvalUreyBradley<true>(a, at(r.i), at(r.j), at(r.k), L, iL, fi, fj, fk, slot(acc.extra[kExtraUreyBradley]), vir);
            add(r.i, fi), add(r.j, fj), add(r.k, fk);
        }
    }
    for (int kind = kKindProper; kind <= kKindRyckaert; ++kind)
    {
        double& e = kind == kKindProper ? acc.base.energy[kEnerDihProp] : kind == kKindPerImproper ? acc.base.energy[kEnerDihImp] : acc.extra[kExtraRyckaert];
        for (int n = 0; n < p.rows.count[kind]; ++n)
        {
            const AaTorsionRow r = p.torsions[aaTorsionPlace(p.rows, kind, n)];
            aaEvalTorsion<true>(p.torsionTypes[r.type], at(r.i), at(r.j), at(r.k), at(r.l), L, iL, fi, fj, fk, fl, slot(e), vir);
            add(r.i, fi), add(r.j, fj), add(r.k, fk), add(r.l, fl);
            aaEvalPair14<true>({ r.i, r.l, r.c6, r.c12, r.qq }, at(r.i), at(r.l), L, iL, fi, fl,
                               slot(acc.base.energy[kEnerLj14]), slot(acc.base.energy[kEnerCoul14]), vir);
            add(r.i, fi), add(r.l, fl);
        }
    }
    for (size_t n = 0; n < p.impropers.size(); ++n)
    {
        const AaImproperRow& d = p.impropers[n];
        double&              e = acc.extra[int(n) < p.rows.count[kKindHarmImproper] ? kExtraImproper : kExtraDihRes];
        aaEvalImproper<true>(d, at(d.i), at(d.j), at(d.k), at(d.l), L, iL, fi, fj, fk, fl, slot(e), vir);
        add(d.i, fi), add(d.j, fj), add(d.k, fk), add(d.l, fl);
    }
    for (const AaCmap& c : p.cmaps)
    {
        float3 x[5], g[5];
        for (int n = 0; n < 5; ++n) x[n] = at(c.a[n]);
        aaEvalCmap<true>(&p.cmapCells[size_t(c.table) * kCmapGrid * kCmapGrid], x, L, iL, g, slot(acc.extra[kExtraCmap]), vir);
        for (int n = 0; n < 5; ++n) add(c.a[n], g[n]);
    }
    for (const AaPair14& q : p.pairs)
    {
        aaEvalPair14<true>(q, at(q.i), at(q.j), L, iL, fi, fj, slot(acc.base.energy[kEnerLj14]), slot(acc.base.energy[kEnerCoul14]), vir);
        add(q.i, fi), add(q.j, fj);
    }
    for (const AaPosRes& r : p.posres)
    {
        aaEvalPosRes<true>(r, at(r.i), L, iL, fi, slot(acc.extra[kExtraPosRes]), vir);
        add(r.i, fi);
    }
}

// -------------------------------------------------------------------------------------------------------- the launch
constexpr AaLaunchInfo kBondedLaunches[] = {
    { "bonded", kBufSolX | kBufBox, kBufSolFNb | kBufAcc, 0, kEveryStep },
};

template<class T>
size_t aaBytes(const std::vector<T>& v)
{
    return v.size() * sizeof(T);
}
inline size_t aaBondedDeviceBytes(const AaBondedPlan& p)
{
    return aaBytes(p.bonds) + aaBytes(p.angles) + aaBytes(p.angleTypes) + aaBytes(p.torsions) + aaBytes(p.torsionTypes) + aaBytes(p.impropers)
           + aaBytes(p.cmaps) + aaBytes(p.cmapCells) + aaBytes(p.pairs) + aaBytes(p.posres);
}

struct AaBondedDev
{
    AaBondedRowsV3        rows{};
    const AaHarmBond*     d_bonds        = nullptr;
    const AaAngleRow*     d_angles       = nullptr;
    const float4*         d_angleTypes   = nullptr;
    const AaTorsionRow*   d_torsions     = nullptr;
    const AaTorsionType*  d_torsionTypes = nullptr;
    const AaImproperRow*  d_impropers    = nullptr;
    const AaCmap*         d_cmaps        = nullptr;
    const AaCmapCell*     d_cmapCells    = nullptr;
    const AaPair14*       d_pairs        = nullptr;
    const AaPosRes*       d_posres       = nullptr;
};

#ifdef __CUDACC__

// Adds the three energies of a kind that all 32 lanes have finished, and clears them.
AA_D void aaBookBonded(int kind, float (&e)[3], AaAccumulatorsV3* __restrict__ d_acc)
{
    double* first = kind == kKindBond           ? &d_acc->base.energy[kEnerBond]
                    : kind == kKindAngle        ? &d_acc->base.energy[kEnerAngle]
                    : kind == kKindUreyBradley  ? &d_acc->extra[kExtraUreyBradley]
                    : kind == kKindProper       ? &d_acc->base.energy[kEnerDihProp]
                    : kind == kKindPerImproper  ? &d_acc->base.energy[kEnerDihImp]
                    : kind == kKindRyckaert     ? &d_acc->extra[kExtraRyckaert]
                    : kind == kKindHarmImproper ? &d_acc->extra[kExtraImproper]
                    : kind == kKindDihRes       ? &d_acc->extra[kExtraDihRes]
                    : kind == kKindCmap         ? &d_acc->extra[kExtraCmap]
                                                : &d_acc->extra[kExtraPosRes];
#pragma unroll
    for (int n = 0; n < 3; ++n)
    {
        const float all = aaWarpSumF(e[n]);
        if ((threadIdx.x & 31) == 0 && all != 0.0f) aaAtomicAddDouble(n == 0 ? first : &d_acc->base.energy[n == 1 ? kEnerLj14 : kEnerCoul14], double(all));
        e[n] = 0.0f;
    }
}

// Block `block` of `blocks`, 128 threads each, one term per thread. Forces and energies are atomic sums, so this can run beside other force
// kernels. Uses no shared memory.
template<bool CalcEV>
AA_D void aaBondedV3Block(const int                      block,
                          const int                      blocks,
                          const AaSoluteArrays&          S,
                          const AaBondedDev&             B,
                          const AaBoxState* __restrict__ d_box,
                          AaAccumulatorsV3* __restrict__ d_acc)
{
    const float3 L = d_box->box, iL = d_box->invBox;
    const float3 zero = make_float3(0.0f, 0.0f, 0.0f);
    const auto   at   = [&](int atom) { const float4 v = S.xq[atom]; return make_float3(v.x, v.y, v.z); };
    float        e[3] = {}, vir[6] = {};
    int          kind = 0;
    for (int row = block * 128 + int(threadIdx.x); (row & ~31) < B.rows.first[kBondedKinds]; row += blocks * 128)
    {
        // the same for all lanes of a warp, because every kind starts with a new warp; lanes behind the last term idle
        int now = kind;
        while ((row & ~31) >= B.rows.first[now + 1]) ++now;
        if (CalcEV && now != kind) aaBookBonded(kind, e, d_acc);
        kind = now;

        const int  n    = row - B.rows.first[kind];
        const bool used = n < B.rows.count[kind];
        const int  safe = used ? n : 0;
        float3     fi = zero, fj = zero, fk = zero, fl = zero, fm = zero;
        float3     xi = zero, xj = zero, xk = zero, xl = zero, xm = zero;
        int        i = -1, j = -1, k = -1, l = -1;
        double     term[3] = {}, unused[6] = {}; // the virial comes from the forces below; what isn't used costs nothing
        if (kind == kKindBond)
        {
            const AaHarmBond b = B.d_bonds[safe];
            i = b.i, j = b.j;
            if (used)
            {
                xi = at(i), xj = at(j);
                aaTogether(xi, xj, L, iL);
                aaEvalHarmBond<CalcEV>(b, xi, xj, L, iL, fi, fj, term[0], unused);
            }
        }
        else if (kind <= kKindUreyBradley)
        {
            const AaAngleRow r = B.d_angles[aaAnglePlace(B.rows, kind, safe)];
            [[maybe_unused]] const float4 t = B.d_angleTypes[r.type]; // nvcc 12.2 misses the use inside braces
            i = r.i, j = r.j, k = r.k;
            if (used)
            {
                xi = at(i), xj = at(j), xk = at(k);
                if (kind == kKindAngle) aaEvalHarmAngle<CalcEV>({ i, j, k, t.x, t.y }, xi, xj, xk, L, iL, fi, fj, fk, term[0], unused);
                else aaEvalUreyBradley<CalcEV>({ i, j, k, t.x, t.y, t.z, t.w }, xi, xj, xk, L, iL, fi, fj, fk, term[0], unused);
            }
        }
        else if (kind <= kKindRyckaert)
        {
            const AaTorsionRow r = B.d_torsions[aaTorsionPlace(B.rows, kind, safe)];
            i = r.i, j = r.j, k = r.k, l = r.l;
            if (used)
            {
                xi = at(i), xl = at(l), xj = at(j), xk = at(k);
                aaEvalTorsion<CalcEV>(B.d_torsionTypes[r.type], xi, xj, xk, xl, L, iL, fi, fj, fk, fl, term[0], unused);
                float3 pi, pl;
                aaEvalPair14<CalcEV>({ i, l, r.c6, r.c12, r.qq }, xi, xl, L, iL, pi, pl, term[1], term[2], unused);
                fi = make_float3(fi.x + pi.x, fi.y + pi.y, fi.z + pi.z);
                fl = make_float3(fl.x + pl.x, fl.y + pl.y, fl.z + pl.z);
            }
        }
        else if (kind <= kKindDihRes)
        {
            const AaImproperRow d = B.d_impropers[aaImproperPlace(B.rows, kind, safe)];
            i = d.i, j = d.j, k = d.k, l = d.l;
            if (used)
            {
                xi = at(i), xj = at(j), xk = at(k), xl = at(l);
                aaEvalImproper<CalcEV>(d, xi, xj, xk, xl, L, iL, fi, fj, fk, fl, term[0], unused);
            }
        }
        else if (kind == kKindCmap)
        {
            const AaCmap c = B.d_cmaps[safe];
            i = c.a[0], j = c.a[1], k = c.a[2], l = c.a[3];
            if (used)
            {
                xi = at(i), xj = at(j), xk = at(k), xl = at(l), xm = at(c.a[4]);
                const float3 x[5] = { xi, xj, xk, xl, xm };
                float3       f[5];
                aaEvalCmap<CalcEV>(B.d_cmapCells + size_t(c.table) * (kCmapGrid * kCmapGrid), x, L, iL, f, term[0], unused);
                fi = f[0], fj = f[1], fk = f[2], fl = f[3], fm = f[4];
            }
            aaWarpAdd3(S.fNb, used ? c.a[4] : -1, fm);
        }
        else if (kind == kKindPair)
        {
            const AaPair14 q = B.d_pairs[safe];
            i = q.i, j = q.j;
            if (used)
            {
                xi = at(i), xj = at(j);
                aaEvalPair14<CalcEV>(q, xi, xj, L, iL, fi, fj, term[1], term[2], unused);
            }
        }
        else
        {
            const AaPosRes r = B.d_posres[safe];
            i = r.i;
            if (used)
            {
                xi = at(i);
                aaEvalPosRes<CalcEV>(r, xi, L, iL, fi, term[0], unused);
                if (CalcEV)
                {
                    // x0 stays where it is when the box changes, so it counts: dx + x0. Stock books the diagonal only.
                    const float3 dx = aaPosResShift(r, xi, L, iL);
                    vir[0] = fmaf(-0.5f * (dx.x + r.x0[0]), fi.x, vir[0]), vir[1] = fmaf(-0.5f * (dx.y + r.x0[1]), fi.y, vir[1]), vir[2] = fmaf(-0.5f * (dx.z + r.x0[2]), fi.z, vir[2]);
                }
            }
        }
        if (CalcEV && used)
        {
#pragma unroll
            for (int n = 0; n < 3; ++n) e[n] += float(term[n]);
            // the forces of a term add up to zero, so atom j can be the origin
            if (kind < kKindPosRes) aaAddVirial(vir, aaMinImage(xi, xj, L, iL), fi);
            if (kind != kKindBond && kind < kKindPair) aaAddVirial(vir, aaMinImage(xk, xj, L, iL), fk);
            if (kind > kKindUreyBradley && kind < kKindPair) aaAddVirial(vir, aaMinImage(xl, xj, L, iL), fl);
            if (kind == kKindCmap) aaAddVirial(vir, aaMinImage(xm, xj, L, iL), fm);
        }
        aaWarpAdd3(S.fNb, used ? i : -1, fi);
        if (kind != kKindPosRes) aaWarpAdd3(S.fNb, used ? j : -1, fj);
        if (kind != kKindBond && kind < kKindPair)
        {
            aaWarpAdd3(S.fNb, used ? k : -1, fk);
            if (kind > kKindUreyBradley) aaWarpAdd3(S.fNb, used ? l : -1, fl);
        }
    }

    if (CalcEV)
    {
        aaBookBonded(kind, e, d_acc);
#pragma unroll
        for (int c = 0; c < 6; ++c)
        {
            const float all = aaWarpSumF(vir[c]);
            if ((threadIdx.x & 31) == 0 && all != 0.0f) aaAtomicAddDouble(&d_acc->base.virialForce[c], double(all));
        }
    }
}

// A guest is a second part with blocks of its own behind the bonded ones. It only reads positions and adds to or writes what the bonded
// terms don't touch (contract, section 6, rule 4), for example SOLIS's `locate`.
struct AaNoGuest
{
    int       blocks() const { return 0; }
    AA_D void operator()(int, int) const {}
};

template<bool CalcEV, class Guest>
__global__ void aaBondedV3Kernel(int bondedBlocks, AaSoluteArrays S, AaBondedDev B, const AaBoxState* d_box, AaAccumulatorsV3* d_acc, Guest guest)
{
    const int block = int(blockIdx.x);
    if (block < bondedBlocks) aaBondedV3Block<CalcEV>(block, bondedBlocks, S, B, d_box, d_acc);
    else guest(block - bondedBlocks, int(gridDim.x) - bondedBlocks);
}

// Lists on the device.
class AaBondedForces
{
public:
    // `maxBlocks`: what the card holds at once (about 16 per SM); each block then takes several rows
    void allocate(const AaBondedPlan& p, int maxBlocks)
    {
        release();
        dev_.rows           = p.rows;
        dev_.d_bonds        = upload(p.bonds);
        dev_.d_angles       = upload(p.angles);
        dev_.d_angleTypes   = upload(p.angleTypes);
        dev_.d_torsions     = upload(p.torsions);
        dev_.d_torsionTypes = upload(p.torsionTypes);
        dev_.d_impropers    = upload(p.impropers);
        dev_.d_cmaps        = upload(p.cmaps);
        dev_.d_cmapCells    = upload(p.cmapCells);
        dev_.d_pairs        = upload(p.pairs);
        dev_.d_posres       = upload(p.posres);
        blocks_             = std::min((p.rows.first[kBondedKinds] + 127) / 128, std::max(1, maxBlocks));
    }
    void release()
    {
        for (void* q : owned_) cudaFree(q);
        owned_.clear();
        dev_    = {};
        blocks_ = 0;
    }
    ~AaBondedForces() { release(); }
    AaBondedForces() = default;
    AaBondedForces(const AaBondedForces&) = delete;
    AaBondedForces& operator=(const AaBondedForces&) = delete;

    int                blocks() const { return blocks_; }
    const AaBondedDev& device() const { return dev_; }

    template<class Guest = AaNoGuest>
    void enqueue(const AaSoluteArrays& S, const AaBoxState* d_box, bool calcEV, AaAccumulatorsV3* d_acc, cudaStream_t stream, Guest guest = {}) const
    {
        const int grid = blocks_ + guest.blocks();
        if (grid == 0) return;
        if (calcEV) aaBondedV3Kernel<true><<<grid, 128, 0, stream>>>(blocks_, S, dev_, d_box, d_acc, guest);
        else aaBondedV3Kernel<false><<<grid, 128, 0, stream>>>(blocks_, S, dev_, d_box, d_acc, guest);
    }

private:
    template<class T>
    const T* upload(const std::vector<T>& v)
    {
        if (v.empty()) return nullptr;
        void* q = nullptr;
        if (cudaMalloc(&q, aaBytes(v)) != cudaSuccess) throw std::runtime_error("no device memory for the bonded terms");
        owned_.push_back(q);
        if (cudaMemcpy(q, v.data(), aaBytes(v), cudaMemcpyHostToDevice) != cudaSuccess) throw std::runtime_error("copy of the bonded terms failed");
        return static_cast<const T*>(q);
    }
    AaBondedDev        dev_{};
    std::vector<void*> owned_;
    int                blocks_ = 0;
};

#endif // __CUDACC__

} // namespace v3
} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V3_BONDED_FF_CUH
