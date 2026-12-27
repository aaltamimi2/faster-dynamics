// AA-v3: reference of all forces, energies and virials of an AaSystem on the host, in FP64 (ORION).
//
// It takes the parameters of the run as the kernels get them (FP32 numbers of AaSystem), so a difference to a kernel is an error of that
// kernel and not of the loader. The loader is checked elsewhere (tests/aa_v3_fp64_oracle.py reads the topology itself).
// Written straight from the formulas and slowly on purpose; nothing here is shared with the engine except the types.
//
// Atoms: canonical, three per water: [nSolute + 3 nWaters] = solute, then O H1 H2 of each water. The M site of 4-site water is made and
// its force spread inside. Virials: -1/2 sum dr F, order xx yy zz xy xz yz.
#ifndef GMX5X_AA_V3_FP64_REF_HPP
#define GMX5X_AA_V3_FP64_REF_HPP

#include "aa_v3_types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <vector>

namespace gmx5x
{
namespace aa
{
namespace v3
{
namespace ref
{

constexpr double kPi = 3.14159265358979323846;

struct V3
{
    double x = 0.0, y = 0.0, z = 0.0;
};
inline V3     operator+(V3 a, V3 b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
inline V3     operator-(V3 a, V3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
inline V3     operator*(double s, V3 a) { return { s * a.x, s * a.y, s * a.z }; }
inline V3&    operator+=(V3& a, V3 b) { return a = a + b; }
inline V3&    operator-=(V3& a, V3 b) { return a = a - b; }
inline double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3     cross(V3 a, V3 b) { return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x }; }
inline double norm(V3 a) { return std::sqrt(dot(a, a)); }

// Results. Every part adds to its own forces, so a kernel can be compared part by part.
struct Terms
{
    double          energy[kEnerCount] = {}, extra[kExtraCount] = {};
    double          virialForce[6] = {}, virialPme[6] = {}; // as in AaAccumulators: everything but the mesh | the mesh
    std::vector<V3> bonded, pairs, mesh;
    // Pairs so close to the cutoff that FP32 may count them differently: the sum of their forces on each atom, and their number.
    std::vector<double> edge;
    int64_t             edgePairs = 0, inRange = 0, excludedBeyondCutoff = 0;
};

class Reference
{
public:
    explicit Reference(const AaSystem& s) : s_(s), n_(size_t(s.nSolute) + 3 * size_t(s.nWaters))
    {
        setBox({ double(s.box.box.x), double(s.box.box.y), double(s.box.box.z) });
        xy_ = s.tilt.xy, xz_ = s.tilt.xz, yz_ = s.tilt.yz;
        mass_.reserve(n_);
        for (float m : s.solMass) mass_.push_back(double(m));
        for (int w = 0; w < s.nWaters; ++w) mass_.push_back(s.water.mO), mass_.push_back(s.water.mH), mass_.push_back(s.water.mH);
    }

    size_t                     atoms() const { return n_; }
    const std::vector<double>& mass() const { return mass_; }
    V3                         box() const { return L_; }
    void                       setBox(V3 L) { L_ = L; }
    void                       setTilt(double xy, double xz, double yz) { xy_ = xy, xz_ = xz, yz_ = yz; }
    V3                         nearest(V3 d) const { return image(d); }

    std::vector<V3> startPositions() const { return gather(s_.solXQ, s_.wO, s_.wH1, s_.wH2); }
    std::vector<V3> startVelocities() const { return gather(s_.solVM, s_.vO, s_.vH1, s_.vH2); }

    // ------------------------------------------------------------------------------------------------------- bonded terms
    void bonded(const std::vector<V3>& x, Terms& t) const
    {
        t.bonded.assign(n_, V3{});
        std::vector<V3>& F   = t.bonded;
        double*          vir = t.virialForce;
        const auto       spring = [&](int i, int j, double r0, double k) {
            const V3     d = image(x[size_t(i)] - x[size_t(j)]);
            const double r = norm(d);
            const V3     f = (-k * (r - r0) / r) * d;
            F[size_t(i)] += f, F[size_t(j)] -= f;
            virial(vir, d, f);
            return 0.5 * k * (r - r0) * (r - r0);
        };
        const auto bend = [&](int i, int j, int k, double th0, double kt) {
            const V3     a = image(x[size_t(i)] - x[size_t(j)]), b = image(x[size_t(k)] - x[size_t(j)]);
            const double ra = norm(a), rb = norm(b), sine = norm(cross(a, b)) / (ra * rb), cosine = dot(a, b) / (ra * rb);
            const double dt = std::atan2(sine, cosine) - th0, dV = kt * dt;
            const V3     fi = (dV / (ra * sine)) * ((1.0 / rb) * b - (cosine / ra) * a), fk = (dV / (rb * sine)) * ((1.0 / ra) * a - (cosine / rb) * b);
            F[size_t(i)] += fi, F[size_t(k)] += fk, F[size_t(j)] -= fi + fk;
            virial(vir, a, fi), virial(vir, b, fk);
            return 0.5 * kt * dt * dt;
        };
        for (const auto& b : s_.bonds) t.energy[kEnerBond] += spring(b.i, b.j, b.r0, b.kb);
        for (const auto& a : s_.angles) t.energy[kEnerAngle] += bend(a.i, a.j, a.k, a.th0Rad, a.kt);
        for (const auto& a : s_.ureyBradleys)
        {
            t.extra[kExtraUreyBradley] += bend(a.i, a.j, a.k, a.th0Rad, a.kt) + spring(a.i, a.k, a.r13, a.kub);
        }
        for (const auto& d : s_.dihedrals)
        {
            const Torsion g   = torsion(x, d.i, d.j, d.k, d.l);
            const double  arg = double(d.mult) * g.phi - double(d.phi0Rad);
            push(g, double(d.kd) * double(d.mult) * std::sin(arg), F, vir); // -dV/dphi
            t.energy[d.isImproper ? kEnerDihImp : kEnerDihProp] += double(d.kd) * (1.0 + std::cos(arg));
        }
        for (const auto& d : s_.ryckaerts)
        {
            const Torsion g = torsion(x, d.i, d.j, d.k, d.l);
            const double  c = std::cos(g.phi - kPi), sine = std::sin(g.phi - kPi);
            double        v = 0.0, dv = 0.0;
            for (int n = 0; n < 6; ++n)
            {
                v += double(d.c[n]) * std::pow(c, n);
                if (n) dv += double(d.c[n]) * n * std::pow(c, n - 1);
            }
            push(g, dv * sine, F, vir);
            t.extra[kExtraRyckaert] += v;
        }
        for (const auto& d : s_.impropers)
        {
            const Torsion g  = torsion(x, d.i, d.j, d.k, d.l);
            double        dp = g.phi - double(d.xi0Rad);
            dp -= 2.0 * kPi * std::rint(dp / (2.0 * kPi));
            push(g, -double(d.kxi) * dp, F, vir);
            t.extra[kExtraImproper] += 0.5 * double(d.kxi) * dp * dp;
        }
        for (const auto& c : s_.cmaps)
        {
            const Torsion     g = torsion(x, c.a[0], c.a[1], c.a[2], c.a[3]), h = torsion(x, c.a[1], c.a[2], c.a[3], c.a[4]);
            const double      a = (g.phi + kPi) * kCmapGrid / (2.0 * kPi), b = (h.phi + kPi) * kCmapGrid / (2.0 * kPi);
            const int         p = std::min(kCmapGrid - 1, int(a)), q = std::min(kCmapGrid - 1, int(b));
            const AaCmapCell& cell = s_.cmapCells[(size_t(c.table) * kCmapGrid + size_t(p)) * kCmapGrid + size_t(q)];
            double            v = 0.0, da = 0.0, db = 0.0;
            for (int m = 0; m < 4; ++m)
            {
                for (int n = 0; n < 4; ++n)
                {
                    const double k = cell.c[4 * m + n], T = std::pow(a - p, m), U = std::pow(b - q, n);
                    v += k * T * U;
                    if (m) da += k * m * std::pow(a - p, m - 1) * U;
                    if (n) db += k * n * T * std::pow(b - q, n - 1);
                }
            }
            push(g, -da * kCmapGrid / (2.0 * kPi), F, vir);
            push(h, -db * kCmapGrid / (2.0 * kPi), F, vir);
            t.extra[kExtraCmap] += v;
        }
        for (const auto& p : s_.pairs14)
        {
            const V3     d  = image(x[size_t(p.i)] - x[size_t(p.j)]);
            const double r2 = dot(d, d), i6 = 1.0 / (r2 * r2 * r2), ir = 1.0 / std::sqrt(r2);
            const V3     f  = ((12.0 * double(p.c12_14) * i6 * i6 - 6.0 * double(p.c6_14) * i6 + double(p.qq_14) * ir) / r2) * d;
            F[size_t(p.i)] += f, F[size_t(p.j)] -= f;
            virial(vir, d, f);
            t.energy[kEnerLj14] += double(p.c12_14) * i6 * i6 - double(p.c6_14) * i6;
            t.energy[kEnerCoul14] += double(p.qq_14) * ir;
        }
        for (const auto& r : s_.posres)
        {
            const V3 x0{ r.x0[0], r.x0[1], r.x0[2] }, scaled = lattice(r.frac[0], r.frac[1], r.frac[2]), d = image(x[size_t(r.i)] - (x0 + scaled));
            const V3 f{ -double(r.k[0]) * d.x, -double(r.k[1]) * d.y, -double(r.k[2]) * d.z };
            F[size_t(r.i)] += f;
            t.extra[kExtraPosRes] -= 0.5 * dot(f, d);
            vir[0] -= 0.5 * (d.x + x0.x) * f.x, vir[1] -= 0.5 * (d.y + x0.y) * f.y, vir[2] -= 0.5 * (d.z + x0.z) * f.z;
        }
        for (const auto& r : s_.dihres)
        {
            const Torsion g = torsion(x, r.i, r.j, r.k, r.l);
            double        d = g.phi - double(r.phi0Rad);
            d -= 2.0 * kPi * std::rint(d / (2.0 * kPi));
            const double over = std::copysign(std::max(0.0, std::abs(d) - double(r.dphiRad)), d);
            push(g, -double(r.kd) * over, F, vir);
            t.extra[kExtraDihRes] += 0.5 * double(r.kd) * over * over;
        }
    }

    // ------------------------------------------------------------------------------------------------------- pair forces
    // Lennard-Jones and direct Coulomb within the cutoff, excluded pairs, self energy, background of a net charge.
    void pairs(const std::vector<V3>& x, Terms& t, int threads = 1) const
    {
        const Sites          p = sites(x);
        const double         rc = s_.params.rc, beta = s_.params.ewaldBeta, sw = s_.params.useForceSwitch ? double(s_.params.rvdwSwitch) : 0.0;
        const double         fc = s_.params.fc;
        const Shape          six(6, sw, rc), twelve(12, sw, rc);
        const double         shift = std::erfc(beta * rc) / rc;
        const std::vector<V3>& r = p.x;

        // cells of at least a quarter of the cutoff, in fractions of the box vectors
        int    nc[3];
        double Ld[3] = { L_.x, L_.y, L_.z };
        for (int d = 0; d < 3; ++d) nc[d] = std::max(1, int(Ld[d] / (0.26 * rc)));
        if (std::min({ L_.x, L_.y, L_.z }) < 2.0 * rc) throw std::runtime_error("reference: the box is smaller than twice the cutoff");
        const auto cellOf = [&](const V3& q) {
            const V3     s    = fraction(q);
            const double f[3] = { s.x, s.y, s.z };
            int          c[3];
            for (int d = 0; d < 3; ++d) c[d] = std::min(nc[d] - 1, int((f[d] - std::floor(f[d])) * nc[d]));
            return (size_t(c[0]) * nc[1] + c[1]) * nc[2] + c[2];
        };
        const size_t        cells = size_t(nc[0]) * nc[1] * nc[2];
        std::vector<size_t> start(cells + 1, 0), at(r.size());
        std::vector<int32_t> order(r.size());
        for (size_t i = 0; i < r.size(); ++i) ++start[(at[i] = cellOf(r[i])) + 1];
        for (size_t c = 0; c < cells; ++c) start[c + 1] += start[c];
        {
            std::vector<size_t> next(start.begin(), start.end() - 1);
            for (size_t i = 0; i < r.size(); ++i) order[next[at[i]]++] = int32_t(i);
        }
        std::vector<std::array<int, 3>> stencil;
        int                             reach[3];
        const V3 g[3] = { gradient({ 1, 0, 0 }), gradient({ 0, 1, 0 }), gradient({ 0, 0, 1 }) }; // 1 / |g| is the distance of two faces of the box
        for (int d = 0; d < 3; ++d) reach[d] = int(std::ceil(rc * norm(g[d]) * nc[d]));
        const bool tilted = xy_ != 0.0 || xz_ != 0.0 || yz_ != 0.0;
        for (int a = -reach[0]; a <= reach[0]; ++a)
        {
            for (int b = -reach[1]; b <= reach[1]; ++b)
            {
                for (int c = -reach[2]; c <= reach[2]; ++c)
                {
                    const auto gap = [&](int k, int d) { return std::max(0, std::abs(k) - 1) * Ld[d] / nc[d]; };
                    if (tilted || gap(a, 0) * gap(a, 0) + gap(b, 1) * gap(b, 1) + gap(c, 2) * gap(c, 2) < rc * rc) stencil.push_back({ a, b, c });
                }
            }
        }

        struct Part
        {
            std::vector<V3>     f;
            std::vector<double> edge;
            double              lj = 0.0, coul = 0.0, vir[6] = {};
            int64_t             edgePairs = 0, inRange = 0;
        };
        threads = std::max(1, threads);
        std::vector<Part> part(static_cast<size_t>(threads));
        const auto        work = [&](int me) {
            Part& o = part[size_t(me)];
            o.f.assign(r.size(), V3{}), o.edge.assign(r.size(), 0.0);
            std::vector<size_t> near;
            for (size_t c = size_t(me); c < cells; c += size_t(threads))
            {
                if (start[c] == start[c + 1]) continue;
                const int cz = int(c % nc[2]), cy = int(c / nc[2] % nc[1]), cx = int(c / nc[2] / nc[1]);
                near.clear();
                for (const auto& k : stencil)
                {
                    const auto   wrap = [&](int v, int d) { return ((v % nc[d]) + nc[d]) % nc[d]; };
                    const size_t e    = (size_t(wrap(cx + k[0], 0)) * nc[1] + wrap(cy + k[1], 1)) * nc[2] + wrap(cz + k[2], 2);
                    if (e >= c) near.push_back(e);
                }
                std::sort(near.begin(), near.end());
                near.erase(std::unique(near.begin(), near.end()), near.end()); // in a small box two shifts can lead to one cell
                for (size_t e : near)
                {
                    for (size_t a = start[c]; a < start[c + 1]; ++a)
                    {
                        const size_t i = size_t(order[a]);
                        for (size_t b = e == c ? a + 1 : start[e]; b < start[e + 1]; ++b)
                        {
                            const size_t j  = size_t(order[b]);
                            const V3     d  = image(r[i] - r[j]);
                            const double r2 = dot(d, d);
                            if (r2 >= (rc + 1e-6) * (rc + 1e-6) || excluded(p, i, j)) continue;
                            const double dist = std::sqrt(r2), qq = fc * p.q[i] * p.q[j], c6 = lj(s_.c6, p, i, j), c12 = lj(s_.c12, p, i, j);
                            if (qq == 0.0 && c6 == 0.0 && c12 == 0.0) continue;
                            const double g = std::erfc(beta * dist) / dist;
                            const double s = (c12 * twelve.force(dist) - c6 * six.force(dist)
                                              + qq * (g + 2.0 * beta / std::sqrt(kPi) * std::exp(-beta * beta * r2)) / dist) / dist;
                            if (std::abs(dist - rc) < 1e-6)
                            {
                                o.edge[i] += std::abs(s) * dist, o.edge[j] += std::abs(s) * dist;
                                ++o.edgePairs;
                            }
                            if (dist >= rc) continue;
                            ++o.inRange;
                            const V3 f = s * d;
                            o.f[i] += f, o.f[j] -= f;
                            virial(o.vir, d, f);
                            o.lj += c12 * twelve.potential(dist) - c6 * six.potential(dist);
                            o.coul += qq * (g - shift);
                        }
                    }
                }
            }
        };
        std::vector<std::thread> pool;
        for (int k = 1; k < threads; ++k) pool.emplace_back(work, k);
        work(0);
        for (auto& k : pool) k.join();

        std::vector<V3>     f(r.size());
        std::vector<double> edge(r.size(), 0.0);
        for (const Part& o : part)
        {
            for (size_t i = 0; i < r.size(); ++i) f[i] += o.f[i], edge[i] += o.edge[i];
            t.energy[kEnerLjSr] += o.lj, t.energy[kEnerCoulSr] += o.coul;
            for (int c = 0; c < 6; ++c) t.virialForce[c] += o.vir[c];
            t.edgePairs += o.edgePairs, t.inRange += o.inRange;
        }
        // excluded pairs: the mesh has them in full, take their smooth part out again
        const auto undo = [&](size_t i, size_t j) {
            const V3     d  = image(r[i] - r[j]);
            const double r2 = dot(d, d), dist = std::sqrt(r2), qq = fc * p.q[i] * p.q[j], g = std::erf(beta * dist) / dist;
            const V3     v  = (qq * (2.0 * beta / std::sqrt(kPi) * std::exp(-beta * beta * r2) - g) / r2) * d;
            f[i] += v, f[j] -= v;
            virial(t.virialForce, d, v);
            t.energy[kEnerCoulExcl] -= qq * g;
            t.excludedBeyondCutoff += dist >= rc;
        };
        for (size_t i = 0; i < size_t(s_.nSolute); ++i)
        {
            for (int32_t e = s_.exclStart[i]; e < s_.exclStart[i + 1]; ++e)
            {
                if (size_t(s_.exclAtom[size_t(e)]) > i) undo(i, size_t(s_.exclAtom[size_t(e)]));
            }
        }
        const size_t sitesPerWater = size_t(s_.water.sites);
        for (size_t w = 0; w < size_t(s_.nWaters); ++w)
        {
            const size_t o = size_t(s_.nSolute) + sitesPerWater * w, q0 = sitesPerWater == 4 ? o + 3 : o;
            undo(q0, o + 1), undo(q0, o + 2), undo(o + 1, o + 2);
        }
        double q = 0.0, q2 = 0.0;
        for (double v : p.q) q += v, q2 += v * v;
        t.energy[kEnerCoulSelf] -= fc * beta / std::sqrt(kPi) * q2;
        const double background = -fc * kPi * q * q / (2.0 * L_.x * L_.y * L_.z * beta * beta);
        t.energy[kEnerCoulBackground] += background;
        backgroundEnergy_ = background;
        t.pairs = collect(p, f);
        t.edge.assign(n_, 0.0);
        for (size_t i = 0; i < r.size(); ++i) t.edge[owner(i)] += edge[i];
    }

    // ------------------------------------------------------------------------------------------------------- mesh
    // Smooth PME with splines of order 4, no approximation beyond that.
    void mesh(const std::vector<V3>& x, Terms& t) const
    {
        const Sites  p = sites(x);
        const int    K[3] = { s_.params.pmeNx, s_.params.pmeNy, s_.params.pmeNz };
        const double V = L_.x * L_.y * L_.z, beta = s_.params.ewaldBeta, fc = s_.params.fc;
        using C = std::complex<double>;
        std::vector<C> grid(size_t(K[0]) * K[1] * K[2]);
        const auto     spline = [&](const V3& r, int (&k)[3], double (&w)[3][4], double (&d)[3][4]) {
            const V3     s    = fraction(r);
            const double c[3] = { s.x, s.y, s.z };
            for (int a = 0; a < 3; ++a)
            {
                double u = c[a];
                u        = (u - std::floor(u)) * K[a];
                k[a]     = std::min(K[a] - 1, int(u));
                const double f = u - k[a], g = 1.0 - f;
                w[a][0] = g * g * g / 6.0, w[a][1] = (3.0 * f * f * f - 6.0 * f * f + 4.0) / 6.0;
                w[a][2] = (3.0 * g * g * g - 6.0 * g * g + 4.0) / 6.0, w[a][3] = f * f * f / 6.0;
                d[a][0] = -0.5 * g * g, d[a][1] = 1.5 * f * f - 2.0 * f, d[a][2] = -(1.5 * g * g - 2.0 * g), d[a][3] = 0.5 * f * f;
            }
        };
        const auto place = [&](const int (&k)[3], int a, int b, int c) {
            return (size_t((k[0] + a) % K[0]) * K[1] + size_t((k[1] + b) % K[1])) * K[2] + size_t((k[2] + c) % K[2]);
        };
        int    k[3];
        double w[3][4], d[3][4];
        for (size_t i = 0; i < p.x.size(); ++i)
        {
            if (p.q[i] == 0.0) continue;
            spline(p.x[i], k, w, d);
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b)
                    for (int c = 0; c < 4; ++c) grid[place(k, a, b, c)] += p.q[i] * w[0][a] * w[1][b] * w[2][c];
        }
        transform(grid, K, -1);
        std::vector<double> b2[3];
        for (int a = 0; a < 3; ++a)
        {
            for (int m = 0; m < K[a]; ++m)
            {
                const double h = 2.0 * kPi * m / K[a]; // |sum of M4(j + 1) exp(i h j)|^2 = ((4 + 2 cos h) / 6)^2
                b2[a].push_back(36.0 / ((4.0 + 2.0 * std::cos(h)) * (4.0 + 2.0 * std::cos(h))));
            }
        }
        // The highest frequency of an even mesh is n/2 and -n/2 at once. In a tilted box the sign matters. As in stock (pme_solve.cpp): -n/2 along x and y, n/2 along z,
        // for the half with z >= 0. The other half are the complex conjugates, with the same factor.
        const auto wave = [&](int a, int b, int c) {
            const auto low = [](int k, int n) { return double(2 * k < n ? k : k - n); };
            if (2 * c <= K[2]) return V3{ low(a, K[0]), low(b, K[1]), double(c) };
            return V3{ -low((K[0] - a) % K[0], K[0]), -low((K[1] - b) % K[1], K[1]), double(c - K[2]) };
        };
        double energy = 0.0, vir[6] = {};
        for (int a = 0; a < K[0]; ++a)
        {
            for (int b = 0; b < K[1]; ++b)
            {
                for (int c = 0; c < K[2]; ++c)
                {
                    C& g = grid[(size_t(a) * K[1] + b) * K[2] + c];
                    if (a == 0 && b == 0 && c == 0)
                    {
                        g = 0.0;
                        continue;
                    }
                    const V3     m  = gradient(wave(a, b, c));
                    const double mx = m.x, my = m.y, mz = m.z, m2 = dot(m, m);
                    const double infl = fc / (kPi * V) * std::exp(-kPi * kPi * m2 / (beta * beta)) / m2 * b2[0][size_t(a)] * b2[1][size_t(b)] * b2[2][size_t(c)];
                    const double e = 0.5 * infl * std::norm(g), v = 2.0 * (1.0 / m2 + kPi * kPi / (beta * beta));
                    energy += e;
                    vir[0] -= 0.5 * e * (1.0 - v * mx * mx), vir[1] -= 0.5 * e * (1.0 - v * my * my), vir[2] -= 0.5 * e * (1.0 - v * mz * mz);
                    vir[3] += 0.5 * e * v * mx * my, vir[4] += 0.5 * e * v * mx * mz, vir[5] += 0.5 * e * v * my * mz;
                    g *= infl;
                }
            }
        }
        transform(grid, K, 1);
        std::vector<V3> f(p.x.size());
        for (size_t i = 0; i < p.x.size(); ++i)
        {
            if (p.q[i] == 0.0) continue;
            spline(p.x[i], k, w, d);
            V3 g;
            for (int a = 0; a < 4; ++a)
            {
                for (int b = 0; b < 4; ++b)
                {
                    for (int c = 0; c < 4; ++c)
                    {
                        const double u = grid[place(k, a, b, c)].real();
                        g.x += u * d[0][a] * w[1][b] * w[2][c], g.y += u * w[0][a] * d[1][b] * w[2][c], g.z += u * w[0][a] * w[1][b] * d[2][c];
                    }
                }
            }
            f[i] = -p.q[i] * gradient({ g.x * K[0], g.y * K[1], g.z * K[2] });
        }
        t.energy[kEnerPmeRecip] += energy;
        for (int c = 0; c < 6; ++c) t.virialPme[c] += vir[c];
        t.mesh = collect(p, f);
    }

    // The virial of the background as stock books it (energy density) on the diagonal; pairs() has to run first.
    double backgroundVirialOfStock() const { return -backgroundEnergy_ / (L_.x * L_.y * L_.z); }

    // ------------------------------------------------------------------------------------------------------- one time step
    struct Step
    {
        std::vector<V3> x, v;
        double          virialConstraint[6] = {};
        double          ekin[kMaxTcGroups][6] = {};      // of the new velocities, per temperature group
        double          com[kMaxComGroups][4] = {};      // momentum and mass of the new velocities, per group
        double          worstLength = 0.0;               // |r^2 - d^2| / d^2
    };
    int tcGroup(size_t atom) const { return atom >= size_t(s_.nSolute) ? s_.groups.waterTc : s_.solTc.empty() ? 0 : s_.solTc[atom]; }
    int comGroup(size_t atom) const { return atom >= size_t(s_.nSolute) ? s_.groups.waterCom : s_.solCom.empty() ? 0 : s_.solCom[atom]; }

    // Leap-frog with the V-rescale factors `lambda` (one per temperature group, or null), then all constraints exactly: each pushes along its
    // direction in x(t), which is what SETTLE solves and LINCS approaches.
    Step step(const std::vector<V3>& x, const std::vector<V3>& v, const std::vector<V3>& f, double dt, const double* lambda = nullptr) const
    {
        struct Con
        {
            size_t i, j;
            double d;
        };
        std::vector<Con> cons;
        cons.reserve(s_.constraints.size() + 3 * size_t(s_.nWaters));
        for (const auto& c : s_.constraints) cons.push_back({ size_t(c.i), size_t(c.j), double(c.r0) });
        const size_t solute = cons.size();
        for (size_t w = 0; w < size_t(s_.nWaters); ++w)
        {
            const size_t o = size_t(s_.nSolute) + 3 * w;
            cons.push_back({ o, o + 1, double(s_.water.dOH) }), cons.push_back({ o, o + 2, double(s_.water.dOH) }), cons.push_back({ o + 1, o + 2, double(s_.water.dHH) });
        }
        Step out;
        out.x = x, out.v = v;
        for (size_t i = 0; i < n_; ++i)
        {
            out.v[i] = (lambda ? lambda[tcGroup(i)] : 1.0) * v[i] + (dt / mass_[i]) * f[i];
            out.x[i] = x[i] + dt * out.v[i];
        }
        const std::vector<V3> free = out.x;
        std::vector<double>   push(cons.size(), 0.0);
        const auto            sweep = [&](size_t from, size_t to) {
            double worst = 0.0;
            for (size_t c = from; c < to; ++c)
            {
                const V3     r = image(out.x[cons[c].i] - out.x[cons[c].j]), e = image(x[cons[c].i] - x[cons[c].j]);
                const double d2 = cons[c].d * cons[c].d, off = dot(r, r) - d2, mi = 1.0 / mass_[cons[c].i], mj = 1.0 / mass_[cons[c].j];
                worst           = std::max(worst, std::abs(off) / d2);
                const double g  = -off / (2.0 * dot(r, e) * (mi + mj));
                push[c] += g;
                out.x[cons[c].i] += (g * mi) * e, out.x[cons[c].j] -= (g * mj) * e;
            }
            return worst;
        };
        for (int n = 0; n < 20000 && sweep(0, solute) > 4e-15; ++n) {}
        for (size_t c = solute; c < cons.size(); c += 3)
        {
            for (int n = 0; n < 2000 && sweep(c, c + 3) > 4e-15; ++n) {}
        }
        for (size_t c = 0; c < cons.size(); ++c)
        {
            const V3 r = image(out.x[cons[c].i] - out.x[cons[c].j]), e = image(x[cons[c].i] - x[cons[c].j]);
            out.worstLength = std::max(out.worstLength, std::abs(dot(r, r) / (cons[c].d * cons[c].d) - 1.0));
            virial(out.virialConstraint, e, (push[c] / (dt * dt)) * e);
        }
        for (size_t i = 0; i < n_; ++i)
        {
            out.v[i] += (1.0 / dt) * (out.x[i] - free[i]);
            kinetic(out.ekin[tcGroup(i)], mass_[i], out.v[i]);
            double* c = out.com[comGroup(i)];
            c[0] += mass_[i] * out.v[i].x, c[1] += mass_[i] * out.v[i].y, c[2] += mass_[i] * out.v[i].z, c[3] += mass_[i];
        }
        return out;
    }

private:
    struct Torsion
    {
        size_t at[4];
        V3     ij, jk, kl, g[4]; // g: d(phi)/d(x)
        double phi;
    };
    // phi = 180 degrees is trans; positive if l turns clockwise seen along j -> k
    Torsion torsion(const std::vector<V3>& x, int i, int j, int k, int l) const
    {
        Torsion t;
        t.at[0] = size_t(i), t.at[1] = size_t(j), t.at[2] = size_t(k), t.at[3] = size_t(l);
        const V3     a = image(x[t.at[1]] - x[t.at[0]]), b = image(x[t.at[2]] - x[t.at[1]]), c = image(x[t.at[3]] - x[t.at[2]]);
        const V3     m = cross(a, b), n = cross(b, c);
        const double lb = norm(b);
        t.phi  = std::atan2(lb * dot(a, n), dot(m, n));
        t.g[0] = (-lb / dot(m, m)) * m, t.g[3] = (lb / dot(n, n)) * n;
        const double s = dot(a, b) / (lb * lb), u = dot(c, b) / (lb * lb);
        t.g[1] = (-1.0 - s) * t.g[0] + u * t.g[3];
        t.g[2] = V3{} - t.g[0] - t.g[1] - t.g[3];
        t.ij = a, t.jk = b, t.kl = c;
        return t;
    }
    // forces -dV/dphi * d(phi)/dx
    static void push(const Torsion& t, double minusdV, std::vector<V3>& F, double* vir)
    {
        for (int n = 0; n < 4; ++n) F[t.at[n]] += minusdV * t.g[n];
        const V3 at1 = t.ij, at2 = t.ij + t.jk, at3 = at2 + t.kl; // seen from atom i
        virial(vir, at1, minusdV * t.g[1]), virial(vir, at2, minusdV * t.g[2]), virial(vir, at3, minusdV * t.g[3]);
    }

    // r^-p with the modifier of the run: F and Phi of the manual, C included so that Phi(rc) = 0
    struct Shape
    {
        double p, r1, rc, A = 0.0, B = 0.0, C;
        Shape(int power, double sw, double cut) : p(power), r1(sw), rc(cut)
        {
            C = std::pow(rc, -p);
            if (r1 > 0.0)
            {
                const double w = rc - r1, q = std::pow(rc, p + 2);
                A = -p * ((p + 4) * rc - (p + 1) * r1) / (q * w * w), B = p * ((p + 3) * rc - (p + 1) * r1) / (q * w * w * w);
                C -= A / 3.0 * w * w * w + B / 4.0 * w * w * w * w;
            }
        }
        double force(double r) const
        {
            const double u = r1 > 0.0 && r > r1 ? r - r1 : 0.0;
            return p * std::pow(r, -p - 1) + (A + B * u) * u * u;
        }
        double potential(double r) const
        {
            const double u = r1 > 0.0 && r > r1 ? r - r1 : 0.0;
            return std::pow(r, -p) - (A / 3.0 + B / 4.0 * u) * u * u * u - C;
        }
    };

    // Everything that carries charge or Lennard-Jones: solute, then `sites` per water
    struct Sites
    {
        std::vector<V3>      x;
        std::vector<double>  q;
        std::vector<int32_t> type; // < 0: no Lennard-Jones
    };
    Sites sites(const std::vector<V3>& x) const
    {
        const AaWaterModel& w = s_.water;
        const size_t        ns = size_t(s_.nSolute), nw = size_t(s_.nWaters);
        Sites               p;
        p.x.assign(x.begin(), x.begin() + long(ns)), p.type = s_.solType;
        for (const float4& q : s_.solXQ) p.q.push_back(q.w);
        for (size_t n = 0; n < nw; ++n)
        {
            const V3 &o = x[ns + 3 * n], &a = x[ns + 3 * n + 1], &b = x[ns + 3 * n + 2];
            const int32_t th = w.ljOnH ? w.typeH : -1;
            p.x.insert(p.x.end(), { o, a, b }), p.type.insert(p.type.end(), { w.typeO, th, th });
            if (w.sites == 4)
            {
                p.q.insert(p.q.end(), { 0.0, double(w.qH), double(w.qH), double(w.q0) });
                p.x.push_back(o + double(w.a) * (image(a - o) + image(b - o))), p.type.push_back(-1);
            }
            else p.q.insert(p.q.end(), { double(w.q0), double(w.qH), double(w.qH) });
        }
        return p;
    }
    size_t owner(size_t site) const // the atom that a site belongs to; M counts as O
    {
        const size_t ns = size_t(s_.nSolute), k = size_t(s_.water.sites);
        if (site < ns) return site;
        const size_t w = (site - ns) / k, a = (site - ns) % k;
        return ns + 3 * w + (a == 3 ? 0 : a);
    }
    std::vector<V3> collect(const Sites& p, const std::vector<V3>& f) const
    {
        std::vector<V3> out(n_);
        const size_t    ns = size_t(s_.nSolute), k = size_t(s_.water.sites);
        const double    a = s_.water.a;
        for (size_t i = 0; i < p.x.size(); ++i)
        {
            if (i >= ns && (i - ns) % k == 3)
            {
                const size_t o = owner(i);
                out[o] += (1.0 - 2.0 * a) * f[i], out[o + 1] += a * f[i], out[o + 2] += a * f[i];
            }
            else out[owner(i)] += f[i];
        }
        return out;
    }
    double lj(const std::vector<float>& table, const Sites& p, size_t i, size_t j) const
    {
        if (p.type[i] < 0 || p.type[j] < 0) return 0.0;
        return double(table[size_t(p.type[i]) * size_t(s_.nTypes) + size_t(p.type[j])]);
    }
    bool excluded(const Sites&, size_t i, size_t j) const
    {
        const size_t ns = size_t(s_.nSolute), k = size_t(s_.water.sites);
        if (i >= ns || j >= ns) return i >= ns && j >= ns && (i - ns) / k == (j - ns) / k;
        const auto from = s_.exclAtom.begin() + s_.exclStart[i], to = s_.exclAtom.begin() + s_.exclStart[i + 1];
        return std::binary_search(from, to, int32_t(j));
    }

    V3 image(V3 d) const
    {
        d -= std::rint(d.z / L_.z) * lattice(0, 0, 1);
        d -= std::rint(d.y / L_.y) * lattice(0, 1, 0);
        d -= std::rint(d.x / L_.x) * lattice(1, 0, 0);
        return d;
    }
    // The box: a = (Lx, 0, 0), b = (xy Lx, Ly, 0), c = (xz Lx, yz Ly, Lz)
    V3 lattice(double a, double b, double c) const { return { (a + b * xy_ + c * xz_) * L_.x, (b + c * yz_) * L_.y, c * L_.z }; }
    V3 fraction(V3 r) const // r = lattice(fraction)
    {
        const double c = r.z / L_.z, b = r.y / L_.y - c * yz_;
        return { r.x / L_.x - b * xy_ - c * xz_, b, c };
    }
    V3 gradient(V3 g) const // from derivatives along the fractions to those along x, y, z; also from whole numbers to a wave vector
    {
        return { g.x / L_.x, (g.y - xy_ * g.x) / L_.y, (g.z - xz_ * g.x - yz_ * (g.y - xy_ * g.x)) / L_.z };
    }
    static void virial(double* v, V3 d, V3 f)
    {
        v[0] -= 0.5 * d.x * f.x, v[1] -= 0.5 * d.y * f.y, v[2] -= 0.5 * d.z * f.z;
        v[3] -= 0.5 * d.x * f.y, v[4] -= 0.5 * d.x * f.z, v[5] -= 0.5 * d.y * f.z;
    }
    static void kinetic(double* e, double m, V3 v)
    {
        e[0] += 0.5 * m * v.x * v.x, e[1] += 0.5 * m * v.y * v.y, e[2] += 0.5 * m * v.z * v.z;
        e[3] += 0.5 * m * v.x * v.y, e[4] += 0.5 * m * v.x * v.z, e[5] += 0.5 * m * v.y * v.z;
    }
    std::vector<V3> gather(const std::vector<float4>& a, const std::vector<float4>& o, const std::vector<float4>& h1, const std::vector<float4>& h2) const
    {
        std::vector<V3> out;
        out.reserve(n_);
        const auto put = [&](const float4& q) { out.push_back({ q.x, q.y, q.z }); };
        for (const float4& q : a) put(q);
        for (size_t w = 0; w < size_t(s_.nWaters); ++w) put(o[w]), put(h1[w]), put(h2[w]);
        return out;
    }

    // ------------------------------------------------------------------------------------------ Fourier transform, any size with small factors
    static void line(std::complex<double>* a, int n, int stride, const std::vector<std::complex<double>>& root, int every, std::complex<double>* tmp)
    {
        if (n == 1) return;
        int p = 2;
        while (n % p) ++p;
        const int m = n / p;
        for (int r = 0; r < p; ++r) line(a + r * stride, m, stride * p, root, every * p, tmp);
        for (int k = 0; k < m; ++k)
        {
            for (int q = 0; q < p; ++q)
            {
                std::complex<double> s = 0.0;
                for (int r = 0; r < p; ++r) s += a[(r + p * k) * stride] * root[size_t(int64_t(r) * (k + int64_t(q) * m) % n * every)];
                tmp[k + q * m] = s;
            }
        }
        for (int k = 0; k < n; ++k) a[k * stride] = tmp[k];
    }
    static void transform(std::vector<std::complex<double>>& g, const int (&K)[3], int sign)
    {
        const size_t step[3] = { size_t(K[1]) * K[2], size_t(K[2]), 1 };
        for (int d = 0; d < 3; ++d)
        {
            const int                         n = K[d];
            std::vector<std::complex<double>> root, buf(static_cast<size_t>(n)), tmp(static_cast<size_t>(n));
            for (int k = 0; k < n; ++k) root.push_back(std::polar(1.0, sign * 2.0 * kPi * k / n));
            const int    a = d == 0 ? 1 : 0, b = d == 2 ? 1 : 2;
            for (int i = 0; i < K[a]; ++i)
            {
                for (int j = 0; j < K[b]; ++j)
                {
                    std::complex<double>* p = g.data() + size_t(i) * step[a] + size_t(j) * step[b];
                    for (int k = 0; k < n; ++k) buf[size_t(k)] = p[size_t(k) * step[d]];
                    line(buf.data(), n, 1, root, 1, tmp.data());
                    for (int k = 0; k < n; ++k) p[size_t(k) * step[d]] = buf[size_t(k)];
                }
            }
        }
    }

    const AaSystem&     s_;
    size_t              n_;
    V3                  L_;
    double              xy_ = 0.0, xz_ = 0.0, yz_ = 0.0; // the tilt
    std::vector<double> mass_;
    mutable double      backgroundEnergy_ = 0.0;
};

} // namespace ref
} // namespace v3
} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V3_FP64_REF_HPP
