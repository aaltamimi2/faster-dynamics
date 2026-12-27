// FP64 sums over pairs and mesh points for the CG-V79 judge (LYRA). CPU only, no engine code, no pair list: every call searches the cells again,
// so a pair can't be lost by a list that has grown old.
//
//   Lennard-Jones   c12 Phi12(r) - c6 Phi6(r), pairs that aren't excluded, r < rc; Phi is cut off with a shift, a force switch, a switched potential, or plainly
//   Coulomb         r < rq, the same pairs: Ewald fel qi qj (erfc(b r)/r - erfc(b rq)/rq), or reaction field fel qi qj (1/r + krf r^2 - crf)
//   excluded pairs  Ewald -fel qi qj erf(b r)/r at any distance (the caller gets the largest one), reaction field fel qi qj (krf r^2 - crf) within rq
//   mesh            cardinal B-splines of order p, spreading of charges and gathering of forces
//
// Virial Xi_ab = -1/2 sum over pairs of r_a F_b, order xx yy zz xy xz yz.
// Boxes: nine numbers, the vectors a = (ax 0 0), b = (bx by 0), c = (cx cy cz) one after the other. Positions may be in any image.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace
{
constexpr double kPi = 3.14159265358979323846;

// par: rc rq rsw kind(0 Ewald, 1 reaction field) beta shift krf crf a6 b6 s6 a12 b12 s12 potentialSwitch fel edge
struct Shape // force F = c12 F12 - c6 F6 and potential V = c12 V12 - c6 V6
{
    double rc, rq, rsw;
    bool   field;
    double beta, coulShift, krf, crf;
    double a6, b6, s6, a12, b12, s12; // force switch: F += a (r - rsw)^2 + b (r - rsw)^3; V -= a/3 (..)^3 + b/4 (..)^4 + s
    bool   potentialSwitch;           // V times 1 - 10 u^3 + 15 u^4 - 6 u^5, u = (r - rsw) / (rc - rsw)
    double fel, edge, reach, tb;

    // dfdr: derivative of the force f by r
    void lj(double r, double c6, double c12, double& v, double& f, double& dfdr) const
    {
        const double ri2 = 1.0 / (r * r), ri6 = ri2 * ri2 * ri2, ri12 = ri6 * ri6;
        const double t = r - rsw;
        if (potentialSwitch)
        {
            const double v0 = c12 * ri12 - c6 * ri6, f0 = (12.0 * c12 * ri12 - 6.0 * c6 * ri6) / r, d0 = -(156.0 * c12 * ri12 - 42.0 * c6 * ri6) * ri2;
            const double w = rc - rsw, u = std::max(0.0, t) / w, sw = 1.0 + u * u * u * (-10.0 + u * (15.0 - 6.0 * u));
            const double d1 = -30.0 * u * u * (1.0 - u) * (1.0 - u) / w, d2 = -60.0 * u * (1.0 - u) * (1.0 - 2.0 * u) / (w * w);
            v = v0 * sw, f = f0 * sw - v0 * d1, dfdr = d0 * sw + 2.0 * f0 * d1 - v0 * d2;
            return;
        }
        double v6 = ri6 - s6, v12 = ri12 - s12, f6 = 6.0 * ri6 / r, f12 = 12.0 * ri12 / r;
        dfdr = -(156.0 * c12 * ri12 - 42.0 * c6 * ri6) * ri2;
        if (t > 0.0)
        {
            const double t2 = t * t, t3 = t2 * t;
            v6 -= a6 / 3.0 * t3 + b6 / 4.0 * t3 * t;
            v12 -= a12 / 3.0 * t3 + b12 / 4.0 * t3 * t;
            f6 += a6 * t2 + b6 * t3;
            f12 += a12 * t2 + b12 * t3;
            dfdr += c12 * (2.0 * a12 * t + 3.0 * b12 * t2) - c6 * (2.0 * a6 * t + 3.0 * b6 * t2);
        }
        v = c12 * v12 - c6 * v6;
        f = c12 * f12 - c6 * f6;
    }
};

struct Sums
{
    double  e[2] = { 0, 0 }, vir[2][6] = {}; // Lennard-Jones, Coulomb
    double  edgeE[2] = { 0, 0 };             // what pairs within `edge` of the cutoff carry
    int64_t pairs = 0, edgePairs = 0;
    double  closest = 1e30;
};

inline void addVirial(double* v, double g, double dx, double dy, double dz)
{
    v[0] -= 0.5 * g * dx * dx, v[1] -= 0.5 * g * dy * dy, v[2] -= 0.5 * g * dz * dz;
    v[3] -= 0.5 * g * dx * dy, v[4] -= 0.5 * g * dx * dz, v[5] -= 0.5 * g * dy * dz;
}

// All pairs with r < rcut, each once, in blocks: f(thread, i, partners, r^2, dx, dy, dz of partner - i). The cells fill the block ax * by * cz, which fills
// space like the box itself. Boxes with ax, by or cz below 2 rcut are refused: every box vector is at least that long, so only one image is in reach.
class Cells
{
public:
    int build(int32_t n, const double* x, const double* box, double rcut)
    {
        n_ = n, rcut_ = rcut, rcut2_ = rcut * rcut;
        const double L[3] = { box[0], box[4], box[8] };
        std::copy_n(box, 9, H_);
        tilted_ = box[3] != 0.0 || box[6] != 0.0 || box[7] != 0.0;
        int reach[3];
        for (int d = 0; d < 3; ++d)
        {
            if (L[d] < 2.0 * rcut) return 1; // more than one image in reach
            L_[d]    = L[d];
            nc_[d]   = std::max(1, std::min(256, int(L[d] / (rcut / 2.5))));
            reach[d] = int(std::ceil(rcut / (L[d] / nc_[d])));
        }
        cells_ = int64_t(nc_[0]) * nc_[1] * nc_[2];
        std::vector<int32_t> cellOf(n);
        std::vector<double>  w(3 * size_t(n));
        start_.assign(size_t(cells_) + 1, 0);
        for (int32_t i = 0; i < n; ++i)
        {
            int    c[3];
            double z[3] = { x[3 * size_t(i)], x[3 * size_t(i) + 1], x[3 * size_t(i) + 2] };
            for (int d = 2; d >= 0; --d)
            {
                double k = std::floor(z[d] / L[d]), y = z[d] - L[d] * k;
                if (y >= L[d]) y -= L[d], k += 1.0; // by rounding
                for (int e = 0; tilted_ && e < d; ++e) z[e] -= k * box[3 * d + e];
                if (!(y >= 0.0 && y < L[d])) return 2; // not a number
                w[3 * size_t(i) + d] = y;
                c[d]                 = std::min(nc_[d] - 1, int(y / L[d] * nc_[d]));
            }
            cellOf[i] = int32_t((int64_t(c[0]) * nc_[1] + c[1]) * nc_[2] + c[2]);
            ++start_[size_t(cellOf[i]) + 1];
        }
        for (int64_t c = 0; c < cells_; ++c) start_[c + 1] += start_[c];
        order_.resize(n), px_.resize(n), py_.resize(n), pz_.resize(n);
        {
            std::vector<int64_t> at(start_.begin(), start_.end() - 1);
            for (int32_t i = 0; i < n; ++i) order_[size_t(at[size_t(cellOf[i])]++)] = i;
        }
        for (int32_t k = 0; k < n; ++k)
            px_[k] = w[3 * size_t(order_[k])], py_[k] = w[3 * size_t(order_[k]) + 1], pz_[k] = w[3 * size_t(order_[k]) + 2];
        half_.clear(); // half of the neighbour cells; every step is one periodic image, so small boxes need no special care
        for (int a = -reach[0]; a <= reach[0]; ++a)
            for (int b = -reach[1]; b <= reach[1]; ++b)
                for (int c = -reach[2]; c <= reach[2]; ++c)
                {
                    if (a < 0 || (a == 0 && (b < 0 || (b == 0 && c < 0)))) continue;
                    const double g[3] = { std::max(0, std::abs(a) - 1) * L[0] / nc_[0], std::max(0, std::abs(b) - 1) * L[1] / nc_[1], std::max(0, std::abs(c) - 1) * L[2] / nc_[2] };
                    if (g[0] * g[0] + g[1] * g[1] + g[2] * g[2] < rcut2_) half_.push_back({ a, b, c });
                }
        return 0;
    }

    // f(i, j, r2, dx, dy, dz) for the share of thread t; excluded pairs are left out
    template<typename F>
    void each(int t, int threads, const int64_t* exStart, const int32_t* exJ, F&& f) const
    {
        std::vector<double> r2v;
        const auto          pairsOf = [&](int64_t ca, int64_t cb, bool self, double sx, double sy, double sz) { // cb moved by s
            const int64_t b0 = start_[cb], b1 = start_[cb + 1];
            if (b0 == b1) return;
            r2v.resize(size_t(b1 - b0));
            for (int64_t ka = start_[ca]; ka < start_[ca + 1]; ++ka)
            {
                const int64_t from = self ? ka + 1 : b0;
                const double  xi = px_[ka] - sx, yi = py_[ka] - sy, zi = pz_[ka] - sz;
                for (int64_t kb = from; kb < b1; ++kb)
                {
                    const double dx = px_[kb] - xi, dy = py_[kb] - yi, dz = pz_[kb] - zi;
                    r2v[size_t(kb - b0)] = dx * dx + dy * dy + dz * dz;
                }
                const int32_t  i  = order_[ka];
                const int32_t *e0 = exJ + exStart[i], *e1 = exJ + exStart[i + 1];
                for (int64_t kb = from; kb < b1; ++kb)
                {
                    const double r2 = r2v[size_t(kb - b0)];
                    if (!(r2 < rcut2_)) continue;
                    const int32_t j = order_[kb];
                    if (e0 != e1 && std::binary_search(e0, e1, j)) continue;
                    f(i, j, r2, px_[kb] - xi, py_[kb] - yi, pz_[kb] - zi);
                }
            }
        };
        for (int64_t ca = t; ca < cells_; ca += threads)
        {
            if (start_[ca] == start_[ca + 1]) continue;
            const int cz = int(ca % nc_[2]), cy = int(ca / nc_[2] % nc_[1]), cx = int(ca / (int64_t(nc_[2]) * nc_[1]));
            if (tilted_)
            {
                const int at[3] = { cx, cy, cz };
                aroundTilted(at, ca, pairsOf);
                continue;
            }
            for (const Step& o : half_)
            {
                const auto wrap = [](int v, int m, int& k) {
                    k = v >= 0 ? v / m : -((-v + m - 1) / m);
                    return v - k * m;
                };
                int           kx, ky, kz;
                const int     bx = wrap(cx + o.a, nc_[0], kx), by = wrap(cy + o.b, nc_[1], ky), bz = wrap(cz + o.c, nc_[2], kz);
                const int64_t cb   = (int64_t(bx) * nc_[1] + by) * nc_[2] + bz;
                pairsOf(ca, cb, o.a == 0 && o.b == 0 && o.c == 0, kx * L_[0], ky * L_[1], kz * L_[2]);
            }
        }
    }

private:
    // The images of cells around cell ca in a tilted box. A layer above or behind is shifted by any amount, not by whole cells, so every image k of the
    // block gets its own range of cells. Of k and -k only one is taken, and within the block itself only cells that don't come before ca.
    template<typename P>
    void aroundTilted(const int* at, int64_t ca, P&& pairsOf) const
    {
        constexpr double slack = 1e-9; // an atom on a face may be counted to either side
        double           lo[3], hi[3], h[3];
        for (int d = 0; d < 3; ++d) h[d] = L_[d] / nc_[d], lo[d] = at[d] * h[d] - slack, hi[d] = (at[d] + 1) * h[d] + slack;
        for (int kz = 0; kz <= 2; ++kz)
            for (int ky = kz ? -2 : 0; ky <= 2; ++ky)
                for (int kx = kz || ky ? -3 : 0; kx <= 3; ++kx)
                {
                    const double s[3] = { kx * H_[0] + ky * H_[3] + kz * H_[6], ky * H_[4] + kz * H_[7], kz * H_[8] };
                    const bool   home = !kx && !ky && !kz;
                    int          a[3], b[3];
                    bool         any = true;
                    for (int d = 0; d < 3; ++d)
                    {
                        a[d] = std::max(0, int(std::floor((lo[d] - rcut_ - s[d]) / h[d])));
                        b[d] = std::min(nc_[d] - 1, int(std::floor((hi[d] + rcut_ - s[d]) / h[d])));
                        any  = any && a[d] <= b[d];
                    }
                    if (!any) continue;
                    const auto gap = [&](int d, int c) { return std::max({ 0.0, c * h[d] + s[d] - hi[d], lo[d] - ((c + 1) * h[d] + s[d]) }); };
                    for (int cx = a[0]; cx <= b[0]; ++cx)
                        for (int cy = a[1]; cy <= b[1]; ++cy)
                            for (int cz = a[2]; cz <= b[2]; ++cz)
                            {
                                const double  gx = gap(0, cx), gy = gap(1, cy), gz = gap(2, cz);
                                const int64_t cb = (int64_t(cx) * nc_[1] + cy) * nc_[2] + cz;
                                if (gx * gx + gy * gy + gz * gz >= rcut2_ || (home && cb < ca)) continue;
                                pairsOf(ca, cb, home && cb == ca, s[0], s[1], s[2]);
                            }
                }
    }

    struct Step
    {
        int a, b, c;
    };
    int32_t              n_ = 0;
    double               L_[3] = {}, H_[9] = {}, rcut_ = 0.0, rcut2_ = 0.0;
    bool                 tilted_ = false;
    int                  nc_[3] = {};
    int64_t              cells_ = 0;
    std::vector<int32_t> order_;
    std::vector<int64_t> start_;
    std::vector<double>  px_, py_, pz_;
    std::vector<Step>    half_;
};

// Force divided by distance and its derivative dF/dr. The formulas go on beyond the cutoffs.
struct PairForce
{
    double lj, coul, vlj, vcoul, slopeLj, slopeCoul;
};

inline PairForce pairForce(const Shape& s, double r, double r2, double c6, double c12, double qq)
{
    PairForce p{ 0, 0, 0, 0, 0, 0 };
    if (c6 != 0.0 || c12 != 0.0)
    {
        s.lj(r, c6, c12, p.vlj, p.lj, p.slopeLj);
        p.lj /= r;
    }
    if (qq != 0.0 && s.field)
    {
        const double ri = 1.0 / r;
        p.vcoul     = qq * (ri + s.krf * r2 - s.crf);
        p.coul      = qq * (ri * ri * ri - 2.0 * s.krf);
        p.slopeCoul = -2.0 * qq * (ri * ri * ri + s.krf);
    }
    else if (qq != 0.0)
    {
        const double br = s.beta * r, ec = std::erfc(br) / r, g = s.tb * std::exp(-br * br);
        p.vcoul     = qq * (ec - s.coulShift);
        p.coul      = qq * (ec + g) / r2;
        p.slopeCoul = -2.0 * qq * ((ec + g) / r2 + s.beta * s.beta * g);
    }
    return p;
}

Shape shapeOf(const double* par)
{
    Shape s;
    s.rc = par[0], s.rq = par[1], s.rsw = par[2], s.field = par[3] != 0.0, s.beta = par[4], s.coulShift = par[5], s.krf = par[6], s.crf = par[7];
    s.a6 = par[8], s.b6 = par[9], s.s6 = par[10], s.a12 = par[11], s.b12 = par[12], s.s12 = par[13], s.potentialSwitch = par[14] != 0.0;
    s.fel = par[15], s.edge = par[16], s.reach = std::max(s.rc, s.rq), s.tb = 2.0 * s.beta / std::sqrt(kPi);
    return s;
}

template<typename F>
void inParallel(int threads, F&& work)
{
    std::vector<std::thread> pool;
    for (int t = 1; t < threads; ++t) pool.emplace_back(work, t);
    work(0);
    for (auto& t : pool) t.join();
}
} // namespace

extern "C" {

// exStart/exJ: for each atom all excluded partners in rising order (both directions)
// out: fLj[3n], fC[3n] (added to), edgeF[n] (largest force that hangs on the decision r < rc), e[4], vir[12], count[2], closest[1]
//      noise[8n], may be null: derivative of the force on an atom by its own position (xx yy zz xy xz yz), sum of the squared norms of the derivatives
//      of its pair forces, sum of the squares of its pair forces. What rounding does to a force follows from these.
int bead_pairs(int32_t n, const double* x, const double* box, const double* par, const double* q, const int32_t* type, int32_t nt, const double* c6m, const double* c12m,
              const int64_t* exStart, const int32_t* exJ, int32_t threads, double* fLj, double* fC, double* edgeF, double* e, double* vir, int64_t* count, double* closest,
              double* noise)
{
    const Shape  s = shapeOf(par);
    const double edge = s.edge;
    Cells        cells;
    if (const int bad = cells.build(n, x, box, s.reach + edge)) return bad;
    threads = std::max(1, threads);
    const size_t                     width = noise ? 15 : 7;
    std::vector<Sums>                sums(threads);
    std::vector<std::vector<double>> buf(threads);
    inParallel(threads, [&](int t) {
        Sums& u = sums[t];
        buf[t].assign(width * size_t(n), 0.0);
        double *lj = buf[t].data(), *co = lj + 3 * size_t(n), *ed = lj + 6 * size_t(n), *nz = lj + 7 * size_t(n);
        cells.each(t, threads, exStart, exJ, [&](int32_t i, int32_t j, double r2, double dx, double dy, double dz) {
            const double    r = std::sqrt(r2);
            const size_t    k = size_t(type[i]) * nt + type[j];
            PairForce       p = pairForce(s, r, r2, c6m[k], c12m[k], s.fel * q[i] * q[j]);
            const bool      el = std::abs(r - s.rc) < edge, ec = std::abs(r - s.rq) < edge;
            if (el || ec)
            {
                // Whatever hangs on it: a program may decide for the two forces one by one, or end that of the charges somewhere else. Between two oxygens of water at 0.9 nm they are 0.031 and -0.026 kJ/mol/nm.
                const double l = el ? p.lj : 0.0, c = ec ? p.coul : 0.0, f = std::max({ std::abs(l), std::abs(c), std::abs(l + c) }) * r;
                ed[i] += f, ed[j] += f;
                u.edgeE[0] += el ? std::abs(p.vlj) : 0.0, u.edgeE[1] += ec ? std::abs(p.vcoul) : 0.0;
                ++u.edgePairs;
            }
            if (!(r < s.reach)) return;
            if (!(r < s.rc)) p.lj = p.vlj = p.slopeLj = 0.0;
            if (!(r < s.rq)) p.coul = p.vcoul = p.slopeCoul = 0.0;
            const double gl = p.lj, gc = p.coul, slope = p.slopeLj + p.slopeCoul;
            ++u.pairs;
            u.closest = std::min(u.closest, r);
            u.e[0] += p.vlj, u.e[1] += p.vcoul;
            addVirial(u.vir[0], gl, dx, dy, dz), addVirial(u.vir[1], gc, dx, dy, dz);
            const size_t a = 3 * size_t(i), b = 3 * size_t(j);
            lj[a] -= gl * dx, lj[a + 1] -= gl * dy, lj[a + 2] -= gl * dz, lj[b] += gl * dx, lj[b + 1] += gl * dy, lj[b + 2] += gl * dz;
            co[a] -= gc * dx, co[a + 1] -= gc * dy, co[a + 2] -= gc * dz, co[b] += gc * dx, co[b + 1] += gc * dy, co[b + 2] += gc * dz;
            if (noise)
            {
                const double g = gl + gc, c = (slope - g) / r2, k2 = 2.0 * g * g + slope * slope, f2 = (gl * gl + gc * gc) * r2;
                const double h[6] = { g + c * dx * dx, g + c * dy * dy, g + c * dz * dz, c * dx * dy, c * dx * dz, c * dy * dz };
                for (const int32_t m : { i, j })
                {
                    double* z = nz + 8 * size_t(m);
                    for (int d = 0; d < 6; ++d) z[d] += h[d];
                    z[6] += k2, z[7] += f2;
                }
            }
        });
    });
    for (int k = 0; k < 4; ++k) e[k] = 0.0;
    for (int k = 0; k < 12; ++k) vir[k] = 0.0;
    count[0] = count[1] = 0, *closest = 1e30;
    for (int t = 0; t < threads; ++t)
    {
        const Sums& u = sums[t];
        e[0] += u.e[0], e[1] += u.e[1], e[2] += u.edgeE[0], e[3] += u.edgeE[1];
        for (int k = 0; k < 6; ++k) vir[k] += u.vir[0][k], vir[6 + k] += u.vir[1][k];
        count[0] += u.pairs, count[1] += u.edgePairs, *closest = std::min(*closest, u.closest);
        const double* b = buf[t].data();
        for (size_t k = 0; k < 3 * size_t(n); ++k) fLj[k] += b[k], fC[k] += b[3 * size_t(n) + k];
        for (size_t k = 0; k < size_t(n); ++k) edgeF[k] += b[6 * size_t(n) + k];
        for (size_t k = 0; noise && k < 8 * size_t(n); ++k) noise[k] += b[7 * size_t(n) + k];
    }
    return 0;
}

// Does the error of the forces look like pairs that a list has lost (or counted twice)?
// body[n]: rigid body or atom group of each atom, err[3 nb]: error of the force on it, w[nb]: 1 / variance of one component of that error.
// For every pair with r0 < r < rc the best c with error = c x (force of this pair): -1 a lost pair, +1 a pair counted twice, 0 a correct one.
// shells: bounds of ns shells in rising order, the last one ends at `reach`; beyond the cutoff the forces go on by the same formulas. out[4 ns]: sum of w c, sum of w, number of pairs, unused; found[6 nmax]: i j r c sigma |f| of single pairs with |c| between 0.65 and 1.35
// that stand out by more than `sure` standard errors and look like a mistake: a force that is missing or there twice, and beyond the cutoffs, where it has to be missing, one that is there. Returns how many there are, or -1/-2 as
// bead_pairs.
int64_t bead_lost(int32_t n, const double* x, const double* box, double reach, const double* par, const double* q, const int32_t* type, int32_t nt, const double* c6m, const double* c12m,
                 const int64_t* exStart, const int32_t* exJ, int32_t threads, const int32_t* body, const double* err, const double* w, int32_t ns, const double* shells,
                 double* out, double sure, int64_t nmax, double* found)
{
    const Shape s = shapeOf(par);
    Cells       cells;
    if (const int bad = cells.build(n, x, box, reach)) return -bad;
    threads = std::max(1, threads);
    std::vector<std::vector<double>> sum(threads), hit(threads);
    std::vector<int64_t>             hits(threads, 0);
    const double                     r0 = shells[0];
    inParallel(threads, [&](int t) {
        sum[t].assign(4 * size_t(ns), 0.0);
        cells.each(t, threads, exStart, exJ, [&](int32_t i, int32_t j, double r2, double dx, double dy, double dz) {
            const double r = std::sqrt(r2);
            const int32_t a = body[i], b = body[j];
            if (!(r > r0) || a == b) return;
            const size_t    k = size_t(type[i]) * nt + type[j];
            const PairForce p = pairForce(s, r, r2, c6m[k], c12m[k], s.fel * q[i] * q[j]);
            const double    g = p.lj + p.coul, *ea = err + 3 * size_t(a), *eb = err + 3 * size_t(b);
            const double    ww = g * g * r2 * (w[a] + w[b]); // 1 / variance of c
            if (!(ww > 0.0)) return;
            const double wc = -g * (w[a] * (ea[0] * dx + ea[1] * dy + ea[2] * dz) - w[b] * (eb[0] * dx + eb[1] * dy + eb[2] * dz));
            int          m = ns - 1;
            while (m > 0 && r < shells[m]) --m;
            double* o = sum[t].data() + 4 * size_t(m);
            o[0] += wc, o[1] += ww, o[2] += 1.0;
            const double c = wc / ww;
            const bool   inside = r < s.rc || (r < s.rq && q[i] * q[j] != 0.0);
            if (std::abs((inside ? std::abs(c) : c) - 1.0) < 0.35 && wc * wc > sure * sure * ww)
            {
                ++hits[t];
                if (int64_t(hit[t].size()) < 6 * nmax)
                    for (const double v : { double(i), double(j), r, c, 1.0 / std::sqrt(ww), std::abs(g) * r }) hit[t].push_back(v);
            }
        });
    });
    int64_t total = 0, put = 0;
    for (int k = 0; k < 4 * ns; ++k) out[k] = 0.0;
    for (int t = 0; t < threads; ++t)
    {
        for (int k = 0; k < 4 * ns; ++k) out[k] += sum[t][size_t(k)];
        total += hits[t];
        for (size_t k = 0; k + 6 <= hit[t].size() && put < nmax; k += 6, ++put) std::copy_n(hit[t].data() + k, 6, found + 6 * put);
    }
    return total;
}

// Pairs within the cutoff that a list of the given radius doesn't have to hold, because they were farther apart than that at one of m earlier times, when the list may have been made.
// xOld[3 n m], boxOld[9 m]: the positions then. out[10 nmax]: i, j, distance now, largest distance then, force / distance of Lennard-Jones and Coulomb, their energies, unused (2).
// Returns how many there are, or -1/-2 as bead_pairs.
int64_t bead_aged(int32_t n, const double* x, const double* box, const double* par, const double* q, const int32_t* type, int32_t nt, const double* c6m, const double* c12m,
                 const int64_t* exStart, const int32_t* exJ, int32_t threads, int32_t m, const double* xOld, const double* boxOld, double radius, int64_t nmax, double* out)
{
    const Shape s = shapeOf(par);
    Cells       cells;
    if (const int bad = cells.build(n, x, box, s.reach)) return -bad;
    const auto apart = [](const double* a, const double* b, const double* H) {
        double d[3] = { b[0] - a[0], b[1] - a[1], b[2] - a[2] };
        for (int k = 2; k >= 0; --k)
        {
            const double t = std::nearbyint(d[k] / H[4 * k]);
            for (int e = 0; e <= k; ++e) d[e] -= t * H[3 * k + e];
        }
        return std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    };
    std::vector<double> went(size_t(n) * size_t(m)); // how far each bead has gone since: most pairs can be left out by that alone
    for (int32_t k = 0; k < m; ++k)
        for (int32_t i = 0; i < n; ++i) went[size_t(k) * n + i] = apart(xOld + 3 * (size_t(k) * n + i), x + 3 * size_t(i), box);
    // the box may have changed in between: images of a bead are then a little farther apart than the bead has gone
    double change = 0.0;
    for (int32_t k = 0; k < 9 * m; ++k) change = std::max(change, std::abs(boxOld[k] - box[k % 9]));
    threads = std::max(1, threads);
    std::vector<std::vector<double>> hit(threads);
    inParallel(threads, [&](int t) {
        cells.each(t, threads, exStart, exJ, [&](int32_t i, int32_t j, double r2, double, double, double) {
            const double r = std::sqrt(r2);
            double       far = 0.0;
            for (int32_t k = 0; k < m; ++k)
            {
                const double* w = went.data() + size_t(k) * n;
                if (r + w[i] + w[j] + 3.0 * change <= radius) continue;
                const double* y = xOld + 3 * size_t(k) * n;
                far             = std::max(far, apart(y + 3 * size_t(i), y + 3 * size_t(j), boxOld + 9 * k));
            }
            if (!(far > radius)) return;
            const size_t k = size_t(type[i]) * nt + type[j];
            PairForce    p = pairForce(s, r, r2, c6m[k], c12m[k], s.fel * q[i] * q[j]);
            if (!(r < s.rc)) p.lj = p.vlj = 0.0;
            if (!(r < s.rq)) p.coul = p.vcoul = 0.0;
            for (const double v : { double(i), double(j), r, far, p.lj, p.coul, p.vlj, p.vcoul, 0.0, 0.0 }) hit[t].push_back(v);
        });
    });
    int64_t total = 0;
    for (const auto& h : hit)
        for (size_t k = 0; k + 10 <= h.size(); k += 10, ++total)
            if (total < nmax) std::copy_n(h.data() + k, 10, out + 10 * total);
    return total;
}

// Excluded pairs i < j (nearest image). reach: rcoulomb of the run input. A mesh has counted every pair; GROMACS takes an excluded one off again only if it is closer than that. Farther
// apart the two charges see each other like all others, and if the real space of this splitting ends beyond `reach`, their share of it is added here.
// e: energy; vir[6]; far: largest distance; edgeF[n] (may be null), edgeE: what hangs on the decision r < reach for pairs within `edge` of it
void bead_excluded(int64_t m, const int32_t* pair, const double* x, const double* box, const double* par, const double* q, double reach, double* f, double* e, double* vir, double* far,
                   double* edgeF, double* edgeE)
{
    const Shape  s    = shapeOf(par);
    const double beta = s.beta, tb = s.tb, fel = s.fel;
    double       sum = 0.0;
    for (int k = 0; k < 6; ++k) vir[k] = 0.0;
    *far = *edgeE = 0.0;
    for (int64_t k = 0; k < m; ++k)
    {
        const size_t i = size_t(pair[2 * k]), j = size_t(pair[2 * k + 1]);
        double       d[3];
        for (int a = 0; a < 3; ++a) d[a] = x[3 * j + a] - x[3 * i + a];
        for (int a = 2; a >= 0; --a)
        {
            const double kk = std::nearbyint(d[a] / box[4 * a]);
            for (int b = 0; b <= a; ++b) d[b] -= box[3 * a + b] * kk;
        }
        const double qq = fel * q[i] * q[j], r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2], r = std::sqrt(r2), br = beta * r;
        *far = std::max(*far, r);
        if (qq == 0.0) continue;
        if (edgeF && std::abs(r - reach) < s.edge)
        {
            const double jump = std::abs(qq) * (s.field ? 2.0 * std::abs(s.krf) * r : 1.0 / r2);
            edgeF[i] += jump, edgeF[j] += jump, *edgeE += std::abs(qq) * (s.field ? std::abs(s.crf - s.krf * r2) : 1.0 / r);
        }
        double g, v;
        if (!(r < reach))
        {
            if (s.field || !(r < s.rq)) continue;
            const double w = std::erfc(br) / r;
            v = s.coulShift - w;
            g = (tb * std::exp(-br * br) + w) / r2;
        }
        else if (s.field)
        {
            v = s.crf - s.krf * r2;
            g = -2.0 * s.krf;
        }
        else if (br < 1e-3)
        {
            const double z = br * br; // erf(br)/r and its derivative as series
            v = tb * (1.0 - z / 3.0 + z * z / 10.0);
            g = -tb * beta * beta * (2.0 / 3.0 - 2.0 * z / 5.0 + z * z / 7.0);
        }
        else
        {
            v = std::erf(br) / r;
            g = (tb * std::exp(-br * br) - v) / r2;
        }
        sum -= qq * v;
        g *= qq; // force on j is g d
        addVirial(vir, g, d[0], d[1], d[2]);
        for (int a = 0; a < 3; ++a) f[3 * i + a] -= g * d[a], f[3 * j + a] += g * d[a];
    }
    *e = sum;
}

// Cardinal B-spline weights of order p at the fraction w in [0,1): M_p(w), M_p(w+1), .. for the mesh points k0, k0-1, .., and derivatives.
static void splines(int p, double w, double* m, double* dm)
{
    // de Boor recursion in terms of M_n(u) = u/(n-1) M_{n-1}(u) + (n-u)/(n-1) M_{n-1}(u-1), u = w + j
    double a[16] = {}, b[16] = {};
    a[0] = 1.0; // M_1(w) = 1 on [0,1); a[j] = M_n(w + j)
    for (int n = 2; n <= p; ++n)
    {
        if (n == p)
            for (int j = 0; j < p; ++j) dm[j] = (j < p - 1 ? a[j] : 0.0) - (j > 0 ? a[j - 1] : 0.0); // M_p'(u) = M_{p-1}(u) - M_{p-1}(u-1)
        for (int j = 0; j < n; ++j)
        {
            const double u = w + j;
            b[j] = (u * (j < n - 1 ? a[j] : 0.0) + (n - u) * (j > 0 ? a[j - 1] : 0.0)) / (n - 1);
        }
        std::copy(b, b + n, a);
    }
    std::copy(a, a + p, m);
}

// x = u[0] a + u[1] b + u[2] c
static inline void fractions(const double* x, const double* box, double* u)
{
    u[2] = x[2] / box[8];
    u[1] = (x[1] - u[2] * box[7]) / box[4];
    u[0] = (x[0] - u[1] * box[3] - u[2] * box[6]) / box[0];
}

// grid[K0][K1][K2] += charges
void bead_spread(int64_t n, const double* x, const double* q, const double* box, const int32_t* K, int32_t p, double* grid)
{
    for (int64_t i = 0; i < n; ++i)
    {
        if (q[i] == 0.0) continue;
        double m[3][16], dm[16], part[3];
        int    k0[3];
        fractions(x + 3 * i, box, part);
        for (int d = 0; d < 3; ++d)
        {
            const double u = (part[d] - std::floor(part[d])) * K[d];
            k0[d]    = int(u);
            splines(p, u - k0[d], m[d], dm);
        }
        for (int a = 0; a < p; ++a)
        {
            const int64_t ga = ((k0[0] - a) % K[0] + K[0]) % K[0];
            for (int b = 0; b < p; ++b)
            {
                const int64_t gb = ((k0[1] - b) % K[1] + K[1]) % K[1];
                const double  w  = q[i] * m[0][a] * m[1][b];
                double*       row = grid + (ga * K[1] + gb) * K[2];
                for (int c = 0; c < p; ++c) row[((k0[2] - c) % K[2] + K[2]) % K[2]] += w * m[2][c];
            }
        }
    }
}

// f -= q dPhi/dx, with Phi on the mesh
void bead_gather(int64_t n, const double* x, const double* q, const double* box, const int32_t* K, int32_t p, const double* phi, double* f)
{
    for (int64_t i = 0; i < n; ++i)
    {
        if (q[i] == 0.0) continue;
        double m[3][16], dm[3][16], g[3] = { 0, 0, 0 }, part[3];
        int    k0[3];
        fractions(x + 3 * i, box, part);
        for (int d = 0; d < 3; ++d)
        {
            const double u = (part[d] - std::floor(part[d])) * K[d];
            k0[d]    = int(u);
            splines(p, u - k0[d], m[d], dm[d]);
        }
        for (int a = 0; a < p; ++a)
        {
            const int64_t ga = ((k0[0] - a) % K[0] + K[0]) % K[0];
            for (int b = 0; b < p; ++b)
            {
                const int64_t gb  = ((k0[1] - b) % K[1] + K[1]) % K[1];
                const double* row = phi + (ga * K[1] + gb) * K[2];
                double        s = 0.0, ds = 0.0;
                for (int c = 0; c < p; ++c)
                {
                    const double v = row[((k0[2] - c) % K[2] + K[2]) % K[2]];
                    s += v * m[2][c], ds += v * dm[2][c];
                }
                g[0] += dm[0][a] * m[1][b] * s, g[1] += m[0][a] * dm[1][b] * s, g[2] += m[0][a] * m[1][b] * ds;
            }
        }
        const double fx = q[i] * g[0] * K[0] / box[0], fy = (q[i] * g[1] * K[1] - box[3] * fx) / box[4], fz = (q[i] * g[2] * K[2] - box[6] * fx - box[7] * fy) / box[8];
        f[3 * i] -= fx, f[3 * i + 1] -= fy, f[3 * i + 2] -= fz;
    }
}

// values of M_p at the integers 1 .. p-1, for the Euler factors of the mesh
void bead_spline_nodes(int32_t p, double* m)
{
    double dm[16];
    splines(p, 0.0, m, dm); // M_p(0), M_p(1), ..
}

} // extern "C"
