// Systems and FP64 forces for the tests of atlas_v79_pairs.cuh (ATLAS). The reference knows nothing of lists and kernels: all pairs within the cutoffs, all images,
// potentials written down from the manual of GROMACS.
#ifndef ATLAS_V79_FORCES_CUH
#define ATLAS_V79_FORCES_CUH
#include "bench79.cuh"

#ifndef ATLAS_PLANNED
#    define ATLAS_PLANNED(...) (std::getenv("PLAN") ? (void)std::printf(__VA_ARGS__) : (void)0) // PLAN=1: what the planner tries
#endif
#include "atlas_v79_pairs.cuh"

using namespace gmx5x::v79;

inline uint32_t bitsOf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// The run input of a mixture. Water has its own strong level; every other pair of types gets one of 22 strengths and one of six sizes, some pairs only repel, and
// some do not interact at all.
//   rvdw=1.1 modifier=shift|none|switch rswitch=0.9 dispcorr=0   coulomb=rf|ewald|none rcoul=1.1 epsr=15 epsrf=0 (infinite) rtol=1e-5 (erfc(beta rc)) coulshift=1
//   size=1 (factor for the sizes of all beads)
//   direct=1: the plan has a direct sum instead of a mesh. The planner then takes all pairs of the charges, see planPairs()
//   planrc=rcoul planalpha=3.42 (alpha rc of the plan, 0: that of the run input)   buffer=0.012 (nm per step) qbuffer=0.008   dt=0.02 nstcalcenergy=100 nstcomm=100
inline Buffers buffersOf(const Options& o)
{
    Buffers      s;
    const double b = o.num("buffer", 0.012), qb = o.num("qbuffer", 0.008);
    s.lj           = [b](int steps) { return float(0.02 + b * steps); };
    s.coulomb      = [qb](int steps, double, double) { return float(0.02 + qb * steps); };
    return s;
}
inline System systemOf(const Mix& m, const Options& o)
{
    System s;
    s.box.edge = { m.box.a, m.box.b, m.box.c };
    s.box.tilt.xy = float(m.box.xy), s.box.tilt.xz = float(m.box.xz), s.box.tilt.yz = float(m.box.yz);
    const int n = m.n(), T = m.types;
    Rng       r(uint64_t(o.whole("seed", 1)) + 5);
    s.lj.nTypes = T, s.lj.rc = float(o.num("rvdw", 1.1)), s.lj.rSwitch = 0;
    const auto how = o.text("modifier", "shift");
    s.lj.form = how == "none" ? Vdw::Cutoff : how == "switch" ? Vdw::ForceSwitch : Vdw::PotentialShift;
    if (s.lj.form == Vdw::ForceSwitch) s.lj.rSwitch = float(o.num("rswitch", 0.9));
    s.lj.tail = s.lj.tailPressure = o.whole("dispcorr", 0) != 0;
    s.lj.table.resize(size_t(T) * size_t(T));
    const double sizes[6] = { 0.47, 0.43, 0.41, 0.395, 0.365, 0.34 };
    for (int i = 0; i < T; ++i)
        for (int j = i; j < T; ++j)
        {
            const bool   water = i == m.water && j == m.water;
            const double sigma = o.num("size", 1) * sizes[water || T <= 2 ? 0 : r.below(6)], eps = water ? 4.65 : 0.5 + 0.35 * r.below(22);
            const int    kind  = i == j ? 0 : r.below(20);
            const bool   site  = o.num("sites", 0) > 0 && j == T - 1; // of the last type, without forces
            const double c6 = site || kind == 1 || kind == 2 ? 0 : 4 * eps * std::pow(sigma, 6), c12 = site || kind == 2 ? 0 : 4 * eps * std::pow(sigma, 12);
            s.lj.table[size_t(i * T + j)] = s.lj.table[size_t(j * T + i)] = { float(6 * c6), float(12 * c12) };
        }
    for (int t = 0; t < T; ++t) s.stockType.push_back(t);
    bool charged = false;
    for (int i = 0; i < n; ++i)
    {
        const uint4& u = m.p.at[size_t(i)];
        const V3     x = m.box.nm(double(u.x) * 0x1p-32, double(u.y) * 0x1p-32, double(u.z) * 0x1p-32);
        s.x.push_back({ float(x.x), float(x.y), float(x.z) }), s.v.push_back({ 0, 0, 0 }), s.mass.push_back(72), s.charge.push_back(float(m.q(i))), charged = charged || m.q(i) != 0;
        // groups at random: whoever forgets to mask the word gets nonsense
        s.word.push_back(uint32_t(m.typeOf(i)) | uint32_t(r.below(8)) << bead::kTcShift | uint32_t(r.below(5)) << bead::kComShift | (m.q(i) != 0 ? bead::kCharged : 0) | (r.below(2) ? bead::kBonded : 0));
    }
    if (!charged) s.charge.clear();
    s.exclStart = m.exclStart, s.exclBead = m.exclAtoms, s.moleculeStart = m.moleculeStart;
    const auto c = o.text("coulomb", "rf");
    s.el.form   = !charged || c == "none" ? Coulomb::None : c == "ewald" ? Coulomb::Ewald : Coulomb::ReactionField;
    const double epsr = o.num("epsr", 15), epsrf = o.num("epsrf", 0);
    s.el.epsfac = 138.935458 / epsr, s.el.rc = double(float(o.num("rcoul", 1.1)));
    if (s.el.form == Coulomb::ReactionField)
        s.el.kRf = epsrf == 0 ? 0.5 / std::pow(s.el.rc, 3) : (epsrf - epsr) / ((2 * epsrf + epsr) * std::pow(s.el.rc, 3)), s.el.cRf = 1 / s.el.rc + s.el.kRf * s.el.rc * s.el.rc;
    if (s.el.form == Coulomb::Ewald)
    {
        double lo = 0, hi = 20;
        for (int k = 0; k < 100; ++k) (std::erfc(0.5 * (lo + hi) * s.el.rc) > o.num("rtol", 1e-5) ? lo : hi) = 0.5 * (lo + hi);
        s.el.beta = lo, s.el.shift = o.whole("coulshift", 1) ? std::erfc(lo * s.el.rc) / s.el.rc : 0;
    }
    s.periods.dt = o.num("dt", 0.02), s.periods.energyCalc = o.whole("nstcalcenergy", 100), s.periods.log = s.periods.energyOut = 1000, s.coupling.nstcomm = o.whole("nstcomm", 100);
    s.buffers = buffersOf(o);
    sortTypes(s);
    tailCorrection(s);
    return s;
}
inline ChargePlan chargePlanOf(const System& s, const Options& o)
{
    ChargePlan c;
    c.form = s.el.form, c.rc = s.el.rc;
    c.direct = c.form == Coulomb::Ewald && o.whole("direct", 0) != 0;
    if (c.form == Coulomb::Ewald) c.rc = o.num("planrc", s.el.rc), c.beta = o.num("planalpha", 3.42) > 0 ? o.num("planalpha", 3.42) / c.rc : s.el.beta;
    return c;
}

// What the loop keeps for a direct sum: position and charge of each charge side by side (State::pointOfCharge) and the table in which the pieces add up the forces
// (ewald::ChargeSums). HalfWork reads the first, so without fill() it has no positions.
struct ChargeTable
{
    Dev<uint4> point;
    Dev<float> sum;
    Dev<int>   finished;
    // table: the forces go to the table, and the last piece gives them to the beads, or nobody if `leave`. Otherwise every piece adds to the beads.
    template<class Work>
    void fill(Work& w, const State& st, cudaStream_t stream, bool table = false, bool leave = false)
    {
        const size_t             n = size_t(w.d.n);
        const auto               slot = down(w.d.of.own, n, stream);
        const auto               p = down(st.p, size_t(st.n), stream);
        const auto               charge = down(w.d.of.charge, size_t(st.n), stream);
        std::vector<uint4>       at(n);
        for (size_t i = 0; i < n; ++i) at[i] = p[size_t(slot[i])], at[i].w = bitsOf(charge[size_t(slot[i])]);
        point.up(at, stream);
        w.sums = {}, w.sums.d_point = point.d, w.sums.n = w.d.n;
        if (!table) return;
        sum.alloc(3 * size_t(w.sums.stride())), finished.alloc(1);
        w.sums.d_sum = sum.d, w.sums.d_finished = finished.d, w.sums.d_slot = w.d.of.own, w.sums.leave = leave;
    }
};

struct Terms // energies, virial -1/2 sum r f (xx yy zz xy xz yz), forces in the input order
{
    double          lj = 0, coulSr = 0, coulRecip = 0, w[6] = {}, size = 0; // size: sum of the absolute energies, which decides about the rounding errors
    bool            far = false;                                         // an excluded pair of charges is beyond the cutoff of the run input, with Ewald
    std::vector<V3> f;
    std::vector<double> parts; // sum of the absolute pair forces of each bead: for close pairs the rounding of the coordinates decides, 1e-7 nm in 0.3 nm times 14
    std::vector<double> edge;  // the same over pairs that sit at a cutoff to 6e-7 nm: in FP32 they may be on its other side
    double              square = 0; // sum of the squared pair energies: some close pairs have most of the energy
    void                add(int i, const V3& r, double fs, double half)
    {
        const V3 g = r * fs;
        f[size_t(i)] += g, parts[size_t(i)] += std::sqrt(g.dot(g));
        const double v[6] = { r.x * g.x, r.y * g.y, r.z * g.z, r.x * g.y, r.x * g.z, r.y * g.z };
        for (int k = 0; k < 6; ++k) w[k] += half * v[k];
    }
};
inline void ljExact(const LennardJones& p, double r, double c6, double c12, double& e, double& fs)
{
    const double rc = double(p.rc), rs = double(p.rSwitch);
    const auto   part = [&](double power, double& v, double& f) { // of r^-power
        v = std::pow(r, -power), f = power * std::pow(r, -power - 1);
        if (p.form == Vdw::Cutoff) return;
        if (p.form == Vdw::PotentialShift) { v -= std::pow(rc, -power); return; }
        // force + A s^2 + B s^3, which makes the force and its slope zero at the cutoff; the potential is its integral from the cutoff
        const double d = rc - rs, F = power * std::pow(rc, -power - 1), S = -power * (power + 1) * std::pow(rc, -power - 2);
        const double B = (2 * F - S * d) / (d * d * d), A = (S * d - 3 * F) / (d * d), s = std::max(0.0, r - rs);
        const auto   whole = [&](double x) { return A * x * x * x / 3 + B * x * x * x * x / 4; };
        v += whole(d) - whole(s) - std::pow(rc, -power), f += A * s * s + B * s * s * s;
    };
    double v6, f6, v12, f12;
    part(6, v6, f6), part(12, v12, f12);
    e = c12 * v12 - c6 * v6, fs = (c12 * f12 - c6 * f6) / r;
}
// The sum over all pairs at `at` (fractions and words, input order).
inline Terms exact(const Mix& m, const System& s, const ChargePlan& c, const std::vector<uint4>& at)
{
    constexpr double root = 1.77245385090551602730;
    Terms            t;
    const int        n = m.n(), T = s.lj.nTypes;
    const bool       field = c.form == Coulomb::ReactionField, ewald = c.form == Coulomb::Ewald, charges = field || ewald;
    const double     ke = s.el.epsfac, rcoul = s.el.rc, beta = s.el.beta, plan = charges ? c.rc : 0;
    t.f.resize(size_t(n)), t.parts.resize(size_t(n)), t.edge.resize(size_t(n));
    const auto at0 = [](double r, double rc) { return rc > 0 && std::abs(r - rc) < 6e-7; };
    // Forces of the plan; energies as stock books them: what the run input asks for in real space, and the rest of the plan's real space beside the mesh
    const auto smooth = [&](double a, double r) { return r > 0 ? std::erf(a * r) / r : 2 * a / root; };
    const auto pair   = [&](int i, int j, const V3& d, double r, bool excluded) {
        const double qq = ke * double(s.charge[size_t(i)]) * double(s.charge[size_t(j)]);
        if (qq == 0) return;
        if (at0(r, plan) || at0(r, rcoul)) t.edge[size_t(i)] += 2 * std::abs(qq) / (r * r);
        double fs = 0, all = 0, sr = 0;
        if (field)
        {
            if (r >= rcoul) return;
            fs = qq * ((excluded ? 0 : 1 / (r * r * r)) - 2 * s.el.kRf), sr = all = qq * ((excluded ? 0 : 1 / r) + s.el.kRf * r * r - s.el.cRf);
        }
        else
        {
            const double x = c.beta * r, gauss = 2 * c.beta / root * std::exp(-x * x);
            t.far = t.far || (excluded && r >= rcoul);
            if (excluded && r < rcoul) fs = -qq * (std::erf(x) / r - gauss) / (r * r), all = -qq * smooth(c.beta, r), sr = -qq * smooth(beta, r);
            else if (r < plan)
            {
                const double shift = r < rcoul ? s.el.shift : 0;
                fs = qq * (std::erfc(x) / r + gauss) / (r * r), all = qq * (std::erfc(x) / r - shift), sr = r < rcoul ? qq * (std::erfc(beta * r) / r - shift) : 0;
            }
        }
        t.coulSr += 0.5 * sr, t.coulRecip += 0.5 * (all - sr), t.size += 0.5 * std::abs(all), t.square += 0.5 * all * all;
        t.add(i, d, fs, -0.25);
    };
    allPairs(m.box, at, std::max(double(s.lj.rc), plan) + 1e-6, [&](int i, int j, const V3& d, double r2) {
        if (i == j || m.excluded(i, j)) return;
        const double r = std::sqrt(r2);
        if (r < double(s.lj.rc) + 1e-6)
        {
            const auto c = s.lj.table[size_t(at[size_t(i)].w & bead::kTypeMask) * size_t(T) + size_t(at[size_t(j)].w & bead::kTypeMask)];
            double     e = 0, fs = 0;
            if (c[0] != 0 || c[1] != 0) ljExact(s.lj, r, double(c[0]) / 6, double(c[1]) / 12, e, fs); // r may be 0 otherwise
            if (at0(r, double(s.lj.rc))) t.edge[size_t(i)] += std::abs(fs) * r;
            if (r < double(s.lj.rc)) t.lj += 0.5 * e, t.size += 0.5 * std::abs(e), t.square += 0.5 * e * e, t.add(i, d, fs, -0.25);
        }
        if (charges) pair(i, j, d, r, false); // knows its own cutoffs
    });
    double sum2 = 0;
    for (int i = 0; charges && i < n; ++i)
    {
        sum2 += double(s.charge[size_t(i)]) * double(s.charge[size_t(i)]);
        for (int a = m.exclStart[size_t(i)]; a < m.exclStart[size_t(i) + 1]; ++a)
        {
            const int j = m.exclAtoms[size_t(a)];
            const V3  d = m.nearest(at[size_t(i)], at[size_t(j)]);
            pair(i, j, d, std::sqrt(d.dot(d)), true);
        }
    }
    if (field) t.coulSr -= 0.5 * ke * s.el.cRf * sum2;
    if (ewald) t.coulSr -= ke * beta / root * sum2, t.coulRecip -= ke * (c.beta - beta) / root * sum2;
    return t;
}
#endif // ATLAS_V79_FORCES_CUH
