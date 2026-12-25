// CG-V79: how far a list has to reach beyond its cutoff (ORION). Host only. Stock's estimate for lists of single pairs (mdlib/calc_verletbuf.cpp) with formulas
// of its own, because it is needed without mdrun, for up to 2,048 types and for charges alone. Everything comes from the run input, nothing from a checkpoint,
// so a run that goes on and one that restarts have the same lists.
//
// Beads move freely for the time that a list lives, each with a Gaussian spread; a pair that wasn't in the list and comes inside the cutoff is missed. Stock adds
// up what is missed without signs. Two limits, as in V78, whose energies drift by less than 1 kJ/mol per ns and 1,000 beads:
//   Lennard-Jones: the energy tolerance of the run input and 0.4 % of its pressure tolerance; the second one decides
//   charges:       2 % of the energy tolerance, and per charged bead instead of per bead, or a few ions in much water could lose anything
#ifndef GMX5X_ORION_V79_BUFFER_HPP
#define GMX5X_ORION_V79_BUFFER_HPP

#include "orion_v79_system.hpp"

#include <algorithm>
#include <limits>
#include <map>

namespace gmx5x
{
namespace v79
{

class BufferEstimate
{
public:
    static constexpr double kPressureShare = 0.004, kChargeShare = 0.02, kGrid = 0.001; // nm

    BufferEstimate(const System& s, double energyTolerance, double pressureTolerance) :
        energy_(energyTolerance), pressure_(pressureTolerance * kPressureShare), dt_(s.periods.dt), beads_(double(s.size())), charged_(double(std::count_if(s.charge.begin(), s.charge.end(), [](float q) { return q != 0.0f; }))),
        rc_(double(s.lj.rc)), nTypes_(std::size_t(s.lj.nTypes)), epsfac_(s.el.epsfac), kRf_(s.el.kRf), table_(s.lj.table)
    {
        movers(s);
        kT_      = 0.00831446261815324 * temperature(s);
        density_ = density(s, std::max(rc_, s.el.form == Coulomb::None ? 0.0 : s.el.rc));
        potential(s);
    }

    // For lists that serve `steps` steps, the one that they are made in included. nm beyond the cutoff
    float lj(int steps)
    {
        float& known = lj_[steps];
        if (known == 0.0f)
            known = smallest(steps, [&](double reach) {
                return drift(steps, reach) <= energy_ && pressureError(steps, reach) <= pressure_;
            });
        return known;
    }
    float coulomb(int steps, double rc, double beta) // beta 0: reaction field or plain cutoff
    {
        float& known = coulomb_[{ double(steps), rc, beta }];
        if (known == 0.0f) known = smallest(steps, [&](double reach) { return chargeDrift(steps, rc, beta, reach) <= energy_ * kChargeShare; });
        return known;
    }

    double drift(int steps, double reach) const // kJ/mol per ps and bead
    {
        return missedLj(time(std::max(1, steps - 1)), reach, 0) / (steps * dt_ * beads_);
    }
    double pressureError(int steps, double reach) const // bar, the mean over the life of the list
    {
        const int last = steps - 1;
        if (last <= 0) return 0.0;
        double sum = 0.0, before = 0.0;
        for (int step = 0, previous = 0;; previous = step, step = std::min(step + 5, last))
        {
            const double now = missedLj(time(step), reach, 1);
            if (step == 0 || step == last) sum += 0.5 * now;
            if (step > 0) sum += 0.5 * (step - previous) * (before + now);
            before = now;
            if (step == last) break;
        }
        return sum / (1 + last) * rc_ * density_ / beads_ * 16.6053906717384659;
    }
    double chargeDrift(int steps, double rc, double beta, double reach) const // kJ/mol per ps and charged bead
    {
        if (charged_ == 0.0) return 0.0;
        // -V' and V'' at the cutoff
        const double br = beta * rc, e = 2.0 / std::sqrt(kPi) * std::exp(-br * br);
        const double slope = beta > 0.0 ? (beta * e / rc + std::erfc(br) / (rc * rc)) : (1.0 / (rc * rc) - 2.0 * kRf_ * rc);
        const double curve = beta > 0.0 ? (2.0 * beta * (1.0 + br * br) * e + 2.0 * std::erfc(br) / rc) / (rc * rc) : (2.0 / (rc * rc * rc) + 2.0 * kRf_);
        const double kT2   = time(std::max(1, steps - 1));
        double       sum   = 0.0;
        for (std::size_t a = 0; a < movers_.size(); ++a)
            for (std::size_t b = a; b < movers_.size(); ++b)
            {
                const Mover &p = movers_[a], &q = movers_[b];
                const double pairs = a == b ? 0.5 * (p.charge * p.charge - p.charge2) : p.charge * q.charge;
                if (!(pairs > 0.0)) continue;
                const Spread                s = spread(kT2, p), t = spread(kT2, q);
                const std::array<double, 4> m = moments(s, t, reach);
                sum += pairs * std::fabs(slope * m[1] + curve * m[2]) * shell(rc + reach + std::sqrt(s.all() + t.all()));
            }
        return epsfac_ * sum / (steps * dt_ * charged_);
    }
    double temperature() const { return kT_ / 0.00831446261815324; }
    double density() const { return density_; }

private:
    static constexpr double kPi = 3.14159265358979323846;

    struct Mover // beads that move alike
    {
        double invMass = 0.0, partner = 0.0, length = 0.0; // 1/m of the heaviest bead at the other end of a constraint, and its length; length 0: moves freely
        std::vector<std::pair<int, double>> ofType;        // Lennard-Jones type, number of beads
        double charge = 0.0, charge2 = 0.0;                // sums of |q| and q^2
    };
    struct Spread // variances: the part of a rotation around a constraint, with two dimensions, and the one with three
    {
        double turn = 0.0, free = 0.0;
        double all() const { return turn + free; }
    };

    double time(int steps) const { return kT_ * (steps * dt_) * (steps * dt_); } // variance times mass
    double shell(double r) const { return 4.0 * kPi * r * r * density_ / beads_; }

    template<typename Good>
    static float smallest(int steps, const Good& good) // on a grid of kGrid, never 0
    {
        if (steps < 1) throw std::logic_error("a list has to live for a step at least");
        int low = 0, high = 1;
        while (!good(high * kGrid))
        {
            low = high, high *= 2;
            if (high * kGrid > 4.0) return std::numeric_limits<float>::infinity();
        }
        while (high - low > 1)
        {
            const int middle = (low + high) / 2;
            (good(middle * kGrid) ? high : low) = middle;
        }
        return float(high * kGrid);
    }

    static Spread spread(double kT2, const Mover& m)
    {
        Spread s;
        if (m.length == 0.0)
        {
            s.free = kT2 * m.invMass;
            return s;
        }
        // Turning around the common centre and moving with it. The mean square chord of a Gaussian angle, a series with the constants 1/3 and 2/45, is an upper limit.
        const double share = 1.0 / (m.partner * (1.0 / m.invMass + 1.0 / m.partner)), arm = m.length * share;
        const double angle = std::min(kT2 * share * m.invMass / (arm * arm), std::sqrt(22.5));
        s.turn = arm * arm * angle / (1.0 + angle / 3.0 + 2.0 / 45.0 * angle * angle);
        s.free = kT2 / (1.0 / m.invMass + 1.0 / m.partner);
        return s;
    }
    // What a pair at a random distance beyond the list loses, for a potential with V, -V', V'' or -V''' = 1 at the cutoff
    static std::array<double, 4> moments(const Spread& a, const Spread& b, double reach)
    {
        const double s2 = a.all() + b.all(), s = std::sqrt(s2);
        if (s2 == 0.0 || reach * reach > 128.0 * s2) return { 0.0, 0.0, 0.0, 0.0 };
        double r = reach, scale = 1.0;
        for (double turn : { a.turn, b.turn })
        {
            if (turn == 0.0) continue; // two dimensions: a Gaussian that touches the right curve from above
            const double x = reach * turn / s2, ex = std::exp(-x * x / (2.0 * turn)), er = std::erfc(x / std::sqrt(2.0 * turn));
            r += -x + std::sqrt(2.0 * turn / kPi) * ex / er;
            scale *= 0.5 * kPi * std::exp(ex * ex / (kPi * er * er)) * er;
        }
        const double g = scale * std::exp(-r * r / (2.0 * s2)) / std::sqrt(2.0 * kPi), c = scale * 0.5 * std::erfc(r / std::sqrt(2.0 * s2)), r2 = r * r;
        return { s * g - r * c, ((r2 + s2) * c - r * s * g) / 2.0, (s * (r2 + 2.0 * s2) * g - r * (r2 + 3.0 * s2) * c) / 6.0,
                 ((r2 * r2 + 6.0 * r2 * s2 + 3.0 * s2 * s2) * c - r * s * (r2 + 5.0 * s2) * g) / 24.0 };
    }
    double missedLj(double kT2, double reach, int order) const // of all pairs; order 0: energy, 1: force
    {
        double sum = 0.0;
        if (kT2 == 0.0) return sum;
        for (std::size_t a = 0; a < movers_.size(); ++a)
            for (std::size_t b = a; b < movers_.size(); ++b)
            {
                const Spread                s = spread(kT2, movers_[a]), t = spread(kT2, movers_[b]);
                const std::array<double, 4> m = moments(s, t, reach);
                double                      w6 = 0.0, w12 = 0.0, pairs = 0.0;
                for (int k = order; k < 4; ++k) w6 += disp_[std::size_t(k)] * m[std::size_t(k - order)], w12 += rep_[std::size_t(k)] * m[std::size_t(k - order)];
                if (w6 == 0.0 && w12 == 0.0) continue;
                w6 /= 6.0, w12 /= 12.0; // the table has 6 C6 and 12 C12
                for (std::size_t i = 0; i < movers_[a].ofType.size(); ++i)
                {
                    const std::pair<int, double>& p   = movers_[a].ofType[i];
                    const std::array<float, 2>*   row = &table_[std::size_t(p.first) * nTypes_];
                    double                        one = 0.0;
                    for (std::size_t j = a == b ? i : 0; j < movers_[b].ofType.size(); ++j)
                    {
                        const std::pair<int, double>& q = movers_[b].ofType[j];
                        const std::array<float, 2>&   c = row[q.first];
                        one += (a == b && i == j ? 0.5 * (q.second - 1.0) : q.second) * std::fabs(double(c[0]) * w6 + double(c[1]) * w12);
                    }
                    pairs += p.second * one;
                }
                sum += pairs * shell(rc_ + reach + std::sqrt(s.all() + t.all()));
            }
        return sum;
    }

    void potential(const System& s) // V, -V', V'' and -V''' of -1/r^6 and 1/r^12 at the cutoff
    {
        if (s.lj.form == Vdw::ForceSwitch) // only the third derivative isn't 0 there
        {
            const auto third = [&](double p) {
                const double from = double(s.lj.rSwitch), d = rc_ - from, c = std::pow(rc_, p + 2.0);
                return p * ((p + 1.0) * (p + 2.0) / std::pow(rc_, p + 3.0) + (6.0 * ((p + 3.0) * rc_ - (p + 1.0) * from) - 2.0 * ((p + 4.0) * rc_ - (p + 1.0) * from)) / (c * d * d));
            }; // stock has rc^(p + 3) in the first part and leaves out the p in front of the second one; the result differs little
            disp_ = { 0.0, 0.0, 0.0, -third(6.0) }, rep_ = { 0.0, 0.0, 0.0, third(12.0) };
            return;
        }
        const double r7 = std::pow(rc_, -7.0), r13 = std::pow(rc_, -13.0);
        disp_ = { 0.0, -6.0 * r7, -42.0 * r7 / rc_, -336.0 * r7 / (rc_ * rc_) };
        rep_  = { 0.0, 12.0 * r13, 156.0 * r13 / rc_, 2184.0 * r13 / (rc_ * rc_) };
    }

    void movers(const System& s)
    {
        const std::size_t   n = std::size_t(s.size());
        std::vector<double> inv(n), partner(n, std::numeric_limits<double>::infinity()), length(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) inv[i] = s.mass[i] > 0.0f ? 1.0 / double(s.mass[i]) : 0.0;
        for (const Term& t : s.of(Kind::Constraint))
            for (std::size_t side = 0; side < 2; ++side)
            {
                const std::size_t me = std::size_t(t.a[side]), other = std::size_t(t.a[1 - side]);
                if (inv[other] > 0.0 && inv[other] < partner[me]) partner[me] = inv[other], length[me] = double(s.types[std::size_t(t.type)].p[0]);
            }
        sites(s, inv);

        const auto grid = [n](const std::vector<double>& values) { // 1 % of the root mean square
            double sum = 0.0, count = 0.0;
            for (std::size_t i = 0; i < n; ++i)
                if (std::isfinite(values[i]) && values[i] > 0.0) sum += values[i] * values[i], count += 1.0;
            return count > 0.0 ? 0.01 * std::sqrt(sum / count) : 1.0;
        };
        const double                                        massGrid = grid(inv), lengthGrid = grid(length);
        std::map<std::array<int64_t, 3>, std::map<int, double>> found;
        std::map<std::array<int64_t, 3>, std::array<double, 2>> charges;
        for (std::size_t i = 0; i < n; ++i)
        {
            if (inv[i] == 0.0) continue;
            const bool turns = length[i] > 0.0 && 0.4 * partner[i] < inv[i]; // a much lighter partner doesn't hold it
            const std::array<int64_t, 3> key = { std::max<int64_t>(1, std::llround(inv[i] / massGrid)), turns ? std::max<int64_t>(1, std::llround(partner[i] / massGrid)) : 0,
                                                 turns ? std::max<int64_t>(1, std::llround(length[i] / lengthGrid)) : 0 };
            found[key][bead::type(s.word[i])] += 1.0;
            const double q = s.charge.empty() ? 0.0 : std::fabs(double(s.charge[i]));
            std::array<double, 2>& c = charges[key];
            c[0] += q, c[1] += q * q;
        }
        for (const auto& f : found)
        {
            Mover m;
            m.invMass = double(f.first[0]) * massGrid, m.partner = double(f.first[1]) * massGrid, m.length = double(f.first[2]) * lengthGrid;
            m.ofType.assign(f.second.begin(), f.second.end());
            m.charge = charges[f.first][0], m.charge2 = charges[f.first][1];
            movers_.push_back(std::move(m));
        }
    }
    static void sites(const System& s, std::vector<double>& inv) // a site moves like a bead of this mass
    {
        for (int round = 0; round < 6; ++round) // sites may be built from sites
        {
            bool all = true;
            for (Kind kind : { Kind::Site2, Kind::Site2FD, Kind::Site3, Kind::Site3FD, Kind::Site3FAD, Kind::Site3Out, Kind::Site4FDN })
                for (const Term& t : s.of(kind))
                {
                    const auto&  p = s.types[std::size_t(t.type)].p;
                    const double a = double(p[0]), b = double(p[1]);
                    double       sum = 0.0;
                    for (std::size_t k = 1; k < std::size_t(kMaxTermBeads) && t.a[k] >= 0; ++k)
                    {
                        const double i = inv[std::size_t(t.a[k])], w = kind == Kind::Site2 ? (k == 1 ? 1.0 - a : a) : k == 1 ? 1.0 - a - b : k == 2 ? a : b;
                        all = all && i > 0.0;
                        sum = kind == Kind::Site2 || kind == Kind::Site3 ? sum + w * w * i : std::max(sum, i); // of the others: like the lightest one
                    }
                    inv[std::size_t(t.a[0])] = sum;
                }
            const std::vector<Term>& many = s.of(Kind::SiteN);
            for (std::size_t k = 0; k < many.size();)
            {
                const int site = many[k].a[0];
                double    sum  = 0.0;
                for (; k < many.size() && many[k].a[0] == site; ++k)
                {
                    const double i = inv[std::size_t(many[k].a[1])], w = double(s.types[std::size_t(many[k].type)].p[1]);
                    all = all && i > 0.0;
                    sum += w * w * i;
                }
                inv[std::size_t(site)] = sum;
            }
            if (all) return;
        }
    }

    static double temperature(const System& s) // the highest one of the thermostat, or the one of the start velocities
    {
        const CouplingSettings& c = s.coupling;
        double                  most = 0.0, freedom = 0.0, twice = 0.0;
        for (int g = 0; g < c.nTc; ++g)
        {
            if (c.tauT[g] >= 0.0) most = std::max(most, c.refT[g]);
            freedom += c.nrdf[g];
        }
        if (most > 0.0 || !(freedom > 0.0)) return most > 0.0 ? most : 300.0;
        for (std::size_t i = 0; i < s.v.size(); ++i)
            for (float v : s.v[i]) twice += double(s.mass[i]) * double(v) * double(v);
        const double t = twice / (freedom * 0.00831446261815324);
        return t > 1.0 ? t : 300.0;
    }
    static double density(const System& s, double cell) // of the surroundings of a bead: mean over the beads, not over the volume
    {
        const auto            h = s.box.matrix();
        std::array<int, 3>    n{};
        for (std::size_t d = 0; d < 3; ++d) n[d] = std::max(1, int(std::lround(s.box.edge[d] / cell)));
        std::vector<int64_t> count(std::size_t(n[0]) * std::size_t(n[1]) * std::size_t(n[2]), 0);
        for (const auto& at : s.x)
        {
            std::array<double, 3> x = { double(at[0]), double(at[1]), double(at[2]) };
            std::size_t           k = 0;
            for (std::size_t d = 3; d-- > 0;)
            {
                const double shift = std::floor(x[d] / h[d][d]);
                for (std::size_t e = 0; e < 3; ++e) x[e] -= shift * h[d][e];
            }
            for (std::size_t d = 0; d < 3; ++d) k = k * std::size_t(n[d]) + std::size_t(std::min(n[d] - 1, std::max(0, int(x[d] / h[d][d] * n[d]))));
            ++count[k];
        }
        double squares = 0.0;
        for (int64_t c : count) squares += double(c) * double(c);
        return squares / double(s.size()) * double(count.size()) / s.box.volume();
    }

    double                              energy_, pressure_, dt_, beads_, charged_, rc_;
    std::size_t                         nTypes_;
    double                              epsfac_, kRf_, kT_ = 0.0, density_ = 0.0;
    std::vector<std::array<float, 2>>   table_;
    std::vector<Mover>                  movers_;
    std::array<double, 4>               disp_{}, rep_{};
    std::map<int, float>                lj_;
    std::map<std::array<double, 3>, float> coulomb_;
};

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_BUFFER_HPP
