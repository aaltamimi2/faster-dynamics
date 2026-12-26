// CG-V79: sums over many beads for PLUMED, calculated on the card (ORION): centres of mass, gyration tensors and numbers of contacts. PLUMED keeps everything else:
// biases, hills, walls, networks and all files. What crosses the bus per step is a few numbers instead of the positions and forces of all these beads.
//
//   gmx5x_plumed_card   what PLUMED can ask for. The same text is in our patch for PLUMED (src/core/CardVariables.h)
//   CardBoard           what PLUMED has ordered, what it needs in a step, the values, and the forces that it gives back           host
//   Two                 numbers of 48 bits, so that a sum over contacts has all digits that PLUMED writes, on cards that are slow in FP64
//   Centres             centres and gyration tensors on the card                                                           kira_v79_centres.cuh
//   Contacts            pair lists and numbers of contacts on the card                                                     orion_v79_contacts.cuh
//   CardSums            both together, for the loop                                                                        orion_v79_cards.cuh
//
// A PLUMED without the patch refuses the first command, and the bridge hands over positions as before. The first time a variable is needed, PLUMED calculates it, too,
// and compares. GMX5X_PLUMED_CARD=0: everything stays in PLUMED; 2: PLUMED calculates and compares in every step, a test.
#ifndef GMX5X_ORION_V79_CV_HPP
#define GMX5X_ORION_V79_CV_HPP

#include "orion_v79_state.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

extern "C" {
struct gmx5x_plumed_card
{
    int   version; // 1
    int   always;  // 1: a test, PLUMED calculates everything itself and compares in every step
    void* engine;
    // The number of the new variable, or -1: PLUMED has to calculate it itself. Beads count from 0 in input order.
    int (*centre)(void* engine, int n, const int* bead, const double* weight, int second); // weight: null for the masses; second: with the sums of w d d
    int (*pairs)(void* engine, int na, const int* a, int nb, const int* b, const double* function, double cutoff); // nb = 0: all pairs i < j of a
    void (*need)(void* engine, int number, int fresh); // fresh: with a new list of pairs
    void (*value)(void* engine, int number, double* v); // centre: sum of w, centre (3), sum of w d d (6); pairs: sum, derivatives by the box (6)
    void (*force)(void* engine, int number, const double* f); // centre: a (3), b (6), each bead gets w (a + b d); pairs: the force on the sum
};
}

namespace gmx5x
{
namespace v79
{

// ------------------------------------------------------------------------------------------------------------------- numbers of 48 bits
// A sum of two floats. The products go through product(), which no compiler fuses with a later sum.
struct Two
{
    float hi, lo;
};
V79_HD float product(float a, float b)
{
#ifdef __CUDA_ARCH__
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}
V79_HD Two two(double v) { return { float(v), float(v - double(float(v))) }; }
V79_HD Two sorted(float a, float b) // |a| >= |b|
{
    const float s = a + b;
    return { s, b - (s - a) };
}
V79_HD Two sumOf(float a, float b)
{
    const float s = a + b, t = s - a;
    return { s, (a - (s - t)) + (b - t) };
}
V79_HD Two operator+(Two a, Two b)
{
    const Two s = sumOf(a.hi, b.hi);
    return sorted(s.hi, s.lo + (a.lo + b.lo));
}
V79_HD Two twoOf(long long w) // the first 48 bits of a whole number, |w| < 2^62: three floats without any error, no conversions of 64 bits (KIRA)
{
    const float high = float(int(w >> 40)) * 0x1p40f, middle = float(int(w >> 20 & 0xfffff)) * 0x1p20f, low = float(int(w & 0xfffff));
    return sorted(high, middle) + Two{ low, 0.0f };
}
V79_HD Two operator*(Two a, Two b)
{
    const float p = product(a.hi, b.hi);
    return sorted(p, fmaf(a.lo, b.hi, fmaf(a.hi, b.lo, fmaf(a.hi, b.hi, -p))));
}
V79_HD Two square(Two a)
{
    const float p = product(a.hi, a.hi);
    return sorted(p, fmaf(a.hi + a.hi, a.lo, fmaf(a.hi, a.hi, -p)));
}
V79_HD Two inverseOf(Two a)
{
    const float q = 1.0f / a.hi;
    return sorted(q, product(q, fmaf(-q, a.lo, fmaf(-q, a.hi, 1.0f))));
}
V79_HD bool below(Two a, Two b) { return a.hi < b.hi || (a.hi == b.hi && a.lo <= b.lo); }

// ------------------------------------------------------------------------------------------------------------------- one contact
struct Contact // the function: PLUMED's rational one, and the box
{
    Two   invR2, stretch, shift, most2; // most2: beyond d_max it is 0
    float slope;  // of the derivative, for fast
    int   half;   // fast: 1 / (1 + (r/r0)^(2 half)), the form of all scripts so far. Everything else goes through function() in FP64
    bool  fast;
    double n, m, invR0, d0, most, stretchD, shiftD, cut2; // cut2: of the pairs in the list
    float  largest, steepest, widest; // at most, for any pair: |s|, |ds/dr| and r |ds/dr|
};
V79_HD double contact(const Contact& c, double r2, double& ds);
inline Contact makeContact(const std::array<double, 7>& f, double cutoff)
{
    Contact c{};
    c.n = f[0], c.m = f[1], c.invR0 = f[2], c.d0 = f[3], c.most = f[4], c.stretchD = f[5], c.shiftD = f[6], c.cut2 = cutoff * cutoff;
    c.invR2 = two(f[2] * f[2]), c.stretch = two(f[5]), c.shift = two(f[6]), c.most2 = two(std::min(f[4] * f[4], 1e30));
    const int n = int(f[0]), m = int(f[1]);
    c.half  = n / 2;
    c.fast  = m == 2 * n && n >= 2 && n <= 24 && n % 2 == 0 && f[3] == 0.0;
    c.slope = float(-f[0] * f[2] * f[2] * f[5]);
    double            most[3] = {};
    bool              finite  = true;
    constexpr int     kPoints = 20000;
    const double      reach   = std::min(f[4], cutoff + 1.0); // a pair of the list may be a little further away by now
    for (int k = 1; k <= kPoints; ++k)
    {
        double       ds;
        const double r = reach * k / kPoints, s = contact(c, r * r, ds);
        most[0] = std::max(most[0], std::abs(s)), most[1] = std::max(most[1], std::abs(ds) * r), most[2] = std::max(most[2], std::abs(ds) * r * r);
        finite  = finite && std::isfinite(s) && std::isfinite(ds);
    }
    if (!finite) most[0] = HUGE_VAL; // not for the card: std::max() leaves out NaN
    c.largest = float(1.1 * most[0]), c.steepest = float(1.1 * most[1]), c.widest = float(1.1 * most[2]);
    return c;
}
// b - a, the nearest image, with all bits of the two positions. PLUMED gets the edges as floats, so they are floats here, too
V79_HD Two apart(float a, float b, float length, float inv)
{
    const Two   d = sumOf(b, -a);
    const float n = rintf(d.hi * inv);
    if (n == 0.0f) return d;
    const float shift = product(-n, length);
    return d + Two{ shift, fmaf(-n, length, -shift) };
}
V79_HD double apart(float a, float b, double length)
{
    const double d = double(b) - double(a);
    return d - length * rint(d / length);
}
// value and (derivative by r) / r
V79_HD void contact(const Contact& c, Two r2, Two& s, float& ds)
{
    s = Two{ 0.0f, 0.0f }, ds = 0.0f;
    if (!below(r2, c.most2)) return;
    const Two u = r2 * c.invR2;
    Two       p{ 1.0f, 0.0f };
    for (int k = 1; k < c.half; ++k) p = k == 1 ? u : p * u;
    const Two t = inverseOf(p * u + Two{ 1.0f, 0.0f });
    s  = t * c.stretch + c.shift;
    ds = c.slope * p.hi * (t.hi * t.hi);
}
V79_HD double power(double x, int n)
{
    double r = 1.0;
    if (n < 0) n = -n, x = 1.0 / x;
    for (; n; n >>= 1, x *= x)
        if (n & 1) r *= x;
    return r;
}
// SwitchingFunction::do_rational: value and derivative at x = (r - d0) / r0 or its square
V79_HD double rational(double x, int n, int m, double& d)
{
    if (2 * n == m)
    {
        const double p = power(x, n - 1), t = 1.0 / (1.0 + p * x);
        d              = -n * p * t * t;
        return t;
    }
    constexpr double kNear = 100.0 * 2.220446049250313e-16;
    if (x > 1.0 - kNear && x < 1.0 + kNear)
    {
        d = 0.5 * n * (n - m) / m;
        return n / m; // PLUMED divides whole numbers here
    }
    const double p = power(x, n - 1), q = power(x, m - 1), t = 1.0 / (1.0 - q * x), f = (1.0 - p * x) * t;
    d = -n * p * t + f * (t * m) * q;
    return f;
}
V79_HD double contact(const Contact& c, double r2, double& ds) // SwitchingFunction::calculateSqr
{
    const int n = int(c.n), m = int(c.m);
    ds = 0.0;
    double s;
    if (n % 2 == 0 && m % 2 == 0 && c.d0 == 0.0)
    {
        if (r2 > c.most * c.most) return 0.0;
        s = rational(r2 * (c.invR0 * c.invR0), n / 2, m / 2, ds);
        ds *= 2.0 * c.invR0 * c.invR0;
    }
    else
    {
        const double r = sqrt(r2), x = (r - c.d0) * c.invR0;
        if (r > c.most) return 0.0;
        if (x <= 0.0) return c.stretchD + c.shiftD;
        s = rational(x, n, m, ds);
        ds *= c.invR0 / r;
    }
    ds *= c.stretchD;
    return s * c.stretchD + c.shiftD;
}

// ------------------------------------------------------------------------------------------------------------------- what PLUMED orders
struct CardNeed
{
    int  number;
    bool fresh; // with a new list of pairs
};
struct CardCentre
{
    std::vector<int>    beads;  // counted from 0 in input order, in the order in which they are made whole; each one once
    std::vector<double> weight; // positive or 0, their sum is positive
    bool                second; // the sums of w d d are needed, too
};
struct CardPairs
{
    std::vector<int>      a, b;
    std::array<double, 7> function;
    double                cutoff;
};
class CardBoard
{
public:
    static constexpr int kMostCentres = 48, kMostContactSums = 32;
    explicit CardBoard(const System& s) : s_(s), table_{ 1, wanted() == 2, this, centre, pairs, need, value, force } {}
    CardBoard(const CardBoard&) = delete;
    CardBoard& operator=(const CardBoard&) = delete;

    static int wanted()
    {
        const char* set = std::getenv("GMX5X_PLUMED_CARD");
        return set ? std::atoi(set) : 1;
    }
    const gmx5x_plumed_card* table() const { return &table_; }
    bool                     empty() const { return kind_.empty(); }

    std::vector<CardCentre> centres; // each one once, also if several variables want it, such as COM and GYRATION of the same molecule
    std::vector<CardPairs>  contacts;
    int                     kindOf(int number) const { return kind_[std::size_t(number)].first; } // 0 a centre, 1 a sum over pairs
    int                     indexOf(int number) const { return kind_[std::size_t(number)].second; }
    int                     size() const { return int(kind_.size()); }

    std::vector<CardNeed>               needs;  // of the step that PLUMED was asked about last
    std::vector<std::array<double, 10>> values; // [size()] as PLUMED gets them
    std::vector<std::array<double, 9>>  forces; // [size()] as PLUMED gives them; zero: none
    void                                noForces() { forces.assign(kind_.size(), {}); }
    std::vector<double>                 numbers(const std::vector<CardNeed>& of) const // all that PLUMED gets for these, one after the other
    {
        std::vector<double> all;
        for (const CardNeed& n : of) all.insert(all.end(), values[std::size_t(n.number)].begin(), values[std::size_t(n.number)].end());
        return all;
    }

private:
    static CardBoard& me(void* p) { return *static_cast<CardBoard*>(p); }
    bool              good(int n, const int* bead) const
    {
        std::vector<int> all(bead, bead + n);
        std::sort(all.begin(), all.end());
        return n > 0 && all.front() >= 0 && all.back() < s_.size() && std::adjacent_find(all.begin(), all.end()) == all.end();
    }
    int add(int kind, std::size_t index)
    {
        kind_.emplace_back(kind, int(index));
        values.push_back({}), forces.push_back({});
        return int(kind_.size()) - 1;
    }
    static int centre(void* engine, int n, const int* bead, const double* weight, int second)
    {
        CardBoard& b = me(engine);
        if (b.s_.box.tilted() || !b.good(n, bead)) return -1;
        CardCentre c;
        double     sum = 0.0;
        c.beads.assign(bead, bead + n), c.second = second != 0;
        for (int i = 0; i < n; ++i)
        {
            const double w = weight ? weight[i] : double(b.s_.mass[std::size_t(bead[i])]);
            if (!(w >= 0.0 && w < 1e9)) return -1;
            c.weight.push_back(w), sum += w;
        }
        if (!(sum > 0.0)) return -1;
        for (std::size_t k = 0; k < b.centres.size(); ++k)
        {
            CardCentre& old = b.centres[k];
            if (old.beads != c.beads || old.weight != c.weight) continue;
            old.second = old.second || c.second;
            return b.add(0, k);
        }
        if (b.centres.size() >= std::size_t(kMostCentres)) return -1;
        b.centres.push_back(std::move(c));
        return b.add(0, b.centres.size() - 1);
    }
    static int pairs(void* engine, int na, const int* a, int nb, const int* b, const double* function, double cutoff)
    {
        CardBoard&      me_   = me(engine);
        constexpr double kMost = 4e9; // pairs to look at for a new list
        if (me_.s_.box.tilted() || !me_.good(na, a) || (nb && !me_.good(nb, b)) || double(na) * double(nb ? nb : na) > kMost || !(cutoff > 0.0 && cutoff < 1e3)) return -1;
        if (!(function[0] >= 1.0 && function[0] < function[1] && function[1] <= 1000.0)) return -1;
        CardPairs c{ { a, a + na }, { b, b + nb }, {}, cutoff };
        std::copy(function, function + 7, c.function.begin());
        // Each of up to 512 blocks adds whole numbers of 2^-40 and, for the box, of 2^-36 in 64 bits: even if every pair is in the list, its share has to fit
        const Contact f     = makeContact(c.function, cutoff);
        const double  share = double(na) * double(nb ? nb : na) / 512.0 + 256.0, most = std::max(16.0 * double(f.largest), double(f.widest));
        if (!(share * most < 134217728.0) || !(double(f.steepest) * double(na + nb) < 1e30) || me_.contacts.size() >= std::size_t(kMostContactSums)) return -1;
        me_.contacts.push_back(std::move(c));
        return me_.add(1, me_.contacts.size() - 1);
    }
    static void need(void* engine, int number, int fresh) { me(engine).needs.push_back({ number, fresh != 0 }); }
    static void value(void* engine, int number, double* v)
    {
        const CardBoard& b = me(engine);
        std::copy_n(b.values[std::size_t(number)].begin(), b.kindOf(number) ? 7 : 10, v);
    }
    static void force(void* engine, int number, const double* f)
    {
        CardBoard& b = me(engine);
        std::copy_n(f, b.kindOf(number) ? 1 : 9, b.forces[std::size_t(number)].begin());
    }

    const System&                    s_;
    gmx5x_plumed_card                table_;
    std::vector<std::pair<int, int>> kind_;
};

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_CV_HPP
