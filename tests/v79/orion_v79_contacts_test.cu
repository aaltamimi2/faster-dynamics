// The contacts for PLUMED against plain double loops in PLUMED's own way (ORION). CPU emulator or card.     contacts_test [SEED]
#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#define private public // for a counter that is wrong
#include "orion_v79_contacts.cuh"
#undef private
using namespace gmx5x::v79;

static double pbc(double x) { const double y = x + 100.0; return y - int(y + 0.5); } // Tools::pbc
struct Sum
{
    double                             value = 0.0, box[6] = {};
    std::vector<std::array<double, 3>> force;
};
static double plain(const std::array<double, 7>& f, double r2, double& ds) // SwitchingFunction::calculateSqr for rational functions
{
    const int    n = int(f[0]), m = int(f[1]);
    const double inv = f[2], d0 = f[3], most = f[4];
    ds = 0.0;
    const auto rat = [](double x, int n, int m, double& d) {
        if (2 * n == m) { const double p = std::pow(x, n - 1), t = 1.0 / (1.0 + p * x); d = -n * p * t * t; return t; }
        if (std::abs(x - 1.0) < 2.2e-14) { d = 0.5 * n * (n - m) / m; return double(n / m); }
        const double p = std::pow(x, n - 1), q = std::pow(x, m - 1), t = 1.0 / (1.0 - q * x), v = (1.0 - p * x) * t;
        d = -n * p * t + v * t * m * q;
        return v;
    };
    double s;
    if (n % 2 == 0 && m % 2 == 0 && d0 == 0.0)
    {
        if (r2 > most * most) return 0.0;
        s = rat(r2 * inv * inv, n / 2, m / 2, ds), ds *= 2.0 * inv * inv;
    }
    else
    {
        const double r = std::sqrt(r2);
        if (r > most) return 0.0;
        const double x = (r - d0) * inv;
        if (x <= 0.0) s = 1.0, ds = 0.0;
        else s = rat(x, n, m, ds), ds *= inv / r;
    }
    ds *= f[5];
    return s * f[5] + f[6];
}
using Pairs = std::vector<std::pair<int, int>>;
static void away(const System& s, int i, int j, double (&d)[3])
{
    for (int k = 0; k < 3; ++k)
    {
        const double L = float(s.box.edge[std::size_t(k)]);
        d[k] = pbc((double(s.x[std::size_t(j)][std::size_t(k)]) - double(s.x[std::size_t(i)][std::size_t(k)])) / L) * L;
    }
}
static Pairs pairsOf(const System& s, const CardPairs& p)
{
    Pairs r;
    const bool one = p.b.empty();
    for (std::size_t i = 0; i < p.a.size(); ++i)
        for (std::size_t j = one ? i + 1 : 0; j < (one ? p.a.size() : p.b.size()); ++j)
        {
            const int a = p.a[i], b = one ? p.a[j] : p.b[j];
            double    d[3];
            away(s, a, b, d);
            if (a != b && d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= p.cutoff * p.cutoff) r.emplace_back(a, b);
        }
    return r;
}
static Sum plainSum(const System& s, const CardPairs& p, const Pairs& list)
{
    Sum r;
    r.force.assign(s.x.size(), {});
    for (const auto& ab : list)
    {
        double d[3], ds;
        away(s, ab.first, ab.second, d);
        r.value += plain(p.function, d[0] * d[0] + d[1] * d[1] + d[2] * d[2], ds);
        const int row[6] = { 0, 1, 2, 0, 0, 1 }, col[6] = { 0, 1, 2, 1, 2, 2 };
        for (int k = 0; k < 6; ++k) r.box[k] -= ds * d[row[k]] * d[col[k]];
        for (int k = 0; k < 3; ++k) r.force[std::size_t(ab.second)][std::size_t(k)] += ds * d[k], r.force[std::size_t(ab.first)][std::size_t(k)] -= ds * d[k];
    }
    return r;
}
static int  g_bad = 0;
static void tell(bool ok, const std::string& what)
{
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_bad;
}
template<class T>
static T* onCard(const std::vector<T>& v)
{
    void* p = nullptr;
    cudaMalloc(&p, v.size() * sizeof(T) + 16);
    cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return static_cast<T*>(p);
}
struct Bench // a state on the card that belongs to a System
{
    System           s;
    State            st{};
    std::vector<int> slot;
    std::mt19937_64  random;
    Accumulators     zero{};
    explicit Bench(unsigned long seed) : random(seed) {}
    void place(bool shuffled)
    {
        const std::size_t n = s.x.size();
        slot.resize(n);
        std::iota(slot.begin(), slot.end(), 0);
        if (shuffled) std::shuffle(slot.begin(), slot.end(), random);
        std::vector<float4> x(n), f(n);
        std::vector<int>    input(n);
        for (std::size_t i = 0; i < n; ++i) x[std::size_t(slot[i])] = make_float4(s.x[i][0], s.x[i][1], s.x[i][2], 0.0f), input[std::size_t(slot[i])] = int(i);
        for (float4& v : f) v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        st.n = int(n), st.x = onCard(x), st.f = onCard(f), st.slotOfInput = onCard(slot), st.inputOfSlot = onCard(input);
        st.box = onCard(std::vector<double>(s.box.edge.begin(), s.box.edge.end())), st.acc = onCard(std::vector<Accumulators>(1, zero));
    }
    std::vector<std::array<double, 3>> forces()
    {
        std::vector<float4> f(s.x.size());
        cudaMemcpy(f.data(), st.f, f.size() * sizeof(float4), cudaMemcpyDeviceToHost);
        std::vector<std::array<double, 3>> r(f.size());
        for (std::size_t i = 0; i < r.size(); ++i) r[i] = { f[std::size_t(slot[i])].x, f[std::size_t(slot[i])].y, f[std::size_t(slot[i])].z };
        return r;
    }
    uint32_t flags()
    {
        Accumulators a;
        cudaMemcpy(&a, st.acc, sizeof a, cudaMemcpyDeviceToHost);
        return a.flags;
    }
};
static std::array<double, 7> rational(double r0, int n, int m, double d0, double most, bool stretch)
{
    std::array<double, 7> f{ double(n), double(m), 1.0 / r0, d0, most, 1.0, 0.0 };
    if (stretch)
    {
        double       ds;
        const double near = plain(f, 0.0, ds), far = plain(f, most * most, ds);
        f[5] = 1.0 / (near - far), f[6] = -far * f[5];
    }
    return f;
}
struct Result
{
    std::vector<std::array<double, 7>> values; // of a step with new lists, then of one with old lists
    std::vector<std::array<double, 3>> late, ahead; // forces: with slopes that come after PLUMED, and with those that come with the sums
    std::pair<int64_t, int64_t>        counts;
};
static Result both(Bench& b, const std::vector<CardPairs>& pairs, cudaStream_t q)
{
    Contacts                            c(b.s, pairs, q, true);
    Result                              r;
    std::vector<std::pair<int, double>> push;
    for (int k = 0; k < int(pairs.size()); ++k) push.emplace_back(k, (k % 2 ? -1.0 : 1.0) * (0.3 + 1.7 * double(k)));
    for (int step = 0; step < 2; ++step)
    {
        std::vector<CardNeed> needs;
        for (int k = 0; k < int(pairs.size()); ++k) needs.push_back({ k, step == 0 });
        b.place(true);
        c.ask(b.st, needs, step, false, true), cudaStreamSynchronize(q), c.settle(b.st);
        for (int k = 0; k < int(pairs.size()); ++k) r.values.push_back(c.value(k));
        c.push(b.st, push), cudaStreamSynchronize(q);
        (step ? r.ahead : r.late) = b.forces();
    }
    r.counts = c.counts();
    return r;
}
static Result compare(const char* what, Bench& b, const std::vector<CardPairs>& pairs, cudaStream_t q)
{
    const auto   n = int64_t(pairs.size());
    const Result r = both(b, pairs, q);
    char         line[300];
    double       off = 0.0;
    std::size_t  most = 0;
    for (std::size_t k = 0; k < pairs.size(); ++k)
    {
        const Pairs list = pairsOf(b.s, pairs[k]);
        const Sum   want = plainSum(b.s, pairs[k], list);
        off              = std::max(off, std::abs(r.values[k][0] - want.value) / std::max(1.0, std::abs(want.value))), most = std::max(most, list.size());
    }
    std::snprintf(line, sizeof line, "%s: sums over up to %zu pairs, relative difference %.1e; slopes %d times with the sums, %d times after PLUMED, the same forces", what, most, off, int(r.counts.first), int(r.counts.second));
    tell(off < 2e-12 && r.late == r.ahead && r.counts == std::make_pair(n, n) && b.flags() == 0, line);
    return r;
}
int main(int argc, char** argv)
{
    Bench            b(argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 1);
    cudaStream_t     q;
    cudaStreamCreate(&q);
    const int n = 6000;
    std::uniform_real_distribution<float>  u(0.0f, 1.0f);
    std::normal_distribution<float>        g(0.0f, 1.0f);
    b.s.box.edge = { 11.123456789, 9.87654321, 14.5 };
    b.s.x.resize(n), b.s.mass.assign(n, 72.0f);
    for (int i = 0; i < n; ++i) // a dense drop across the corner of the box and gas
        for (int k = 0; k < 3; ++k) b.s.x[std::size_t(i)][std::size_t(k)] = i < 2500 ? 1.1f * g(b.random) : (1.2f * u(b.random) - 0.1f) * float(b.s.box.edge[std::size_t(k)]);
    std::vector<int> all(n), small, rest;
    std::iota(all.begin(), all.end(), 0);
    for (int i : all) (i % 23 == 5 ? small : rest).push_back(i);
    const std::vector<int> drop(all.begin(), all.begin() + 777), one{ 17 }, other{ 18 };
    const std::vector<CardPairs> pairs{
        { small, rest, rational(0.6, 6, 12, 0.0, 0.6 * std::pow(1e-5, 1.0 / (6 - 12)), true), 1.5 },   // as in the lab's scripts
        { small, rest, rational(0.55, 6, 12, 0.0, 0.8, false), 1.0 },                                 // D_MAX, NOSTRETCH
        { drop, {}, rational(0.5, 8, 16, 0.0, 0.5 * std::pow(1e-5, 1.0 / (8 - 16)), true), 1.2 },     // one group
        { small, small, rational(0.6, 6, 12, 0.0, 2.0, true), 2.0 },                                  // the same group twice
        { small, rest, rational(0.4, 6, 10, 0.0, 1.4, true), 1.4 },                                   // even powers, not 1 to 2
        { small, rest, rational(0.4, 5, 9, 0.1, 1.4, true), 1.4 },                                    // odd ones and d0
        { one, other, rational(0.6, 2, 4, 0.0, 5.0, false), 5.0 },                                    // one pair
        { drop, all, rational(0.9, 12, 24, 0.0, 2.5, true), 2.5 },                                    // more pairs than the first list has room for
    };
    b.place(true);
    Contacts c(b.s, pairs, q);
    std::vector<CardNeed> fresh, old;
    for (int k = 0; k < int(pairs.size()); ++k) fresh.push_back({ k, true }), old.push_back({ k, false });
    std::vector<Pairs> lists;
    for (const CardPairs& p : pairs) lists.push_back(pairsOf(b.s, p));

    const auto check = [&](const std::string& what, bool box, double limit) {
        std::vector<std::array<double, 7>> got;
        for (std::size_t k = 0; k < pairs.size(); ++k)
        {
            const Sum                   want = plainSum(b.s, pairs[k], lists[k]);
            const std::array<double, 7> v    = c.value(int(k));
            double                      most = 0.0, size = 1e-30;
            for (int i = 0; box && i < 6; ++i) most = std::max(most, std::abs(v[std::size_t(1 + i)] - want.box[i])), size = std::max(size, std::abs(want.box[i]));
            const double off = std::abs(v[0] - want.value) / std::max(1.0, std::abs(want.value));
            char         line[200];
            std::snprintf(line, sizeof line, "%s, contact %zu: %zu pairs, %.10f, relative difference %.1e, of the box derivatives %.1e", what.c_str(), k, lists[k].size(), want.value, off, most / size);
            tell(off <= limit && most / size < 1e-5, line);
            got.push_back(v);
        }
        return got;
    };
    c.ask(b.st, fresh, 100, false, true), cudaStreamSynchronize(q), c.settle(b.st);
    const auto first = check("new lists", true, 2e-12);

    // forces, all together
    std::vector<std::pair<int, double>> push;
    std::vector<std::array<double, 3>>  want(std::size_t(n), { 0.0, 0.0, 0.0 });
    double                              size = 0.0;
    for (std::size_t k = 0; k < pairs.size(); ++k)
    {
        const double F = (k % 2 ? -1.0 : 1.0) * (0.3 + 1.7 * double(k));
        push.emplace_back(int(k), F);
        const Sum w = plainSum(b.s, pairs[k], lists[k]);
        for (std::size_t i = 0; i < want.size(); ++i)
            for (std::size_t j = 0; j < 3; ++j) want[i][j] += F * w.force[i][j], size = std::max(size, std::abs(want[i][j]));
    }
    c.push(b.st, push), cudaStreamSynchronize(q);
    auto   f    = b.forces();
    double most = 0.0, net[3] = {};
    for (std::size_t i = 0; i < want.size(); ++i)
        for (std::size_t j = 0; j < 3; ++j) most = std::max(most, std::abs(f[i][j] - want[i][j])), net[j] += f[i][j];
    char line[300];
    std::snprintf(line, sizeof line, "forces: largest %.3f, largest difference %.1e; sum of all %.1e %.1e %.1e; flags 0x%x", size, most, net[0], net[1], net[2], b.flags());
    tell(most < 3e-6 * size && b.flags() == 0, line);

    // another order of the slots: the same bits. And the lists of step 100 are still good for step 105
    b.place(true);
    c.ask(b.st, old, 105, false, true), cudaStreamSynchronize(q), c.settle(b.st);
    bool same = true;
    for (std::size_t k = 0; k < pairs.size(); ++k) same = same && c.value(int(k)) == first[k];
    tell(same, "other slots: the same bits");
    c.ask(b.st, old, 106, false, false), cudaStreamSynchronize(q), c.settle(b.st);
    same = true;
    for (std::size_t k = 0; k < pairs.size(); ++k) same = same && c.value(int(k))[0] == first[k][0] && c.value(int(k))[1] == 0.0;
    tell(same, "without the box derivatives: the same sums");

    // beads move: old lists, then new ones, then back to the old ones
    c.good(110); // a search step
    const auto from = b.s.x;
    for (auto& x : b.s.x)
        for (float& v : x) v += 0.03f * g(b.random);
    b.place(true);
    c.ask(b.st, old, 111, false, true), cudaStreamSynchronize(q), c.settle(b.st);
    const auto moved = check("old lists", true, 2e-12);
    const auto before = lists;
    for (std::size_t k = 0; k < pairs.size(); ++k) lists[k] = pairsOf(b.s, pairs[k]);
    c.ask(b.st, fresh, 120, false, true), cudaStreamSynchronize(q), c.settle(b.st);
    check("new lists again", true, 2e-12);
    c.ask(b.st, fresh, 130, false, true), cudaStreamSynchronize(q), c.settle(b.st);
    c.ask(b.st, fresh, 140, false, true); // the loop goes back before settle()
    cudaStreamSynchronize(q), c.back(110);
    c.ask(b.st, old, 111, false, true), cudaStreamSynchronize(q), c.settle(b.st);
    same = true;
    for (std::size_t k = 0; k < pairs.size(); ++k) same = same && c.value(int(k)) == moved[k];
    tell(same, "back to step 110: the old lists are still there, the same bits");

    // wrap: beads outside of the box go into it first, as PLUMED gets them
    for (auto& x : b.s.x)
    {
        float3 p = make_float3(x[0], x[1], x[2]);
        intoBox(p, edges(b.s.box.edge.data()), b.s.box.tilt);
        x = { p.x, p.y, p.z };
    }
    std::vector<std::array<float, 3>> inside = b.s.x;
    std::vector<std::array<double, 7>> wrapped;
    c.ask(b.st, fresh, 150, true, true), cudaStreamSynchronize(q), c.settle(b.st);
    for (std::size_t k = 0; k < pairs.size(); ++k) wrapped.push_back(c.value(int(k))), lists[k] = pairsOf(b.s, pairs[k]);
    check("into the box first", true, 2e-12);
    b.place(true);
    c.ask(b.st, fresh, 160, false, true), cudaStreamSynchronize(q), c.settle(b.st);
    same = true;
    for (std::size_t k = 0; k < pairs.size(); ++k) same = same && c.value(int(k)) == wrapped[k];
    tell(same, "the same as with beads that are in the box already");

    // Sums and forces beyond 2^23 and 2^31: what 64 bits hold of whole numbers of 2^-40 and 2^-32
    {
        std::vector<CardPairs> big{ pairs[7] };
        big[0].function[5] *= 300.0, big[0].function[6] *= 300.0;
        Contacts    h(b.s, big, q);
        const Pairs list = pairsOf(b.s, big[0]);
        b.place(true);
        h.ask(b.st, { { 0, true } }, 0, false, true), cudaStreamSynchronize(q), h.settle(b.st);
        const Sum                   w = plainSum(b.s, big[0], list);
        const std::array<double, 7> v = h.value(0);
        double                      off = 0.0, large = 0.0;
        for (int i = 0; i < 6; ++i) off = std::max(off, std::abs(v[std::size_t(1 + i)] - w.box[i])), large = std::max(large, std::abs(w.box[i]));
        std::snprintf(line, sizeof line, "a large sum: %.6f instead of %.6f; box derivatives off by %.1e of %.1e", v[0], w.value, off, large);
        tell(std::abs(v[0] - w.value) < 2e-12 * w.value && off < 1e-5 * large, line);
        const double F = -1e5;
        h.push(b.st, { { 0, F } }), cudaStreamSynchronize(q);
        const auto many = b.forces();
        most = size = 0.0;
        for (std::size_t i = 0; i < many.size(); ++i)
            for (std::size_t j = 0; j < 3; ++j) most = std::max(most, std::abs(many[i][j] - F * w.force[i][j])), size = std::max(size, std::abs(F * w.force[i][j]));
        std::snprintf(line, sizeof line, "large forces: largest %.4e, largest difference %.1e, flags 0x%x", size, most, b.flags());
        tell(most < 3e-6 * size && b.flags() == 0, line);
    }

    // Slopes with the sums and after PLUMED. Groups the other way round. A dense drop in a box that is empty otherwise: the first list has too little room
    {
        std::vector<CardPairs> some{ pairs[0], pairs[1], pairs[3], pairs[6], pairs[7] };
        some.push_back({ rest, small, pairs[0].function, pairs[0].cutoff }); // the smaller group is the second one
        b.place(true); // without the forces of before
        const Result r = compare("usual box", b, some, q);
        tell(r.values.front() == r.values[some.size() - 1], "groups the other way round: the same bits");
        compare("other powers", b, { pairs[0], pairs[4], pairs[5] }, q);
        Bench far(11);
        far.s.box.edge = { 40.0, 41.0, 42.0 };
        far.s.x.resize(n), far.s.mass.assign(n, 72.0f);
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < 3; ++k) far.s.x[std::size_t(i)][std::size_t(k)] = i < 4500 ? 20.0f + 1.1f * g(far.random) : (0.001f + 0.998f * u(far.random)) * float(far.s.box.edge[std::size_t(k)]);
        const std::vector<int> centre(all.begin(), all.begin() + 512), others(all.begin() + 512, all.end());
        compare("nearly empty box", far, { { centre, others, pairs[0].function, 1.2 }, { others, centre, pairs[1].function, 1.0 } }, q);
        // Rows of beads that are neighbours in space, so the box around them leaves most of the others out; and rows across the edge of the box
        std::vector<int> column(all.begin() + 512, all.begin() + 4500);
        std::sort(column.begin(), column.end(), [&](int i, int j) { return far.s.x[std::size_t(i)][2] < far.s.x[std::size_t(j)][2]; });
        const std::vector<int> low(column.begin(), column.begin() + 300), high(column.begin() + 300, column.end());
        compare("neighbours", far, { { low, high, pairs[0].function, 1.2 }, { high, low, pairs[1].function, 1.0 } }, q);
        for (auto& x : far.s.x)
            for (std::size_t k = 0; k < 3; ++k) x[k] = float(std::fmod(double(x[k]) + 0.5 * far.s.box.edge[k], far.s.box.edge[k]));
        compare("neighbours at the edge", far, { { low, high, pairs[0].function, 1.2 }, { high, low, pairs[1].function, 1.0 } }, q);
    }

    // One block sends the numbers of all, also for more variables than one launch takes, or each block sends its own: the same bits. And if none of them does it, the run has to stop
    {
        std::vector<CardPairs>             many;
        std::vector<CardNeed>              needs;
        std::vector<std::array<double, 7>> got[2];
        for (int k = 0; k < 19; ++k) many.push_back(pairs[std::size_t(k % 8)]), needs.push_back({ k, true });
        for (int way = 0; way < 2; ++way)
        {
            if (way) setenv("GMX5X_PLUMED_SEND", "apart", 1);
            Contacts m(b.s, many, q);
            unsetenv("GMX5X_PLUMED_SEND");
            for (int step = 0; step < 3; ++step)
            {
                for (CardNeed& c : needs) c.fresh = step == 0;
                m.ask(b.st, needs, step, false, step == 1), cudaStreamSynchronize(q), m.settle(b.st);
                for (int k = 0; k < 19; ++k) got[way].push_back(m.value(k));
            }
            if (m.together_ != (way == 0) || m.launches_ < (way ? 0U : 9U)) got[way].clear();
        }
        tell(got[0].size() == 57 && got[0] == got[1], "19 variables in three launches, one block sends the numbers or each its own: the same bits");
        Contacts  m(b.s, { pairs[0] }, q);
        const int lost = -1;
        m.ask(b.st, { { 0, true } }, 0, false, true), cudaStreamSynchronize(q), m.settle(b.st);
        cudaMemcpy(m.ready_, &lost, sizeof lost, cudaMemcpyHostToDevice);
        m.ask(b.st, { { 0, false } }, 1, false, true), cudaStreamSynchronize(q);
        std::string says = "nothing";
        try { m.settle(b.st); }
        catch (const std::runtime_error& e) { says = e.what(); }
        m.renew(), m.ask(b.st, { { 0, false } }, 2, false, true), cudaStreamSynchronize(q), m.settle(b.st);
        std::snprintf(line, sizeof line, "a block gets lost: %s; and all is well after renew()", says.c_str());
        tell(says.find("hasn't sent") != std::string::npos && b.flags() == 0, line);
    }

    // what the card doesn't take
    {
        System s = b.s;
        s.x.resize(200000), s.mass.assign(200000, 72.0f);
        CardBoard        board(s);
        std::vector<int> g1(100000), g2(40000);
        std::iota(g1.begin(), g1.end(), 0), std::iota(g2.begin(), g2.end(), 100000);
        const auto offer = [&](const std::array<double, 7>& f, double cutoff) { return board.table()->pairs(board.table()->engine, 40000, g1.data(), 40000, g2.data(), f.data(), cutoff); };
        const auto usual = rational(0.6, 6, 12, 0.0, 2.0, false);
        auto       times = usual, upside = usual;
        times[5] = 100.0, upside[0] = 12, upside[1] = 6;
        const int  yes = offer(usual, 2.0), no = offer(times, 2.0), never = offer(upside, 2.0);
        std::snprintf(line, sizeof line, "40000 times 40000 beads: taken as number %d; a hundred times as much: %d; NN above MM: %d", yes, no, never);
        tell(yes == 0 && no == -1 && never == -1 && board.contacts.size() == 1, line);
    }

    // a force that is no number
    c.push(b.st, { { 0, std::nan("") } }), cudaStreamSynchronize(q);
    tell(b.flags() == uint32_t(kNonFinite), "a force that is no number sets the flag");
    std::printf("%s\n", g_bad ? "FAILED" : "PASS");
    return g_bad != 0;
}
