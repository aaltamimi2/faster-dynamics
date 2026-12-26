// Centres and gyration tensors on the card (kira_v79_centres.cuh) against a plain loop in double precision, written as PLUMED does it: ActionAtomistic::makeWhole,
// vatom/Center.cpp, colvar/Gyration.cpp. And the way back of forces on contacts: random sums against long double, one launch against one after the other.
//   kira_centres_test                 all checks, exit 0: passed. The last line has a hash of all results
//   kira_centres_test time [ROUNDS]   on a card: times of ask() and push() in a box of 117,000 beads
#include "kira_v79_centres.cuh"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>

using namespace gmx5x::v79;
using D3 = std::array<double, 3>;
using F3 = std::array<float, 3>;

static int      failures = 0, checks = 0;
static uint64_t hash     = 1469598103934665603ULL;
static void     ok(bool good, const std::string& what)
{
    ++checks;
    if (!good && ++failures <= 40) std::printf("FAIL  %s\n", what.c_str());
}
static void must(cudaError_t e, const char* what)
{
    if (e != cudaSuccess) std::printf("CUDA: %s: %s\n", what, cudaGetErrorString(e)), std::exit(2);
}
static void mix(const void* p, std::size_t n)
{
    for (std::size_t i = 0; i < n; ++i) hash = (hash ^ static_cast<const unsigned char*>(p)[i]) * 1099511628211ULL;
}

// ------------------------------------------------------------------------------------------------ a box full of beads
struct World
{
    System              s;
    std::vector<float4> x, f; // input order
    std::vector<int>    slot; // of a bead
    State               st;
    cudaStream_t        q = nullptr;
    Accumulators*       acc = nullptr;
    double*             box = nullptr;

    World(int n, D3 edge, unsigned seed) : x(std::size_t(n)), f(std::size_t(n), make_float4(0, 0, 0, 0)), slot(std::size_t(n))
    {
        std::mt19937_64 r(seed);
        s.box.edge = edge, s.x.resize(std::size_t(n)), s.mass.resize(std::size_t(n));
        for (int i = 0; i < n; ++i)
        {
            const float len[3] = { float(edge[0]), float(edge[1]), float(edge[2]) };
            float       p[3];
            for (int k = 0; k < 3; ++k) p[k] = std::min(float(std::uniform_real_distribution<double>(0.0, 1.0)(r)) * len[k], std::nextafter(len[k], 0.0f));
            x[std::size_t(i)]      = make_float4(p[0], p[1], p[2], 0.0f);
            const float mass[4]    = { 72.0f, 54.0f, 36.0f, 0.0f };
            s.mass[std::size_t(i)] = mass[r() % 16 < 1 ? 3 : r() % 3];
        }
        must(cudaStreamCreate(&q), "stream");
        st.n = n;
        must(cudaMalloc(&st.x, std::size_t(n) * 16), "x"), must(cudaMalloc(&st.f, std::size_t(n) * 16), "f"), must(cudaMalloc(&st.slotOfInput, std::size_t(n) * 4), "slots");
        must(cudaMalloc(&acc, sizeof *acc), "acc"), must(cudaMalloc(&box, 24), "box");
        st.acc = acc, st.box = box;
        const Accumulators none{};
        must(cudaMemcpy(acc, &none, sizeof none, cudaMemcpyHostToDevice), "acc"), must(cudaMemcpy(box, edge.data(), 24, cudaMemcpyHostToDevice), "box");
        for (int i = 0; i < n; ++i) slot[std::size_t(i)] = i;
        send();
    }
    void shuffle(unsigned seed)
    {
        std::mt19937_64 r(seed);
        std::shuffle(slot.begin(), slot.end(), r);
        send();
    }
    void send() // x, f and the slots go to the card
    {
        std::vector<float4> a(x.size()), b(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) a[std::size_t(slot[i])] = x[i], b[std::size_t(slot[i])] = f[i];
        must(cudaStreamSynchronize(q), "stream");
        must(cudaMemcpy(st.x, a.data(), a.size() * 16, cudaMemcpyHostToDevice), "x"), must(cudaMemcpy(st.f, b.data(), b.size() * 16, cudaMemcpyHostToDevice), "f");
        must(cudaMemcpy(st.slotOfInput, slot.data(), slot.size() * 4, cudaMemcpyHostToDevice), "slots");
    }
    std::vector<float4> forces()
    {
        std::vector<float4> b(x.size()), out(x.size());
        must(cudaStreamSynchronize(q), "stream"), must(cudaMemcpy(b.data(), st.f, b.size() * 16, cudaMemcpyDeviceToHost), "f");
        for (std::size_t i = 0; i < x.size(); ++i) out[i] = b[std::size_t(slot[i])];
        return out;
    }
    uint32_t flags()
    {
        uint32_t v = 0;
        must(cudaStreamSynchronize(q), "stream"), must(cudaMemcpy(&v, &acc->flags, 4, cudaMemcpyDeviceToHost), "flags");
        return v;
    }
    F3 edge() const { return { float(s.box.edge[0]), float(s.box.edge[1]), float(s.box.edge[2]) }; }
};

// ------------------------------------------------------------------------------------------------------- the plain loop
struct Plain
{
    std::array<double, 10> v{};
    std::vector<D3>        d; // of each bead from the centre
    double                 reach = 0.0; // the largest distance along an axis between a bead and the first one of its chunk or the centre, for the limits
    int                    ties  = 0;
};
// wrapped: the beads go into the box first. raw: the images from the positions as they are, otherwise from the one before made whole, literally as in PLUMED
static Plain plain(const CardCentre& c, const World& w, bool wrapped, bool raw)
{
    Plain            p;
    const F3         edge = w.edge();
    const std::size_t n   = c.beads.size();
    std::vector<D3>  at(n), whole(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        const float4 x = w.x[std::size_t(c.beads[i])];
        float3       u = make_float3(x.x, x.y, x.z);
        if (wrapped) intoBox(u, make_float3(edge[0], edge[1], edge[2]), Tilt{});
        at[i] = { double(u.x), double(u.y), double(u.z) };
    }
    whole[0] = at[0];
    for (std::size_t i = 1; i < n; ++i)
        for (std::size_t k = 0; k < 3; ++k)
        {
            const double L = double(edge[k]), from = raw ? at[i - 1][k] : whole[i - 1][k], s = (at[i][k] - from) * (1.0 / L), y = s + 100.0;
            const double near = y >= 0 ? y - int(y + 0.5) : y - int(y - 0.5); // Tools::pbc
            if (raw && std::fabs(std::fabs(s) - 0.5) < 1e-13) ++p.ties;
            whole[i][k] = whole[i - 1][k] + near * L;
        }
    // Sums in long double: the check wants to see the errors of the card, not its own
    long double sum[3] = {}, W = 0.0L, second[6] = {};
    for (std::size_t i = 0; i < n; ++i)
    {
        W += c.weight[i];
        for (std::size_t k = 0; k < 3; ++k) sum[k] += (long double)(c.weight[i]) * whole[i][k];
    }
    p.d.resize(n), p.v[0] = double(W);
    for (std::size_t k = 0; k < 3; ++k) p.v[1 + k] = double(sum[k] / W);
    for (std::size_t i = 0; i < n; ++i)
    {
        long double d[3];
        for (std::size_t k = 0; k < 3; ++k) d[k] = whole[i][k] - sum[k] / W, p.d[i][k] = double(d[k]), p.reach = std::max(p.reach, std::fabs(p.d[i][k]));
        const int a[6] = { 0, 1, 2, 0, 0, 1 }, b[6] = { 0, 1, 2, 1, 2, 2 };
        for (int k = 0; k < 6; ++k) second[k] += (long double)(c.weight[i]) * d[a[k]] * d[b[k]];
    }
    if (c.second)
        for (std::size_t k = 0; k < 6; ++k) p.v[4 + k] = double(second[k]);
    return p;
}

// ---------------------------------------------------------------------------------------------------------- one step
using Forces = std::vector<std::pair<int, std::array<double, 9>>>;
static std::vector<std::array<double, 10>> ask(World& w, Centres& c, const std::vector<int>& which, bool wrap)
{
    c.ask(w.st, which, wrap);
    must(cudaStreamSynchronize(w.q), "stream");
    std::vector<std::array<double, 10>> v;
    for (int k : which) v.push_back(c.value(k)), mix(v.back().data(), 80);
    return v;
}
static Forces someForces(const std::vector<CardCentre>& centres, const std::vector<int>& which, unsigned seed)
{
    std::mt19937_64                        r(seed);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    Forces                                 g;
    for (int c : which)
    {
        std::array<double, 9> f{};
        for (std::size_t k = 0; k < 3; ++k) f[k] = 0.02 * u(r);
        if (centres[std::size_t(c)].second)
            for (std::size_t k = 3; k < 9; ++k) f[k] = 0.05 * u(r);
        g.push_back({ c, f });
    }
    return g;
}
static double worstCentre = 0.0, worstSecond = 0.0, worstForce = 0.0;
static long   forcesSeen = 0, otherBits = 0; // components of forces from a single launch; those that aren't the double result rounded once, as PLUMED gives it
static void compare(const std::string& name, const CardCentre& c, const std::array<double, 10>& v, const Plain& p)
{
    double e = 0.0, size = 0.0, e2 = 0.0;
    for (std::size_t k = 1; k < 4; ++k) e = std::max(e, std::fabs(v[k] - p.v[k]));
    for (std::size_t k = 4; k < 7; ++k) size += p.v[k];
    for (std::size_t k = 4; k < 10; ++k) e2 = std::max(e2, std::fabs(v[k] - p.v[k]));
    if (!c.second) size = 0.0;
    char text[300];
    std::snprintf(text, sizeof text, "%s: %zu beads: centre off by %.2e nm, sums of w d d by %.2e of %.2e", name.c_str(), c.beads.size(), e, e2, size);
    ok(std::fabs(v[0] - p.v[0]) <= 1e-14 * p.v[0] && e < 1e-9 && e2 <= 1e-10 * size, text);
    worstCentre = std::max(worstCentre, e);
    if (size > 0.0) worstSecond = std::max(worstSecond, e2 / size);
}
static void compareForces(const std::string& name, World& w, const std::vector<CardCentre>& centres, const Forces& g, const std::vector<Plain>& p, const std::vector<float4>& before)
{
    const bool one = std::count_if(g.begin(), g.end(), [&](const auto& f) { return centres[std::size_t(f.first)].second; }) <= kira::kMostMatrices;
    const std::vector<float4> f = w.forces();
    std::vector<D3>           want(f.size(), D3{}), limit(f.size(), D3{});
    for (std::size_t j = 0; j < g.size(); ++j)
    {
        const CardCentre& c = centres[std::size_t(g[j].first)];
        const auto&       h = g[j].second;
        const Plain&      q = p[j];
        for (std::size_t i = 0; i < c.beads.size(); ++i)
        {
            const D3     d = q.d[i];
            const double m[3][3] = { { h[3], h[6], h[7] }, { h[6], h[4], h[8] }, { h[7], h[8], h[5] } };
            for (std::size_t k = 0; k < 3; ++k)
            {
                const double v = h[k] + m[k][0] * d[0] + m[k][1] * d[1] + m[k][2] * d[2];
                want[std::size_t(c.beads[i])][k] += c.weight[i] * v;
                limit[std::size_t(c.beads[i])][k] += c.weight[i] * (std::fabs(h[k]) + 3.0 * q.reach * (std::fabs(m[k][0]) + std::fabs(m[k][1]) + std::fabs(m[k][2])));
            }
        }
    }
    double most = 0.0;
    int    bad  = 0;
    for (std::size_t i = 0; i < f.size(); ++i)
    {
        const float a[3] = { before[i].x, before[i].y, before[i].z }, b[3] = { f[i].x, f[i].y, f[i].z };
        for (std::size_t k = 0; k < 3; ++k)
        {
            const double e = std::fabs(double(b[k]) - (double(a[k]) + want[i][k])), allowed = 4e-7 * limit[i][k] + 6e-8 * std::max(std::fabs(double(a[k])), std::fabs(double(b[k])));
            if (e > allowed) ++bad;
            if (one && limit[i][k] > 0.0)
            {
                const volatile float add = float(want[i][k]), sum = a[k] + add;
                ++forcesSeen, otherBits += b[k] != sum;
            }
            if (limit[i][k] > 0.0 && a[k] == 0.0f) most = std::max(most, e / limit[i][k]);
        }
        if (f[i].w != before[i].w) ++bad;
    }
    ok(bad == 0, name + ": " + std::to_string(bad) + " forces are wrong");
    worstForce = std::max(worstForce, most);
    mix(f.data(), f.size() * 16);
}
static CardCentre listOf(const World& w, int n, int kind, bool second, unsigned seed) // kind 0: masses, 1: ones, 2: any numbers. All beads in a random order
{
    std::mt19937_64  r(seed);
    std::vector<int> all(std::size_t(w.s.size()));
    for (std::size_t i = 0; i < all.size(); ++i) all[i] = int(i);
    std::shuffle(all.begin(), all.end(), r);
    CardCentre c;
    c.second = second;
    for (int i = 0; i < n; ++i)
    {
        const int b = all[std::size_t(i)];
        c.beads.push_back(b);
        c.weight.push_back(kind == 0 ? double(w.s.mass[std::size_t(b)]) : kind == 1 ? 1.0 : std::exp(std::uniform_real_distribution<double>(-5.0, 5.0)(r)));
    }
    if (kind == 0 && std::all_of(c.weight.begin(), c.weight.end(), [](double v) { return v == 0.0; })) c.weight[0] = 72.0;
    return c;
}
static std::vector<int> all(const std::vector<CardCentre>& c)
{
    std::vector<int> v;
    for (std::size_t i = 0; i < c.size(); ++i) v.push_back(int(i));
    return v;
}
// Everything for one set of lists: values, forces, other slots, a new order between ask() and push(), forces that are there already
static void step(const std::string& name, World& w, const std::vector<CardCentre>& centres, unsigned seed, bool literal)
{
    Centres            c(w.s, centres, {}, w.q);
    const auto         which = all(centres);
    std::vector<Plain> p;
    int                ties = 0;
    for (const CardCentre& l : centres) p.push_back(plain(l, w, false, true)), ties += p.back().ties;
    w.f.assign(w.f.size(), make_float4(0, 0, 0, 0)), w.shuffle(seed);
    const auto v = ask(w, c, which, false);
    for (std::size_t i = 0; i < centres.size(); ++i)
    {
        compare(name + " list " + std::to_string(i), centres[i], v[i], p[i]);
        if (!literal || p[i].ties) continue;
        const Plain q = plain(centres[i], w, false, false);
        double      e = 0.0;
        for (std::size_t k = 1; k < 4; ++k) e = std::max(e, std::fabs(v[i][k] - q.v[k]));
        ok(e < 1e-9, name + " list " + std::to_string(i) + ": differs from PLUMED's own loop");
    }
    const Forces g = someForces(centres, which, seed);
    c.push(w.st, g);
    compareForces(name, w, centres, g, p, w.f);
    const std::vector<float4> f = w.forces();
    // Other slots: the same bits
    w.shuffle(seed + 1);
    const auto v2 = ask(w, c, which, false);
    ok(std::memcmp(v.data(), v2.data(), v.size() * 80) == 0, name + ": other bits with other slots");
    c.push(w.st, g);
    const std::vector<float4> f2 = w.forces();
    ok(std::memcmp(f.data(), f2.data(), f.size() * 16) == 0, name + ": other forces with other slots");
    // Beads outside of the box; ask() puts them back as the coming step does. Then the order changes, and the forces are not empty any more
    std::mt19937_64 r(seed + 2);
    const F3        edge = w.edge();
    const auto      old  = w.x;
    for (float4& x : w.x)
    {
        const auto out = [&](float& a, float L) { a += float(int(r() % 5) == 0) * (r() % 2 ? L : -L), a = std::nextafter(a, float(r() % 3) * a); };
        if (!ties) out(x.x, edge[0]), out(x.y, edge[1]), out(x.z, edge[2]);
        x.w = float(r() % 100);
    }
    w.send();
    const auto         v3 = ask(w, c, which, true);
    std::vector<Plain> p3;
    for (const CardCentre& l : centres) p3.push_back(plain(l, w, true, true));
    for (std::size_t i = 0; i < centres.size(); ++i) compare(name + " with beads outside, list " + std::to_string(i), centres[i], v3[i], p3[i]);
    std::uniform_real_distribution<float> u(-900.0f, 900.0f);
    for (std::size_t i = 0; i < w.x.size(); ++i)
    {
        float3 a = make_float3(w.x[i].x, w.x[i].y, w.x[i].z);
        intoBox(a, make_float3(edge[0], edge[1], edge[2]), Tilt{});
        w.x[i].x = a.x, w.x[i].y = a.y, w.x[i].z = a.z, w.f[i] = make_float4(u(r), u(r), u(r), u(r));
    }
    w.shuffle(seed + 3);
    c.push(w.st, g);
    compareForces(name + ", new order in between", w, centres, g, p3, w.f);
    // Only some of the centres, others left alone
    std::vector<int> some;
    for (int k : which)
        if (k % 3 != 1) some.push_back(k);
    if (some.size() > 1 && some.size() < which.size())
    {
        const auto v4 = ask(w, c, some, false);
        std::vector<Plain> p4;
        for (std::size_t i = 0; i < some.size(); ++i)
        {
            p4.push_back(plain(centres[std::size_t(some[i])], w, false, true));
            compare(name + ", some lists, list " + std::to_string(some[i]), centres[std::size_t(some[i])], v4[i], p4[i]);
        }
        Forces h = someForces(centres, some, seed + 4);
        for (std::size_t k = 3; k < 9; ++k) h[0].second[k] = 0.0; // a centre whose tensor isn't biased in this step
        w.send();
        c.push(w.st, h);
        compareForces(name + ", some lists", w, centres, h, p4, w.f);
    }
    ok(w.flags() == 0, name + ": flags are set");
    w.x = old;
}

// ------------------------------------------------------------------------------------------------------- the way back of contacts
static CardPairs pairsOf(const World& w, int na, int nb, unsigned seed) // random groups; the second one may have beads of the first one
{
    CardPairs p{};
    p.a = listOf(w, na, 1, false, seed).beads, p.cutoff = 1.0;
    if (nb) p.b = listOf(w, nb, 1, false, seed + 1).beads;
    return p;
}
struct Sums // over the pairs, as orion_v79_contacts.cuh leaves them on the card. Random whole numbers, also where nobody may look
{
    std::vector<unsigned long long> v;
    unsigned long long*             card = nullptr;
    Sums(std::size_t n, unsigned seed) : v(n)
    {
        std::mt19937_64 r(seed);
        for (unsigned long long& s : v)
        {
            const long long size = r() % 8 ? (long long)(r() >> (2 + r() % 62)) : 0; // below 2^62, small ones as often as large ones
            s                    = (unsigned long long)(r() % 2 ? size : -size);
        }
        for (std::size_t i = 0; i + 2 < n; i += 3)
            if (r() % 2) v[i] = v[i + 1] = v[i + 2] = 0; // many beads have no contact
        must(cudaMalloc(&card, n * 8), "sums");
    }
    ~Sums() { cudaFree(card); }
    void send(cudaStream_t q) { must(cudaStreamSynchronize(q), "stream"), must(cudaMemcpy(card, v.data(), v.size() * 8, cudaMemcpyHostToDevice), "sums"), must(cudaStreamSynchronize(nullptr), "sums"); }
    std::vector<unsigned long long> now(cudaStream_t q)
    {
        std::vector<unsigned long long> a(v.size());
        must(cudaStreamSynchronize(q), "stream"), must(cudaMemcpy(a.data(), card, v.size() * 8, cudaMemcpyDeviceToHost), "sums");
        return a;
    }
};
static long pullsSeen = 0, otherPulls = 0; // components of forces on contacts, and those that aren't the long double result rounded once
static void back(const std::string& name, World& w, const std::vector<CardCentre>& centres, const std::vector<CardPairs>& pairs, const std::vector<int>& forced, unsigned seed, bool pulled)
{
    const std::size_t                     n = w.x.size();
    std::mt19937_64                       r(seed);
    std::uniform_real_distribution<float> u(-900.0f, 900.0f);
    Centres                               c(w.s, centres, pairs, w.q);
    const auto                            which = all(centres);
    const Forces                          g     = pulled ? someForces(centres, which, seed) : Forces{};
    std::vector<std::pair<int, double>>   on;
    for (int k : forced) on.push_back({ k, std::uniform_real_distribution<double>(-3.0, 3.0)(r) * std::ldexp(1.0, -40 - int(r() % 12)) });
    for (std::size_t i = 0; i < n; ++i) w.f[i] = r() % 4 ? make_float4(u(r), u(r), u(r), u(r)) : make_float4(0.0f, -0.0f, 0.0f, 0.0f);
    Sums sums(3 * n * pairs.size(), seed + 1);
    std::vector<std::vector<char>> in(pairs.size(), std::vector<char>(n, 0));
    for (std::size_t k = 0; k < pairs.size(); ++k)
        for (const auto* group : { &pairs[k].a, &pairs[k].b })
            for (int b : *group) in[k][std::size_t(b)] = 1;
    const auto left = [&](const std::string& when) { // what has been used is 0 again, everything else is as before
        const auto now = sums.now(w.q);
        long       bad = 0;
        for (std::size_t k = 0; k < pairs.size(); ++k)
        {
            const bool used = std::find(forced.begin(), forced.end(), int(k)) != forced.end();
            for (std::size_t i = 0; i < 3 * n; ++i) bad += now[3 * n * k + i] != (used && in[k][i / 3] ? 0ULL : sums.v[3 * n * k + i]);
        }
        ok(bad == 0, name + when + ": " + std::to_string(bad) + " sums are wrong afterwards");
    };
    // One after the other
    w.shuffle(seed + 2), sums.send(w.q), ask(w, c, which, false);
    c.push(w.st, g);
    const std::vector<float4> first = w.forces();
    std::vector<char>         central(n, 0); // beads that have a force on a centre
    for (const auto& h : g)
        for (std::size_t i = 0; i < centres[std::size_t(h.first)].beads.size(); ++i)
            if (centres[std::size_t(h.first)].weight[i] != 0.0) central[std::size_t(centres[std::size_t(h.first)].beads[i])] = 1;
    long touched = 0;
    for (std::size_t i = 0; i < n; ++i) touched += !central[i] && std::memcmp(&first[i], &w.f[i], 16) != 0;
    ok(touched == 0, name + ": " + std::to_string(touched) + " beads without a centre have other forces");
    c.push(w.st, {}, on, sums.card);
    const std::vector<float4> apart = w.forces();
    left(", one after the other");
    long bad = 0;
    for (std::size_t i = 0; i < n; ++i)
    {
        const float a[3] = { first[i].x, first[i].y, first[i].z }, b[3] = { apart[i].x, apart[i].y, apart[i].z };
        bool        some = false;
        for (int k : forced)
            for (std::size_t d = 0; d < 3; ++d) some = some || (in[std::size_t(k)][i] && sums.v[3 * (n * std::size_t(k) + i) + d]);
        for (std::size_t d = 0; d < 3; ++d)
        {
            long double want = 0.0L, size = 0.0L;
            for (std::size_t k = 0; k < on.size(); ++k)
                if (in[std::size_t(on[k].first)][i])
                {
                    const long double v = (long double)(on[k].second) * (long double)((long long)(sums.v[3 * (n * std::size_t(on[k].first) + i) + d]));
                    want += v, size += fabsl(v);
                }
            const volatile float add = float(want), sum = some ? a[d] + add : a[d];
            if (!some)
            {
                bad += std::memcmp(&a[d], &b[d], 4) != 0;
                continue;
            }
            ++pullsSeen, otherPulls += b[d] != sum;
            bad += !(fabsl((long double)(b[d]) - ((long double)(a[d]) + want)) <= 6.1e-8L * (fabsl((long double)(b[d])) + fabsl(want)) + 1e-13L * size);
        }
        bad += apart[i].w != w.f[i].w;
    }
    ok(bad == 0, name + ": " + std::to_string(bad) + " forces on contacts are wrong");
    // Both in one launch: the same bits, also with other slots
    for (unsigned round = 0; round < 2; ++round)
    {
        round ? w.shuffle(seed + 3) : w.send();
        sums.send(w.q), ask(w, c, which, false);
        c.push(w.st, g, on, sums.card);
        const std::vector<float4> one = w.forces();
        long                      other = 0;
        for (std::size_t i = 0; i < n; ++i) other += std::memcmp(&apart[i], &one[i], 16) != 0;
        ok(other == 0, name + (round ? ", other slots: " : ", one launch: ") + std::to_string(other) + " beads have other bits");
        left(round ? ", other slots" : ", one launch");
        mix(one.data(), n * 16);
    }
    ok(w.flags() == 0, name + ": flags are set");
}
static void contacts()
{
    {
        // The lab's box: a chain of 495 against 16,500 beads. Two variables have no force in this step
        World                         w(17000, { 24.1f, 24.1f, 22.2f }, 12);
        const std::vector<CardCentre> c{ listOf(w, 16500, 0, false, 1), listOf(w, 495, 0, false, 2), listOf(w, 495, 1, true, 2) };
        std::vector<CardPairs>        p{ pairsOf(w, 495, 16500, 31), pairsOf(w, 300, 0, 33), pairsOf(w, 2000, 3000, 35), pairsOf(w, 1, 1, 37), pairsOf(w, 17000, 0, 39) };
        p[0].a = c[1].beads, p[0].b = c[0].beads;
        back("contacts, lab", w, c, p, { 0, 2, 3 }, 51, true);
        back("contacts, one variable", w, c, p, { 1 }, 52, true);
        back("contacts, no force on a centre", w, c, p, { 0, 4 }, 53, false);
        back("contacts, no force on contacts", w, c, p, {}, 54, true);
    }
    {
        // As many as there can be. The centres need two launches, the contacts wait for the second one
        World                   w(3000, { 9.7, 30.3, 12.2 }, 13);
        std::vector<CardCentre> c;
        std::vector<CardPairs>  p;
        std::vector<int>        some, every;
        for (unsigned k = 0; k < 48; ++k) c.push_back(listOf(w, 1 + int(k * 31), int(k) % 3, true, 600 + k));
        for (unsigned k = 0; k < 32; ++k)
        {
            p.push_back(pairsOf(w, 1 + int(k * 40), k % 4 ? int(k * 25) : 0, 700 + 2 * k));
            every.push_back(int(k));
            if (k % 3) some.push_back(int(k));
        }
        back("48 centres, 32 variables", w, c, p, every, 55, true);
        back("48 centres, 21 variables", w, c, p, some, 56, true);
        back("no centres", w, {}, p, some, 57, false);
        p.push_back(p[0]);
        bool refused = false;
        try
        {
            Centres one(w.s, c, p, w.q);
        }
        catch (const std::logic_error&)
        {
            refused = true;
        }
        ok(refused, "33 variables with contacts");
    }
    {
        World                         w(500, { 6.0, 7.0, 8.0 }, 14);
        const std::vector<CardPairs>  p{ pairsOf(w, 100, 200, 81), pairsOf(w, 50, 0, 83) };
        const std::vector<CardCentre> none; // the class keeps a reference to it
        Centres                       one(w.s, none, p, w.q);
        Sums                          sums(3 * 500 * 2, 9);
        sums.send(w.q);
        const auto no = [&](const std::vector<std::pair<int, double>>& on, unsigned long long* s) {
            try
            {
                one.push(w.st, {}, on, s);
            }
            catch (const std::logic_error&)
            {
                return true;
            }
            return false;
        };
        ok(no({ { 1, 1.0 }, { 0, 1.0 } }, sums.card) && no({ { 1, 1.0 }, { 1, 1.0 } }, sums.card) && no({ { 2, 1.0 } }, sums.card) && no({ { -1, 1.0 } }, sums.card) && no({ { 0, 1.0 } }, nullptr),
           "forces on contacts that can't be are not refused");
        ok(sums.now(w.q) == sums.v && w.flags() == 0, "a refused push() has done something");
        one.renew();
        one.push(w.st, {}, { { 1, double(NAN) } }, sums.card);
        ok(w.flags() == uint32_t(kNonFinite), "a force on contacts that isn't a number sets no flag");
    }
}

static void run()
{
    contacts();
    {
        // Sizes around the borders of blocks and chunks, in one launch: beads are in up to 24 centres at once
        World                   w(20000, { 14.3, 11.7, 19.9 }, 1);
        std::vector<CardCentre> c;
        unsigned                k = 0;
        for (int n : { 1, 2, 3, 31, 33, 127, 128, 129, 255, 256, 257, 495, 512, 513, 1000 }) c.push_back(listOf(w, n, int(k) % 3, k % 2 == 0, 100 + k)), ++k;
        for (int n : { 1, 2, 256, 257, 495 }) c.push_back(listOf(w, n, int(k) % 3, true, 200 + k)), ++k;
        c.push_back(listOf(w, 20000, 0, false, 300)), c.push_back(listOf(w, 16500, 0, true, 301));
        step("sizes", w, c, 5, true);
    }
    {
        // The box that counts: 16,500 beads, a chain of 495 as centre of mass and as gyration tensor
        World                   w(17000, { 24.1f, 24.1f, 22.2f }, 2);
        std::vector<CardCentre> c{ listOf(w, 16500, 0, false, 1), listOf(w, 495, 0, false, 2), listOf(w, 495, 1, true, 2) };
        step("lab", w, c, 6, true);
        const std::vector<CardCentre> only{ c[2] };
        step("one chain", w, only, 7, true);
        const std::vector<CardCentre> first{ c[0] };
        step("one group", w, first, 8, true);
    }
    {
        // All 48 lists, each with second sums: two chunks per list are left, whatever its length
        World                   w(3000, { 9.7, 30.3, 12.2 }, 3);
        std::vector<CardCentre> c;
        for (unsigned k = 0; k < 48; ++k) c.push_back(listOf(w, 1 + int(k * 61), int(k) % 3, true, 400 + k));
        step("48 lists", w, c, 9, true);
    }
    {
        // Neighbours exactly half a box apart, on both sides, and one step of a float beside it
        World           w(6000, { 8.0, 10.1, 12.7 }, 4);
        std::mt19937_64 r(11);
        const F3        edge = w.edge();
        for (float4& x : w.x)
        {
            float a[3];
            for (std::size_t k = 0; k < 3; ++k)
            {
                a[k] = float(r() % 64) / 64.0f; // the sum with half an edge is exact
                if (r() % 2) a[k] += 0.5f * edge[k];
                if (r() % 8 == 0) a[k] = std::nextafter(a[k], r() % 2 ? 0.0f : 99.0f);
                if (r() % 16 == 0) a[k] = r() % 2 ? 0.0f : 0.5f * edge[k];
            }
            x.x = a[0], x.y = a[1], x.z = a[2];
        }
        std::vector<CardCentre> c;
        for (int n : { 2, 2, 2, 3, 128, 129, 257, 495, 4000 }) c.push_back(listOf(w, n, 0, c.size() % 2 == 0, unsigned(500 + c.size())));
        for (CardCentre& l : c)
            for (std::size_t i = 1; i < l.beads.size(); ++i) // half of all steps: exactly half an edge along one axis
                if (r() % 2)
                {
                    const float4 &p = w.x[std::size_t(l.beads[i - 1])];
                    float4&       q = w.x[std::size_t(l.beads[i])];
                    const float   a = p.x < 0.5f * edge[0] ? p.x + 0.5f * edge[0] : p.x - 0.5f * edge[0];
                    if (r() % 2) q.x = a;
                }
        int ties = 0;
        for (const CardCentre& l : c) ties += plain(l, w, false, true).ties;
        std::printf("ties: %d steps of exactly half an edge\n", ties);
        ok(ties > 1000, "too few ties");
        step("ties", w, c, 10, false);
    }
    {
        // Lists that go to the card again, forces that aren't numbers, nothing to do
        World                   w(900, { 6.0, 7.0, 8.0 }, 5);
        std::vector<CardCentre> c{ listOf(w, 700, 0, true, 21), listOf(w, 300, 2, false, 22) };
        Centres                 one(w.s, c, {}, w.q);
        const auto              v = ask(w, one, { 0, 1 }, false);
        one.renew();
        const auto v2 = ask(w, one, { 0, 1 }, false);
        ok(std::memcmp(v.data(), v2.data(), v.size() * 80) == 0, "renew: other bits");
        one.ask(w.st, {}, false), one.push(w.st, {}), one.push(w.st, { { 0, {} } });
        const auto f = w.forces();
        ok(std::all_of(f.begin(), f.end(), [](const float4& a) { return a.x == 0.0f && a.y == 0.0f && a.z == 0.0f; }), "no forces, but the beads got some");
        ok(w.flags() == 0, "flags without a reason");
        one.push(w.st, { { 1, { NAN, 0, 0, 0, 0, 0, 0, 0, 0 } } });
        ok(w.flags() == uint32_t(kNonFinite), "a force that isn't a number sets no flag");
        bool refused = false;
        try
        {
            one.push(w.st, { { 1, { 0, 0, 0, 1, 0, 0, 0, 0, 0 } } });
        }
        catch (const std::logic_error&)
        {
            refused = true;
        }
        ok(refused, "a matrix for a centre without second sums");
        ok(one.bytes() >= 1000 * sizeof(kira::CentreBead), "bytes()");
    }
}

static void times(int rounds)
{
    World                   w(117000, { 24.1f, 24.1f, 24.1f }, 2);
    std::vector<CardCentre> c{ listOf(w, 16500, 0, false, 1), listOf(w, 495, 0, false, 2), listOf(w, 495, 1, true, 2) };
    w.shuffle(3);
    {
        // The way back: centres and two variables with contacts, one after the other and in one launch
        std::vector<CardPairs> p{ pairsOf(w, 1, 1, 5), pairsOf(w, 1, 1, 6) };
        p[0].a = p[1].a = c[1].beads, p[0].b = c[0].beads, p[1].b.assign(c[0].beads.begin(), c[0].beads.begin() + 2900);
        Centres one(w.s, c, p, w.q);
        Sums    sums(3 * w.x.size() * 2, 7);
        sums.send(w.q), ask(w, one, { 0, 1, 2 }, false);
        const Forces                              g = someForces(c, { 0, 1, 2 }, 5);
        const std::vector<std::pair<int, double>> on{ { 0, 1e-12 }, { 1, 2e-12 } };
        const auto                                now  = [] { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        double                                    t[4] = {};
        for (int warm = 0; warm < 2; ++warm)
            for (int way = 0; way < 4; ++way)
            {
                must(cudaStreamSynchronize(w.q), "stream");
                const double a = now();
                for (int i = 0; i < rounds; ++i)
                {
                    if (way == 0 || way == 2) one.push(w.st, g);
                    if (way == 1 || way == 2) one.push(w.st, {}, on, sums.card);
                    if (way == 3) one.push(w.st, g, on, sums.card);
                }
                must(cudaStreamSynchronize(w.q), "stream"), t[way] = (now() - a) / rounds;
            }
        std::printf("the way back                 centres %.2f us, contacts %.2f us, one after the other %.2f us, both in one launch %.2f us\n", t[0], t[1], t[2], t[3]);
    }
    for (int part = 0; part < 4; ++part)
    {
        const std::vector<std::vector<CardCentre>> sets{ c, { c[0] }, { c[1] }, { c[2] } };
        const char*                                names[4] = { "all three", "16,500 beads", "495 beads", "495 beads with second sums" };
        Centres                                    one(w.s, sets[std::size_t(part)], {}, w.q);
        const auto                                 which = all(sets[std::size_t(part)]);
        const Forces                               g     = someForces(sets[std::size_t(part)], which, 5);
        const auto                                 now   = [] { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        double                                     t[4]  = {};
        for (int warm = 0; warm < 2; ++warm)
        {
            must(cudaStreamSynchronize(w.q), "stream");
            double a = now();
            for (int i = 0; i < rounds; ++i) one.ask(w.st, which, false);
            must(cudaStreamSynchronize(w.q), "stream"), t[0] = (now() - a) / rounds, a = now();
            for (int i = 0; i < rounds; ++i) one.push(w.st, g);
            must(cudaStreamSynchronize(w.q), "stream"), t[1] = (now() - a) / rounds, a = now();
            for (int i = 0; i < rounds; ++i) one.ask(w.st, which, false), must(cudaStreamSynchronize(w.q), "stream");
            t[2] = (now() - a) / rounds, a = now();
            double sink = 0.0;
            for (int i = 0; i < rounds; ++i)
                for (int k : which) sink += one.value(k)[1];
            t[3] = (now() - a) / rounds;
            if (sink == 12345.0) std::printf(" ");
        }
        std::printf("%-28s ask %.2f us, push %.2f us in a row; ask and wait %.2f us; value() of all %.2f us on the host\n", names[part], t[0], t[1], t[2], t[3]);
    }
}

int main(int argc, char** argv)
{
    try
    {
        if (argc > 1 && std::string(argv[1]) == "time") return times(argc > 2 ? std::atoi(argv[2]) : 2000), 0;
        run();
    }
    catch (const std::exception& e)
    {
        std::printf("FAIL  stopped: %s\n", e.what());
        return 1;
    }
    ok(forcesSeen > 100000 && otherBits * 5000 < forcesSeen, "forces: " + std::to_string(otherBits) + " of " + std::to_string(forcesSeen) + " components have other bits than the double result rounded once");
    std::printf("largest errors: centre %.2e nm, sums of w d d %.2e, forces %.2e of their size; %ld of %ld components of forces have other bits than PLUMED's\n", worstCentre, worstSecond, worstForce, otherBits,
                forcesSeen);
    ok(pullsSeen > 50000 && otherPulls * 1000 < pullsSeen, "contacts: " + std::to_string(otherPulls) + " of " + std::to_string(pullsSeen) + " components have other bits than the exact result rounded once");
    std::printf("contacts: %ld of %ld components of forces have other bits than the exact result rounded once\n", otherPulls, pullsSeen);
    std::printf("%d checks, %d failed, hash %016llx\n", checks, failures, (unsigned long long)hash);
    return failures ? 1 : 0;
}
