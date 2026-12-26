// PL-8, the way back: PLUMED's forces on centres and contacts in one launch, against GMX5X_PLUMED_BACK=apart (bit for bit) and against plain double loops (SOLIS).
// CPU emulator or card.     back_test [SEED]     exit 0: passed. The last line has a hash of all forces: the same for every order of blocks and threads
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#define private public // the test looks at what the classes remember, and plants errors there
#include "orion_v79_cards.cuh"
#undef private

using namespace gmx5x::v79;
using D3 = std::array<double, 3>;
using D9 = std::array<double, 9>;

static int      g_bad = 0, g_all = 0;
static uint64_t g_hash = 1469598103934665603ULL;
static void     tell(bool good, const std::string& what)
{
    std::printf("%s %s\n", good ? "ok  " : "FAIL", what.c_str()), std::fflush(stdout);
    ++g_all, g_bad += !good;
}
static void must(cudaError_t e)
{
    if (e != cudaSuccess) std::printf("CUDA: %s\n", cudaGetErrorString(e)), std::exit(2);
}

// ------------------------------------------------------------------------------------------------------- PLUMED's functions, plainly
static double plain(const std::array<double, 7>& f, double r2, double& ds)
{
    const int    n = int(f[0]), m = int(f[1]);
    const double inv = f[2], d0 = f[3], most = f[4], r = std::sqrt(r2), x = (r - d0) * inv;
    ds = 0.0;
    if (r > most) return 0.0;
    if (x <= 0.0) return f[5] + f[6];
    const double p = std::pow(x, n - 1), q = std::pow(x, m - 1), t = 1.0 / (1.0 - q * x), v = m == 2 * n ? 1.0 / (1.0 + p * x) : (1.0 - p * x) * t;
    ds = (m == 2 * n ? -n * p * v * v : -n * p * t + v * t * m * q) * inv / r * f[5];
    return v * f[5] + f[6];
}
static std::array<double, 7> rational(double r0, int n, int m, double d0, double most, double times = 1.0)
{
    std::array<double, 7> f{ double(n), double(m), 1.0 / r0, d0, most, 1.0, 0.0 };
    double                ds;
    const double          near = plain(f, 0.0, ds), far = plain(f, most * most, ds);
    f[5] = times / (near - far), f[6] = -far * f[5];
    return f;
}

// ------------------------------------------------------------------------------------------------------- a box, as the loop has it
void arrived() { must(cudaStreamSynchronize(nullptr)); } // our stream doesn't wait for copies of the default one, as in the loop
struct World
{
    System              s;
    State               st{};
    std::vector<int>    slot;
    std::vector<float4> base; // the forces of the step before PLUMED's, by bead
    std::mt19937_64     random;
    cudaStream_t        q = nullptr;
    World(int n, unsigned long seed) : slot(std::size_t(n)), base(std::size_t(n)), random(seed)
    {
        s.box.edge = { 11.123456789, 9.87654321, 14.5 };
        s.x.resize(std::size_t(n)), s.mass.resize(std::size_t(n));
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        std::normal_distribution<float>       g(0.0f, 1.0f);
        for (int i = 0; i < n; ++i)
        {
            s.mass[std::size_t(i)] = i % 5 ? 72.0f : 54.0f, base[std::size_t(i)] = make_float4(300.0f * g(random), 300.0f * g(random), 300.0f * g(random), 0.0f);
            for (int k = 0; k < 3; ++k) s.x[std::size_t(i)][std::size_t(k)] = i < n * 5 / 12 ? 1.1f * g(random) : (1.2f * u(random) - 0.1f) * float(s.box.edge[std::size_t(k)]);
        }
        std::iota(slot.begin(), slot.end(), 0);
        must(cudaStreamCreateWithFlags(&q, cudaStreamNonBlocking));
        st.n = n;
        const auto get = [](std::size_t bytes) {
            void* p = nullptr;
            must(cudaMalloc(&p, bytes));
            return p;
        };
        st.x = static_cast<float4*>(get(std::size_t(n) * 16)), st.f = static_cast<float4*>(get(std::size_t(n) * 16));
        st.slotOfInput = static_cast<int*>(get(std::size_t(n) * 4)), st.inputOfSlot = static_cast<int*>(get(std::size_t(n) * 4)), st.acc = static_cast<Accumulators*>(get(sizeof(Accumulators)));
        double* const box = static_cast<double*>(get(24));
        const Accumulators none{};
        must(cudaMemcpy(st.acc, &none, sizeof none, cudaMemcpyHostToDevice)), must(cudaMemcpy(box, s.box.edge.data(), 24, cudaMemcpyHostToDevice));
        arrived();
        st.box = box;
    }
    void send()
    {
        const std::size_t   n = slot.size();
        std::vector<float4> x(n), f(n);
        std::vector<int>    input(n);
        for (std::size_t i = 0; i < n; ++i) x[std::size_t(slot[i])] = make_float4(s.x[i][0], s.x[i][1], s.x[i][2], 0.0f), f[std::size_t(slot[i])] = base[i], input[std::size_t(slot[i])] = int(i);
        must(cudaStreamSynchronize(q));
        const auto put = [](const void* to, const void* from, std::size_t bytes) { must(cudaMemcpy(const_cast<void*>(to), from, bytes, cudaMemcpyHostToDevice)); };
        put(st.x, x.data(), n * 16), put(st.f, f.data(), n * 16), put(st.slotOfInput, slot.data(), n * 4), put(st.inputOfSlot, input.data(), n * 4);
        arrived();
    }
    void enter() // launch 1 with a new order
    {
        for (auto& x : s.x)
        {
            float3 p = make_float3(x[0], x[1], x[2]);
            intoBox(p, edges(s.box.edge.data()), s.box.tilt);
            x = { p.x, p.y, p.z };
        }
        std::shuffle(slot.begin(), slot.end(), random);
        send();
    }
    void jiggle(float by)
    {
        std::normal_distribution<float> g(0.0f, by);
        for (auto& x : s.x)
            for (float& v : x) v += g(random);
    }
    std::vector<float4> forces()
    {
        std::vector<float4> f(slot.size()), r(slot.size());
        must(cudaStreamSynchronize(q)), must(cudaMemcpy(f.data(), st.f, f.size() * 16, cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < r.size(); ++i) r[i] = f[std::size_t(slot[i])];
        return r;
    }
    uint32_t flags()
    {
        Accumulators a;
        must(cudaStreamSynchronize(q)), must(cudaMemcpy(&a, st.acc, sizeof a, cudaMemcpyDeviceToHost));
        return a.flags;
    }
    void clearFlags()
    {
        const Accumulators none{};
        must(cudaMemcpy(st.acc, &none, sizeof none, cudaMemcpyHostToDevice));
        arrived();
    }
};
struct Engine // one CardSums with its own board
{
    World&                    w;
    CardBoard                 board;
    BiasDevice                device;
    std::unique_ptr<CardSums> c;
    Engine(World& world, const std::vector<CardCentre>& centres, const std::vector<CardPairs>& pairs, const char* back) : w(world), board(world.s), device(world.st.n, world.q)
    {
        for (const CardCentre& o : centres) board.table()->centre(board.table()->engine, int(o.beads.size()), o.beads.data(), o.weight.empty() ? nullptr : o.weight.data(), o.second);
        for (const CardPairs& p : pairs)
            if (board.table()->pairs(board.table()->engine, int(p.a.size()), p.a.data(), int(p.b.size()), p.b.data(), p.function.data(), p.cutoff) < 0) std::printf("the board refuses a contact\n"), std::exit(3);
        if (back) setenv("GMX5X_PLUMED_BACK", back, 1);
        else unsetenv("GMX5X_PLUMED_BACK");
        c.reset(new CardSums(w.s, board, w.q));
    }
    auto&              variable(int number) { return c->contacts_.variables_[std::size_t(board.indexOf(number))]; }
    unsigned long long left(int number) // what is in the slopes of a contact on the card
    {
        std::vector<unsigned long long> v(3 * std::size_t(w.st.n));
        must(cudaStreamSynchronize(w.q)), must(cudaMemcpy(v.data(), c->contacts_.slopes_ + v.size() * std::size_t(board.indexOf(number)), v.size() * 8, cudaMemcpyDeviceToHost));
        unsigned long long some = 0;
        for (unsigned long long x : v) some += x != 0;
        return some;
    }
    void ask(int64_t step, const std::vector<CardNeed>& needs, bool wrap, bool box)
    {
        c->ask(w.st, needs, step, wrap, box, device.give(w.st, nullptr, wrap));
        must(cudaStreamSynchronize(w.q));
    }
};
struct Forces // of a step: what PLUMED needs and gives back
{
    std::vector<CardNeed> needs;
    std::vector<D9>       on;
};
static bool same(const std::vector<float4>& a, const std::vector<float4>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 16) == 0; }
static std::vector<std::pair<int, int>> pairsOf(const World& w, const CardPairs& p)
{
    std::vector<std::pair<int, int>> r;
    const bool                       one = p.b.empty();
    for (std::size_t i = 0; i < p.a.size(); ++i)
        for (std::size_t j = one ? i + 1 : 0; j < (one ? p.a.size() : p.b.size()); ++j)
        {
            const int a = p.a[i], b = one ? p.a[j] : p.b[j];
            double    r2 = 0.0;
            for (std::size_t k = 0; k < 3; ++k)
            {
                const double L = float(w.s.box.edge[k]), d = double(w.s.x[std::size_t(b)][k]) - double(w.s.x[std::size_t(a)][k]), e = d - L * std::rint(d / L);
                r2 += e * e;
            }
            if (a != b && r2 <= p.cutoff * p.cutoff) r.emplace_back(a, b);
        }
    return r;
}

int main(int argc, char** argv)
{
    const unsigned long seed = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 1;
    const int           n    = 2400;
    World               w(n, seed);
    std::vector<int>    all(std::size_t(n), 0), small, rest;
    std::iota(all.begin(), all.end(), 0);
    for (int i : all) (i % 23 == 5 ? small : rest).push_back(i);
    const std::vector<int> drop(all.begin(), all.begin() + 300), chain(all.begin() + 100, all.begin() + 700);
    // Centres, some of them of the same beads as the contacts
    const std::vector<CardCentre> centres{ { std::vector<int>(all.begin(), all.begin() + 30), {}, false }, { chain, {}, true }, { small, {}, false }, { rest, {}, true } };
    std::vector<CardPairs>        pairs{
        { small, rest, rational(0.6, 6, 12, 0.0, 3.0), 1.5 }, // as in the lab's scripts
        { small, rest, rational(0.55, 6, 12, 0.0, 0.8), 1.0 },
        { drop, {}, rational(0.5, 8, 16, 0.0, 2.1), 1.2 }, // one group
        { small, small, rational(0.6, 6, 12, 0.0, 2.0), 2.0 }, // the same group twice
        { small, rest, rational(0.4, 6, 10, 0.0, 1.4), 1.4 }, // FP64
        { small, rest, rational(0.4, 5, 9, 0.1, 1.4), 1.4 }, // FP64, odd powers and d0
        { { 17 }, { 18 }, rational(0.6, 2, 4, 0.0, 5.0), 5.0 }, // one pair
        { drop, all, rational(0.9, 12, 24, 0.0, 2.0), 2.0 }, // more pairs than the first list has room for
        { chain, small, rational(0.7, 6, 12, 0.0, 1.5), 1.6 }, // and three more, so that all together need two launches
        { drop, small, rational(0.8, 4, 8, 0.0, 1.5), 1.6 },
        { chain, {}, rational(0.45, 6, 12, 0.0, 1.0), 1.1 },
    };
    const int nc = int(centres.size()), np = int(pairs.size());
    Engine    one(w, centres, pairs, nullptr), apart(w, centres, pairs, "apart"), * both[2] = { &one, &apart };
    tell(!one.c->apart_ && apart.c->apart_ && int(one.board.contacts.size()) == np && int(one.board.centres.size()) == nc, "two engines with " + std::to_string(nc) + " centres and " + std::to_string(np) + " contacts, one way back each");

    std::normal_distribution<double> g(0.0, 1.0);
    // Forces on these contacts and, if wanted, on all centres; new lists for the contacts in `fresh`
    const auto give = [&](const std::vector<int>& forced, bool onCentres, bool fresh) {
        Forces f;
        for (int c = 0; c < nc; ++c)
        {
            D9 v{};
            if (onCentres)
                for (std::size_t k = 0; k < (centres[std::size_t(c)].second ? 9u : 3u); ++k) v[k] = (k < 3 ? 3.0 : 0.4) * g(w.random);
            f.needs.push_back({ c, false }), f.on.push_back(v);
        }
        for (int p = 0; p < np; ++p)
        {
            D9 v{};
            if (std::find(forced.begin(), forced.end(), p) != forced.end()) v[0] = 20.0 * g(w.random);
            f.needs.push_back({ nc + p, fresh }), f.on.push_back(v);
        }
        return f;
    };
    std::vector<int> every(std::size_t(np), 0);
    std::iota(every.begin(), every.end(), 0);
    std::vector<std::vector<std::pair<int, int>>> lists; // of the last step with new ones, for the plain sums
    const auto newLists = [&] {
        lists.clear();
        for (const CardPairs& p : pairs) lists.push_back(pairsOf(w, p));
    };
    // A whole step as in the loop. wrap: the step makes a new order. Returns the forces of both ways, checks that bits and values are the same and that no slope is left of what had a force
    int        ahead = 0;
    const auto step = [&](const std::string& what, int64_t number, const Forces& f, bool wrap, bool box, const std::function<void(Engine&)>& after = nullptr, bool expect = true) {
        std::vector<float4>    r[2];
        std::vector<double>    values[2];
        bool                   clean = true;
        const auto             raw = w.s.x;
        const std::vector<int> slots = w.slot;
        const std::mt19937_64  state = w.random;
        ahead = 0;
        for (int e = 0; e < 2; ++e)
        {
            Engine& o = *both[e];
            w.s.x = raw, w.slot = slots, w.random = state, w.send();
            o.ask(number, f.needs, wrap, box);
            for (int p = 0; e == 0 && p < np; ++p) ahead += o.variable(nc + p).slopesOf == number;
            if (wrap) w.enter();
            if (after) after(o);
            o.c->settle(w.st);
            values[e] = o.c->numbers();
            o.c->push(w.st, f.needs, f.on, false);
            r[e] = w.forces();
            for (int p = 0; p < np; ++p) clean = clean && (f.on[std::size_t(nc + p)][0] == 0.0 || o.left(nc + p) == 0);
        }
        const bool equal = same(r[0], r[1]) && values[0] == values[1] && clean && w.flags() == 0;
        std::size_t different = 0;
        for (std::size_t i = 0; i < r[0].size(); ++i) different += std::memcmp(&r[0][i], &r[1][i], 16) != 0;
        tell(equal == expect, what + ": " + std::to_string(ahead) + " of " + std::to_string(np) + " with slopes ahead of PLUMED; " + (expect ? "" : "PLANTED, ")
                                  + (equal ? "the same bits both ways" : std::to_string(different) + " beads differ" + (values[0] == values[1] ? "" : ", other values") + (clean ? "" : ", slopes are left") + ", flags " + std::to_string(w.flags())));
        if (expect)
            for (const float4& v : r[0])
                for (int k = 0; k < 12; ++k) g_hash = (g_hash ^ reinterpret_cast<const unsigned char*>(&v)[k]) * 1099511628211ULL;
        return r[0];
    };
    // against plain loops: the contacts and the first centre, which has no matrix
    const auto against = [&](const std::string& what, const std::vector<float4>& f, const Forces& given, double limit) {
        std::vector<D3> want(std::size_t(n), { 0.0, 0.0, 0.0 });
        double          size = 0.0, off = 0.0, net = 0.0;
        for (int p = 0; p < np; ++p)
            for (const auto& ab : lists[std::size_t(p)])
            {
                double d[3], r2 = 0.0, ds;
                for (std::size_t k = 0; k < 3; ++k)
                {
                    const double L = float(w.s.box.edge[k]), e = double(w.s.x[std::size_t(ab.second)][k]) - double(w.s.x[std::size_t(ab.first)][k]);
                    d[k] = e - L * std::rint(e / L), r2 += d[k] * d[k];
                }
                plain(pairs[std::size_t(p)].function, r2, ds);
                for (std::size_t k = 0; k < 3; ++k)
                    want[std::size_t(ab.second)][k] += given.on[std::size_t(nc + p)][0] * ds * d[k], want[std::size_t(ab.first)][k] -= given.on[std::size_t(nc + p)][0] * ds * d[k];
            }
        for (std::size_t i = 0; i < want.size(); ++i)
        {
            const float now[3] = { f[i].x, f[i].y, f[i].z }, before[3] = { w.base[i].x, w.base[i].y, w.base[i].z };
            for (std::size_t k = 0; k < 3; ++k)
                size = std::max(size, std::abs(want[i][k])), off = std::max(off, std::abs(double(now[k]) - double(before[k]) - want[i][k]) - 6e-8 * std::abs(double(now[k]))), net += want[i][k];
        }
        char line[220];
        std::snprintf(line, sizeof line, "%s against plain loops: largest force %.4g, largest difference %.1e", what.c_str(), size, off);
        tell(off < limit * size && size > 0.0, line);
    };

    // ---------------------------------------------------------------------------------------------- steps
    newLists();
    Forces f = give(every, true, true);
    step("first step, new lists, forces on everything", 100, f, false, true);
    tell(ahead == 0, "nobody knows of a force before the first step");
    w.jiggle(0.004f);
    step("second step, old lists", 101, give(every, true, false), false, false);
    tell(ahead == np, "all slopes come along now");
    f = give(every, false, false);
    against("only contacts", step("no force on a centre", 102, f, false, true), f, 2e-6);
    step("only some contacts have a force", 103, give({ 0, 2, 5 }, true, false), false, false);
    tell(ahead == np && one.left(nc + 1) > 0 && one.left(nc + 0) == 0, "slopes of the others stay on the card");
    f = give(every, false, false);
    against("all again", step("all contacts again", 104, f, false, false), f, 2e-6);
    tell(ahead == 3, "three slopes ahead, eight after PLUMED");
    step("no force at all", 105, give({}, false, false), false, false);
    step("forces on centres only", 106, give({}, true, false), false, false);
    tell(ahead == 0, "no slopes for contacts without a force");
    step("one contact", 107, give({ 7 }, true, false), false, false);
    step("the same one again", 108, give({ 7 }, true, false), false, false);
    tell(ahead == 1, "one slope ahead");
    step("all, with the box", 109, give(every, true, false), false, true);
    // a variable that PLUMED doesn't ask for in a step
    f = give(every, true, false), f.needs.erase(f.needs.begin() + nc + 2), f.on.erase(f.on.begin() + nc + 2);
    {
        std::vector<float4> r[2];
        w.send();
        for (int e = 0; e < 2; ++e) w.send(), both[e]->ask(110, f.needs, false, false), both[e]->c->settle(w.st), both[e]->c->push(w.st, f.needs, f.on, false), r[e] = w.forces();
        tell(same(r[0], r[1]), "a contact that isn't asked for in a step: the same bits both ways");
    }
    step("and all again", 111, give(every, true, false), false, false);

    // a new order: beads outside of the box go into it first
    for (Engine* e : both) e->c->good(112);
    w.jiggle(0.02f);
    for (std::size_t i = 0; i < w.s.x.size(); i += 7) w.s.x[i][i % 3] += float(w.s.box.edge[i % 3]) * (i % 2 ? 1.0f : -1.0f);
    f = give(every, false, true);
    const auto moved = step("a new order with new lists, beads outside of the box", 120, f, true, true);
    tell(ahead == np, "all slopes come along, from beads that aren't in the box yet");
    newLists();
    against("after it", moved, f, 2e-6);

    // the loop goes back
    f = give(every, true, false);
    const auto first = step("a step", 121, f, false, false);
    for (Engine* e : both) e->ask(122, f.needs, false, false), e->ask(123, f.needs, false, false), e->c->back(121);
    tell(same(first, step("back to it from two steps later, without PLUMED's forces of those", 121, f, false, false)), "and the same bits as the first time");
    tell(ahead == np, "slopes ahead in the step after going back");
    for (Engine* e : both) e->ask(122, f.needs, false, false);
    tell(same(first, step("the same step asked for twice", 121, f, false, false)), "the same bits, too");
    // a short fault: something else is in the memory of the slopes
    const auto spoil = [&](Engine& e) {
        unsigned long long x[5] = { 1ull << 45, 7, ~0ull, 1ull << 33, 12345 };
        must(cudaMemcpy(e.c->contacts_.slopes_ + 3 * std::size_t(n) * 4 + 3 * std::size_t(small[3]), x, sizeof x, cudaMemcpyHostToDevice));
        arrived();
    };
    step("wrong numbers in the slopes between ask and push", 122, f, false, false, [&](Engine& e) { if (&e == &one) spoil(e); }, false);
    w.clearFlags();
    spoil(one), one.c->back(122), apart.c->back(122);
    step("wrong numbers there, then the loop goes back", 122, f, false, false);
    spoil(one), one.c->renew(), apart.c->renew();
    step("wrong numbers there, then all tables anew", 123, f, false, false);
    // Some contacts have no force in the first try of a step, but one in the repeat. The loop gives PLUMED's old forces once more, so it doesn't come to this
    step("all forces once more", 124, f, false, false);
    step("then some of them", 125, give({ 0, 2, 5 }, true, false), false, false);
    spoil(one), one.c->back(125), apart.c->back(125);
    step("wrong numbers in the others, back to the same step, and now all have a force", 125, give(every, true, false), false, false);

    // a list that is too long while a force acts: the beads of the box come together
    for (Engine* e : both) e->c->good(130);
    const auto wide = w.s.x;
    for (std::size_t i = 0; i < w.s.x.size(); ++i)
        for (std::size_t k = 0; k < 3; ++k) w.s.x[i][k] = float(w.s.box.edge[k]) * 0.5f + (w.s.x[i][k] - float(w.s.box.edge[k]) * 0.5f) * 0.16f;
    newLists();
    const auto rooms = [&] {
        unsigned r = 0;
        for (int p = 0; p < np; ++p) r += one.variable(nc + p).room;
        return r;
    };
    const unsigned before = rooms();
    f = give(every, false, true);
    const auto dense = step("lists that are too long while all forces act", 130, f, false, true);
    tell(ahead == np && rooms() > before, "it was so: room for " + std::to_string(before) + " pairs, then for " + std::to_string(rooms()));
    against("after the second try", dense, f, 2e-6);
    w.s.x = wide;
    step("back in the wide box", 140, give(every, true, true), false, false);

    // Planted: slopes that aren't set to zero before the second try, and slopes that nobody has used
    {
        for (Engine* e : both)
            for (int p = 0; p < np; ++p)
            {
                auto& v = e->variable(nc + p);
                v.room = 64;
                for (auto& l : v.lists) must(cudaFree(l.pairs)), l.pairs = nullptr, l.room = 0; // the next lists are too short again
            }
        for (int p = 0; p < np; ++p) one.variable(nc + p).forced = true;
        step("the second try without clearing", 150, give(every, false, true), false, false, [&](Engine& e) { for (int p = 0; p < np; ++p) e.variable(nc + p).there = std::decay_t<decltype(e.variable(0))>::kZeros; }, false);
        w.clearFlags();
        for (Engine* e : both) e->c->back(151);
        step("with it", 151, give(every, false, true), false, false);
        step("some without a force", 152, give({ 1, 3 }, false, false), false, false);
        for (int p = 0; p < np; ++p) one.variable(nc + p).there = std::decay_t<decltype(one.variable(0))>::kZeros;
        step("then all, without clearing those", 153, give(every, false, false), false, false, nullptr, false);
        for (Engine* e : both) e->c->back(154);
        w.clearFlags();
    }

    // a function so steep and forces so large that the usual unit is too small
    {
        std::vector<CardPairs> big{ { drop, all, rational(0.9, 12, 24, 0.0, 2.0, 3000.0), 2.0 }, { small, rest, rational(0.1, 30, 60, 0.0, 1.0, 5000.0), 1.0 } };
        Engine                 a(w, centres, big, nullptr), b(w, centres, big, "apart");
        Forces                 h;
        h.needs = { { nc, true }, { nc + 1, true } }, h.on = { D9{ -1e5 }, D9{ 2e4 } };
        std::vector<float4> r[2][2];
        for (int e = 0; e < 2; ++e)
            for (int t = 0; t < 2; ++t) w.send(), (e ? b : a).ask(200 + t, h.needs, false, false), (e ? b : a).c->settle(w.st), (e ? b : a).c->push(w.st, h.needs, h.on, false), r[e][t] = w.forces();
        std::vector<D3> want(std::size_t(n), { 0.0, 0.0, 0.0 });
        double          size = 0.0, off = 0.0;
        for (int p = 0; p < 2; ++p)
            for (const auto& ab : pairsOf(w, big[std::size_t(p)]))
            {
                double d[3], r2 = 0.0, ds;
                for (std::size_t k = 0; k < 3; ++k)
                {
                    const double L = float(w.s.box.edge[k]), e = double(w.s.x[std::size_t(ab.second)][k]) - double(w.s.x[std::size_t(ab.first)][k]);
                    d[k] = e - L * std::rint(e / L), r2 += d[k] * d[k];
                }
                plain(big[std::size_t(p)].function, r2, ds);
                for (std::size_t k = 0; k < 3; ++k) want[std::size_t(ab.second)][k] += h.on[std::size_t(p)][0] * ds * d[k], want[std::size_t(ab.first)][k] -= h.on[std::size_t(p)][0] * ds * d[k];
            }
        for (std::size_t i = 0; i < want.size(); ++i)
        {
            const float now[3] = { r[0][1][i].x, r[0][1][i].y, r[0][1][i].z }, before[3] = { w.base[i].x, w.base[i].y, w.base[i].z };
            for (std::size_t k = 0; k < 3; ++k) size = std::max(size, std::abs(want[i][k])), off = std::max(off, std::abs(double(now[k]) - double(before[k]) - want[i][k]) - 6e-8 * std::abs(double(now[k])));
        }
        char line[260];
        std::snprintf(line, sizeof line, "a steep function and large forces: largest %.3g, largest difference %.1e, units 2^-40 / %g and %g, flags 0x%x", size, off, double(a.variable(nc).shrink), double(a.variable(nc + 1).shrink), w.flags());
        tell(off < 3e-6 * size && w.flags() == 0 && a.variable(nc).shrink < 1.0f && same(r[0][0], r[0][1]) && same(r[0][0], r[1][0]) && same(r[1][0], r[1][1]), line);
    }

    // what the board leaves to PLUMED
    {
        CardBoard  board(w.s);
        const auto ask = [&](std::array<double, 7> g) { return board.table()->pairs(board.table()->engine, int(small.size()), small.data(), int(rest.size()), rest.data(), g.data(), 1.5); };
        const auto good = rational(0.6, 6, 12, 0.0, 3.0);
        auto       flat = good, none = good, wild = good;
        flat[2] = 1e-6, flat[4] = 1.0, flat[5] = 1.0 / (1.0 - 1.0 / (1.0 + 1e-36)), flat[6] = -flat[5]; // R_0 far beyond D_MAX: PLUMED divides by 0
        none[3] = std::nan(""), wild[5] = 1e200;
        const bool refused = ask(flat) < 0 && ask(none) < 0 && ask(wild) < 0;
        int        taken   = 0;
        while (taken < 100 && ask(good) >= 0) ++taken;
        tell(refused && taken == CardBoard::kMostContactSums, "the board refuses functions that aren't finite, and takes " + std::to_string(taken) + " contacts");
    }

    // a force that is no number
    f = give({}, false, false), f.on[std::size_t(nc)][0] = std::nan("");
    w.send(), one.ask(300, f.needs, false, false), one.c->settle(w.st), one.c->push(w.st, f.needs, f.on, false);
    tell(w.flags() == uint32_t(kNonFinite), "a force that is no number sets the flag");
    std::printf("%s: %d of %d, hash %016llx\n", g_bad ? "FAILED" : "PASS", g_all - g_bad, g_all, (unsigned long long)(g_hash));
    return g_bad != 0;
}
