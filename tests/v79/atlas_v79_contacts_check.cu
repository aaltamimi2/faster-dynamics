// ORION's numbers of contacts for PLUMED (orion_v79_contacts.cuh) against a plain sum over all pairs in double precision, written from PLUMED's formulas and not from
// the kernels. Every box runs through: a step with a new order and a new list, steps with the old list and moved beads, a second and a third list, a step back, the same
// step with the beads in other slots, forces and the derivatives by the box. (ATLAS)
#include "orion_v79_contacts.cuh"

#include <cstdio>
#include <cstring>
#include <map>
#include <set>

using namespace gmx5x::v79;

#define CK(x)                                                                                       \
    do                                                                                              \
    {                                                                                               \
        if ((x) != cudaSuccess) std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, #x), std::exit(2); \
    } while (0)

struct Rng
{
    uint64_t s;
    uint64_t next()
    {
        uint64_t h = (s += 0x9e3779b97f4a7c15ull);
        h = (h ^ h >> 30) * 0xbf58476d1ce4e5b9ull, h = (h ^ h >> 27) * 0x94d049bb133111ebull;
        return h ^ h >> 31;
    }
    double even() { return double(next() >> 11) * 0x1p-53; }
    int    below(int n) { return int(next() % uint64_t(n)); }
};

struct Function // PLUMED's RATIONAL with R_0, D_0, NN, MM, D_MAX and its stretch
{
    int    n = 6, m = 12;
    double r0 = 0.6, d0 = 0.0, most = 0, stretch = 1, shift = 0;
    double plain(double r) const
    {
        const double x = (r - d0) / r0;
        if (x <= 0) return 1.0;
        return std::abs(x - 1.0) < 1e-13 ? double(n) / m : (1.0 - std::pow(x, n)) / (1.0 - std::pow(x, m));
    }
    void finish(bool stretched)
    {
        if (most == 0) most = d0 + r0 * std::pow(0.00001, 1.0 / (n - m)); // PLUMED's default
        if (stretched) stretch = 1.0 / (plain(0) - plain(most)), shift = -plain(most) * stretch;
    }
    double at(double r) const { return r > most ? 0.0 : plain(r) * stretch + shift; }
    double slope(double r) const // derivative by r
    {
        if (r > most || r <= d0) return 0.0;
        const double x = (r - d0) / r0, a = std::pow(x, n - 1), b = std::pow(x, m - 1), top = 1.0 - a * x, low = 1.0 - b * x;
        return stretch / r0 * (std::abs(x - 1.0) < 1e-6 ? 0.5 * n * (n - m) / m : (-n * a * low + top * m * b) / (low * low));
    }
    std::array<double, 7> list() const { return { double(n), double(m), 1.0 / r0, d0, most, stretch, shift }; }
};

struct Case
{
    std::string name;
    int         beads, na, nb; // nb = 0: one group
    double      edge[3], cutoff, dense; // dense: the first group and half of the second sit in a ball of this radius
    int         shared;                 // so many beads are in both groups
    Function    f;
    bool        stretched;
    double      strong = 1.0; // factor of the forces on the sums
};

struct Bench
{
    System              s;
    State               st;
    std::vector<float4> x;    // by input number
    std::vector<int>    slot; // of the input number
    Rng                 r{ 7 };
    cudaStream_t        q = nullptr;
    int                 n;
    explicit Bench(const Case& c) : n(c.beads)
    {
        for (int d = 0; d < 3; ++d) s.box.edge[size_t(d)] = float(c.edge[d]);
        s.x.resize(size_t(n));
        for (int i = 0; i < n; ++i)
        {
            double p[3];
            const bool in = c.dense > 0 && i < c.na + c.nb / 2;
            do
                for (int d = 0; d < 3; ++d) p[d] = in ? (2 * r.even() - 1) * c.dense : r.even() * c.edge[d];
            while (in && p[0] * p[0] + p[1] * p[1] + p[2] * p[2] > c.dense * c.dense);
            x.push_back(make_float4(float(p[0]), float(p[1]), float(p[2]), 0.0f)); // the ball is around a corner of the box, so half of its pairs cross a face
        }
        slot.resize(size_t(n));
        for (int i = 0; i < n; ++i) slot[size_t(i)] = i;
        CK(cudaStreamCreateWithFlags(&q, cudaStreamNonBlocking));
        st.n = n;
        void* p;
        CK(cudaMalloc(&p, size_t(n) * 16)); st.x = static_cast<float4*>(p);
        CK(cudaMalloc(&p, size_t(n) * 16)); st.f = static_cast<float4*>(p);
        CK(cudaMalloc(&p, size_t(n) * 4)); st.slotOfInput = static_cast<int*>(p);
        CK(cudaMalloc(&p, sizeof(Accumulators))); st.acc = static_cast<Accumulators*>(p);
        CK(cudaMalloc(&p, 24)); st.box = static_cast<double*>(p);
        CK(cudaMemset(st.acc, 0, sizeof(Accumulators)));
        CK(cudaMemcpy(const_cast<double*>(st.box), s.box.edge.data(), 24, cudaMemcpyHostToDevice));
        up();
    }
    void up() // positions and slots go to the card, forces to zero
    {
        std::vector<float4> y(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) y[size_t(slot[size_t(i)])] = x[size_t(i)];
        CK(cudaStreamSynchronize(q));
        CK(cudaMemcpy(st.x, y.data(), y.size() * 16, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(st.slotOfInput, slot.data(), slot.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(st.f, 0, size_t(n) * 16));
        CK(cudaDeviceSynchronize());
    }
    void intoTheBox() // what launch 1 does when it makes a new order: beads into the box, other slots
    {
        for (float4& p : x)
        {
            float3 v = make_float3(p.x, p.y, p.z);
            intoBox(v, make_float3(float(s.box.edge[0]), float(s.box.edge[1]), float(s.box.edge[2])), st.tilt);
            p.x = v.x, p.y = v.y, p.z = v.z;
        }
        shuffle();
    }
    void shuffle()
    {
        for (int i = n - 1; i > 0; --i) std::swap(slot[size_t(i)], slot[size_t(r.below(i + 1))]);
        up();
    }
    void move(double by) // some beads also leave the box
    {
        for (float4& p : x) p.x += float((r.even() - 0.5) * by), p.y += float((r.even() - 0.5) * by), p.z += float((r.even() - 0.5) * by);
        up();
    }
    std::vector<float3> forces()
    {
        CK(cudaStreamSynchronize(q));
        std::vector<float4> y(static_cast<size_t>(n));
        CK(cudaMemcpy(y.data(), st.f, y.size() * 16, cudaMemcpyDeviceToHost));
        std::vector<float3> f;
        for (int i = 0; i < n; ++i)
        {
            const float4 a = y[size_t(slot[size_t(i)])];
            f.push_back(make_float3(a.x, a.y, a.z));
        }
        return f;
    }
    void apart(int i, int j, double (&d)[3]) const // j - i, nearest image
    {
        const float4 a = x[size_t(i)], b = x[size_t(j)];
        const double v[3] = { double(b.x) - a.x, double(b.y) - a.y, double(b.z) - a.z };
        for (int k = 0; k < 3; ++k) d[k] = v[k] - s.box.edge[size_t(k)] * std::rint(v[k] / s.box.edge[size_t(k)]);
    }
};

struct Reference
{
    double                             sum = 0, box[6] = {};
    std::vector<std::array<double, 3>> f; // for a force of 1 on the sum
};

int main(int argc, char** argv)
{
    std::vector<Case> cases;
    const auto        add = [&](const char* name, int beads, int na, int nb, double ex, double ey, double ez, double cutoff, double dense, int shared, Function f, bool stretched = true, double large = 1.0, double strong = 1.0) {
        f.finish(stretched);
        f.stretch *= large, f.shift *= large;
        cases.push_back({ name, beads, na, nb, { ex, ey, ez }, cutoff, dense, shared, f, stretched, strong });
    };
    const Function f612{}, f816{ 8, 16, 0.8 }, f1224{ 12, 24, 0.7 }, f24{ 2, 4, 0.3, 0, 1.4 }, f610{ 6, 10, 0.6 }, f713{ 7, 13, 0.5 }, shifted{ 6, 12, 0.4, 0.3 }, cut{ 6, 12, 0.6, 0, 1.1 };
    add("two groups", 4000, 495, 3000, 8, 9, 10, 1.6, 0, 0, f612);
    add("wide", 1500, 130, 900, 5, 6, 7, 4.2, 0, 0, f1224); // the list goes beyond half the box
    add("one group", 1200, 700, 0, 6, 6, 7, 1.5, 0, 0, f816);
    add("256", 900, 256, 0, 5, 5, 5, 1.3, 0, 0, cut);
    add("257", 900, 257, 0, 5, 5, 5, 1.3, 0, 0, cut);
    add("65 and 64", 700, 65, 64, 5, 5, 5, 1.3, 0, 0, f612);
    add("one bead", 700, 1, 600, 5, 5, 5, 1.3, 0, 0, f612);
    add("many to few", 1500, 1300, 60, 6, 6, 6, 1.4, 0, 0, f24);
    add("same beads", 1500, 300, 700, 6, 6, 6, 1.4, 0, 250, f612);
    add("6 and 10", 1500, 200, 700, 6, 6, 6, 1.4, 0, 0, f610);
    add("7 and 13", 1500, 200, 700, 6, 6, 6, 1.4, 0, 0, f713);
    add("with d0", 1500, 200, 700, 6, 6, 6, 1.4, 0, 0, shifted);
    add("not stretched", 1500, 200, 700, 6, 6, 6, 1.4, 0, 0, cut, false);
    add("ball", 3000, 400, 1600, 14, 14, 14, 1.4, 1.2, 0, f612); // far more pairs than the first list has room for
    add("large sum", 3000, 400, 1600, 14, 14, 14, 1.4, 1.2, 0, f1224, true, 1000.0);      // above 2^23 times the largest unit: 64 bits of 2^-40 aren't enough
    add("large force", 3000, 400, 1600, 14, 14, 14, 1.4, 1.2, 0, f612, true, 1.0, 1e6); // above 2^31 in units of 2^-32
    int bad = 0, done = 0;
    for (const Case& c : cases)
    {
        if (argc > 1 && c.name.find(argv[1]) == std::string::npos) continue;
        ++done;
        Bench b(c);
        // the groups: numbers in no particular order
        std::vector<int> all;
        for (int i = 0; i < c.beads; ++i) all.push_back(i);
        std::vector<int> ga(all.begin(), all.begin() + c.na), gb(all.begin() + c.na - c.shared, all.begin() + c.na - c.shared + c.nb);
        for (size_t i = ga.size(); i > 1; --i) std::swap(ga[i - 1], ga[size_t(b.r.below(int(i)))]);
        for (size_t i = gb.size(); i > 1; --i) std::swap(gb[i - 1], gb[size_t(b.r.below(int(i)))]);
        // a second variable of the same kind, so that two are under way at once: all of the first group with itself
        std::vector<CardPairs> orders{ { ga, gb, c.f.list(), c.cutoff }, { ga, {}, c.f.list(), c.cutoff } };
        Contacts               contacts(b.s, orders, b.q);
        std::vector<std::set<std::pair<int, int>>> lists(2);
        const auto makeLists = [&] {
            for (int k = 0; k < 2; ++k)
            {
                lists[size_t(k)].clear();
                const std::vector<int>&B = orders[size_t(k)].b.empty() ? ga : orders[size_t(k)].b;
                for (size_t i = 0; i < ga.size(); ++i)
                    for (size_t j = orders[size_t(k)].b.empty() ? i + 1 : 0; j < B.size(); ++j)
                    {
                        double d[3];
                        b.apart(ga[i], B[j], d);
                        if (ga[i] != B[j] && d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= c.cutoff * c.cutoff) lists[size_t(k)].insert({ ga[i], B[j] });
                    }
            }
        };
        const auto reference = [&](int k) {
            Reference r;
            r.f.assign(size_t(c.beads), {});
            for (const auto& p : lists[size_t(k)])
            {
                double d[3];
                b.apart(p.first, p.second, d);
                const double l = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), g = c.f.slope(l) / l;
                r.sum += c.f.at(l);
                const int to[6][2] = { { 0, 0 }, { 1, 1 }, { 2, 2 }, { 0, 1 }, { 0, 2 }, { 1, 2 } };
                for (int q = 0; q < 6; ++q) r.box[q] -= g * d[to[q][0]] * d[to[q][1]];
                for (int q = 0; q < 3; ++q) r.f[size_t(p.second)][size_t(q)] += g * d[q], r.f[size_t(p.first)][size_t(q)] -= g * d[q];
            }
            return r;
        };
        double worstSum = 0, worstBox = 0, worstForce = 0, largest = 0, mostSum = 0;
        size_t mostPairs = 0;
        int    wrong = 0;
        std::map<int64_t, std::array<std::array<double, 7>, 2>> seen; // values by step
        // one step as the loop does it. again: it has been done before and has to give the same bits
        const auto step = [&](int64_t at, bool fresh, bool search, bool box, bool again) {
            contacts.ask(b.st, { { 0, fresh }, { 1, fresh } }, at, search, box);
            CK(cudaStreamSynchronize(b.q));
            if (search) b.intoTheBox(); // launch 1
            if (fresh) makeLists();
            CK(cudaStreamSynchronize(b.q)); // the loop waits for the positions here
            if (search) contacts.good(at);
            contacts.settle(b.st);
            std::array<std::array<double, 7>, 2> v{ contacts.value(0), contacts.value(1) };
            const Reference                      r[2] = { reference(0), reference(1) };
            for (int k = 0; k < 2; ++k)
            {
                worstSum = std::max(worstSum, std::abs(v[size_t(k)][0] - r[k].sum) / std::max(1.0, std::abs(r[k].sum)));
                for (int q = 0; box && q < 6; ++q) worstBox = std::max(worstBox, std::abs(v[size_t(k)][size_t(1 + q)] - r[k].box[q]) / std::max(1.0, std::abs(r[k].box[0]) + std::abs(r[k].box[1])));
                mostPairs = std::max(mostPairs, lists[size_t(k)].size()), mostSum = std::max(mostSum, std::abs(r[k].sum));
            }
            const double force[2] = { 37.5 * c.strong, -12.25 * c.strong };
            contacts.push(b.st, { { 0, force[0] }, { 1, force[1] } });
            const auto f = b.forces();
            double     sum2 = 0;
            for (int i = 0; i < c.beads; ++i)
                for (int q = 0; q < 3; ++q)
                {
                    const double want = force[0] * r[0].f[size_t(i)][size_t(q)] + force[1] * r[1].f[size_t(i)][size_t(q)], is = q == 0 ? f[size_t(i)].x : q == 1 ? f[size_t(i)].y : f[size_t(i)].z;
                    worstForce = std::max(worstForce, std::abs(want - is)), sum2 += want * want, largest = std::max(largest, std::abs(want));
                }
            if (again && std::memcmp(&seen[at], &v, box ? sizeof v : 0) != 0) ++wrong;
            if (again && (seen[at][0][0] != v[0][0] || seen[at][1][0] != v[1][0])) ++wrong;
            seen[at] = v;
            // the same beads in other slots: the same bits, forces included
            b.shuffle();
            contacts.push(b.st, { { 0, force[0] }, { 1, force[1] } });
            const auto g = b.forces();
            for (int i = 0; i < c.beads; ++i) wrong += std::memcmp(&f[size_t(i)], &g[size_t(i)], 12) != 0;
        };
        step(100, true, true, true, false);
        b.move(0.05), step(101, false, false, false, false);
        b.move(0.05), step(102, false, false, true, false);
        b.move(0.05), step(120, true, false, false, false); // a second list, no search
        b.move(0.05), step(140, true, false, true, false);
        const auto kept = b.x;
        b.move(0.05), step(141, false, true, true, false); // a search with an old list: the loop may come back here
        const auto after = b.x;
        const auto listsThen = lists;
        b.move(0.05), step(160, true, false, true, false);
        b.move(0.05), step(180, true, false, false, false);
        b.move(0.05), step(200, true, false, false, false);
        contacts.renew(), contacts.back(141); // a fault: back to step 141, whose list was made in step 140
        lists = listsThen, b.x = after, b.up();
        step(141, false, false, true, true);
        b.move(0.05), step(160, true, false, true, false);
        Accumulators a;
        CK(cudaMemcpy(&a, b.st.acc, sizeof a, cudaMemcpyDeviceToHost));
        const bool ok = worstSum < 2e-9 && worstBox < 2e-6 && worstForce < 3e-6 * std::max(1.0, largest) && wrong == 0 && a.flags == 0;
        bad += !ok;
        std::printf("%-5s %-14s %5d and %4d beads, at most %7zu pairs | sum %.1e of %.4g  box %.1e  force %.1e of %.4g | other bits %d, flags 0x%x\n", ok ? "PASS" : "FAIL", c.name.c_str(), c.na, c.nb, mostPairs, worstSum, mostSum, worstBox,
                    worstForce, largest, wrong, a.flags);
        std::fflush(stdout);
    }
    std::printf("%d of %d boxes right\n", done - bad, done);
    return bad != 0;
}
