// Parts of the V79 tests (ATLAS): options, synthetic mixtures in any box, search of all pairs in FP64 over all images, and a check of every entry of the brick lists.
// Compiles with nvcc for a GPU and with tools/emu for the CPU.
#ifndef ATLAS_V79_BENCH_CUH
#define ATLAS_V79_BENCH_CUH
#include "atlas_v79_lists.cuh"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>

using namespace gmx5x::v79;

#define CK(x)                                                                                              \
    do                                                                                                     \
    {                                                                                                      \
        const cudaError_t e_ = (x);                                                                        \
        if (e_ != cudaSuccess) std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)), std::exit(2); \
    } while (0)

struct Options
{
    std::map<std::string, std::string> v;
    explicit Options(const std::string& line)
    {
        std::istringstream in(line);
        for (std::string w; in >> w;)
            if (const auto e = w.find('='); e != std::string::npos) v[w.substr(0, e)] = w.substr(e + 1);
            else v[w] = "1";
    }
    double num(const char* key, double or_) const { const auto i = v.find(key); return i == v.end() ? or_ : std::atof(i->second.c_str()); }
    int    whole(const char* key, int or_) const { return int(std::llround(num(key, or_))); }
    std::vector<double> list(const char* key, std::vector<double> or_) const
    {
        const auto i = v.find(key);
        if (i == v.end()) return or_;
        std::vector<double> r;
        std::istringstream  in(i->second);
        for (std::string w; std::getline(in, w, ',');) r.push_back(std::atof(w.c_str()));
        return r;
    }
    std::string text(const char* key, const char* or_) const { const auto i = v.find(key); return i == v.end() ? or_ : i->second; }
};

struct V3
{
    double x = 0, y = 0, z = 0;
    V3  operator+(const V3& o) const { return { x + o.x, y + o.y, z + o.z }; }
    V3  operator-(const V3& o) const { return { x - o.x, y - o.y, z - o.z }; }
    V3  operator*(double k) const { return { x * k, y * k, z * k }; }
    V3& operator+=(const V3& o) { return *this = *this + o; }
    double dot(const V3& o) const { return x * o.x + y * o.y + z * o.z; }
};
// The box as the engine has it: lengths and ratios are FP32 numbers, everything else is double precision.
struct Cell
{
    double a = 1, b = 1, c = 1, xy = 0, xz = 0, yz = 0;
    V3     nm(double u, double v, double w) const { return { a * (u + xy * v + xz * w), b * (v + yz * w), c * w }; }
    V3     turn(const V3& r) const { const double w = r.z / c, v = r.y / b - yz * w; return { r.x / a - xy * v - xz * w, v, w }; } // fractions
    double height(int d) const
    {
        const double p = xy * a / b, q = (xy * yz - xz) * a / c, r = yz * b / c;
        return d == 0 ? a / std::sqrt(1 + p * p + q * q) : d == 1 ? b / std::sqrt(1 + r * r) : c;
    }
};

struct Rng
{
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9e3779b97f4a7c15ull + 0x1234567ull) {}
    uint64_t next()
    {
        uint64_t h = (s += 0x9e3779b97f4a7c15ull);
        h = (h ^ h >> 30) * 0xbf58476d1ce4e5b9ull, h = (h ^ h >> 27) * 0x94d049bb133111ebull;
        return h ^ h >> 31;
    }
    double even() { return double(next() >> 11) * 0x1p-53; }
    int    below(int n) { return int(next() % uint64_t(n)); }
    double normal() { return std::sqrt(-2 * std::log(even() + 1e-300)) * std::cos(6.283185307179586 * even()); }
};

inline uint32_t u32(double f) { return uint32_t(uint64_t(std::floor((f - std::floor(f)) * 4294967296.0)) & 0xffffffffull); }
constexpr double kUnit = 1.0 / 4294967296.0;

// n beads with a smallest distance, bulk or where `where` says. Neighbours are joined to molecules of M beads until `solute` of all beads are in one; the rest is water.
//   n=20000 box=AX,BY,CZ tilt=XY,XZ,YZ or rho=8.3 with shape=X,Y,Z   apart=0.40   slab=0.4 (part of c that is filled)   vapour=30 (more beads anywhere)   cluster=RADIUS,NUMBER of beads in it
//   types=8 solute=0.3 chain=12 excl=2 (partners along the chain)   charged=0.05 (part of the beads) net=0   seed=1   copies=1,1,1 of all this along the box vectors
//   sites=0.02: so many beads more, for each bead one, exactly on top of others and of a type without Lennard-Jones forces. Every second one is excluded from its bead
//   and may have a charge.
struct Mix
{
    Cell                box;
    lists::Points       p;    // word = type | number of its charge << 16
    std::vector<int>    exclStart{ 0 }, exclAtoms, moleculeStart{ 0 };
    std::vector<float>  charges{ 0.0f }; // the different charges; number 0 = none
    int                 types = 1, water = 0;
    double              netCharge = 0;
    Mix(const Mix&) = delete; // p points to the exclusions
    Mix& operator=(const Mix&) = delete;
    int                 n() const { return p.size(); }
    int                 typeOf(int i) const { return int(p.at[size_t(i)].w & 0xffffu); }
    double              q(int i) const { return double(charges[p.at[size_t(i)].w >> 16]); }

    explicit Mix(const System& s) // from a run input
    {
        const auto& t = s.box.tilt;
        box.a = float(s.box.edge[0]), box.b = float(s.box.edge[1]), box.c = float(s.box.edge[2]), box.xy = t.xy, box.xz = t.xz, box.yz = t.yz;
        exclStart = s.exclStart, exclAtoms = s.exclBead, moleculeStart = s.moleculeStart, types = s.lj.nTypes;
        for (size_t i = 0; i < s.x.size(); ++i)
        {
            const V3 f = box.turn(V3{ double(s.x[i][0]), double(s.x[i][1]), double(s.x[i][2]) });
            p.at.push_back(make_uint4(u32(f.x), u32(f.y), u32(f.z), s.word[i] & bead::kTypeMask));
            if (!s.charge.empty()) netCharge += double(s.charge[i]);
        }
        p.box[0] = box.a, p.box[1] = box.b, p.box[2] = box.c, p.tilt = { t.xy, t.xz, t.yz };
        p.exclStart = &exclStart, p.exclAtoms = &exclAtoms;
    }
    explicit Mix(const Options& o)
    {
        Rng  r(uint64_t(o.whole("seed", 1)));
        int  want = o.whole("n", 20000);
        auto tilt = o.list("tilt", { 0, 0, 0 });
        box.xy = float(tilt.at(0)), box.xz = float(tilt.at(1)), box.yz = float(tilt.at(2));
        auto L = o.list("box", {});
        if (L.empty())
        {
            const auto   shape = o.list("shape", { 1, 1, 1 });
            const double e     = std::cbrt(want / o.num("rho", 8.3) / (shape.at(0) * shape.at(1) * shape.at(2)) / o.num("slab", 1.0));
            L = { e * shape[0], e * shape[1], e * shape[2] };
        }
        box.a = float(L.at(0)), box.b = float(L.at(1)), box.c = float(L.at(2));
        const double apart = o.num("apart", 0.40), slab = o.num("slab", 1.0);
        // cells no narrower than `apart` across the faces
        int nc[3];
        for (int d = 0; d < 3; ++d) nc[d] = std::max(3, int(box.height(d) / apart));
        std::vector<int> head(size_t(nc[0]) * size_t(nc[1]) * size_t(nc[2]), -1), next;
        std::vector<V3>  f; // fractions
        const auto       cell = [&](const V3& s) {
            const int c[3] = { std::min(nc[0] - 1, int(s.x * nc[0])), std::min(nc[1] - 1, int(s.y * nc[1])), std::min(nc[2] - 1, int(s.z * nc[2])) };
            return std::array<int, 3>{ c[0], c[1], c[2] };
        };
        const auto apartFrom = [&](const V3& s, double limit, const std::function<void(int, double)>& near) {
            const auto c = cell(s);
            int        w[3]; // cells to look at on each side, none of them twice
            for (int d = 0; d < 3; ++d) w[d] = std::min((nc[d] - 1) / 2, int(std::ceil(limit * nc[d] / box.height(d) - 1e-9)));
            for (int z = -w[2]; z <= w[2]; ++z)
                for (int y = -w[1]; y <= w[1]; ++y)
                    for (int x = -w[0]; x <= w[0]; ++x)
                    {
                        const int i = (c[0] + x + nc[0]) % nc[0], j = (c[1] + y + nc[1]) % nc[1], k = (c[2] + z + nc[2]) % nc[2];
                        for (int q = head[(size_t(k) * nc[1] + j) * nc[0] + i]; q >= 0; q = next[size_t(q)])
                        {
                            V3 d = f[size_t(q)] - s;
                            d = { d.x - std::rint(d.x), d.y - std::rint(d.y), d.z - std::rint(d.z) };
                            const V3 e = box.nm(d.x, d.y, d.z);
                            if (e.dot(e) < limit * limit) near(q, e.dot(e));
                        }
                    }
        };
        const auto put = [&](const V3& s) {
            bool ok = true;
            apartFrom(s, apart, [&](int, double) { ok = false; });
            if (!ok) return false;
            const auto   c = cell(s);
            const size_t h = (size_t(c[2]) * nc[1] + c[1]) * nc[0] + c[0];
            next.push_back(head[h]), head[h] = int(f.size()), f.push_back(s);
            return true;
        };
        const auto cluster = o.list("cluster", {});
        long long  tries   = 0;
        for (int k = 0; cluster.size() == 2 && k < int(cluster[1]) && tries < 400ll * want;)
        {
            const V3     g{ 2 * r.even() - 1, 2 * r.even() - 1, 2 * r.even() - 1 };
            ++tries;
            if (g.dot(g) > 1) continue;
            V3 s = box.turn(g * cluster[0]) + V3{ 0.5, 0.5, 0.5 };
            s = { s.x - std::floor(s.x), s.y - std::floor(s.y), s.z - std::floor(s.z) };
            k += put(s);
        }
        const int inCluster = int(f.size());
        for (tries = 0; int(f.size()) < want && tries < 400ll * want; ++tries) put(V3{ r.even(), r.even(), 0.5 + slab * (r.even() - 0.5) });
        if (int(f.size()) < want) std::printf("only %zu of %d beads fit in\n", f.size(), want);
        for (int k = 0; k < o.whole("vapour", 0) && tries < 800ll * want; ++tries) k += put(V3{ r.even(), r.even(), r.even() });
        want = int(f.size());
        // Molecules: from a start bead to its nearest free neighbours, one after the other. Beads of the cluster come first.
        types            = std::max(1, o.whole("types", 8));
        const int    M   = std::max(1, o.whole("chain", 12)), depth = o.whole("excl", 2);
        const double sol = o.num("solute", 0.3);
        std::vector<char>             used(size_t(want), 0);
        std::vector<std::vector<int>> mols;
        std::vector<int>              start(static_cast<size_t>(want));
        std::iota(start.begin(), start.end(), 0);
        for (int i = want - 1; i > inCluster; --i) std::swap(start[size_t(i)], start[size_t(inCluster + r.below(i - inCluster + 1))]);
        long long solute = 0;
        const double link = std::max(apart, 0.6);
        for (int s0 : start)
        {
            if (types < 2 || solute >= sol * want) break;
            if (used[size_t(s0)]) continue;
            std::vector<int> m{ s0 };
            used[size_t(s0)] = 1;
            for (size_t at = 0; int(m.size()) < M && at < m.size(); ++at)
                apartFrom(f[size_t(m[m.size() - 1 - at])], link, [&](int q, double) { if (!used[size_t(q)] && int(m.size()) < M) used[size_t(q)] = 1, m.push_back(q); });
            solute += (long long)(m.size()), mols.push_back(m);
        }
        water = 0; // type 0
        const double charged = o.num("charged", 0.0);
        charges = { 0.0f, 1.0f, -1.0f, 0.5f, -0.5f };
        const auto add = [&](int from, int type, int charge) {
            const V3& s = f[size_t(from)];
            p.at.push_back(make_uint4(u32(s.x), u32(s.y), u32(s.z), uint32_t(type) | uint32_t(charge) << 16)), netCharge += double(charges[size_t(charge)]);
        };
        const auto charge = [&] { return r.even() < charged ? (netCharge > 0 ? 2 : netCharge < 0 ? 1 : 1 + r.below(2)) : 0; };
        for (const auto& m : mols)
        {
            const int base = p.size(), k = int(m.size());
            for (int a = 0; a < k; ++a)
            {
                add(m[size_t(a)], 1 + r.below(types - 1), charge());
                for (int b = std::max(0, a - depth); b < std::min(k, a + depth + 1); ++b)
                    if (b != a) exclAtoms.push_back(base + b);
                exclStart.push_back(int(exclAtoms.size()));
            }
            moleculeStart.push_back(p.size());
        }
        for (int i = 0; i < want; ++i)
            if (!used[size_t(i)]) add(i, 0, o.whole("ions", 0) ? charge() : 0), exclStart.push_back(int(exclAtoms.size())), moleculeStart.push_back(p.size());
        if (const int sites = int(o.num("sites", 0) * want); sites > 0)
        {
            std::vector<std::vector<int>> rows(size_t(want + sites));
            for (int i = 0; i < want; ++i) rows[size_t(i)].assign(exclAtoms.begin() + exclStart[size_t(i)], exclAtoms.begin() + exclStart[size_t(i) + 1]);
            for (int k = 0; k < sites; ++k)
            {
                const int   on = int((long long)(k) * want / sites), i = p.size(), q = k % 2 ? charge() : 0;
                const uint4 u  = p.at[size_t(on)];
                p.at.push_back(make_uint4(u.x, u.y, u.z, uint32_t(types) | uint32_t(q) << 16)), netCharge += double(charges[size_t(q)]), moleculeStart.push_back(i + 1);
                if (k % 2) rows[size_t(on)].push_back(i), rows[size_t(i)].push_back(on);
            }
            ++types, exclStart.assign(1, 0), exclAtoms.clear();
            for (const auto& v : rows) exclAtoms.insert(exclAtoms.end(), v.begin(), v.end()), exclStart.push_back(int(exclAtoms.size()));
        }
        p.box[0] = box.a, p.box[1] = box.b, p.box[2] = box.c, p.tilt = { float(box.xy), float(box.xz), float(box.yz) }, p.waterType = o.whole("nowater", 0) ? -1 : 0;
        p.exclStart = &exclStart, p.exclAtoms = &exclAtoms;
        if (const auto copies = o.list("copies", { 1, 1, 1 }); copies.at(0) * copies.at(1) * copies.at(2) > 1) repeat({ int(copies[0]), int(copies[1]), int(copies[2]) });
    }
    // The box several times along its vectors. Molecules stay in one piece.
    void repeat(const std::array<int, 3>& c)
    {
        const auto one = p.at;
        const auto start = exclStart, partner = exclAtoms, molecule = moleculeStart;
        p.at.clear(), exclStart.assign(1, 0), exclAtoms.clear(), moleculeStart.assign(1, 0);
        const int all = c[0] * c[1] * c[2], n1 = int(one.size());
        p.at.reserve(one.size() * size_t(all)), exclStart.reserve(one.size() * size_t(all) + 1), exclAtoms.reserve(partner.size() * size_t(all));
        const auto place = [](uint32_t u, uint32_t first, int k, int many) { // copy k, but near the first bead of the molecule
            const int far = int64_t(u) - int64_t(first) > int64_t(1) << 31 ? -1 : int64_t(first) - int64_t(u) > int64_t(1) << 31 ? 1 : 0;
            return uint32_t(((uint64_t((k + far + many) % many) << 32) + u) / uint64_t(many));
        };
        for (int k = 0; k < all; ++k)
            for (size_t m = 0; m + 1 < molecule.size(); ++m)
            {
                const uint4 f = one[size_t(molecule[m])];
                for (int i = molecule[m]; i < molecule[m + 1]; ++i)
                {
                    const uint4 u = one[size_t(i)];
                    p.at.push_back(make_uint4(place(u.x, f.x, k % c[0], c[0]), place(u.y, f.y, k / c[0] % c[1], c[1]), place(u.z, f.z, k / c[0] / c[1], c[2]), u.w));
                    for (int e = start[size_t(i)]; e < start[size_t(i) + 1]; ++e) exclAtoms.push_back(partner[size_t(e)] + k * n1);
                    exclStart.push_back(int(exclAtoms.size()));
                }
                moleculeStart.push_back(p.size());
            }
        // the ratios of the box vectors change with the copies: xy = b_x / a_x and so on
        box.a = float(box.a * c[0]), box.b = float(box.b * c[1]), box.c = float(box.c * c[2]);
        box.xy = float(box.xy * c[1] / c[0]), box.xz = float(box.xz * c[2] / c[0]), box.yz = float(box.yz * c[2] / c[1]);
        p.box[0] = box.a, p.box[1] = box.b, p.box[2] = box.c, p.tilt = { float(box.xy), float(box.xz), float(box.yz) };
    }
    // All beads moved together, in fractions of the box vectors.
    static std::vector<uint4> shifted(std::vector<uint4> v, const V3& by)
    {
        for (uint4& u : v) u.x += u32(by.x), u.y += u32(by.y), u.z += u32(by.z);
        return v;
    }
    // Every bead moved by a random step, in nm rms per axis.
    std::vector<uint4> moved(double rms, uint64_t seed) const
    {
        Rng  r(seed + 77);
        auto v = p.at;
        if (rms > 0)
            for (uint4& u : v)
            {
                const V3 s = box.turn(V3{ rms * r.normal(), rms * r.normal(), rms * r.normal() });
                u.x += u32(s.x), u.y += u32(s.y), u.z += u32(s.z);
            }
        return v;
    }
    // The same for beads that keep their distance: every one tries steps (rms per axis, or anywhere within `most`) until none of the others is closer than `apart`, or
    // no closer than before; after six it stays where it is.
    std::vector<uint4> jittered(std::vector<uint4> at, double rms, double most, uint64_t seed, double apart) const
    {
        Rng r(seed + 78);
        int nc[3];
        for (int d = 0; d < 3; ++d) nc[d] = std::max(1, int(box.height(d) / apart));
        const auto cellOf = [&](const uint4& u) { return (size_t((uint64_t(u.z) * uint64_t(nc[2])) >> 32) * nc[1] + size_t((uint64_t(u.y) * uint64_t(nc[1])) >> 32)) * nc[0] + size_t((uint64_t(u.x) * uint64_t(nc[0])) >> 32); };
        std::vector<std::vector<int>> cells(size_t(nc[0]) * size_t(nc[1]) * size_t(nc[2]));
        for (size_t i = 0; i < at.size(); ++i) cells[cellOf(at[i])].push_back(int(i));
        const auto nearestTo = [&](const uint4& u, int self) {
            const int c[3] = { int((uint64_t(u.x) * uint64_t(nc[0])) >> 32), int((uint64_t(u.y) * uint64_t(nc[1])) >> 32), int((uint64_t(u.z) * uint64_t(nc[2])) >> 32) };
            double    least = 1e30;
            for (int z = -1; z <= 1; ++z)
                for (int y = -1; y <= 1; ++y)
                    for (int x = -1; x <= 1; ++x)
                        for (int j : cells[(size_t((c[2] + z + nc[2]) % nc[2]) * nc[1] + size_t((c[1] + y + nc[1]) % nc[1])) * nc[0] + size_t((c[0] + x + nc[0]) % nc[0])])
                            if (j != self) { const V3 e = wrapped(u, at[size_t(j)]); least = std::min(least, e.dot(e)); }
            return std::sqrt(least);
        };
        for (size_t i = 0; i < at.size(); ++i)
        {
            const double was = nearestTo(at[i], int(i));
            for (int turn = 0; turn < 6; ++turn)
            {
                V3 d{ r.normal(), r.normal(), r.normal() };
                d = most > 0 ? d * (most * std::cbrt(r.even()) / std::sqrt(d.dot(d))) : d * rms;
                const V3 q = box.turn(d);
                uint4    u = at[i];
                u.x += u32(q.x), u.y += u32(q.y), u.z += u32(q.z);
                if (nearestTo(u, int(i)) < std::min(apart, was)) continue;
                auto& from = cells[cellOf(at[i])];
                from.erase(std::find(from.begin(), from.end(), int(i)));
                at[i] = u, cells[cellOf(u)].push_back(int(i));
                break;
            }
        }
        return at;
    }
    bool excluded(int i, int j) const { return std::binary_search(exclAtoms.begin() + exclStart[size_t(i)], exclAtoms.begin() + exclStart[size_t(i) + 1], j); }
    // Nearest image of j seen from i, whatever the box: the shortest one of 125.
    V3 nearest(const uint4& i, const uint4& j) const
    {
        const V3 d{ double(int32_t(i.x - j.x)) * kUnit, double(int32_t(i.y - j.y)) * kUnit, double(int32_t(i.z - j.z)) * kUnit };
        V3       best;
        double   least = 1e30;
        for (int c = -2; c <= 2; ++c)
            for (int b = -2; b <= 2; ++b)
                for (int a = -2; a <= 2; ++a)
                    if (const V3 e = box.nm(d.x + a, d.y + b, d.z + c); e.dot(e) < least) least = e.dot(e), best = e;
        return best;
    }
    V3 wrapped(const uint4& i, const uint4& j) const { return box.nm(double(int32_t(i.x - j.x)) * kUnit, double(int32_t(i.y - j.y)) * kUnit, double(int32_t(i.z - j.z)) * kUnit); }
};

// All images of all pairs within `radius`: use(i, j, x_i - x_j, r^2) for both directions. Cells of at least radius / 2 across the faces; every image has its own cell.
template<typename Fn>
void allPairs(const Cell& box, const std::vector<uint4>& at, double radius, Fn&& use)
{
    int nc[3], reach[3];
    for (int d = 0; d < 3; ++d) nc[d] = std::max(1, std::min(512, int(2 * box.height(d) / radius))), reach[d] = int(std::ceil(radius / (box.height(d) / nc[d]) - 1e-12));
    const int        n = int(at.size());
    std::vector<int> head(size_t(nc[0]) * size_t(nc[1]) * size_t(nc[2]) + 1, 0), id(static_cast<size_t>(n));
    const auto       cell = [&](uint32_t v, int d) { return int((uint64_t(v) * uint64_t(nc[d])) >> 32); };
    const auto       all  = [&](const uint4& u) { return (size_t(cell(u.z, 2)) * nc[1] + size_t(cell(u.y, 1))) * nc[0] + size_t(cell(u.x, 0)); };
    for (const uint4& u : at) ++head[all(u) + 1];
    for (size_t q = 1; q < head.size(); ++q) head[q] += head[q - 1];
    auto fill = head;
    for (int i = 0; i < n; ++i) id[size_t(fill[all(at[size_t(i)])]++)] = i;
    std::vector<V3> x(static_cast<size_t>(n)); // along the cells, in memory order
    for (int k = 0; k < n; ++k) { const uint4& u = at[size_t(id[size_t(k)])]; x[size_t(k)] = box.nm(u.x * kUnit, u.y * kUnit, u.z * kUnit); }
    const double r2 = radius * radius;
    for (int k = 0; k < n; ++k)
    {
        const int   i = id[size_t(k)];
        const uint4 u = at[size_t(i)];
        const int   c[3] = { cell(u.x, 0), cell(u.y, 1), cell(u.z, 2) };
        for (int dz = -reach[2]; dz <= reach[2]; ++dz)
            for (int dy = -reach[1]; dy <= reach[1]; ++dy)
                for (int dx = -reach[0]; dx <= reach[0]; ++dx)
                {
                    const int g[3] = { c[0] + dx, c[1] + dy, c[2] + dz };
                    int       w[3], q[3];
                    for (int d = 0; d < 3; ++d) w[d] = g[d] >= 0 ? g[d] / nc[d] : -((nc[d] - 1 - g[d]) / nc[d]), q[d] = g[d] - w[d] * nc[d];
                    const V3     s    = x[size_t(k)] - box.nm(w[0], w[1], w[2]);
                    const size_t cl   = (size_t(q[2]) * nc[1] + size_t(q[1])) * nc[0] + size_t(q[0]);
                    const bool   home = !w[0] && !w[1] && !w[2];
                    for (int e = head[cl]; e < head[cl + 1]; ++e)
                    {
                        const V3     r = s - x[size_t(e)];
                        const double d = r.dot(r);
                        if (d < r2 && !(home && e == k)) use(i, id[size_t(e)], r, d);
                    }
                }
    }
}

inline uint64_t mix64(int i, int j)
{
    uint64_t h = (uint64_t(uint32_t(i)) << 32 | uint32_t(j)) + 0x9e3779b97f4a7c15ull;
    h = (h ^ h >> 30) * 0xbf58476d1ce4e5b9ull, h = (h ^ h >> 27) * 0x94d049bb133111ebull;
    return h ^ h >> 31;
}
struct Tally // the partners of a bead: number and sum of their hashes
{
    int      n = 0;
    uint64_t h = 0;
    void     add(int i, int j) { ++n, h += mix64(i, j); }
    bool     operator==(const Tally& o) const { return n == o.n && h == o.h; }
};
struct PairSet
{
    std::vector<Tally> of;
    long long          all = 0, twice = 0; // twice: beads that see another one through two images
};
inline PairSet pairsWithin(const Mix& m, const std::vector<uint4>& at, double radius)
{
    PairSet s;
    s.of.resize(at.size());
    allPairs(m.box, at, radius, [&](int i, int j, const V3&, double) {
        if (i == j) ++s.twice;
        else if (!m.excluded(i, j)) s.of[size_t(i)].add(i, j), ++s.all;
    });
    return s;
}

template<typename T>
std::vector<T> down(const T* d, size_t n, cudaStream_t s)
{
    std::vector<T> v(n);
    if (n) CK(cudaMemcpyAsync(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    return v;
}
template<typename T>
struct Dev
{
    T*     d = nullptr;
    size_t n = 0;
    Dev() = default;
    explicit Dev(size_t m) { alloc(m); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    ~Dev() { if (d) (void)cudaFree(d); }
    void alloc(size_t m)
    {
        if (d) CK(cudaFree(d));
        n = m;
        CK(cudaMalloc(&d, std::max<size_t>(m, 1) * sizeof(T)));
        CK(cudaMemset(d, 0, std::max<size_t>(m, 1) * sizeof(T)));
        CK(cudaStreamSynchronize(nullptr)); // cudaMemset does not wait, and a stream that does not block would overtake it
    }
    void up(const std::vector<T>& h, cudaStream_t s)
    {
        if (!d || n != h.size()) alloc(h.size());
        if (n) CK(cudaMemcpyAsync(d, h.data(), n * sizeof(T), cudaMemcpyHostToDevice, s));
        CK(cudaStreamSynchronize(s));
    }
};

// What the lists hold, entry by entry. Everything that the force kernel relies on is checked.
struct Verdict
{
    long long          extra = 0, bad = 0, pureRows = 0, groups = 0;
    int                slotMax = 0, rawMax = 0, rowsMax = 0, exclusiveMax = 0, partnersMax = 0, groupsMax = 0;
    double             far = 0, rows = 0, use = 0;
    std::string        why;
    std::vector<Tally> of; // pairs within the radius
    void               no(const char* w) { ++bad; if (why.empty()) why = w; }
};
// `at`: positions in the original order; the entries of the halo list are slots, or fourth words if `fourth` tells the slot that belongs to one.
// `order`: the bead of every slot, if it is not where the builder puts it.
inline Verdict decode(const Mix& m, const lists::Builder& l, const std::vector<uint4>& at, double radius, cudaStream_t stream, const std::vector<int>* slotOf = nullptr, const std::vector<int>& order = {})
{
    Verdict      r;
    const int    n = int(at.size()), nB = l.g.nBrick, hs = l.k.haloStride;
    const auto   desc = down(l.k.desc, size_t(nB), stream);
    const auto   cen = down(l.k.center, size_t(nB), stream);
    const auto   halo = down(l.k.haloIdx, size_t(nB) * size_t(hs), stream);
    const auto   s2o = order.empty() ? down(l.s.slotToOrig, size_t(n), stream) : order;
    const auto   meta = down(l.k.meta, size_t(nB) * 32, stream);
    const size_t perBrick = size_t(64) * size_t(l.k.groupRows) * 64;
    std::vector<uint32_t> words;
    r.of.resize(size_t(n));
    std::vector<int> written(size_t(n), 0), owner(size_t(n), -1), home(size_t(n), 0), local, partners(size_t(n), 0);
    int              seen = 0;
    long long        entries = 0, live = 0;
    for (int b = 0; b < nB; ++b)
    {
        words = down(l.k.words + size_t(b) * perBrick, perBrick, stream);
        const auto& d = desc[size_t(b)];
        const int   P = int(cen[size_t(b)].w), end = d.haloCount;
        if (d.atomStart < 0 || d.atomStart + d.atomCount > n || P < d.atomCount || P + 1 >= l.k.rawStride || end > l.k.slotStride || end - d.atomCount > hs || d.haloStart != b * hs || d.groupStart != b * 32)
        {
            r.no("description of a brick");
            return r;
        }
        seen += d.atomCount, r.groups += d.groupCount, r.groupsMax = std::max(r.groupsMax, d.groupCount);
        for (int i = 0; i < d.atomCount; ++i) if (home[size_t(d.atomStart + i)]++) r.no("bead in two bricks");
        local.assign(4096, -9);
        for (int i = 0; i < d.atomCount; ++i) local[size_t(i)] = s2o[size_t(d.atomStart + i)];
        int low = end;
        for (int i = 0; i < hs; ++i)
        {
            int       g = halo[size_t(b) * size_t(hs) + size_t(i)];
            const int s = d.atomCount + i;
            if (g == -1) continue;
            if (slotOf) g = g >= 0 && g < int(slotOf->size()) ? (*slotOf)[size_t(g)] : -2;
            if (s == P || s == P + 1 || s >= end || g < 0 || g >= n || (g >= d.atomStart && g < d.atomStart + d.atomCount) || owner[size_t(g)] == b) r.no("halo list");
            else local[size_t(s)] = s2o[size_t(g)], owner[size_t(g)] = b;
            if (s > P + 1) low = std::min(low, s);
        }
        r.slotMax = std::max(r.slotMax, end - low + P + 2), r.rawMax = std::max(r.rawMax, P + 2);
        local[size_t(P)] = -1, local[size_t(P + 1)] = -2;
        int  nG = 0;
        bool alone = true, pairs = d.groupCount > lists::kAlone;
        for (int w = 0; w < 32; ++w)
        {
            const int4 g       = meta[size_t(b) * 32 + size_t(w)];
            size_t     row     = size_t(g.x) - size_t(b) * perBrick;
            const int  code[2] = { g.y, g.y ? g.z : 0 };
            // Warp w has groups 2 w and 2 w + 1 or, in bricks with few groups, w and w + 32. The kernel decides by the number before dense tiles are divided.
            alone = alone && (g.y != 0) == (w < d.groupCount) && (g.z != 0) == (w + 32 < d.groupCount);
            pairs = pairs && (g.y != 0) == (2 * w < d.groupCount) && (g.z != 0) == (2 * w + 1 < d.groupCount);
            for (int t = 0; t < 2 && code[t]; ++t)
            {
                const int  nS = code[t] & 255, nX = (code[t] >> 8) & 255;
                const bool pure = (code[t] >> 16) & 1;
                ++nG, r.pureRows += pure, r.rows += 1 + nS + nX, r.rowsMax = std::max(r.rowsMax, 1 + nS + nX), r.exclusiveMax = std::max(r.exclusiveMax, nX);
                if (1 + nS + nX > l.k.groupRows || row + size_t(1 + nS + nX) * 64 > words.size()) { r.no("rows of a group"); return r; }
                for (int lane = 0; lane < 32; ++lane)
                {
                    const auto entry = [&](int e, int k) {
                        const uint32_t v = (words[row + size_t(e * 64 + lane * 2 + k / 2)] >> (16 * (k & 1))) & 0xffffu;
                        if ((v & 15u) || int(v >> 4) >= end || local[v >> 4] == -9) { r.no("entry"); return P; }
                        return int(v >> 4);
                    };
                    const int      i1 = entry(0, 0), i2 = entry(0, 1);
                    const uint32_t h0 = words[row + size_t((lane & ~3) * 2)];
                    if ((lane & 2) ? (uint32_t(i1) != (h0 >> 20) || uint32_t(i2) != ((h0 & 0xffffu) >> 4)) : (uint32_t(i2) != (h0 >> 20) || uint32_t(i1) != ((h0 & 0xffffu) >> 4))) r.no("lanes of a cluster");
                    const int A = local[size_t(i1)], B = local[size_t(i2)];
                    if (A == -1 || B == -1 || (A >= 0 && i1 >= d.atomCount) || (B >= 0 && i2 >= d.atomCount)) r.no("own bead");
                    if ((lane & 1) == 0 && A >= 0) ++written[size_t(A)];
                    const auto use = [&](int i, int s) {
                        const int j = local[size_t(s)];
                        ++entries;
                        if (j == -2) r.no("absent partner");
                        if (j < 0 || i < 0) return;
                        ++live, ++partners[size_t(i)];
                        if (pure && (int(at[size_t(i)].w & bead::kTypeMask) != m.p.waterType || int(at[size_t(j)].w & bead::kTypeMask) != m.p.waterType)) r.no("rows of pure water");
                        const V3     e = m.wrapped(at[size_t(i)], at[size_t(j)]);
                        const double x = std::sqrt(e.dot(e));
                        if (i == j || m.excluded(i, j)) r.no("bead with itself or an excluded pair");
                        if (x < radius) r.of[size_t(i)].add(i, j);
                        else ++r.extra, r.far = std::max(r.far, x - radius);
                    };
                    for (int k = 2; k < 4; ++k)
                    {
                        const int s = entry(0, k);
                        if (s >= l.k.rawStride) r.no("near partner without a raw record");
                        use(A, s), use(B, s);
                    }
                    for (int e = 1; e <= nS + nX; ++e)
                        for (int k = 0; k < 4; ++k)
                        {
                            const int s = entry(e, k);
                            if (e <= nS) use(A, s), use(B, s);
                            else use((k & 1) ? B : A, s);
                        }
                }
                row += size_t(1 + nS + nX) * 64;
            }
        }
        if (nG != d.groupCount) r.no("number of groups");
        if (!alone && !pairs) r.no("warps are not filled in order");
    }
    if (seen != n) r.no("number of beads");
    for (int w : written) if (w != 1) { r.no("bead not in exactly one cluster"); break; }
    r.partnersMax = *std::max_element(partners.begin(), partners.end());
    r.rows /= double(std::max(1ll, r.groups)), r.use = double(live) / double(std::max(1ll, entries));
    return r;
}
#endif // ATLAS_V79_BENCH_CUH
