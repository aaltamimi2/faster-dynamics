// opus_o2_o5_host_test.cpp (S3-3-OPUS-06, OPUS): host tests of src/opus_o2_o5_split_cap.hpp (no CUDA, no GPU).
//   g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror -Isrc src/opus_o2_o5_host_test.cpp
//   ./opus_o2_o5_host_test [FRAME.bin ...]        (frames: src/opus_o2_o5_frames.py export)
// T1 failure bits; T2 capacity policy table; T3 environment parsing; T4 setup line; T5 O5 decode and failure text;
// T6 probe against an O(n^2) reference (wrapping, small and anisotropic boxes, exclusions, coarsened cells);
// T7 probe against the OPUS-05 demand tool on real frames, atom by atom; T8 policyFor gating (mock HostSystem).
#include "opus_o2_o5_split_cap.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace gmx5x::o2;

namespace
{
int nChecks = 0, nFailed = 0;
void check(bool ok, const std::string& what)
{
    ++nChecks;
    if (!ok)
    {
        ++nFailed;
        std::cout << "FAIL " << what << "\n";
    }
}
bool contains(const std::string& s, const std::string& t)
{
    return s.find(t) != std::string::npos;
}
template<class F>
bool throws(F f)
{
    try
    {
        f();
    }
    catch (const std::exception&)
    {
        return true;
    }
    return false;
}

// ---- T2 ---------------------------------------------------------------------------------------------------------
struct Row
{
    int    rule, probeMax, forced;
    double margin;
    int    chosen, need;
    bool   marginShort, throwsExpected;
    const char* note;
};
void testPolicy()
{
    const Row rows[] = {
        { 0, 200, 0, 1.5, 0, 0, false, false, "no split rows (Ci 1, half list or not AtomExact)" },
        { 192, -1, 0, 1.5, 192, 0, false, false, "probe off: V71.4" },
        { 192, 79, 0, 1.5, 192, 119, false, false, "binary pilot" },
        { 192, 108, 0, 1.5, 192, 162, false, false, "binary pilot" },
        { 192, 109, 0, 1.5, 192, 164, false, false, "witness 2 at t = 0" },
        { 192, 114, 0, 1.5, 192, 171, false, false, "System B final frame" },
        { 192, 121, 0, 1.5, 192, 182, false, false, "witness 3 at t = 0" },
        { 192, 124, 0, 1.5, 192, 186, false, false, "System C final frame" },
        { 192, 128, 0, 1.5, 192, 192, false, false, "largest demand kept at 192" },
        { 192, 129, 0, 1.5, 256, 194, false, false, "" },
        { 192, 144, 0, 1.5, 256, 216, false, false, "witness 1 at t = 0" },
        { 192, 170, 0, 1.5, 256, 255, false, false, "" },
        { 192, 171, 0, 1.5, 320, 257, false, false, "" },
        { 192, 213, 0, 1.5, 320, 320, false, false, "" },
        { 192, 214, 0, 1.5, 384, 321, false, false, "" },
        { 192, 256, 0, 1.5, 384, 384, false, false, "" },
        { 192, 257, 0, 1.5, 384, 386, true, false, "largest capacity below the margin" },
        { 192, 384, 0, 1.5, 384, 576, true, false, "" },
        { 192, 385, 0, 1.5, 0, 0, false, true, "demand above 384: setup error" },
        { 256, 100, 0, 1.5, 256, 150, false, false, "rule 256 (1.27 < inner <= 1.40) never lowered" },
        { 384, 100, 0, 1.5, 384, 150, false, false, "rule 384 never lowered" },
        { 192, 128, 0, 1.0, 192, 128, false, false, "margin 1" },
        { 192, 193, 0, 1.0, 256, 193, false, false, "margin 1" },
        { 192, 100, 0, 0.5, 0, 0, false, true, "margin below 1 refused" },
        { 192, 300, 144, 1.5, 144, 0, false, false, "forced 144 (V71.3) wins over the probe" },
        { 192, -1, 384, 1.5, 384, 0, false, false, "forced 384" },
        { 0, -1, 256, 1.5, 0, 0, false, false, "forced ignored without split rows" },
        { 192, -1, 200, 1.5, 0, 0, false, true, "forced 200 is not compiled" },
    };
    std::cout << "T2 rule probe_max forced margin -> chosen need below_margin | note\n";
    for (const Row& r : rows)
    {
        Policy p;
        p.probeMax = r.probeMax;
        p.forced   = r.forced;
        p.margin   = r.margin;
        const std::string tag = "T2 rule " + std::to_string(r.rule) + " probe " + std::to_string(r.probeMax)
                                + " forced " + std::to_string(r.forced) + " margin " + std::to_string(r.margin);
        if (r.throwsExpected)
        {
            check(throws([&] { chooseSplitCap(r.rule, p); }), tag + ": expected a setup error");
            std::cout << "  " << r.rule << " " << r.probeMax << " " << r.forced << " " << r.margin
                      << " -> setup error | " << r.note << "\n";
            continue;
        }
        const Choice c = chooseSplitCap(r.rule, p);
        check(c.chosen == r.chosen && c.need == r.need && c.marginShort == r.marginShort,
              tag + ": chosen " + std::to_string(c.chosen) + " need " + std::to_string(c.need));
        check(c.rule == 0 || c.forced || c.chosen >= c.rule, tag + ": lowered the rule capacity");
        check(c.rule == 0 || isCompiledCap(c.chosen) || c.chosen == c.rule, tag + ": capacity not compiled");
        std::cout << "  " << r.rule << " " << r.probeMax << " " << r.forced << " " << r.margin << " -> " << c.chosen
                  << " " << c.need << " " << (c.marginShort ? "yes" : "no") << " | " << r.note << "\n";
    }
    // exhaustive: rule 192 (V71.4 compact rule), every demand 0..384, margin 1.5
    int prev = 0;
    for (int m = 0; m <= 384; ++m)
    {
        Policy p;
        p.probeMax     = m;
        const Choice c = chooseSplitCap(192, p);
        check(isCompiledCap(c.chosen) && c.chosen >= 192 && c.chosen >= prev, "T2 monotone at demand " + std::to_string(m));
        check(c.marginShort || c.chosen >= 1.5 * m, "T2 margin held at demand " + std::to_string(m));
        check(c.chosen >= m, "T2 capacity covers demand " + std::to_string(m));
        prev = c.chosen;
    }
}

// ---- T3 ---------------------------------------------------------------------------------------------------------
void testEnv()
{
    unsetenv("GMX5X_SPLIT_CAP");
    unsetenv("GMX5X_SPLIT_CAP_PROBE");
    check(forcedCapFromEnv() == 0 && probeEnabledFromEnv(), "T3 defaults: no forced capacity, probe on");
    for (const char* v : { "144", "192", "256", "320", "384" })
    {
        setenv("GMX5X_SPLIT_CAP", v, 1);
        check(forcedCapFromEnv() == std::atoi(v), std::string("T3 GMX5X_SPLIT_CAP=") + v);
    }
    for (const char* v : { "0", "128", "200", "512", "-192", "256x", "abc", "", " 256", "99999999999999999999" })
    {
        setenv("GMX5X_SPLIT_CAP", v, 1);
        check(throws([] { forcedCapFromEnv(); }), std::string("T3 GMX5X_SPLIT_CAP='") + v + "' refused");
    }
    unsetenv("GMX5X_SPLIT_CAP");
    setenv("GMX5X_SPLIT_CAP_PROBE", "0", 1);
    check(!probeEnabledFromEnv(), "T3 GMX5X_SPLIT_CAP_PROBE=0");
    setenv("GMX5X_SPLIT_CAP_PROBE", "1", 1);
    check(probeEnabledFromEnv(), "T3 GMX5X_SPLIT_CAP_PROBE=1");
    for (const char* v : { "", "2", "yes", "00" })
    {
        setenv("GMX5X_SPLIT_CAP_PROBE", v, 1);
        check(throws([] { probeEnabledFromEnv(); }), std::string("T3 GMX5X_SPLIT_CAP_PROBE='") + v + "' refused");
    }
    unsetenv("GMX5X_SPLIT_CAP_PROBE");
}

// ---- T4 / T5 ----------------------------------------------------------------------------------------------------
Choice choiceOf(int rule, int probeMax, int forced)
{
    Policy p;
    p.probeMax = probeMax;
    p.forced   = forced;
    return chooseSplitCap(rule, p);
}
void testDescribe()
{
    const struct
    {
        Choice      c;
        const char* text;
    } cases[] = {
        { choiceOf(192, 144, 0), "GMX5X_SPLIT_CAP rule=192 chosen=256 source=probe probe_max=144 need=216 margin=1.50" },
        { choiceOf(192, 114, 0), "GMX5X_SPLIT_CAP rule=192 chosen=192 source=probe probe_max=114 need=171 margin=1.50" },
        { choiceOf(192, -1, 0), "GMX5X_SPLIT_CAP rule=192 chosen=192 source=rule probe_max=-1 need=0 margin=1.50" },
        { choiceOf(192, 300, 144), "GMX5X_SPLIT_CAP rule=192 chosen=144 source=env probe_max=300 need=0 margin=1.50" },
        { choiceOf(192, 300, 0),
          "GMX5X_SPLIT_CAP rule=192 chosen=384 source=probe probe_max=300 need=450 margin=1.50 WARNING=below_margin" },
    };
    for (const auto& k : cases)
    {
        const std::string s = describeChoice(k.c);
        check(s == k.text, "T4 setup line: '" + s + "'");
        std::cout << "T4 " << s << "\n";
    }
}
std::string v714Message(int outer, int inner, int force)
{
    // astra_md_gpu.cu after the O5 edit (C04-D adds c04::describeForceFailure after the force flags)
    return "gmx5x unsafe epoch ending before 25000 list flags " + std::to_string(outer | inner) + " force/LINCS flags "
           + std::to_string(force) + " pressure warnings 0 RNG misses 0";
}
void testDecode()
{
    for (int o = 0; o < 16; ++o)
    {
        for (int i = 0; i < 16; ++i)
        {
            const int d = listDetail(o, i);
            check((d & ~(kOuterRowOverflow | kInnerRowOverflow)) == (o | i), "T5 legacy value kept");
            check(((d & kOuterRowOverflow) != 0) == ((o & kRowOverflow) != 0), "T5 outer attribution");
            check(((d & kInnerRowOverflow) != 0) == ((i & kRowOverflow) != 0), "T5 inner attribution");
            check(listFailureSuffix(o, i, choiceOf(192, 114, 0), 1536, 24576).empty() == ((o | i) == 0),
                  "T5 suffix only with a list failure");
        }
    }
    check(listDetail(4, 0) == 0x104 && listDetail(0, 4) == 0x204 && listDetail(4, 4) == 0x304 && listDetail(0, 8) == 0x8,
          "T5 listDetail values");
    const Choice c256 = choiceOf(192, 144, 0);
    const std::string in = listFailureSuffix(0, kRowOverflow, c256, 1536, 24576);
    check(contains(in, "list detail 0x204") && contains(in, "InnerRowOverflow") && contains(in, "splitCap 256")
                  && contains(in, "setup probe max 144") && !contains(in, "OuterRowOverflow"),
          "T5 inner overflow text");
    const std::string out = listFailureSuffix(kRowOverflow, 0, c256, 1536, 24576);
    check(contains(out, "list detail 0x104") && contains(out, "OuterRowOverflow") && contains(out, "outer capacity 1536")
                  && !contains(out, "InnerRowOverflow"),
          "T5 outer overflow text");
    const std::string both = listFailureSuffix(kRowOverflow, kRowOverflow | kDeltaOverflow, c256, 1536, 24576);
    check(contains(both, "0x30c") && contains(both, "OuterRowOverflow") && contains(both, "InnerRowOverflow")
                  && contains(both, "DeltaOverflow") && contains(both, "ghost span 24576"),
          "T5 combined text");
    check(largerCaps(144) == "192, 256, 320 or 384" && largerCaps(192) == "256, 320 or 384" && largerCaps(256) == "320 or 384"
                  && largerCaps(320) == "384" && largerCaps(384).empty(),
          "T5 larger capacities");
    check(contains(listFailureSuffix(0, kRowOverflow, choiceOf(192, 300, 0), 1536, 24576), "no larger compiled capacity"),
          "T5 inner overflow at 384 names no larger capacity");
    check(contains(in, "set GMX5X_SPLIT_CAP=320 or 384"), "T5 inner overflow at 256 suggests 320 or 384");
    const std::string odd = listFailureSuffix(kBadBox | 0x40, 0, c256, 1536, 24576);
    check(contains(odd, "BadBox") && contains(odd, "unknown bits 0x40"), "T5 unknown bits named");
    check(v714Message(0, 0, 2) + listFailureSuffix(0, 0, c256, 1536, 24576) == v714Message(0, 0, 2),
          "T5 force-only failure keeps the V71.4 text");
    for (const auto& oi : { std::array<int, 2>{ 0, kRowOverflow }, std::array<int, 2>{ kRowOverflow, 0 },
                            std::array<int, 2>{ 0, kDeltaOverflow } })
    {
        std::cout << "T5 " << v714Message(oi[0], oi[1], 0) + listFailureSuffix(oi[0], oi[1], c256, 1536, 24576) << "\n";
    }
}

// ---- T6 ---------------------------------------------------------------------------------------------------------
struct Sys
{
    int                   n = 0;
    std::array<double, 3> box{};
    std::vector<float>    xyz;
    std::vector<int>      start, excl;
};
std::vector<int> reference(const Sys& s, double inner)
{
    std::vector<int>    c(static_cast<std::size_t>(s.n), 0);
    std::vector<double> w(3 * static_cast<std::size_t>(s.n));
    for (std::size_t k = 0; k < w.size(); ++k)
    {
        const double L = s.box[k % 3];
        double       v = static_cast<double>(s.xyz[k]);
        v -= L * std::floor(v / L);
        w[k] = (v >= 0.0 && v < L) ? v : 0.0;
    }
    auto d2 = [&](int i, int j) {
        double r = 0.0;
        for (std::size_t a = 0; a < 3; ++a)
        {
            double dx = w[3 * static_cast<std::size_t>(j) + a] - w[3 * static_cast<std::size_t>(i) + a];
            dx -= s.box[a] * std::nearbyint(dx / s.box[a]);
            r += dx * dx;
        }
        return r;
    };
    for (int i = 0; i < s.n; ++i)
    {
        std::vector<char> ex(static_cast<std::size_t>(s.n), 0);
        if (!s.start.empty())
        {
            for (int e = s.start[static_cast<std::size_t>(i)]; e < s.start[static_cast<std::size_t>(i) + 1]; ++e)
            {
                ex[static_cast<std::size_t>(s.excl[static_cast<std::size_t>(e)])] = 1;
            }
        }
        for (int j = 0; j < s.n; ++j)
        {
            if (j != i && !ex[static_cast<std::size_t>(j)] && d2(i, j) < inner * inner)
            {
                ++c[static_cast<std::size_t>(i)];
            }
        }
    }
    return c;
}
Sys randomSys(std::mt19937_64& g, int n, std::array<double, 3> box, bool clustered, int exclPerAtom)
{
    Sys s;
    s.n   = n;
    s.box = box;
    std::uniform_real_distribution<double> u(-1.0, 2.0), small(-0.6, 0.6);
    for (int i = 0; i < n; ++i)
    {
        for (std::size_t a = 0; a < 3; ++a)
        {
            const double v = clustered && i % 2 ? 0.5 * box[a] + small(g) : u(g) * box[a]; // some outside [0, L)
            s.xyz.push_back(static_cast<float>(v));
        }
    }
    if (exclPerAtom > 0 && n > 1)
    {
        std::vector<std::vector<int>>      ex(static_cast<std::size_t>(n));
        std::uniform_int_distribution<int> pick(0, n - 1);
        for (int i = 0; i < n; ++i)
        {
            for (int k = 0; k < exclPerAtom; ++k)
            {
                const int j = (i + 1 + pick(g) % 3) % n; // near-sequence partners, as bonded neighbours
                if (j == i)
                {
                    continue;
                }
                auto& a = ex[static_cast<std::size_t>(i)];
                auto& b = ex[static_cast<std::size_t>(j)];
                if (std::find(a.begin(), a.end(), j) == a.end())
                {
                    a.push_back(j);
                    b.push_back(i);
                }
            }
        }
        s.start.push_back(0);
        for (auto& v : ex)
        {
            std::sort(v.begin(), v.end());
            s.excl.insert(s.excl.end(), v.begin(), v.end());
            s.start.push_back(static_cast<int>(s.excl.size()));
        }
    }
    return s;
}
Demand probe(const Sys& s, double inner, std::vector<int>* counts)
{
    const auto pos = [&s](int i, int a) { return s.xyz[3 * static_cast<std::size_t>(i) + static_cast<std::size_t>(a)]; };
    return probeInnerDemand(s.n, pos, s.box.data(), inner, s.start.empty() ? nullptr : s.start.data(),
                            s.excl.empty() ? nullptr : s.excl.data(), counts);
}
void testProbeReference()
{
    std::mt19937_64 g(20261219);
    const struct
    {
        int                   n;
        std::array<double, 3> box;
        double                inner;
        bool                  clustered;
        int                   excl;
    } cases[] = {
        { 1, { 3.0, 3.0, 3.0 }, 1.28, false, 0 },        { 2, { 3.0, 3.0, 3.0 }, 1.28, false, 1 },
        { 60, { 2.6, 2.6, 2.6 }, 1.28, true, 2 },        // 2 cells per axis
        { 300, { 3.9, 3.9, 3.9 }, 1.28, true, 2 },       // 3 cells per axis
        { 400, { 2.7, 5.1, 9.7 }, 1.256, false, 3 },     // anisotropic, 2 / 4 / 7 cells
        { 1500, { 7.3, 7.3, 7.3 }, 1.28, true, 2 },      // dense core
        { 1500, { 6.0, 6.0, 15.0 }, 0.9, false, 4 },     // slab
        { 64, { 500.0, 500.0, 500.0 }, 1.28, true, 0 },  // coarsened cell grid
        { 2000, { 3.9, 7.7, 11.6 }, 1.28, true, 3 },     // 3 / 6 / 9 cells, half stencil edges
    };
    for (const auto& k : cases)
    {
        const Sys        s = randomSys(g, k.n, k.box, k.clustered, k.excl);
        std::vector<int> got;
        const Demand     d   = probe(s, k.inner, &got);
        const auto       ref = reference(s, k.inner);
        int              refMax = -1;
        for (int v : ref)
        {
            refMax = std::max(refMax, v);
        }
        const std::string tag = "T6 n " + std::to_string(k.n) + " box " + std::to_string(k.box[0]) + " "
                                + std::to_string(k.box[1]) + " " + std::to_string(k.box[2]);
        check(got == ref, tag + ": per-atom counts differ from the O(n^2) reference");
        check(d.maxCount == refMax, tag + ": maximum");
        std::cout << tag << " inner " << k.inner << ": max " << d.maxCount << " mean " << d.meanCount
                  << (got == ref ? " (all atoms match)" : " MISMATCH") << "\n";
    }
    Sys s = randomSys(g, 10, { 3.0, 3.0, 3.0 }, false, 0);
    check(probe(s, 1.5, nullptr).maxCount == -1, "T6 box not longer than 2 * inner: no probe");
    check(probe(s, 0.0, nullptr).maxCount == -1, "T6 inner 0: no probe");
    s.n = 0;
    check(probe(s, 1.28, nullptr).maxCount == -1, "T6 no atoms: no probe");
    Sys nanSys = randomSys(g, 20, { 4.0, 4.0, 4.0 }, false, 0);
    nanSys.xyz[3] = std::numeric_limits<float>::quiet_NaN();
    check(probe(nanSys, 1.28, nullptr).maxCount >= 0, "T6 non-finite coordinate tolerated (the device list flags it)");
}

// ---- T7 ---------------------------------------------------------------------------------------------------------
bool testFrame(const char* path)
{
    std::ifstream f(path, std::ios::binary);
    char          magic[8];
    if (!f.read(magic, 8) || std::memcmp(magic, "O2O5FRM1", 8) != 0)
    {
        check(false, std::string("T7 cannot read ") + path);
        return false;
    }
    std::int32_t nn = 0, ne = 0;
    double       hdr[4];
    f.read(reinterpret_cast<char*>(&nn), 4).read(reinterpret_cast<char*>(&ne), 4).read(reinterpret_cast<char*>(hdr), 32);
    Sys s;
    s.n   = nn;
    s.box = { hdr[0], hdr[1], hdr[2] };
    s.xyz.resize(3 * static_cast<std::size_t>(nn));
    s.start.resize(static_cast<std::size_t>(nn) + 1);
    s.excl.resize(static_cast<std::size_t>(ne));
    std::vector<int> expect(static_cast<std::size_t>(nn));
    f.read(reinterpret_cast<char*>(s.xyz.data()), static_cast<std::streamsize>(4 * s.xyz.size()));
    f.read(reinterpret_cast<char*>(s.start.data()), static_cast<std::streamsize>(4 * s.start.size()));
    f.read(reinterpret_cast<char*>(s.excl.data()), static_cast<std::streamsize>(4 * s.excl.size()));
    f.read(reinterpret_cast<char*>(expect.data()), static_cast<std::streamsize>(4 * expect.size()));
    std::int32_t len = 0;
    f.read(reinterpret_cast<char*>(&len), 4);
    std::string label(static_cast<std::size_t>(std::max(0, len)), ' ');
    f.read(label.data(), len);
    if (!f)
    {
        check(false, std::string("T7 truncated ") + path);
        return false;
    }
    std::vector<int> got;
    const auto       t0 = std::chrono::steady_clock::now();
    const Demand     d  = probe(s, hdr[3], &got);
    const auto       t1 = std::chrono::steady_clock::now();
    int              mismatch = 0;
    for (std::size_t i = 0; i < got.size() && i < expect.size(); ++i)
    {
        mismatch += got[i] != expect[i];
    }
    check(got.size() == expect.size() && mismatch == 0, "T7 " + label + ": " + std::to_string(mismatch) + " atoms differ");
    const Choice c = choiceOf(192, d.maxCount, 0);
    std::cout << "T7 " << label << " n " << nn << " inner " << hdr[3] << ": probe max " << d.maxCount << " (atom "
              << d.argMax << ") mean " << d.meanCount << ", " << (nn - mismatch) << "/" << nn
              << " atoms equal to the demand tool, "
              << std::chrono::duration<double, std::milli>(t1 - t0).count() << " ms | " << describeChoice(c) << "\n";
    return true;
}

// ---- T8 ---------------------------------------------------------------------------------------------------------
enum class MockMask
{
    AtomExact,
    Other
};
struct MockPos
{
    float x, y, z;
    int   type;
};
struct MockHost
{
    std::array<double, 3> box{};
    std::vector<MockPos>  x;
    std::vector<int>      exclStart, exclAtoms;
    int                   size() const { return static_cast<int>(x.size()); }
};
struct MockConfig
{
    int      nAtoms;
    int      Ci;
    float    inner;
    MockMask maskMode;
    bool     fullList;
};
void testPolicyFor()
{
    std::mt19937_64 g(7);
    const Sys       s = randomSys(g, 500, { 5.0, 5.0, 5.0 }, true, 2);
    MockHost        h;
    h.box = s.box;
    for (int i = 0; i < s.n; ++i)
    {
        const std::size_t k = 3 * static_cast<std::size_t>(i);
        h.x.push_back({ s.xyz[k], s.xyz[k + 1], s.xyz[k + 2], 0 });
    }
    h.exclStart          = s.start;
    h.exclAtoms          = s.excl;
    const float  inner   = 1.28f;
    const int    refMax  = probe(s, static_cast<double>(inner), nullptr).maxCount;
    const MockConfig on  = { s.n, 4, inner, MockMask::AtomExact, true };
    unsetenv("GMX5X_SPLIT_CAP");
    unsetenv("GMX5X_SPLIT_CAP_PROBE");
    check(policyFor(h, on).probeMax == refMax && refMax > 0, "T8 split rows: probed");
    MockConfig c = on;
    c.Ci         = 1;
    check(policyFor(h, c).probeMax == -1, "T8 Ci 1: no probe");
    c          = on;
    c.fullList = false;
    check(policyFor(h, c).probeMax == -1, "T8 half list: no probe");
    c          = on;
    c.maskMode = MockMask::Other;
    check(policyFor(h, c).probeMax == -1, "T8 not AtomExact: no probe");
    c        = on;
    c.nAtoms = s.n + 1;
    check(policyFor(h, c).probeMax == -1, "T8 atom count mismatch: no probe");
    MockHost h2 = h;
    h2.exclStart.pop_back();
    check(policyFor(h2, on).probeMax == -1, "T8 exclusion table mismatch: no probe");
    setenv("GMX5X_SPLIT_CAP_PROBE", "0", 1);
    check(policyFor(h, on).probeMax == -1, "T8 GMX5X_SPLIT_CAP_PROBE=0: no probe");
    unsetenv("GMX5X_SPLIT_CAP_PROBE");
    setenv("GMX5X_SPLIT_CAP", "320", 1);
    const Policy p = policyFor(h, on);
    check(p.forced == 320 && p.probeMax == -1, "T8 GMX5X_SPLIT_CAP=320: forced, probe skipped");
    unsetenv("GMX5X_SPLIT_CAP");
    std::cout << "T8 policyFor: mock system n " << s.n << " probe max " << refMax << "\n";
}
} // namespace

int main(int argc, char** argv)
{
    std::cout << "T1 OuterRowOverflow " << hex(kOuterRowOverflow) << " InnerRowOverflow " << hex(kInnerRowOverflow)
              << " | bits in use " << hex(kInUse) << " | compiled capacities 144 192 256 320 384, probe set 192 256 "
              << "320 384, margin " << kMargin << "\n";
    check(((kOuterRowOverflow | kInnerRowOverflow) & kInUse) == 0, "T1 O5 bits disjoint from the bits in use");
    check((kBadBox | kBadCoordinate | kRowOverflow | kDeltaOverflow) == 0xf, "T1 list word bits");
    testPolicy();
    testEnv();
    testDescribe();
    testDecode();
    testProbeReference();
    for (int k = 1; k < argc; ++k)
    {
        testFrame(argv[k]);
    }
    testPolicyFor();
    std::cout << (nFailed == 0 ? "O2/O5 HOST TESTS PASSED" : "O2/O5 HOST TESTS FAILED") << " (" << nChecks - nFailed
              << "/" << nChecks << " checks)\n";
    return nFailed == 0 ? 0 : 1;
}
