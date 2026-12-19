// opus_o2_o5_split_cap.hpp (S3-3-OPUS-06, OPUS): host-only policy for the inner (split) row capacity (O2) and the
// attribution of list failures to the outer or the inner producers (O5). No CUDA, no device code: including it
// changes no kernel. src/opus_o2_o5_patch.py installs it unchanged as src/gromacs/gmx5x/opus_o2_o5_split_cap.hpp.
//
// O2  DeviceList keeps the V71.4 rule capacity, which still selects the list path (packed short rows, fast prune or
//     splitInner), and may only RAISE the capacity of that path:
//         chosen = max(rule, smallest of {192, 256, 320, 384} >= ceil(1.5 * setup demand)).
//     Every producer stages and stores the retained entries k < Cap in retention order and every consumer reads
//     rowCapacity at run time, so a larger capacity leaves each row's stored entries, their order and the forces
//     unchanged: an epoch that does not overflow is bitwise identical to V71.4.
//     GMX5X_SPLIT_CAP=144|192|256|320|384 forces a capacity (tests and bisection; 144 reproduces V71.3).
//     GMX5X_SPLIT_CAP_PROBE=0 skips the probe (V71.4 exactly).
// O5  The inner producers (short, fast and initial prune, splitInner) write a second sticky word next to the outer
//     word (search, makeKeys). "list flags" keeps its V71.4 value (outer | inner). A failing epoch appends a decoded
//     detail carrying the host-only bits OuterRowOverflow (0x100) and InnerRowOverflow (0x200).
#ifndef GMX5X_OPUS_O2_O5_SPLIT_CAP_HPP
#define GMX5X_OPUS_O2_O5_SPLIT_CAP_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace gmx5x
{
namespace o2
{
// ---- failure bits -------------------------------------------------------------------------------------------------
// Device list word (astra_device_list.cuh ListFailure static_asserts that it matches these values).
inline constexpr int kBadBox        = 0x1;
inline constexpr int kBadCoordinate = 0x2;
inline constexpr int kRowOverflow   = 0x4;
inline constexpr int kDeltaOverflow = 0x8;
// O5 attribution bits, decoded on the host only; no device code sets them.
inline constexpr int kOuterRowOverflow = 0x100;
inline constexpr int kInnerRowOverflow = 0x200;
// Bits already in use: list word 0x1..0x8, force/LINCS word 0x1 | 0x2 | 0x4 | 0x10 | 0x80, C04 0x10000..0x40000.
inline constexpr int kInUse = 0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x80 | 0x10000 | 0x20000 | 0x40000;
constexpr bool       singleBit(int b) { return b > 0 && (b & (b - 1)) == 0; }
static_assert(singleBit(kOuterRowOverflow) && singleBit(kInnerRowOverflow), "O5 bits are single bits");
static_assert(kOuterRowOverflow != kInnerRowOverflow, "O5 bits are distinct");
static_assert(((kOuterRowOverflow | kInnerRowOverflow) & kInUse) == 0, "O5 bits overlap a failure bit in use");

// ---- capacities ---------------------------------------------------------------------------------------------------
// Instances of shortPruneKernel / fastPruneV10Kernel (launchShortPrune, launchRollingPrune, launchInitialShortPrune).
inline constexpr int    kCompiledCaps[] = { 144, 192, 256, 320, 384 };
inline constexpr int    kProbeCaps[]    = { 192, 256, 320, 384 };
inline constexpr double kMargin         = 1.5;
inline bool             isCompiledCap(int c)
{
    for (const int k : kCompiledCaps)
    {
        if (k == c)
        {
            return true;
        }
    }
    return false;
}

// ---- setup demand probe -------------------------------------------------------------------------------------------
struct Demand
{
    int       maxCount  = -1; // -1: not probed
    int       argMax    = -1; // original atom index of the first maximum
    double    meanCount = 0;
    long long pairs     = 0; // sum of the counts (ordered pairs)
};

// Inner row demand of a configuration: for every atom i, |{j != i, (i, j) not excluded, |r_ij|^2 < inner^2}| under
// the minimum image of an orthorhombic box, in FP64. This is the retention test of every inner producer, which
// compare in FP32 on U32 offsets, so a pair at |r| = inner can count differently; the margin covers that.
// pos(i, a) returns coordinate a (0, 1, 2) of atom i. exclStart: n + 1 offsets into exclAtoms (symmetric, no self
// pairs, no duplicates), or null. counts (optional) receives the per-atom demand.
// Returns maxCount = -1 when the inputs are empty or a box edge is not longer than 2 * inner.
// Cell grid of cells at least inner wide; with three or more cells per axis each unordered pair is visited once
// (half stencil, periodic image from the cell offset), otherwise every neighbour cell is visited once per atom.
template<class Pos>
inline Demand probeInnerDemand(int n, const Pos& pos, const double box[3], double inner, const int* exclStart,
                               const int* exclAtoms, std::vector<int>* counts = nullptr)
{
    Demand d;
    if (n <= 0 || !(inner > 0.0))
    {
        return d;
    }
    int nc[3];
    for (int a = 0; a < 3; ++a)
    {
        if (!std::isfinite(box[a]) || !(box[a] > 2.0 * inner))
        {
            return d;
        }
        nc[a] = static_cast<int>(std::min(1024.0, std::floor(box[a] / inner))); // coarser cells are equally exact
    }
    const long long cellLimit = std::max(4096LL, 4LL * n);
    while (static_cast<long long>(nc[0]) * nc[1] * nc[2] > cellLimit)
    {
        const int a = nc[0] >= nc[1] ? (nc[0] >= nc[2] ? 0 : 2) : (nc[1] >= nc[2] ? 1 : 2);
        nc[a]       = (nc[a] + 1) / 2;
    }
    using Size                = std::size_t;
    const Size          un     = static_cast<Size>(n);
    const Size          nCells = static_cast<Size>(nc[0]) * static_cast<Size>(nc[1]) * static_cast<Size>(nc[2]);
    std::vector<double> w(3 * un);
    std::vector<int>    cellOf(un), start(nCells + 1, 0), order(un);
    for (Size i = 0; i < un; ++i)
    {
        int c[3];
        for (int a = 0; a < 3; ++a)
        {
            double v = static_cast<double>(pos(static_cast<int>(i), a));
            v -= box[a] * std::floor(v / box[a]);
            if (!(v >= 0.0 && v < box[a]))
            {
                v = 0.0; // v == box[a] after rounding, or a non-finite input (the device list flags those)
            }
            w[3 * i + static_cast<Size>(a)] = v;
            c[a]                            = std::min(nc[a] - 1, static_cast<int>(v / box[a] * nc[a]));
        }
        cellOf[i] = (c[0] * nc[1] + c[1]) * nc[2] + c[2];
        ++start[static_cast<Size>(cellOf[i]) + 1];
    }
    for (Size c = 0; c < nCells; ++c)
    {
        start[c + 1] += start[c];
    }
    std::vector<double> sx(un), sy(un), sz(un); // wrapped coordinates in cell order
    {
        std::vector<int> fill(start.begin(), start.end() - 1);
        for (Size i = 0; i < un; ++i)
        {
            const Size s = static_cast<Size>(fill[static_cast<Size>(cellOf[i])]++);
            order[s]     = static_cast<int>(i);
            sx[s]        = w[3 * i];
            sy[s]        = w[3 * i + 1];
            sz[s]        = w[3 * i + 2];
        }
    }
    const double     r2 = inner * inner;
    std::vector<int> slotCount(un, 0);
    // pairs of the slot ranges [s0, s1) x [t0, t1) with the image shift (hx, hy, hz) added to the second atom
    auto cross = [&](int s0, int s1, int t0, int t1, double hx, double hy, double hz) {
        for (int s = s0; s < s1; ++s)
        {
            const Size   us = static_cast<Size>(s);
            const double xs = sx[us] - hx, ys = sy[us] - hy, zs = sz[us] - hz;
            int          k  = 0;
            for (int t = (t0 < 0 ? s + 1 : t0); t < t1; ++t)
            {
                const Size   ut = static_cast<Size>(t);
                const double dx = sx[ut] - xs, dy = sy[ut] - ys, dz = sz[ut] - zs;
                if (dx * dx + dy * dy + dz * dz < r2)
                {
                    ++k;
                    ++slotCount[ut];
                }
            }
            slotCount[us] += k;
        }
    };
    auto cellIndex = [&](int x, int y, int z) { return static_cast<Size>((x * nc[1] + y) * nc[2] + z); };
    if (nc[0] >= 3 && nc[1] >= 3 && nc[2] >= 3)
    {
        for (int x = 0; x < nc[0]; ++x)
        {
            for (int y = 0; y < nc[1]; ++y)
            {
                for (int z = 0; z < nc[2]; ++z)
                {
                    const Size c  = cellIndex(x, y, z);
                    const int  s0 = start[c], s1 = start[c + 1];
                    if (s0 == s1)
                    {
                        continue;
                    }
                    cross(s0, s1, -1, s1, 0.0, 0.0, 0.0); // pairs inside the cell, t > s
                    for (int o = 14; o < 27; ++o)         // the 13 offsets after (0, 0, 0) in lexicographic order
                    {
                        const int ox = o / 9 - 1, oy = (o / 3) % 3 - 1, oz = o % 3 - 1;
                        const int X = x + ox, Y = y + oy, Z = z + oz;
                        const int wx = (X + nc[0]) % nc[0], wy = (Y + nc[1]) % nc[1], wz = (Z + nc[2]) % nc[2];
                        const Size nb = cellIndex(wx, wy, wz);
                        // image of the neighbour cell next to (x, y, z): shift by -L or +L where the offset wrapped
                        const double hx = X < 0 ? -box[0] : (X >= nc[0] ? box[0] : 0.0);
                        const double hy = Y < 0 ? -box[1] : (Y >= nc[1] ? box[1] : 0.0);
                        const double hz = Z < 0 ? -box[2] : (Z >= nc[2] ? box[2] : 0.0);
                        cross(s0, s1, start[nb], start[nb + 1], hx, hy, hz);
                    }
                }
            }
        }
    }
    else
    {
        // fewer than three cells on an axis: visit each distinct neighbour cell once per atom, minimum image
        std::vector<int> off[3];
        for (int a = 0; a < 3; ++a)
        {
            off[a] = nc[a] >= 3 ? std::vector<int>{ -1, 0, 1 }
                                : (nc[a] == 2 ? std::vector<int>{ 0, 1 } : std::vector<int>{ 0 });
        }
        for (Size i = 0; i < un; ++i)
        {
            const int cz = cellOf[i] % nc[2], cy = (cellOf[i] / nc[2]) % nc[1], cx = cellOf[i] / (nc[1] * nc[2]);
            int       k  = 0;
            for (const int ox : off[0])
            {
                for (const int oy : off[1])
                {
                    for (const int oz : off[2])
                    {
                        const Size nb = cellIndex((cx + ox + nc[0]) % nc[0], (cy + oy + nc[1]) % nc[1],
                                                  (cz + oz + nc[2]) % nc[2]);
                        for (int t = start[nb]; t < start[nb + 1]; ++t)
                        {
                            const Size j = static_cast<Size>(order[static_cast<Size>(t)]);
                            if (j == i)
                            {
                                continue;
                            }
                            double s = 0.0;
                            for (Size a = 0; a < 3; ++a)
                            {
                                double dx = w[3 * j + a] - w[3 * i + a];
                                dx -= box[a] * std::nearbyint(dx / box[a]);
                                s += dx * dx;
                            }
                            k += s < r2;
                        }
                    }
                }
            }
            // slot of atom i is found below through order; store by atom here and skip the slot mapping
            slotCount[i] = k;
        }
    }
    std::vector<int> count(un, 0);
    if (nc[0] >= 3 && nc[1] >= 3 && nc[2] >= 3)
    {
        for (Size s = 0; s < un; ++s)
        {
            count[static_cast<Size>(order[s])] = slotCount[s];
        }
    }
    else
    {
        count.swap(slotCount);
    }
    if (exclStart != nullptr && exclAtoms != nullptr)
    {
        for (Size i = 0; i < un; ++i)
        {
            for (int e = exclStart[i]; e < exclStart[i + 1]; ++e)
            {
                const int j = exclAtoms[e];
                if (j < 0 || j >= n || static_cast<Size>(j) == i)
                {
                    continue;
                }
                double s = 0.0;
                for (Size a = 0; a < 3; ++a)
                {
                    double dx = w[3 * static_cast<Size>(j) + a] - w[3 * i + a];
                    dx -= box[a] * std::nearbyint(dx / box[a]);
                    s += dx * dx;
                }
                count[i] -= s < r2;
            }
        }
    }
    long long sum = 0;
    for (Size i = 0; i < un; ++i)
    {
        sum += count[i];
        if (count[i] > d.maxCount)
        {
            d.maxCount = count[i];
            d.argMax   = static_cast<int>(i);
        }
    }
    d.pairs     = sum;
    d.meanCount = static_cast<double>(sum) / n;
    if (counts != nullptr)
    {
        counts->swap(count);
    }
    return d;
}

// ---- policy -------------------------------------------------------------------------------------------------------
struct Policy
{
    int    probeMax = -1; // Demand::maxCount of the starting configuration (-1: no probe)
    int    forced   = 0;  // GMX5X_SPLIT_CAP (0: none)
    double margin   = kMargin;
};

struct Choice
{
    int    rule     = 0; // V71.4 rule capacity (0: no split rows); selects the list path
    int    chosen   = 0; // capacity in use
    int    probeMax = -1;
    int    need     = 0; // ceil(margin * probeMax)
    double margin   = kMargin;
    bool   forced      = false;
    bool   marginShort = false; // need > 384 >= probeMax: the largest capacity, below the margin
};

// Never lowers the rule capacity unless forced; throws when the setup demand exceeds the largest capacity.
inline Choice chooseSplitCap(int rule, const Policy& p)
{
    Choice c;
    c.rule     = rule;
    c.chosen   = rule;
    c.probeMax = p.probeMax;
    c.margin   = p.margin;
    if (rule <= 0)
    {
        return c;
    }
    if (p.forced != 0)
    {
        if (!isCompiledCap(p.forced))
        {
            throw std::invalid_argument("GMX5X_SPLIT_CAP must be 144, 192, 256, 320 or 384");
        }
        c.chosen = p.forced;
        c.forced = true;
        return c;
    }
    if (p.probeMax < 0)
    {
        return c;
    }
    if (!(p.margin >= 1.0))
    {
        throw std::invalid_argument("gmx5x split capacity margin must be at least 1");
    }
    c.need  = static_cast<int>(std::ceil(p.margin * p.probeMax));
    int cap = 0;
    for (const int k : kProbeCaps)
    {
        if (k >= c.need)
        {
            cap = k;
            break;
        }
    }
    if (cap == 0)
    {
        if (p.probeMax > kProbeCaps[3])
        {
            throw std::runtime_error("gmx5x inner (split) row demand " + std::to_string(p.probeMax)
                                     + " of the starting configuration exceeds the largest compiled capacity 384");
        }
        cap           = kProbeCaps[3];
        c.marginShort = true;
    }
    c.chosen = std::max(rule, cap);
    return c;
}

inline bool probeEnabledFromEnv()
{
    const char* s = std::getenv("GMX5X_SPLIT_CAP_PROBE");
    if (s == nullptr)
    {
        return true;
    }
    const std::string v(s);
    if (v == "0" || v == "1")
    {
        return v == "1";
    }
    throw std::invalid_argument("GMX5X_SPLIT_CAP_PROBE must be 0 or 1");
}

inline int forcedCapFromEnv()
{
    const char* s = std::getenv("GMX5X_SPLIT_CAP");
    if (s == nullptr)
    {
        return 0;
    }
    char*      end = nullptr;
    const long v   = std::strtol(s, &end, 10);
    if (!(*s >= '0' && *s <= '9') || *end != '\0' || v > 4096 || !isCompiledCap(static_cast<int>(v)))
    {
        throw std::invalid_argument("GMX5X_SPLIT_CAP must be 144, 192, 256, 320 or 384");
    }
    return static_cast<int>(v);
}

// Policy for a HostSystem (positions x.x/.y/.z, orthorhombic box, original-order exclusions) and a CgListConfig.
// The probe runs only where DeviceList has split rows (full list, Ci != 1, AtomExact) and nothing is forced.
template<class HostSystemT, class ConfigT>
inline Policy policyFor(const HostSystemT& h, const ConfigT& c)
{
    using MaskMode = std::remove_cv_t<decltype(c.maskMode)>;
    Policy    p;
    p.forced          = forcedCapFromEnv();
    const int  n      = h.size();
    const bool split  = c.fullList && c.Ci != 1 && c.maskMode == MaskMode::AtomExact;
    const bool usable = n > 0 && n == c.nAtoms && h.exclStart.size() == static_cast<std::size_t>(n) + 1;
    if (p.forced == 0 && split && usable && probeEnabledFromEnv())
    {
        const auto pos = [&h](int i, int a) {
            const auto& r = h.x[static_cast<std::size_t>(i)];
            return a == 0 ? r.x : (a == 1 ? r.y : r.z);
        };
        p.probeMax = probeInnerDemand(n, pos, h.box.data(), static_cast<double>(c.inner), h.exclStart.data(),
                                      h.exclAtoms.empty() ? nullptr : h.exclAtoms.data())
                             .maxCount;
    }
    return p;
}

inline std::string describeChoice(const Choice& c)
{
    const long m100 = std::lround(c.margin * 100.0);
    return "GMX5X_SPLIT_CAP rule=" + std::to_string(c.rule) + " chosen=" + std::to_string(c.chosen) + " source="
           + (c.forced ? "env" : (c.probeMax >= 0 ? "probe" : "rule")) + " probe_max=" + std::to_string(c.probeMax)
           + " need=" + std::to_string(c.need) + " margin=" + std::to_string(m100 / 100) + "."
           + (m100 % 100 < 10 ? "0" : "") + std::to_string(m100 % 100)
           + (c.marginShort ? " WARNING=below_margin" : "");
}

// ---- O5 decode ----------------------------------------------------------------------------------------------------
inline int listDetail(int outer, int inner)
{
    return (outer | inner) | ((outer & kRowOverflow) ? kOuterRowOverflow : 0)
           | ((inner & kRowOverflow) ? kInnerRowOverflow : 0);
}

inline std::string hex(int v)
{
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%x", static_cast<unsigned>(v));
    return std::string(buf);
}

// Compiled capacities above c, e.g. "320 or 384"; empty above 320.
inline std::string largerCaps(int c)
{
    std::string s;
    int         left = 0;
    for (const int k : kCompiledCaps)
    {
        left += k > c;
    }
    for (const int k : kCompiledCaps)
    {
        if (k > c)
        {
            s += std::to_string(k) + (--left == 0 ? "" : (left == 1 ? " or " : ", "));
        }
    }
    return s;
}

// Empty when neither word is set, so a failure message without a list failure keeps its V71.4 text.
inline std::string listFailureSuffix(int outer, int inner, const Choice& c, int outerCap, int pad)
{
    if ((outer | inner) == 0)
    {
        return std::string();
    }
    std::string s = " | list detail " + hex(listDetail(outer, inner)) + " (outer word " + hex(outer) + ", inner word "
                    + hex(inner) + ")";
    if (outer & kRowOverflow)
    {
        s += " OuterRowOverflow: an outer (cluster) row exceeded the outer capacity " + std::to_string(outerCap) + ";";
    }
    if (inner & kRowOverflow)
    {
        const std::string up = largerCaps(c.chosen);
        s += " InnerRowOverflow: a per-atom inner (split) row exceeded splitCap " + std::to_string(c.chosen) + " (rule "
             + std::to_string(c.rule) + ", setup probe max " + std::to_string(c.probeMax) + "); "
             + (up.empty() ? std::string("no larger compiled capacity (more than 384 neighbours within the inner radius);")
                           : "a restart re-probes the configuration, or set GMX5X_SPLIT_CAP=" + up + ";");
    }
    if ((outer | inner) & kDeltaOverflow)
    {
        s += " DeltaOverflow: an inner entry did not fit its encoding (short rows: slot delta beyond the ghost span "
             + std::to_string(pad) + " or j == i; split rows: LJ type index >= 16);";
    }
    if ((outer | inner) & kBadBox)
    {
        s += " BadBox: the cell grid does not fit the list key;";
    }
    if ((outer | inner) & kBadCoordinate)
    {
        s += " BadCoordinate: a non-finite or out-of-range coordinate;";
    }
    const int other = (outer | inner) & ~(kBadBox | kBadCoordinate | kRowOverflow | kDeltaOverflow);
    if (other != 0)
    {
        s += " unknown bits " + hex(other) + ";";
    }
    return s;
}
} // namespace o2
} // namespace gmx5x
#endif // GMX5X_OPUS_O2_O5_SPLIT_CAP_HPP
