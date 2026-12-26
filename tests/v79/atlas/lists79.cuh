// V79 brick lists against a search of all pairs over all images in FP64: listsMain() of t_pairs. usage: t_pairs lists FILE_WITH_CASES [part of a name], or
// t_pairs lists - "name key=value ..."
// Keys of the mixture: see bench79.cuh. Others: rin=1.28 radius of the lists   move=0.08 step after the sort, nm rms per axis   sms=48 bricks=M per SM (0: as few as fit)
//   tpr=FILE a run input instead of a mixture   shifts=72 (all beads moved together, in this many steps through the box; only failures are printed)   strips=3,2
//   gap=1 the sort starts in an empty region, if there is one   gro=FILE positions of another frame of the run input
//   shared=99840 memory of a block   weight=16   rows=32 rows per group   raw=-1 raw records (-1: what the LJ kernel leaves)   refuse=1 the status has to report a failure
#ifndef ATLAS_V79_LISTS_TEST_CUH
#define ATLAS_V79_LISTS_TEST_CUH
#include "tpr79.cuh"

#include <fstream>

// Everything that the force kernel reads of the lists, as one number (HASH=1): two versions of the list kernel can be compared with it.
static unsigned long long hashOf(const lists::Builder& b, cudaStream_t stream)
{
    unsigned long long h   = 1469598103934665603ull;
    const auto         add = [&h](const void* p, size_t bytes) { for (size_t i = 0; i < bytes; ++i) h = (h ^ static_cast<const unsigned char*>(p)[i]) * 1099511628211ull; };
    const size_t       nB = size_t(b.g.nBrick), hs = size_t(b.k.haloStride), perBrick = size_t(64) * size_t(b.k.groupRows) * 64;
    const auto         desc = down(b.k.desc, nB, stream);
    const auto         cen = down(b.k.center, nB, stream);
    const auto         halo = down(b.k.haloIdx, nB * hs, stream);
    const auto         meta = down(b.k.meta, nB * 32, stream);
    for (const auto& d : desc) add(&d, offsetof(lists::BrickDesc, groupCount) + 4);
    add(cen.data(), cen.size() * 16), add(halo.data(), halo.size() * 4), add(meta.data(), meta.size() * 16);
    for (size_t i = 0; i < nB; ++i)
    {
        const auto words = down(b.k.words + i * perBrick, perBrick, stream);
        for (size_t w = 0; w < 32; ++w)
        {
            const int4 g   = meta[i * 32 + w];
            size_t     row = size_t(g.x) - i * perBrick;
            for (const int code : { g.y, g.y ? g.z : 0 })
                if (code)
                {
                    const size_t rows = size_t(1 + (code & 255) + ((code >> 8) & 255));
                    add(words.data() + row, rows * 64 * 4), row += rows * 64;
                }
        }
    }
    return h;
}

static int runLists(const std::string& line, cudaStream_t stream)
{
    const Options o(line);
    const auto    t0 = std::chrono::steady_clock::now();
    const auto    file = o.text("tpr", "") != "" ? std::make_unique<System>(systemOfTpr(o)) : nullptr;
    const auto    mix  = file ? std::make_unique<Mix>(*file) : std::make_unique<Mix>(o);
    const Mix&    m    = *mix;
    const double  rin = double(float(o.num("rin", 1.28)));
    lists::Layout y;
    const int     shared = o.whole("shared", 99840), sms = o.whole("sms", 48);
    y.threads = lists::rowThreadsFor(shared), y.other = o.whole("weight", 16), y.groupRows = o.whole("rows", 32), y.slotStride = lists::slotsFor(shared);
    y.rawStride = o.whole("raw", -1) >= 0 ? o.whole("raw", -1) : std::min(y.slotStride, ((shared - 1040 - 8 * std::min(m.types, 32) * std::min(m.types, 32)) / 16 - y.slotStride) & ~15);
    y.nBricks = o.whole("bricks", 0) > 0 ? std::max(1, int(o.num("bricks", 1) * sms)) : lists::bricksFor(m.p, sms, y.other);
    if (const auto k = o.list("strips", {}); k.size() == 2) y.kx = int(k[0]), y.ky = int(k[1]);
    lists::Builder b(m.p, rin, y);
    Dev<uint4>     orig, slot;
    Dev<double>    box;
    box.up({ m.box.a, m.box.b, m.box.c }, stream);
    int fails = 0;
    std::printf("%s\n  %d beads, box %.2f %.2f %.2f tilt %.3f %.3f %.3f, %zu exclusions, %d bricks (%d x %d strips), %d threads, room for %d slots, %d raw, %d rows\n", line.c_str(), m.n(), m.box.a, m.box.b, m.box.c, m.box.xy,
                m.box.xz, m.box.yz, m.exclAtoms.size(), y.nBricks, b.g.nx / 2, b.g.ny / 2, y.threads, y.slotStride, y.rawStride, y.groupRows);
    const int shifts = o.whole("shifts", 0), turns = shifts ? shifts : 2;
    long long pairs = 0;
    for (int turn = 0; turn < turns; ++turn)
    {
        const double move = shifts || turn ? o.num("move", 0.08) : 0.0, part = shifts ? double(turn) / shifts : 0.0;
        const V3     by{ 0.618034 * turn * (shifts > 0), 0.414214 * turn * (shifts > 0), part };
        const auto   at0 = Mix::shifted(m.moved(0, 0), by), at = Mix::shifted(m.moved(move, 5), by);
        if (o.whole("gap", 0)) // the sort starts in the empty region, as the planner wants it
        {
            lists::Points h = m.p;
            h.at = at0;
            lists::findGaps(h);
            b.g.from = make_uint3(uint32_t(h.from[0]) << 24, uint32_t(h.from[1]) << 24, uint32_t(h.from[2]) << 24);
            if (turn == 0) std::printf("  empty: %d %d %d of 256\n", h.gap[0], h.gap[1], h.gap[2]);
        }
        orig.up(at0, stream);
        b.order(orig.d, box.d, stream);
        const auto s2o = down(b.s.slotToOrig, size_t(m.n()), stream);
        std::vector<uint4> v(at.size());
        std::vector<char>  once(at.size(), 0);
        bool               perm = true;
        for (size_t i = 0; i < v.size(); ++i) perm = perm && s2o[i] >= 0 && s2o[i] < m.n() && !once[size_t(s2o[i])]++, v[i] = at[perm ? size_t(s2o[i]) : 0];
        slot.up(v, stream);
        b.rows(slot.d, box.d, stream);
        const uint32_t status = down(b.k.say.status, 1, stream)[0];
        CK(cudaMemset(b.k.say.status, 0, 4));
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (o.whole("refuse", 0) || status)
        {
            const bool ok = o.whole("refuse", 0) && status;
            std::printf("  move %.2f nm, shift %.3f: status 0x%x %s (%.0f s)\n", move, part, status, ok ? "as expected" : "FAIL", sec), fails += !ok;
            continue;
        }
        if (std::getenv("HASH")) std::printf("  hash %016llx\n", hashOf(b, stream));
        const Verdict r = decode(m, b, at, rin, stream);
        const PairSet s = pairsWithin(m, at, rin);
        int           wrong = 0, first = -1;
        for (int i = 0; i < m.n(); ++i) if (!(r.of[size_t(i)] == s.of[size_t(i)])) ++wrong, first = first < 0 ? i : first;
        // Extra pairs: the test in the prune is wider by 9 u (n_i + n_j) of the radius, see setRadius(); n is large in bricks that reach across an empty region.
        const double n = 0.25 * (std::pow(m.box.height(0), 2) + std::pow(m.box.height(1), 2) + std::pow(m.box.height(2), 2)) / (rin * rin);
        const double wider = rin * 18.0 / 16777216.0 * n * (m.box.xy != 0 || m.box.xz != 0 || m.box.yz != 0 ? 2.5 : 1.0);
        const bool   ok   = perm && !wrong && !r.bad && !s.twice && r.far < std::max(1e-4, wider);
        fails += !ok, pairs = s.all;
        if (shifts && ok) continue;
        if (shifts) std::printf("  shift %.3f", part);
        std::printf("  move %.2f nm: %s  %lld pairs, %d beads with other partners%s, %lld wrong entries %s, %lld beyond the radius (by %.1e nm at most); most: %d partners, %d slots, %d raw, %d rows, %d exclusive, %d groups; %.1f rows a group, %.0f %% of the entries used, %.0f %% pure water (%.0f s)\n",
                    move, ok ? "PASS" : "FAIL", s.all, wrong, first < 0 ? "" : (" (first: " + std::to_string(first) + ")").c_str(), r.bad, r.why.c_str(), r.extra, r.far, r.partnersMax, r.slotMax, r.rawMax, r.rowsMax, r.exclusiveMax,
                    r.groupsMax, r.rows, 100 * r.use, 100.0 * double(r.pureRows) / double(std::max(1ll, r.groups)), sec);
        std::fflush(stdout);
    }
    if (shifts) std::printf("  %s: %d of %d places of the box right, %lld pairs\n", fails ? "FAIL" : "PASS", shifts - fails, shifts, pairs);
    return fails;
}

inline int listsMain(int argc, char** argv)
try
{
    cudaStream_t stream;
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    int         fails = 0, cases = 0;
    std::string only = argc > 2 ? argv[2] : "";
    if (argc > 1 && std::string(argv[1]) == "-") return runLists(only, stream) ? 1 : 0;
    std::ifstream in(argc > 1 ? argv[1] : "cases_lists.txt");
    for (std::string line; std::getline(in, line);)
        if (!line.empty() && line[0] != '#' && line.find(only) != std::string::npos)
        {
            ++cases;
            try { fails += runLists(line, stream) ? 1 : 0; }
            catch (const std::exception& e) { std::printf("%s\n  FAIL %s\n", line.c_str(), e.what()), ++fails; }
            std::fflush(stdout);
        }
    std::printf("%d of %d cases right\n", cases - fails, cases);
    return fails || !cases ? 1 : 0;
}
catch (const std::exception& e) { return std::printf("FAIL %s\n", e.what()), 2; }
#endif // ATLAS_V79_LISTS_TEST_CUH
