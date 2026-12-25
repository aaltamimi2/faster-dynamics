// V79 brick lists against a search of all pairs over all images in FP64: listsMain() of t_pairs. usage: t_pairs lists FILE_WITH_CASES [part of a name], or
// t_pairs lists - "name key=value ..."
// Keys of the mixture: see bench79.cuh. Others: rin=1.28 radius of the lists   move=0.08 step after the sort, nm rms per axis   sms=48 bricks=M per SM (0: as few as fit)
//   shared=99840 memory of a block   weight=16   rows=32 rows per group   raw=-1 raw records (-1: what the LJ kernel leaves)   refuse=1 the status has to report a failure
#ifndef ATLAS_V79_LISTS_TEST_CUH
#define ATLAS_V79_LISTS_TEST_CUH
#include "bench79.cuh"

#include <fstream>

static int runLists(const std::string& line, cudaStream_t stream)
{
    const Options o(line);
    const auto    t0 = std::chrono::steady_clock::now();
    const Mix     m(o);
    const double  rin = double(float(o.num("rin", 1.28)));
    lists::Layout y;
    const int     shared = o.whole("shared", 99840), sms = o.whole("sms", 48);
    y.threads = lists::rowThreadsFor(shared), y.other = o.whole("weight", 16), y.groupRows = o.whole("rows", 32), y.slotStride = lists::slotsFor(shared);
    y.rawStride = o.whole("raw", -1) >= 0 ? o.whole("raw", -1) : std::min(y.slotStride, ((shared - 1040 - 8 * std::min(m.types, 32) * std::min(m.types, 32)) / 16 - y.slotStride) & ~15);
    y.nBricks = o.whole("bricks", 0) > 0 ? std::max(1, int(o.num("bricks", 1) * sms)) : lists::bricksFor(m.p, sms, y.other);
    lists::Builder b(m.p, rin, y);
    Dev<uint4>     orig, slot;
    Dev<double>    box;
    box.up({ m.box.a, m.box.b, m.box.c }, stream);
    int fails = 0;
    std::printf("%s\n  %d beads, box %.2f %.2f %.2f tilt %.3f %.3f %.3f, %zu exclusions, %d bricks (%d x %d strips), %d threads, room for %d slots, %d raw, %d rows\n", line.c_str(), m.n(), m.box.a, m.box.b, m.box.c, m.box.xy,
                m.box.xz, m.box.yz, m.exclAtoms.size(), y.nBricks, b.g.nx / 2, b.g.ny / 2, y.threads, y.slotStride, y.rawStride, y.groupRows);
    for (const double move : { 0.0, o.num("move", 0.08) })
    {
        const auto at0 = m.moved(0, 0), at = m.moved(move, 5);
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
            std::printf("  move %.2f nm: status 0x%x %s (%.0f s)\n", move, status, ok ? "as expected" : "FAIL", sec), fails += !ok;
            continue;
        }
        const Verdict r = decode(m, b, at, rin, stream);
        const PairSet s = pairsWithin(m, at, rin);
        int           wrong = 0, first = -1;
        for (int i = 0; i < m.n(); ++i) if (!(r.of[size_t(i)] == s.of[size_t(i)])) ++wrong, first = first < 0 ? i : first;
        const bool ok = perm && !wrong && !r.bad && !s.twice && r.far < 1e-4;
        fails += !ok;
        std::printf("  move %.2f nm: %s  %lld pairs, %d beads with other partners%s, %lld wrong entries %s, %lld beyond the radius (by %.1e nm at most); most: %d partners, %d slots, %d raw, %d rows, %d exclusive, %d groups; %.1f rows a group, %.0f %% of the entries used, %.0f %% pure water (%.0f s)\n",
                    move, ok ? "PASS" : "FAIL", s.all, wrong, first < 0 ? "" : (" (first: " + std::to_string(first) + ")").c_str(), r.bad, r.why.c_str(), r.extra, r.far, r.partnersMax, r.slotMax, r.rawMax, r.rowsMax, r.exclusiveMax,
                    r.groupsMax, r.rows, 100 * r.use, 100.0 * double(r.pureRows) / double(std::max(1ll, r.groups)), sec);
        std::fflush(stdout);
    }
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
