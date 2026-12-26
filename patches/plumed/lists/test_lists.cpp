// PLUMED's neighbor list with the patch against the original one, entry by entry: random boxes, rectangular and tilted, positions far outside of the box, one group and two,
// cutoffs up to the thickness of the box. run.sh builds and starts it. ORION, 2026-12-25
#include "tools/NeighborList.h"
#include "NeighborListOld.h"
#ifndef NEW
#define NEW NeighborList // the one in the installed library
#else
#include "NeighborListNew.h"
#endif
#include "tools/Pbc.h"
#include "tools/Communicator.h"
#include "tools/OpenMP.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <algorithm>
using namespace PLMD;
int main(int argc, char** argv)
{
    const int cases = argc > 1 ? atoi(argv[1]) : 200;
    std::mt19937_64 gen(argc > 2 ? atoi(argv[2]) : 1);
    std::uniform_real_distribution<double> uni(0, 1);
    Communicator comm;
    double gain = 0;
    long pairs = 0; int bad = 0, shuffled = 0, tilted = 0, single = 0, thin = 0;
    for (int n = 0; n < cases; ++n)
    {
        const bool big = n == 0, two = big || uni(gen) < 0.6, tilt = !big && uni(gen) < 0.5;
        const unsigned n0 = big ? 495 : 100 + unsigned(uni(gen) * 900), n1 = big ? 16500 : 300 + unsigned(uni(gen) * 2500);
        Tensor box;
        for (int k = 0; k < 3; ++k) box[k][k] = big ? (k == 2 ? 48.0 : 24.0) : 3.0 + 9.0 * uni(gen);
        if (tilt) { box[1][0] = box[0][0] * (uni(gen) - 0.5); box[2][0] = box[0][0] * (uni(gen) - 0.5); box[2][1] = box[1][1] * (uni(gen) - 0.5); }
        if (tilt && uni(gen) < 0.3) for (int k = 0; k < 3; ++k) { const double keep = box[k][0]; box[k][0] = box[k][2], box[k][2] = keep; } // an unusual orientation
        Pbc pbc; pbc.setBox(box);
        const double cutoff = big ? 1.5 : (uni(gen) < 0.2 ? 2.0 + 4.0 * uni(gen) : 0.4 + 1.4 * uni(gen));
        std::vector<Vector> x(two ? n0 + n1 : n0);
        const double far = uni(gen) < 0.3 ? 20.0 : 1.0;
        for (auto& r : x) { Vector s(uni(gen), uni(gen), uni(gen)); for (int k = 0; k < 3; ++k) s[k] = s[k] * far - (far > 1 ? 10 : 0) + (uni(gen) < 0.02 ? std::floor(s[k] * 3) : 0); if (uni(gen) < 0.02) s[int(uni(gen) * 3)] = 0.0; r = pbc.scaledToReal(s); }
        if (big) for (auto& r : x) r[2] = 0.35 * r[2];
        if (two && uni(gen) < 0.3) for (unsigned i = 0; i < std::min(n0, n1) / 2; ++i) x[n0 + i] = x[i]; // atoms in both groups
        std::vector<AtomNumber> a(n0), b(n1);
        for (unsigned i = 0; i < n0; ++i) a[i] = AtomNumber::index(3 * i + 7);
        for (unsigned i = 0; i < n1; ++i) b[i] = AtomNumber::index(uni(gen) < 0.1 && i < n0 ? 3 * i + 7 : 100000 + 2 * ((i * 7919u) % n1));
        const bool serial = false, alone = true, pair = false, periodic = true; const unsigned stride = 10; // the old list always with one thread
        std::unique_ptr<NeighborListOld> old(two ? new NeighborListOld(a, b, alone, pair, periodic, pbc, comm, cutoff, stride) : new NeighborListOld(a, alone, periodic, pbc, comm, cutoff, stride));
        std::unique_ptr<NEW> now(two ? new NEW(a, b, serial, pair, periodic, pbc, comm, cutoff, stride) : new NEW(a, serial, periodic, pbc, comm, cutoff, stride));
        double tOld = 1e9, tNew = 1e9;
        for (int k = 0; k < (big ? 3 : 1); ++k) // the best of three, for a busy machine
        {
            const auto t0 = std::chrono::steady_clock::now(); old->update(x);
            const auto t1 = std::chrono::steady_clock::now(); now->update(x);
            const auto t2 = std::chrono::steady_clock::now();
            tOld = std::min(tOld, std::chrono::duration<double>(t1 - t0).count()), tNew = std::min(tNew, std::chrono::duration<double>(t2 - t1).count());
        }
        const auto sec = [](auto d) { return std::chrono::duration<double>(d).count(); };
        bool same = old->size() == now->size();
        for (unsigned i = 0; same && i < old->size(); ++i) same = old->getClosePair(i) == now->getClosePair(i);
        bool order = true;
        if (!same && OpenMP::getNumThreads() > 1 && old->size() == now->size()) // where no grid is possible the old loop runs, whose order depends on the threads: the same pairs?
        {
            std::vector<std::pair<unsigned, unsigned>> p, q;
            for (unsigned i = 0; i < old->size(); ++i) p.push_back(old->getClosePair(i)), q.push_back(now->getClosePair(i));
            std::sort(p.begin(), p.end()), std::sort(q.begin(), q.end());
            same = p == q, order = false, ++shuffled;
        }
        const auto t3 = std::chrono::steady_clock::now(); const std::vector<AtomNumber> r0 = old->getReducedAtomList();
        const auto t4 = std::chrono::steady_clock::now(); const std::vector<AtomNumber> r1 = now->getReducedAtomList();
        const auto t5 = std::chrono::steady_clock::now();
        same = same && r0.size() == r1.size();
        for (unsigned i = 0; same && i < r0.size(); ++i) same = r0[i] == r1[i];
        for (unsigned i = 0; order && same && i < old->size(); ++i) same = old->getClosePair(i) == now->getClosePair(i);
        if (big) gain = tOld / tNew, printf("495 x 16500 beads, 1.5 nm: rebuild %.2f ms -> %.2f ms (one thread -> %u), renumbering %.2f ms -> %.2f ms, %u pairs\n", 1e3 * tOld, 1e3 * tNew, OpenMP::getNumThreads(), 1e3 * sec(t4 - t3), 1e3 * sec(t5 - t4), old->size());
        pairs += old->size(); bad += !same; tilted += tilt; single += !two; thin += cutoff > 2.0;
        if (!same) printf("case %d: DIFFERENT (%s, %s, cutoff %.3f, %u against %u pairs)\n", n, two ? "two groups" : "one group", tilt ? "tilted" : "rectangular", cutoff, old->size(), now->size());
    }
    printf("%s: %d of %d cases with the same list, %ld pairs; %d in another order (only with several threads); %d tilted boxes, %d with one group, %d cutoffs above 2 nm\n", bad ? "FAIL" : "PASS", cases - bad, cases, pairs, shuffled, tilted, single, thin);
    if (gain < 4) printf("FAIL: the rebuild of a large list is only %.1f times as fast as the original one. Is the patch in this library?\n", gain);
    return bad != 0 || gain < 4;
}
