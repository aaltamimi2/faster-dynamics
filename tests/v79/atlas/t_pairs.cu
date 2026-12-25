// Plans, lists and forces of atlas_v79_pairs.cuh as the step loop uses them, against FP64 sums over all pairs.
//   t_pairs CASES [name part]   or   t_pairs - "name key=value ..."   or   t_pairs lists ...: the lists alone, see lists79.cuh
// Options beside those of bench79.cuh and forces79.cuh: sms shared arch (the card that is planned for, that of the test or 48 101376 89 on a CPU)
//   trials (origins that a plan tries, 13, or 2 on a CPU)   plant=1 (damages one table after the other and wants the flag for it)   rods=1 (constraints along the chains of a mixture)
//   tpr=FILE (a run input instead of a mixture)   room=1 (Room of everything)   move=0.06 (nm rms per axis between order and lists)   drift=0.9 (part of the buffer that beads use up after the lists)
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include "orion_v79_system.hpp"
#include "orion_v79_state.cuh"
#define private public // the planted errors are written into tables that belong to Pairs
#include "atlas_v79_pairs.cuh"
#undef private
#include "forces79.cuh"
#include "lists79.cuh"
#include "tpr79.cuh"

struct Bench // the arrays that belong to the loop
{
    Dev<float4>       f;
    Dev<uint4>        input, slot;
    Dev<int>          inputOfSlot, slotOfInput;
    Dev<double>       box;
    Dev<Accumulators> acc;
    State             st;
};

// Constraints along the chains of a mixture, each second bead left out if every = 2: so there are rods and longer ways.
void addRods(System& s)
{
    for (int i = 0; i + 1 < s.size(); ++i)
        for (int e = s.exclStart[size_t(i)]; e < s.exclStart[size_t(i) + 1]; ++e)
            if (s.exclBead[size_t(e)] == i + 1 && i % 7 != 3)
            {
                double r2 = 0;
                for (size_t d = 0; d < 3; ++d) { const double L = s.box.edge[d]; double t = double(s.x[size_t(i)][d]) - double(s.x[size_t(i) + 1][d]); t -= L * std::rint(t / L), r2 += t * t; }
                TermType y;
                y.kind = Kind::Constraint, y.p[0] = float(std::sqrt(r2));
                Term c;
                c.type = int(s.types.size()), c.a[0] = i, c.a[1] = i + 1;
                s.types.push_back(y), s.of(Kind::Constraint).push_back(c);
            }
}
// The marks of ChargedBeads against the shortest ways found in another way: every constraint is applied to all distances until nothing gets shorter.
int heldMarks(const System& s)
{
    const ChargedBeads q(s);
    int                held = 0, direct = 0, wrong = 0;
    std::map<int, std::vector<std::pair<int, double>>> next;
    for (const Term& t : s.of(Kind::Constraint)) { const double l = s.types[size_t(t.type)].p[0]; next[t.a[0]].push_back({ t.a[1], l }), next[t.a[1]].push_back({ t.a[0], l }); }
    for (const int2& ij : q.pairs)
    {
        const bool mark = ij.y < 0;
        const int  j    = mark ? ~ij.y : ij.y;
        std::map<int, double> way{ { ij.x, 0.0 } };
        for (bool more = true; more;)
        {
            more = false;
            const auto now = way;
            for (const auto& [b, d] : now)
                for (const auto& [c, l] : next[b]) if (d + l < 0.9 * double(s.el.rc) && (!way.count(c) || d + l < way[c])) way[c] = d + l, more = true;
        }
        bool one = false;
        for (const auto& [c, l] : next[ij.x]) one = one || c == j;
        held += mark, direct += mark && one, wrong += mark != (way.count(j) > 0);
    }
    std::printf("  %s marks: %zu excluded pairs of charges, constraints hold %d, %d of them over several, %d wrong marks\n", wrong ? "FAIL" : "PASS", q.pairs.size(), held, held - direct, wrong);
    return wrong != 0;
}

int run(const std::string& line)
{
    Options o(line);
    o.v.emplace("apart", "0.42");
    const auto    t0    = std::chrono::steady_clock::now();
    const auto    since = [&t0] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    const auto    file = o.text("tpr", "") != "" ? std::make_unique<System>(systemOfTpr(o)) : nullptr;
    const auto    mix  = file ? std::make_unique<Mix>(*file) : std::make_unique<Mix>(o);
    const Mix&    m    = *mix;
    System        sys  = file ? *file : systemOf(m, o);
    if (o.whole("rods", 0)) addRods(sys);
    const System& s    = sys;
    const int     n    = s.size();
    cudaStream_t  stream = nullptr;
    Card          card;
    card.arch = 89, card.sms = 48, card.sharedBytes = 101376, card.memory = std::size_t(1) << 34;
    int trials = 2;
#ifndef CUDA_ON_CPU
    cudaDeviceProp real;
    CK(cudaGetDeviceProperties(&real, 0));
    card.arch = real.major * 10 + real.minor, card.sms = real.multiProcessorCount, card.sharedBytes = int(real.sharedMemPerBlockOptin), trials = lists::Planner::kOrigins;
#endif
    card.arch = o.whole("arch", card.arch), card.sms = o.whole("sms", card.sms), card.sharedBytes = o.whole("shared", card.sharedBytes);
    Room room;
    room.lists = room.charges = room.box = float(o.num("room", 1));
    lists::Planner::origins() = o.whole("trials", trials);
    Frame frame;
    frame.box = s.box, frame.x = &s.x;
    const ChargePlan charge = chargePlanOf(s, o);
    std::printf("%s\n  %d beads in %.2f x %.2f x %.2f nm%s, %d types, %zu exclusions, %d charges\n", line.c_str(), n, s.box.edge[0], s.box.edge[1], s.box.edge[2], s.box.tilted() ? " (tilted)" : "", s.lj.nTypes, s.exclBead.size(),
                int(std::count_if(s.charge.begin(), s.charge.end(), [](float q) { return q != 0; })));
    PairPlan plan;
    try
    {
        plan = planPairs(s, frame, charge, card, room);
    }
    catch (const NoRoom& e)
    {
        const bool ok = o.whole("refuse", 0) != 0;
        std::printf("  no plan: %s: %s (%.0f s)\n", e.what(), ok ? "as expected" : "FAIL", since());
        return !ok;
    }
    if (file) mix->p.waterType = plan.waterType; // for the check of the lists
    Pairs pairs(s, plan);
    std::printf("  %s\n  %.0f MB, planned in %.0f s\n", pairs.path().c_str(), double(pairs.bytes()) / 1048576, since());

    Bench b;
    b.f.alloc(size_t(n)), b.inputOfSlot.alloc(size_t(n)), b.slotOfInput.alloc(size_t(n)), b.box.up({ s.box.edge[0], s.box.edge[1], s.box.edge[2] }, stream), b.acc.up({ Accumulators{} }, stream);
    b.st.n = n, b.st.f = b.f.d, b.st.box = b.box.d, b.st.tilt = s.box.tilt, b.st.tilted = s.box.tilted(), b.st.acc = b.acc.d, b.st.inputOfSlot = b.inputOfSlot.d, b.st.slotOfInput = b.slotOfInput.d;
    // Positions as the loop makes them: FP32 nm, then fractions
    const Packer       k = makePacker(s.box.edge.data(), s.box.tilt);
    std::vector<uint4> at(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
    {
        const float4 x = make_float4(s.x[size_t(i)][0], s.x[size_t(i)][1], s.x[size_t(i)][2], 0.0f);
        at[size_t(i)] = s.box.tilted() ? pack<true>(x, k) : pack<false>(x, k), at[size_t(i)].w = s.word[size_t(i)];
    }
    b.input.up(at, stream);
    Step search;
    search.search = search.renew = true;
    pairs.order(stream, b.input.d, b.st);
    const auto order = down(b.inputOfSlot.d, size_t(n), stream);
    // Every bead moves a little between the order and the lists, and again between the lists and the forces, by no more than half of the buffer.
    const auto load = [&](const std::vector<uint4>& v) {
        std::vector<uint4> w(v.size());
        for (size_t i = 0; i < w.size(); ++i) w[i] = v[size_t(order[i])];
        b.slot.up(w, stream), b.st.p = b.slot.d;
    };
    const double apart = o.num("apart", 0.42) - 0.02;
    at = m.jittered(at, o.num("move", 0.06), 0, 1, apart);
    load(at);
    pairs.rows(stream, b.st, search);
    int listFail = 0;
    const auto used = pairs.limits();
    if (const uint32_t flags = down(b.acc.d, 1, stream)[0].flags) std::printf("  FAIL flags after the lists 0x%x\n", flags), listFail = 1;
    if (!s.charge.empty() && !s.of(Kind::Constraint).empty()) listFail += heldMarks(s);
    if (pairs.beads())
    {
        const double  radius = double(plan.radius);
        const Verdict v      = decode(m, *pairs.beads(), at, radius, stream, nullptr, order);
        const PairSet w      = pairsWithin(m, at, radius);
        int           wrong  = 0;
        for (int i = 0; i < n; ++i) wrong += !(v.of[size_t(i)] == w.of[size_t(i)]);
        listFail = wrong || v.bad || w.twice;
        std::printf("  %s lists: %lld pairs, %d beads with other partners, %lld wrong entries %s; %d partners at most, %d groups\n", listFail ? "FAIL" : "PASS", w.all, wrong, v.bad, v.why.c_str(), v.partnersMax, v.groupsMax);
    }
    const double buffer = plan.direct ? 0.2 : std::min(double(plan.radius) - double(s.lj.rc), plan.charges.nBricks ? double(plan.chargeRadius) - charge.rc : 1e9);
    at = m.jittered(at, 0, 0.5 * buffer * o.num("drift", 0.9), 2, apart);
    load(at);
    const Terms ref  = exact(m, s, charge, at);
    double      rms  = 0, virial = 0;
    int         fail = listFail;
    for (const V3& f : ref.f) rms += f.dot(f) / n;
    rms = std::sqrt(rms);
    for (const double w : ref.w) virial = std::max(virial, std::abs(w));
    std::vector<float4> first;
    const char* const   names[] = { "force", "planar", "virial", "energy" };
    for (int mode = 0; mode < 4; ++mode)
    {
        Step q;
        q.couple.pressure = mode > 0, q.couple.planar = mode == 1, q.energies = mode == 3;
        b.acc.up({ Accumulators{} }, stream);
        const auto dirt = std::vector<float4>(size_t(n), make_float4(1e9f, 1e9f, 1e9f, 0.0f)); // the first launch has to overwrite all of this
        b.f.up(dirt, stream), b.st.f = b.f.d, b.st.acc = b.acc.d;
        pairs.forces(stream, b.st, q);
        const auto         f = down(b.f.d, size_t(n), stream);
        const Accumulators a = down(b.acc.d, 1, stream)[0];
        double             e2 = 0, worst = 0, over = 0, e2close = 0; // over: largest error in units of what is allowed for that bead
        int                who = -1, atEdge = 0;                     // atEdge: beads that would fail without what a pair at a cutoff is allowed
        for (int i = 0; i < n; ++i)
        {
            const V3     g = V3{ double(f[size_t(i)].x), double(f[size_t(i)].y), double(f[size_t(i)].z) } - ref.f[size_t(order[size_t(i)])];
            const double d = std::sqrt(g.dot(g));
            const double part = ref.parts[size_t(order[size_t(i)])], edge = ref.edge[size_t(order[size_t(i)])], most = o.num("most", 4e-5) * rms + o.num("close", 2e-5) * part, share = d / (most + 1.1 * edge);
            e2 += d * d / n, e2close += part * part * 36e-12 / n + (d > most ? edge * edge / n : 0), atEdge += d > most && share <= 1;
            if (!(share <= over)) over = share;
            if (!(d <= worst)) worst = d, who = order[size_t(i)];
        }
        const double relative = std::sqrt(e2) / rms, largest = worst / rms;
        double       vir      = 0;
        const auto*  w        = a.sums.virialForces;
        if (mode == 1) vir = std::max(std::abs(w[0] - ref.w[0] - ref.w[1]), std::abs(w[2] - ref.w[2]));
        for (int d = 0; mode > 1 && d < 6; ++d) vir = std::max(vir, std::abs(w[d] - ref.w[d]));
        const double bar = vir * 2 / 3 * 16.6054 / (s.box.edge[0] * s.box.edge[1] * s.box.edge[2]);
        const double scale = ref.size + 1 + 10 * std::sqrt(ref.square), eLj = mode == 3 ? std::abs(a.energy[kEnLjSr] - ref.lj) : 0, eSr = mode == 3 ? std::abs(a.energy[kEnCoulSr] - ref.coulSr) : 0,
                     eRec = mode == 3 ? std::abs(a.energy[kEnCoulRecip] - ref.coulRecip) : 0;
        const bool   ok = e2 < std::pow(o.num("rms", 2e-6) * rms, 2) + e2close && over < 1 && bar < o.num("bar", 0.05) && eLj < 2e-7 * scale && eSr < 2e-7 * scale && eRec < 2e-7 * scale && a.flags == (ref.far ? uint32_t(kWarnExcluded) : 0u);
        fail += !ok;
        std::printf("  %s %-6s force error %.1e rms, %.1e at most (bead %d, |f| rms %.0f, its pair forces %.0f, %.2f of the limit); virial %.4f bar", ok ? "PASS" : "FAIL", names[mode], relative, largest, who, rms,
                    who < 0 ? 0.0 : ref.parts[size_t(who)], over, bar);
        if (atEdge) std::printf("; %d beads with a pair at the cutoff", atEdge);
        if (mode == 3) std::printf("; sum of all |energies| %.0f, LJ %.3f (%.1e), Coulomb (SR) %.4f (%+.1e), rest %.4f (%+.1e)", ref.size, ref.lj, a.energy[kEnLjSr] - ref.lj, ref.coulSr, a.energy[kEnCoulSr] - ref.coulSr, ref.coulRecip, a.energy[kEnCoulRecip] - ref.coulRecip);
        std::printf("%s\n", a.flags ? (" flags " + std::to_string(a.flags)).c_str() : "");
        std::fflush(stdout);
    }
    // One damaged table after the other: each has to raise kOrder, and nothing may without damage.
    if (o.whole("plant", 0) && pairs.nQ_ > 0)
    {
        const auto word = [&](const void* at, size_t i, const std::function<uint32_t(uint32_t)>& change) { // -> the old value
            uint32_t v, w; CK(cudaMemcpy(&v, static_cast<const uint32_t*>(at) + i, 4, cudaMemcpyDeviceToHost)); w = change(v); CK(cudaMemcpy(const_cast<uint32_t*>(static_cast<const uint32_t*>(at)) + i, &w, 4, cudaMemcpyHostToDevice)); return v;
        };
        uint32_t   before   = 0; // flags that are there already
        const auto flagsNow = [&](bool forces) {
            Accumulators a0{};
            a0.flags = before, b.acc.up({ a0 }, stream), b.st.acc = b.acc.d;
            pairs.rows(stream, b.st, search); Step q;
            if (forces) pairs.forces(stream, b.st, q);
            return down(b.acc.d, 1, stream)[0].flags;
        };
        const uint32_t usual = ref.far ? uint32_t(kWarnExcluded) : 0u;
        const auto     tryOne = [&](const char* name, bool expected, const std::function<std::function<void()>()>& damage, bool forces = true) {
            const auto     repair = damage();
            const uint32_t with   = flagsNow(forces);
            repair(), before = 0;
            const uint32_t after = flagsNow(true);
            const bool     ok    = ((with & kOrder) != 0) == expected && after == usual;
            std::printf("  %s planted %-34s flags 0x%x, repaired 0x%x\n", ok ? "PASS" : "FAIL", name, with, after), fail += !ok;
            std::fflush(stdout);
        };
        const auto swap = [&](const int* at, size_t i, size_t j) { const uint32_t a = word(at, i, [](uint32_t v) { return v; }), c = word(at, j, [a](uint32_t) { return a; }); word(at, i, [c](uint32_t) { return c; }); };
        const size_t half = size_t(pairs.nQ_) / 2;
        if (pairs.charges_)
        {
            const auto& t = pairs.charges_->s;
            const std::vector<std::pair<const char*, const int*>> tables{ { "own, two entries swapped", pairs.own_ }, { "slotToOrig, two entries swapped", t.slotToOrig }, { "origToSlot, two entries swapped", t.origToSlot }, { "beadOf, two entries swapped", pairs.beadOf_ } };
            for (const auto& [name, at] : tables) tryOne(name, true, [&, at = at] { swap(at, 3, half); return [&, at] { swap(at, 3, half); }; });
            tryOne("own, an impossible slot (lists only)", true, [&] { const uint32_t v = word(pairs.own_, 5, [](uint32_t) { return 0x7fffff00u; }); return [&, v] { word(pairs.own_, 5, [v](uint32_t) { return v; }); }; }, false); // the force kernel would read there: on a card the run ends
            tryOne("one charge, one bit", true, [&] { const size_t at = size_t(word(pairs.beadOf_, half, [](uint32_t v) { return v; })); word(pairs.chargeOfInput_, at, [](uint32_t v) { return v ^ 1u; }); return [&, at] { word(pairs.chargeOfInput_, at, [](uint32_t v) { return v ^ 1u; }); }; });
            tryOne("slotOfInput of one charge", true, [&] { const size_t at = size_t(word(pairs.beadOf_, half, [](uint32_t v) { return v; })); const uint32_t v = word(b.slotOfInput.d, at, [n](uint32_t w) { return (w + 1u) % uint32_t(n); }); return [&, at, v] { word(b.slotOfInput.d, at, [v](uint32_t) { return v; }); }; });
        }
        else tryOne("own without lists, two swapped", true, [&] { swap(pairs.own_, 3, half); return [&] { swap(pairs.own_, 3, half); }; });
        // After a full list the order may be anything, and that is no damage.
        for (const uint32_t f : { uint32_t(kRoomLists), uint32_t(kRoomCharges) }) tryOne(f == kRoomLists ? "own swapped after kRoomLists" : "own swapped after kRoomCharges", false, [&, f] { before = f, swap(pairs.own_, 3, half); return [&] { swap(pairs.own_, 3, half); }; });
        // A new order hides the damage of a table that it is made from, but not this one.
        const auto again = [&] { pairs.order(stream, b.input.d, b.st); const auto now = down(b.inputOfSlot.d, size_t(n), stream); std::vector<uint4> w(at.size()); for (size_t i = 0; i < w.size(); ++i) w[i] = at[size_t(now[i])]; b.slot.up(w, stream), b.st.p = b.slot.d; };
        b.input.up(at, stream);
        tryOne("beadOf, two swapped before the order", true, [&] { swap(pairs.beadOf_, 3, half), again(); return [&] { swap(pairs.beadOf_, 3, half), again(); }; });
        tryOne("beadOf, a bead without a charge", true, [&] {
            size_t e = 0; while (e < size_t(n) && s.charge[e] != 0.0f) ++e;
            const uint32_t v = word(pairs.beadOf_, half, [e](uint32_t) { return uint32_t(e); }); again();
            return [&, v] { word(pairs.beadOf_, half, [v](uint32_t) { return v; }), again(); };
        });
        // The partner of a held pair becomes a bead at least 2 nm away.
        const auto pairsNow = down(pairs.x_.pairs, size_t(pairs.x_.n), stream);
        size_t     which = pairsNow.size();
        for (size_t e = 0; e < pairsNow.size(); ++e) if (pairsNow[e].y < 0) which = e;
        if (which < pairsNow.size())
        {
            const uint4 a = at[size_t(pairsNow[which].x)];
            int         other = -1;
            for (int i = 0; i < n && other < 0; ++i)
            {
                double least = 1e9; // along one edge alone is enough in an upright box
                for (int d = 0; d < 3; ++d) { const uint32_t u = d == 0 ? a.x - at[size_t(i)].x : d == 1 ? a.y - at[size_t(i)].y : a.z - at[size_t(i)].z; const double t = std::abs(double(int32_t(u))) * 0x1p-32 * s.box.edge[size_t(d)]; least = d ? std::max(least, t) : t; }
                if (least > double(s.el.rc) + 0.3 && !s.box.tilted()) other = i;
            }
            const size_t at2 = 2 * which + 1;
            if (other >= 0) tryOne("partner of a held pair", true, [&] { const uint32_t v = word(pairs.x_.pairs, at2, [other](uint32_t) { return ~uint32_t(other); }); return [&, v] { word(pairs.x_.pairs, at2, [v](uint32_t) { return v; }); }; });
            if (other >= 0) tryOne("held pair after kRoomLists", false, [&] { before = kRoomLists; const uint32_t v = word(pairs.x_.pairs, at2, [other](uint32_t) { return ~uint32_t(other); }); return [&, v] { word(pairs.x_.pairs, at2, [v](uint32_t) { return v; }); }; });
            if (other >= 0) tryOne("the same pair, not held: a warning", false, [&] { const uint32_t v = word(pairs.x_.pairs, at2, [other](uint32_t) { return uint32_t(other); }); return [&, v] { word(pairs.x_.pairs, at2, [v](uint32_t) { return v; }); }; });
        }
        else std::printf("  no held pair of charges in this system\n");
    }
    // Order, lists and forces once more: a restart needs the same bits, on a card too.
#ifdef CUDA_ON_CPU
    const int again = o.whole("again", 0);
#else
    const int again = o.whole("again", 3);
#endif
    std::vector<float4> f0;
    Accumulators        a0;
    int                 differ = 0;
    for (int r = 0; r <= again && again > 0; ++r)
    {
        b.input.up(at, stream), pairs.order(stream, b.input.d, b.st);
        const auto         o2 = down(b.inputOfSlot.d, size_t(n), stream);
        std::vector<uint4> w(at.size());
        for (size_t i = 0; i < w.size(); ++i) w[i] = at[size_t(o2[i])];
        b.slot.up(w, stream), b.st.p = b.slot.d, b.acc.up({ Accumulators{} }, stream), b.st.acc = b.acc.d;
        pairs.rows(stream, b.st, search);
        Step q;
        q.couple.pressure = q.energies = true;
        pairs.forces(stream, b.st, q);
        const auto         f = down(b.f.d, size_t(n), stream);
        const Accumulators a = down(b.acc.d, 1, stream)[0];
        std::vector<float4> in(f.size()); // by input number
        for (size_t i = 0; i < f.size(); ++i) in[size_t(o2[i])] = f[i];
        if (r == 0) f0 = in, a0 = a;
        else differ += std::memcmp(f0.data(), in.data(), f0.size() * sizeof(float4)) != 0 || std::memcmp(a0.energy, a.energy, sizeof a.energy) != 0
                       || std::memcmp(a0.sums.virialForces, a.sums.virialForces, sizeof a.sums.virialForces) != 0;
    }
    if (again > 0) std::printf("  %s same bits in %d repeats\n", differ ? "FAIL" : "PASS", again), fail += differ != 0;
    std::printf("  used:");
    for (const Limit& l : used) std::printf(" %s %d of %d;", l.name, l.fill, l.limit);
    std::printf(" %.0f s\n", since());
    return fail;
}

int main(int argc, char** argv)
{
    if (argc > 1 && std::string(argv[1]) == "lists") return listsMain(argc - 1, argv + 1);
    std::vector<std::string> cases;
    if (argc > 2 && std::string(argv[1]) == "-") cases.assign(argv + 2, argv + argc);
    else if (argc > 1)
    {
        std::ifstream in(argv[1]);
        for (std::string l; std::getline(in, l);)
            if (!l.empty() && l[0] != '#' && (argc < 3 || l.substr(0, l.find(' ')).find(argv[2]) != std::string::npos)) cases.push_back(l);
    }
    int bad = 0;
    for (const auto& c : cases)
    {
        int f = 1;
        try { f = run(c); }
        catch (const std::exception& e) { std::printf("  FAIL %s\n", e.what()); }
        bad += f != 0;
        std::fflush(stdout);
    }
    std::printf("%zu of %zu cases right\n", cases.size() - size_t(bad), cases.size());
    return bad != 0;
}
