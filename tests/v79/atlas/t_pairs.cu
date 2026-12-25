// Plans, lists and forces of atlas_v79_pairs.cuh as the step loop uses them, against FP64 sums over all pairs.
//   t_pairs CASES [name part]   or   t_pairs - "name key=value ..."   or   t_pairs lists ...: the lists alone, see lists79.cuh
// Options beside those of bench79.cuh and forces79.cuh: sms shared arch (the card that is planned for, that of the test or 48 101376 89 on a CPU)
//   trials (origins that a plan tries, 13, or 2 on a CPU)
//   tpr=FILE (a run input instead of a mixture)   room=1 (Room of everything)   move=0.06 (nm rms per axis between order and lists)   drift=0.9 (part of the buffer that beads use up after the lists)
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

int run(const std::string& line)
{
    Options o(line);
    o.v.emplace("apart", "0.42");
    const auto    t0    = std::chrono::steady_clock::now();
    const auto    since = [&t0] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    const auto    file = o.text("tpr", "") != "" ? std::make_unique<System>(systemOfTpr(o)) : nullptr;
    const auto    mix  = file ? std::make_unique<Mix>(*file) : std::make_unique<Mix>(o);
    const Mix&    m    = *mix;
    const System  s    = file ? *file : systemOf(m, o);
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
