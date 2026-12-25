// Times of the pair forces on a card: planning, order, lists and forces. Only the flags are checked here, everything else in t_pairs.cu.
//   t_time CASES [name part]   or   t_time - "name key=value ..."     keys: see bench79.cuh and forces79.cuh; reps=200
//   pairs=bricks|all charges=bricks|all table=wide: the switches GMX5X_PAIRS, GMX5X_CHARGES and GMX5X_TABLE for this case alone; again=1: plan once more and compare
// All times are those of launches in a graph, as in the step loop.
#include "clock79.cuh"
#include "forces79.cuh"
#include "old79.cuh"

#include <fstream>

// Excluded pairs of charges beyond the cutoff of the run input, which stock would leave out: with Ewald the engine has to warn of them. In the mixtures the last
// molecules are made of the beads that were left over, so some are long.
int farPairs(const Mix& m, const System& s, const std::vector<uint4>& at)
{
    int many = 0;
    if (s.charge.empty() || s.el.form != Coulomb::Ewald) return many;
    for (int i = 0; i < s.size(); ++i)
        for (int e = s.exclStart[size_t(i)]; e < s.exclStart[size_t(i) + 1]; ++e)
        {
            const int j = s.exclBead[size_t(e)];
            if (j <= i || s.charge[size_t(i)] == 0 || s.charge[size_t(j)] == 0) continue;
            const uint4 &a = at[size_t(i)], &b = at[size_t(j)];
            const V3     d = m.box.nm(kUnit * int(a.x - b.x), kUnit * int(a.y - b.y), kUnit * int(a.z - b.z));
            many += d.dot(d) >= double(s.el.rc) * double(s.el.rc);
        }
    return many;
}

int main(int argc, char** argv)
{
    std::vector<std::string> cases;
    if (argc > 2 && std::string(argv[1]) == "-") cases.assign(argv + 2, argv + argc);
    else if (argc > 1)
    {
        std::ifstream in(argv[1]);
        for (std::string l; std::getline(in, l);)
            if (!l.empty() && l[0] != '#' && (argc < 3 || l.substr(0, l.find(' ')).find(argv[2]) != std::string::npos)) cases.push_back(l);
    }
    cudaDeviceProp card;
    CK(cudaGetDeviceProperties(&card, 0));
    Card c;
    c.arch = card.major * 10 + card.minor, c.sms = card.multiProcessorCount, c.sharedBytes = int(card.sharedMemPerBlockOptin), c.memory = card.totalGlobalMem;
    std::printf("%s, sm_%d, %d SMs, %d bytes of shared memory\n%-12s %9s %6s %7s %5s %5s | %7s %7s %7s %7s | %7s %8s | %s\n", card.name, c.arch, c.sms, c.sharedBytes, "case", "beads", "types", "charged", "renew", "search",
                "force", "planar", "virial", "energy", "lists", "order", "us; planning, memory, plan");
    int bad = 0;
    for (const auto& line : cases)
        try
        {
            const Options o(line);
            const Mix     m(o);
            const System  s = systemOf(m, o);
            const int     n = s.size(), reps = o.whole("reps", n > 200000 ? 40 : 200);
            for (const auto& [key, name] : { std::pair("pairs", "GMX5X_PAIRS"), std::pair("charges", "GMX5X_CHARGES"), std::pair("table", "GMX5X_TABLE") })
                if (const auto way = o.text(key, ""); way != "") setenv(name, way.c_str(), 1);
                else unsetenv(name);
            Frame         frame;
            frame.box = s.box, frame.x = &s.x;
            const auto     t0   = std::chrono::steady_clock::now();
            const PairPlan plan = planPairs(s, frame, chargePlanOf(s, o), c, Room{});
            if (o.text("old", "") != "") saveOld(s, o.text("old", "")), std::ofstream(o.text("old", "") + ".radius") << double(plan.radius) << "\n";
            const double   sec  = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            Pairs          pairs(s, plan);
            cudaStream_t   stream;
            CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            Dev<float4>       f{ size_t(n) };
            Dev<uint4>        input, slot;
            Dev<int>          to{ size_t(n) }, from{ size_t(n) };
            Dev<double>       box;
            Dev<Accumulators> acc;
            box.up({ s.box.edge[0], s.box.edge[1], s.box.edge[2] }, stream), acc.up({ Accumulators{} }, stream);
            State st;
            st.n = n, st.f = f.d, st.box = box.d, st.tilt = s.box.tilt, st.tilted = s.box.tilted(), st.acc = acc.d, st.inputOfSlot = to.d, st.slotOfInput = from.d;
            const Packer       k = makePacker(s.box.edge.data(), s.box.tilt);
            std::vector<uint4> at(size_t(n), make_uint4(0, 0, 0, 0)), w;
            for (int i = 0; i < n; ++i)
            {
                const float4 x = make_float4(s.x[size_t(i)][0], s.x[size_t(i)][1], s.x[size_t(i)][2], 0.0f);
                at[size_t(i)] = s.box.tilted() ? pack<true>(x, k) : pack<false>(x, k), at[size_t(i)].w = s.word[size_t(i)];
            }
            input.up(at, stream);
            Step search;
            search.search = search.renew = true;
            const auto time = [&](auto&& launch, int many) { return inGraph(launch, many, stream); };
            const double order = time([&] { pairs.order(stream, input.d, st); }, reps / 4 + 1);
            const auto   place = down(to.d, size_t(n), stream);
            for (int i = 0; i < n; ++i) w.push_back(at[size_t(place[size_t(i)])]);
            slot.up(w, stream), st.p = slot.d;
            const double rows = time([&] { pairs.rows(stream, st, search); }, reps / 4 + 1);
            double       forces[4];
            for (int mode = 0; mode < 4; ++mode)
            {
                Step q;
                q.couple.pressure = mode > 0, q.couple.planar = mode == 1, q.energies = mode == 3;
                forces[mode] = time([&] { pairs.forces(stream, st, q); }, reps);
            }
            const uint32_t flags = down(acc.d, 1, stream)[0].flags;
            const int      far   = farPairs(m, s, at);
            const bool     right = flags == (far > 0 ? uint32_t(kWarnExcluded) : 0u);
            std::printf("%-12s %9d %6d %7d %5d %5d | %7.2f %7.2f %7.2f %7.2f | %7.2f %8.2f | %.2f s, %.0f MB, %s%s\n", line.substr(0, line.find(' ')).c_str(), n, s.lj.nTypes,
                        int(std::count_if(s.charge.begin(), s.charge.end(), [](float q) { return q != 0; })), plan.renew, plan.search, forces[0], forces[1], forces[2], forces[3], rows, order, sec, double(pairs.bytes()) / 1048576,
                        pairs.path().c_str(), right ? far > 0 ? (" (" + std::to_string(far) + " excluded pairs of charges beyond the cutoff, and the warning is there)").c_str() : "" : (" FAIL flags " + std::to_string(flags) + ", excluded pairs beyond the cutoff: " + std::to_string(far)).c_str());
            std::fflush(stdout);
            bad += !right;
            CK(cudaStreamDestroy(stream));
        }
        catch (const std::exception& e)
        {
            std::printf("%s: FAIL %s\n", line.c_str(), e.what()), ++bad;
        }
    return bad != 0;
}
