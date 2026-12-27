// Two orders of the same lists, and all pairs of the charges with 1 to 8 blocks for a row, taking turns inside one program: the clock of a card that is held by its power
// limit changes from run to run by up to 10 %, a ratio of neighbours doesn't notice.
//   chains: warp w of the force kernel works off groups w and w + 32 (now) or 2 w and 2 w + 1 (before). The rows are the same, moved on the host; so are the bits of the forces.
//   split:  forces between all pairs of the charges, Ewald, in `k` blocks for 32 charges
//   half:   the same as planned, against each pair once in 1 to 16 pieces of 128 threads for 32 charges (HalfWork), without the excluded pairs
//   t_turns CASES [name part]   or   t_turns - "name tpr=FILE part=chains"      keys: rounds=40 reps=200, those of a mixture, ask=bricks (GMX5X_CHARGES for the plan)
#include "bench79.cuh"
#define private public // the arguments of the kernels belong to Pairs
#include "atlas_v79_pairs.cuh"
#undef private
#include "clock79.cuh"
#include "forces79.cuh"
#include "tpr79.cuh"

#include <cstdlib>
#include <fstream>
#include <functional>

// Graphs of `reps` launches each, one after the other, forth and back. us per launch, [way][round]
static std::vector<std::vector<double>> turns(const std::vector<std::function<void()>>& ways, int reps, int rounds, cudaStream_t stream)
{
    std::vector<cudaGraphExec_t> graphs;
    for (const auto& launch : ways)
    {
        cudaGraph_t     g{};
        cudaGraphExec_t e{};
        launch();
        CK(cudaStreamSynchronize(stream));
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int q = 0; q < reps; ++q) launch();
        CK(cudaStreamEndCapture(stream, &g));
        CK(cudaGraphInstantiate(&e, g, 0));
        CK(cudaGraphLaunch(e, stream)); // uploads it
        CK(cudaStreamSynchronize(stream));
        CK(cudaGraphDestroy(g));
        graphs.push_back(e);
    }
    std::vector<std::vector<double>> t(ways.size());
    for (int r = 0; r < rounds; ++r)
        for (size_t q = 0; q < ways.size(); ++q)
        {
            const size_t w    = r & 1 ? ways.size() - 1 - q : q;
            const auto   from = std::chrono::steady_clock::now();
            CK(cudaGraphLaunch(graphs[w], stream));
            CK(cudaStreamSynchronize(stream));
            t[w].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - from).count() / reps);
        }
    for (const cudaGraphExec_t e : graphs) CK(cudaGraphExecDestroy(e));
    return t;
}
static double middle(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]); }
// Median of the ratios to the first way in the same round, and its standard error
static std::array<double, 2> against(const std::vector<double>& a, const std::vector<double>& b)
{
    std::vector<double> r, far;
    for (size_t i = 0; i < a.size(); ++i) r.push_back(b[i] / a[i]);
    const double m = middle(r);
    for (const double x : r) far.push_back(std::abs(x - m));
    return { m, 1.2533 * 1.4826 * middle(far) / std::sqrt(double(r.size())) };
}
static unsigned long long bitsOf(const std::vector<float4>& f)
{
    unsigned long long h = 1469598103934665603ull;
    for (const float4& v : f)
        for (size_t c = 0; c < 12; ++c) h = (h ^ reinterpret_cast<const unsigned char*>(&v)[c]) * 1099511628211ull;
    return h;
}
// Gives every warp two neighbouring groups instead of w and w + 32: the same groups with the same rows. Returns the longest chain of rows, now and before, and the most groups.
static std::array<int, 3> asBefore(const lists::Builder& b, cudaStream_t stream)
{
    const size_t nB = size_t(b.g.nBrick), each = size_t(b.k.groupRows), all = nB * 64 * each * 64;
    const auto   meta = down(const_cast<int4*>(b.k.meta), nB * 32, stream);
    const auto   from = down(const_cast<uint32_t*>(b.k.words), all, stream);
    std::vector<uint32_t> to(all, 0u);
    std::vector<int4>     out(nB * 32, make_int4(0, 0, 0, 0));
    const auto            rows = [](int code) { return 1 + (code & 255) + ((code >> 8) & 255); };
    std::array<int, 3>    most{ 0, 0, 0 };
    for (size_t k = 0; k < nB; ++k)
    {
        struct Group { size_t at; int code; };
        std::vector<Group> low, high;
        for (size_t w = 0; w < 32; ++w)
        {
            const int4 m = meta[k * 32 + w];
            if (m.y) low.push_back({ size_t(m.x), m.y });
            if (m.y && m.z) high.push_back({ size_t(m.x) + size_t(rows(m.y)) * 64, m.z });
            most[0] = std::max(most[0], (m.y ? rows(m.y) : 0) + (m.y && m.z ? rows(m.z) : 0));
        }
        low.insert(low.end(), high.begin(), high.end());
        most[2] = std::max(most[2], int(low.size()));
        for (size_t g = 0; g < low.size(); ++g)
        {
            const size_t w = g / 2, edge = ((k * 32 + w) * 2 + 1) * each, start = g & 1 ? edge : edge - size_t(rows(low[g].code));
            std::copy_n(from.begin() + std::ptrdiff_t(low[g].at), size_t(rows(low[g].code)) * 64, to.begin() + std::ptrdiff_t(start * 64));
            int4& m = out[k * 32 + w];
            if (g & 1) m.z = low[g].code;
            else m.x = int(start * 64), m.y = low[g].code;
        }
        for (size_t w = 0; w < 32; ++w) most[1] = std::max(most[1], (out[k * 32 + w].y ? rows(out[k * 32 + w].y) : 0) + (out[k * 32 + w].z ? rows(out[k * 32 + w].z) : 0));
    }
    CK(cudaMemcpy(b.k.words, to.data(), to.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.k.meta, out.data(), out.size() * sizeof(int4), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
    return most;
}
// The pair forces of one frame, ready to be launched
struct Side
{
    System              s;
    PairPlan            plan;
    Pairs               pairs;
    Dev<float4>         f;
    Dev<uint4>          input, slot;
    Dev<int>            to, from;
    Dev<double>         box;
    Dev<Accumulators>   acc;
    State               st;
    Side(const System& t, const PairPlan& p, cudaStream_t stream) : s(t), plan(p), pairs(s, plan), f(size_t(t.size())), to(size_t(t.size())), from(size_t(t.size()))
    {
        const int n = s.size();
        Frame     frame;
        frame.box = s.box, frame.x = &s.x;
        box.up({ s.box.edge[0], s.box.edge[1], s.box.edge[2] }, stream), acc.up({ Accumulators{} }, stream);
        st.n = n, st.f = f.d, st.box = box.d, st.tilt = s.box.tilt, st.tilted = s.box.tilted(), st.acc = acc.d, st.inputOfSlot = to.d, st.slotOfInput = from.d;
        const lists::Points h = pointsOf(s, frame);
        input.up(h.at, stream);
        pairs.order(stream, input.d, st);
        const auto         place = down(to.d, size_t(n), stream);
        std::vector<uint4> w;
        for (int i = 0; i < n; ++i) w.push_back(h.at[size_t(place[size_t(i)])]);
        slot.up(w, stream), st.p = slot.d;
        Step k;
        k.renew = k.renewCharges = true;
        pairs.rows(stream, st, k);
        CK(cudaStreamSynchronize(stream));
    }
    void     forces(cudaStream_t stream) { pairs.forces(stream, st, Step{}); }
    uint32_t flags(cudaStream_t stream) const { return down(acc.d, 1, stream)[0].flags & ~uint32_t(kWarnExcluded); }
    std::vector<float4> once(cudaStream_t stream)
    {
        forces(stream);
        CK(cudaStreamSynchronize(stream));
        return down(f.d, size_t(st.n), stream);
    }
};

__global__ void __launch_bounds__(128, 4) halfKernel(const nb::HalfWork<> w) { w.run(blockIdx.x); }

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
    std::printf("%s, sm_%d, %d SMs, times in us; ratios to the first way of the same round, with standard error; `again` is the first way once more\n", card.name, c.arch, c.sms);
    int bad = 0;
    for (const auto& line : cases)
        try
        {
            const Options     o(line);
            const std::string name = line.substr(0, line.find(' ')), ask = o.text("ask", ""), part = o.text("part", "chains");
            if (ask.empty()) unsetenv("GMX5X_CHARGES");
            else setenv("GMX5X_CHARGES", ask.c_str(), 1);
            System s = o.text("tpr", "") != "" ? systemOfTpr(o) : systemOf(Mix(o), o);
            const int rounds = o.whole("rounds", 40), reps = o.whole("reps", s.size() > 200000 ? 40 : 200);
            Frame     frame;
            frame.box = s.box, frame.x = &s.x;
            const PairPlan plan = planPairs(s, frame, chargePlanOf(s, o), c, Room{});
            cudaStream_t   stream;
            CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            const int nQ = int(std::count_if(s.charge.begin(), s.charge.end(), [](float q) { return q != 0; }));
            uint32_t  flags = 0;
            if (part == "split")
            {
                if (!plan.directCharges || plan.charge.form != Coulomb::Ewald) throw std::runtime_error("the plan has no all pairs with Ewald");
                Side                               a(s, plan, stream);
                std::vector<std::function<void()>> ways;
                std::vector<int>                   k;
                for (const int split : { 1, 1, 2, 3, 4, 5, 6, 8 })
                    if (32 * split <= nQ) k.push_back(split);
                for (const int split : k)
                    ways.push_back([&a, split, nQ, stream] {
                        nb::DirectArgs d = a.pairs.chargeWork(a.st).d;
                        d.split          = split;
                        const auto kernel = nb::directFor(nb::Ewald, nb::Force);
                        kernel<<<(nQ + 31) / 32 * split, nb::kThreads, nb::kDirectShared, stream>>>(d);
                    });
                const auto t = turns(ways, reps, rounds, stream);
                std::printf("%-10s split  %5d charges, the plan has %d:", name.c_str(), nQ, std::max(1, plan.charges.kx));
                for (size_t q = 0; q < k.size(); ++q)
                {
                    const auto r = against(t[0], t[q]);
                    if (q == 0) std::printf(" 1: %.2f", middle(t[0]));
                    else if (k[q] == 1) std::printf(", again %.3f +- %.3f", r[0], r[1]);
                    else std::printf(", %d: %.2f (%.3f)", k[q], middle(t[q]), r[0]);
                }
                std::printf("; expected");
                for (size_t q = 0; q < k.size(); ++q)
                    if (q == 0 || k[q] > 1) std::printf(" %d: %.0f", k[q], directCycles(nQ, c.sms, c.arch, k[q]));
                std::printf(" cycles\n");
                flags = a.flags(stream);
            }
            else if (part == "half")
            {
                if (!plan.directCharges || plan.charge.form != Coulomb::Ewald) throw std::runtime_error("the plan has no all pairs with Ewald");
                Side                               a(s, plan, stream);
                const int                          planned = std::max(1, plan.charges.kx);
                std::vector<std::function<void()>> ways;
                std::vector<std::string>           names;
                for (int again = 0; again < 2; ++again)
                    names.push_back("blocks " + std::to_string(planned)), ways.push_back([&a, planned, nQ, stream] {
                        nb::DirectArgs d = a.pairs.chargeWork(a.st).d;
                        d.split          = planned;
                        const auto kernel = nb::directFor(nb::Ewald, nb::Force);
                        kernel<<<(nQ + 31) / 32 * planned, nb::kThreads, nb::kDirectShared, stream>>>(d);
                    });
                ChargeTable    table; // as in the loop: the pieces add to it, and the last one gives the forces to the beads
                nb::HalfWork<> first = a.pairs.halfWork(a.st);
                table.fill(first, a.st, stream, true);
                const ewald::ChargeSums sums = first.sums;
                for (const int perRow : { 1, 2, 4, 8, 16 })
                    names.push_back("pieces " + std::to_string(perRow)), ways.push_back([&a, perRow, stream, sums] {
                        nb::HalfWork<> w = a.pairs.halfWork(a.st, perRow);
                        w.excluded     = 0;
                        w.sums         = sums;
                        halfKernel<<<w.blocks(), 128, 0, stream>>>(w);
                    });
                const auto t = turns(ways, reps, rounds, stream);
                std::printf("%-10s half   %5d charges, usually %d pieces:", name.c_str(), nQ, a.pairs.halfWork(a.st).perRow);
                for (size_t q = 0; q < ways.size(); ++q)
                {
                    const auto r = against(t[0], t[q]);
                    std::printf("%s %s: %.2f (%.3f +- %.3f)", q ? "," : "", names[q].c_str(), middle(t[q]), r[0], r[1]);
                }
                std::printf("\n");
                flags = a.flags(stream);
            }
            else
            {
                System bare = s; // the beads alone
                std::fill(bare.charge.begin(), bare.charge.end(), 0.0f);
                for (const bool all : { false, true })
                {
                    if (all && nQ == 0) continue;
                    PairPlan p = plan;
                    if (!all) p.charge = ChargePlan{}, p.directCharges = false, p.charges = lists::Layout{};
                    Side a(all ? s : bare, p, stream), b(all ? s : bare, p, stream);
                    std::array<int, 3> beads{ 0, 0, 0 }, charges{ 0, 0, 0 };
                    if (a.pairs.beads()) beads = asBefore(*a.pairs.beads(), stream);
                    if (a.pairs.charges()) charges = asBefore(*a.pairs.charges(), stream);
                    const auto fa = a.once(stream), fb = b.once(stream);
                    const bool same = bitsOf(fa) == bitsOf(fb);
                    const auto t = turns({ [&] { a.forces(stream); }, [&] { a.forces(stream); }, [&] { b.forces(stream); } }, reps, rounds, stream);
                    const auto again = against(t[0], t[1]), now = against(t[0], t[2]);
                    std::printf("%-10s %-6s %6d beads %5d charges | bricks %4d chain %3d -> %3d, groups %2d | charge bricks %3d chain %3d -> %3d | %7.2f -> %7.2f us | %.3f +- %.3f, again %.3f +- %.3f%s\n", name.c_str(),
                                all ? "all" : "beads", s.size(), all ? nQ : 0, p.direct ? 0 : p.beads.nBricks, beads[1], beads[0], beads[2], p.directCharges ? 0 : p.charges.nBricks, charges[1], charges[0],
                                middle(t[0]), middle(t[2]), now[0], now[1], again[0], again[1], same ? "" : " FAIL other bits");
                    bad += !same, flags |= a.flags(stream) | b.flags(stream);
                }
            }
            if (flags) std::printf("%s: FAIL flags %u\n", name.c_str(), flags), ++bad;
            std::fflush(stdout);
            CK(cudaStreamDestroy(stream));
        }
        catch (const std::exception& e)
        {
            std::printf("%s: FAIL %s\n", line.c_str(), e.what()), ++bad;
        }
    return bad != 0;
}
