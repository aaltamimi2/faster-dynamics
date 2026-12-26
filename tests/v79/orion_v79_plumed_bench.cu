// CG-V79: the bridge to PLUMED alone, for one run input and one script: sums on the card, PLUMED, its forces back to the card. No other forces, so it is quick on every card,
// and it shows where the time of a step with bias goes. Beads move a little at random. (ORION)
//   orion_v79_plumed_bench FILE.tpr plumed.dat [STEPS] [PRESSURE]       GMX5X_PLUMED_CARD=0|1|2, PLUMED_KERNEL and PLUMED_NUM_THREADS count; PRESSURE: every so many steps
// HOST_ONLY=1: from step 21 on the card stands still, and PLUMED gets the same sums and positions again. What is left is PLUMED's own time, also without a card. COLVAR means nothing then.
// CPU: tests/cuda_on_cpu/build.sh (the numbers of the card mean nothing there, those of PLUMED do). Card: nvcc -std=c++17 -O3 -arch=sm_89 -Isrc/v79 ... orion_v79_plumed.o -ldl
#include "orion_v79_files.hpp"

#include <dlfcn.h>

#include <chrono>
#include <numeric>

#include "orion_v79_cards.cuh"
#include "orion_v79_mixture.cuh"
#include "orion_v79_tpr.hpp"

using namespace gmx5x::v79;
PlumedCommand loadPlumed(const char* input, const char* logFile, int beads, float timeStep, float kT, bool restart); // orion_v79_plumed.cpp

namespace
{
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double, std::micro>(Clock::now() - t).count(); }
template<class T>
T* onCard(const std::vector<T>& v)
{
    void* p = nullptr;
    if (cudaMalloc(&p, v.size() * sizeof(T) + 16) != cudaSuccess || cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) throw std::runtime_error("memory on the card");
    return static_cast<T*>(p);
}
// All beads a little further, and no forces
template<int = 0>
__global__ void shakeKernel(const State st, const unsigned step)
{
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= st.n) return;
    unsigned h = (unsigned(st.inputOfSlot[i]) * 2654435761u) ^ (step * 40503u);
    h ^= h >> 15, h *= 2246822519u, h ^= h >> 13;
    st.x[i].x += (float(h & 1023u) - 511.5f) * 1e-5f, st.x[i].y += (float((h >> 10) & 1023u) - 511.5f) * 1e-5f, st.x[i].z += (float((h >> 20) & 1023u) - 511.5f) * 1e-5f;
    st.f[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}
struct Times
{
    std::vector<double> t;
    void                add(double v) { t.push_back(v); }
    void                print(const char* what)
    {
        if (t.empty()) return;
        std::sort(t.begin(), t.end());
        std::printf("  %-58s median %9.2f us   mean %9.2f us   largest %9.1f us   (%zu steps)\n", what, t[t.size() / 2], std::accumulate(t.begin(), t.end(), 0.0) / double(t.size()), t.back(), t.size());
    }
};
} // namespace

int main(int argc, char** argv)
{
    if (argc < 3) return std::fprintf(stderr, "usage: orion_v79_plumed_bench FILE.tpr plumed.dat [STEPS] [PRESSURE]\n"), 2;
    const int64_t steps = argc > 3 ? std::stoll(argv[3]) : 2000, every = argc > 4 ? std::stoll(argv[4]) : 10;
    try
    {
        raw::Input   in = tpr::read(argv[1]);
        const System s  = Importer(in)(Finishers{ Mixture::sortTypes, Mixture::tailCorrection, Mixture::pull, Mixture::markBeads });
        const std::size_t n = s.x.size();
        cudaStream_t q;
        cudaStreamCreate(&q);

        // Slots in cells of 1 nm, about as near to each other as in the real loop
        std::vector<int> input(n), slot(n);
        std::iota(input.begin(), input.end(), 0);
        const auto cell = [&](int i) {
            const auto&  x = s.x[std::size_t(i)];
            const auto   k = [&](int d) { const double L = s.box.edge[std::size_t(d)], c = std::floor(L); double u = double(x[std::size_t(d)]) / L; u -= std::floor(u); return int64_t(std::min(c - 1.0, u * c)); };
            return ((k(2) * 4096 + k(1)) * 4096 + k(0));
        };
        std::vector<int64_t> key(n);
        for (std::size_t i = 0; i < n; ++i) key[i] = cell(int(i));
        std::stable_sort(input.begin(), input.end(), [&](int a, int b) { return key[std::size_t(a)] < key[std::size_t(b)]; });
        for (std::size_t k = 0; k < n; ++k) slot[std::size_t(input[k])] = int(k);
        std::vector<float4> x(n);
        for (std::size_t k = 0; k < n; ++k) x[k] = make_float4(s.x[std::size_t(input[k])][0], s.x[std::size_t(input[k])][1], s.x[std::size_t(input[k])][2], 0.0f);
        State st{};
        st.n = int(n), st.x = onCard(x), st.f = onCard(std::vector<float4>(n, make_float4(0.0f, 0.0f, 0.0f, 0.0f))), st.slotOfInput = onCard(slot), st.inputOfSlot = onCard(input);
        st.box = onCard(std::vector<double>(s.box.edge.begin(), s.box.edge.end())), st.acc = onCard(std::vector<Accumulators>(1, Accumulators{}));

        const double t = s.coupling.ensembleT;
        PlumedHost   plumed(loadPlumed(argv[2], "bench.plumed.log", s.size(), float(s.periods.dt), t > 0.0 ? float(t) * float(coupling::kBoltz) : 0.0f, false), s);
        BiasDevice   device(int(n), q);
        std::unique_ptr<CardSums> cards;
        if (!plumed.board().empty()) cards.reset(new CardSums(s, plumed.board(), q));
        std::printf("%zu beads, %zu centres, %zu sums over contacts on the card\n", n, plumed.board().centres.size(), plumed.board().contacts.size());

        Times   ask, sums, host, back, cycle, hostBeads, cycleBeads;
        int64_t    biased = 0;
        const char* only  = std::getenv("HOST_ONLY");
        for (int64_t step = 0; step <= steps; ++step)
        {
            if (only && step == 21)
                if (void* f = dlsym(RTLD_DEFAULT, "samplerStart")) reinterpret_cast<void (*)()>(f)(); // a profiler that waits for this
            cudaStreamSynchronize(q);
            const auto begin = Clock::now();
            if (plumed.next(step, steps) != step) continue;
            const double preparing = since(begin);
            const bool   pressure  = step % every == 0, still = only && *only == '1' && step > 20;
            const auto   first     = Clock::now();
            if (still) {}
            else if (cards) cards->ask(st, plumed.needs(), step, false, pressure, device.give(st, &plumed.beads(), false)), device.asked();
            else device.ask(st, &plumed.beads(), false);
            const uint32_t flags = device.wait();
            if (cards && !still) cards->good(step), cards->settle(st);
            const double waiting = since(first);
            if (flags) throw std::runtime_error("flags " + std::to_string(flags));
            const auto  second = Clock::now();
            const Box   box{ { device.box()[0], device.box()[1], device.box()[2] }, s.box.tilt };
            const Bias  b       = plumed.calculate(device.positions(), box, 0.0, false);
            const double working = since(second);
            const auto  third   = Clock::now();
            if (!still) device.add(st, b, pressure);
            if (cards && !still) cards->push(st, b.needs, b.on, false);
            cudaStreamSynchronize(q);
            const double pushing = since(third), all = since(begin);
            ++biased;
            if (step >= 20) // the first ones compare, and libraries load
            {
                const bool some = !b.beads.empty();
                (some ? hostBeads : host).add(preparing + working), (some ? cycleBeads : cycle).add(all);
                if (!some) sums.add(waiting), back.add(pushing);
            }
            if (!still) shakeKernel<><<<(st.n + 255) / 256, 256, 0, q>>>(st, unsigned(step));
        }
        std::printf("%lld of %lld steps with work for PLUMED; without the first 20:\n", static_cast<long long>(biased), static_cast<long long>(steps + 1));
        sums.print("sums on the card, until PLUMED has them");
        host.print("PLUMED on the CPU, steps without positions of beads");
        back.print("forces back to the beads");
        cycle.print("all together, steps without positions of beads");
        hostBeads.print("PLUMED on the CPU, steps that need positions of beads");
        cycleBeads.print("all together, steps that need positions of beads");
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 5;
    }
    return 0;
}
