// CG-V79: time per launch of KIRA's kernels on a real card, in graphs of 40 steps as in the step loop.                  kira_bench FILE.tpr...
// The beads lie still (no forces, no velocities), so constraints and terms keep the places of the run input. Their order in memory follows cells of 1.2 nm.
// Numbers are medians in us per step: plain steps, steps with kinetic energies and virial, steps with energies too.
// Build as orion_v79_md.cu: nvcc -std=c++17 -O3 -arch=sm_89 -Isrc/v79 -DREAL_TERMS -DREAL_UPDATE tests/v79/kira_bench.cu
#ifdef CUDA_ON_CPU // the emulator doesn't know this call of the loop
static cudaError_t memoryOfHost(std::size_t* unused, std::size_t* total) { return *unused = *total = std::size_t(16) << 30, cudaSuccess; }
#    define cudaMemGetInfo memoryOfHost
#endif
#include "orion_v79_files.hpp"
#include "orion_v79_mixture.cuh"
#include "orion_v79_tpr.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <numeric>

using namespace gmx5x::v79;
using Used = Mixture;

static void need(cudaError_t e, int line)
{
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "CUDA error %d (%s) in line %d\n", int(e), cudaGetErrorString(e), line);
    std::exit(3);
}
#define NEED(x) need(x, __LINE__)
struct Memory
{
    std::vector<void*> all;
    template<class T>
    T* up(const std::vector<T>& v)
    {
        T* d = nullptr;
        NEED(cudaMalloc(&d, std::max<std::size_t>(1, v.size()) * sizeof(T)));
        if (!v.empty()) NEED(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        all.push_back(d);
        return d;
    }
    ~Memory()
    {
        for (void* p : all) cudaFree(p);
    }
};
static double time(cudaStream_t stream, const std::function<void()>& launches)
{
    const int       steps = 40, repeats = 11;
    cudaGraph_t     graph;
    cudaGraphExec_t exec;
    NEED(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int k = 0; k < steps; ++k) launches();
    NEED(cudaStreamEndCapture(stream, &graph));
    std::size_t nodes = 0;
    NEED(cudaGraphGetNodes(graph, nullptr, &nodes));
    std::vector<double> t(1, 0.0);
    if (nodes)
    {
        NEED(cudaGraphInstantiate(&exec, graph, 0));
        t.clear();
        for (int r = -2; r < repeats; ++r)
        {
            const auto a = std::chrono::steady_clock::now();
            for (int k = 0; k < 4; ++k) NEED(cudaGraphLaunch(exec, stream));
            NEED(cudaStreamSynchronize(stream));
            if (r >= 0) t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / (4 * steps));
        }
        std::sort(t.begin(), t.end());
        NEED(cudaGraphExecDestroy(exec));
    }
    NEED(cudaGraphDestroy(graph));
    return t[t.size() / 2];
}

static bool measure(const std::string& file, const Card& card)
{
    using Clock      = std::chrono::steady_clock;
    const auto since = [](Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); };
    const auto begin = Clock::now();
    raw::Input   in = tpr::read(file);
    Buffers      b;
    const float  wide = 0.1f;
    b.lj              = [=](int) { return wide; };
    b.coulomb         = [=](int, double, double) { return wide; };
    const System      s = Importer(in, b)(Finishers{ Used::sortTypes, Used::tailCorrection, Used::pull, Used::markBeads });
    const double      read = since(begin);
    const std::size_t n    = std::size_t(s.size());

    // slots by cells, row after row in turning directions
    std::vector<int>      slotOf(n), inputOf(n);
    std::vector<int64_t>  key(n);
    std::vector<uint4>    fractions(n);
    const Packer          packer = makePacker(s.box.edge.data(), s.box.tilt);
    std::vector<float4>   x(n), v(n);
    int64_t               cells[3];
    for (std::size_t d = 0; d < 3; ++d) cells[d] = std::max<int64_t>(1, int64_t(s.box.edge[d] / 1.2));
    for (std::size_t i = 0; i < n; ++i)
    {
        const float4 at = make_float4(s.x[i][0], s.x[i][1], s.x[i][2], wordAsFloat(s.word[i]));
        fractions[i]    = s.box.tilted() ? pack<true>(at, packer) : pack<false>(at, packer);
        const auto cell = [&](uint32_t f, int d) { return int64_t((uint64_t(f) * uint64_t(cells[d])) >> 32); };
        int64_t    a = cell(fractions[i].x, 0), c = cell(fractions[i].y, 1), e = cell(fractions[i].z, 2);
        if (a & 1) c = cells[1] - 1 - c;
        if ((a * cells[1] + c) & 1) e = cells[2] - 1 - e;
        key[i] = (a * cells[1] + c) * cells[2] + e, inputOf[i] = int(i);
    }
    std::stable_sort(inputOf.begin(), inputOf.end(), [&](int i, int j) { return key[std::size_t(i)] < key[std::size_t(j)]; });
    std::vector<uint4> p(n);
    for (std::size_t k = 0; k < n; ++k)
    {
        const std::size_t i = std::size_t(inputOf[k]);
        slotOf[i]           = int(k);
        x[k]                = make_float4(s.x[i][0], s.x[i][1], s.x[i][2], wordAsFloat(s.word[i]));
        v[k]                = make_float4(0.0f, 0.0f, 0.0f, s.mass[i] > 0.0f ? 1.0f / s.mass[i] : 0.0f);
        p[k]                = fractions[i];
    }
    Memory memory;
    State  st{};
    st.n = int(n), st.tilt = s.box.tilt, st.tilted = s.box.tilted();
    st.x = memory.up(x), st.v = memory.up(v), st.p = memory.up(p), st.f = memory.up(std::vector<float4>(n, make_float4(0, 0, 0, 0)));
    st.slotOfInput = memory.up(slotOf), st.inputOfSlot = memory.up(inputOf);
    st.box = memory.up(std::vector<double>{ s.box.edge[0], s.box.edge[1], s.box.edge[2] }), st.epochStart = memory.up(std::vector<int64_t>{ 0 }), st.acc = memory.up(std::vector<Accumulators>(1));
    const float* lambda   = memory.up(std::vector<float>(kMaxTcGroups, 1.0f));
    const float* friction = memory.up(std::vector<float>(3, 0.0f));
    float4*      rest     = memory.up(std::vector<float4>(n, make_float4(0, 0, 0, 0)));

    cudaStream_t q;
    NEED(cudaStreamCreate(&q));
    {
        const auto   before = Clock::now();
        Used::Terms  terms(s, card);
        Used::Update update(s, card);
        const double made = since(before);
        std::printf("%s: %d beads%s; %s %s\n", file.substr(file.find_last_of('/') + 1).c_str(), s.size(), st.tilted ? ", tilted" : "", terms.path().c_str(), update.path().c_str());
        std::printf("  on the host: input read in %.0f ms, my parts planned and on the card in %.0f ms\n", read, made);
        terms.remap(q, st), update.remap(q, st), terms.startPull(0, Used::firstPullCentres(s));
        NEED(cudaStreamSynchronize(q));
        Step kinds[3];
        kinds[1].couple.kinetic = kinds[1].couple.pressure = kinds[1].couple.stopCom = kinds[1].scaleV = true;
        kinds[2]          = kinds[1];
        kinds[2].energies = true;
        const auto row    = [&](const char* name, const std::function<void(const Step&)>& launches) {
            std::printf("  %-34s", name);
            for (const Step& k : kinds)
            {
                NEED(cudaMemcpy(st.f, rest, n * sizeof(float4), cudaMemcpyDeviceToDevice));
                std::printf(" %8.2f", time(q, [&]() { launches(k); }));
            }
            std::printf("\n");
        };
        row("terms", [&](const Step& k) { terms.forces(q, st, k); });
        row("pulling", [&](const Step& k) { terms.pull(q, st, k); });
        row("forces of sites to their parents", [&](const Step& k) { terms.spread(q, st, k); });
        // The forces above add up from launch to launch; from here on they are 0 again, and nothing moves
        row("update", [&](const Step& k) { update.step(q, st, k, lambda, friction); });
        row("places of sites", [&](const Step& k) { update.sites(q, st, k); });
        std::printf("  %-34s %8.2f\n", "new order", time(q, [&]() { terms.remap(q, st), update.remap(q, st); }));
    }
    Accumulators acc;
    NEED(cudaMemcpy(&acc, st.acc, sizeof acc, cudaMemcpyDeviceToHost));
    NEED(cudaStreamDestroy(q));
    if (acc.flags) std::printf("  flags %#x, %d constraint warnings\n", acc.flags, acc.constraintWarnings);
    std::fflush(stdout);
    return acc.flags == 0;
}

int main(int argc, char** argv)
{
    cudaDeviceProp prop{};
    NEED(cudaGetDeviceProperties(&prop, 0));
    Card card;
    card.arch = prop.major * 10 + prop.minor, card.sms = prop.multiProcessorCount, card.sharedBytes = int(prop.sharedMemPerBlockOptin), card.memory = prop.totalGlobalMem;
    std::printf("%s sm_%d, %d multiprocessors. us per step: plain, with kinetic energies and virial, with energies too\n", prop.name, card.arch, card.sms);
    bool good = argc > 1;
    for (int k = 1; k < argc; ++k)
    {
        try
        {
            good = measure(argv[k], card) && good;
        }
        catch (const std::exception& e)
        {
            std::printf("%s: %s\n", argv[k], e.what()), good = false;
        }
    }
    std::printf(good ? "done\n" : "PROBLEMS\n");
    return !good;
}
