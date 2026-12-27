// The PME kernels of AA-v3 on a system of random waters and ions, or on one from a file. The same program runs on a GPU and on the CPU
// (tests/cuda_on_cpu/build.sh). aa_v3_pme_test.sh runs all cases, aa_v3_pme_ref.cpp compares the results with FP64.
//
//   aa_v3_pme_test OUT sites waters solute bx by bz nx ny nz way seed      way: 0 planes, 1 beams, 2 cuFFT, 3 automatic
//   aa_v3_pme_test OUT FILE.tpr way                                        a real system with its own mesh
//
// Environment: JOINT=1 the step without energies in one launch, as inside that of the pair forces: it has to give the same bits | SYSTEM=FILE positions and charges from aa_v3_pme_system.py | SHARED=BYTES shared memory per block | OTHER_BOX=1 a step in another
// box comes first | TILT="xy xz yz" ratios of a tilted box, for a random system | OVERFLOW=1 only the tests that must stop a run | STEPS=N time N steps on a GPU | SORTED=1 waters in spatial order, as in a run
#include "aa_v3_pme_scalable.cuh"
#include "aa_v3_topology_loader.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <random>

using namespace gmx5x::aa;
using namespace gmx5x::aa::v3;

// Forward, lines and backward in one launch, see AaPmePhases. Here they have the launch for themselves.
template<class Phases>
__global__ void __launch_bounds__(2 * fft::lineThreads) phasesKernel(const Phases g)
{
    g.template place<0>(int(blockIdx.x));
}

static void check(cudaError_t e, int line)
{
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "CUDA error %d in line %d\n", int(e), line);
    std::exit(3);
}
#define CHECK(x) check(x, __LINE__)

template<class T>
T* up(const std::vector<T>& v)
{
    T* d = nullptr;
    CHECK(cudaMalloc(&d, std::max<size_t>(1, v.size()) * sizeof(T)));
    CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template<class T>
std::vector<T> down(const T* d, size_t n)
{
    std::vector<T> v(n);
    CHECK(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

#ifdef CUDA_ON_CPU
// On the CPU the shared memory is an array that is larger than the part of a block. What lies behind that part must not be read (the forces would be no
// numbers) or written.
namespace gmx5x
{
namespace aa
{
namespace v3
{
extern float2 s_mesh[], s_line[];
}
} // namespace aa
} // namespace gmx5x
struct BehindTheBlock
{
    static constexpr size_t   all  = 1 << 16; // tests/cuda_on_cpu/build.sh
    static constexpr uint32_t mark = 0x7fc01234U; // not a number
    size_t                    mesh = 0, line = 0;
    explicit BehindTheBlock(const AaPmeSizes& s, const fft::Plan& one)
    {
        if (s.mode == AaMeshMode::CuFft) mesh = line = all;
        else mesh = (std::max({ fft::planeBytes(s.f), fft::planeBytes(fft::planBack(s.f)), fft::planeBytes(one) }) + 7) / 8,
             line = (std::max({ fft::lineBytes(s.f, s.f.nx, 2), fft::lineBytes(s.f, s.f.ny, 1), fft::lineBytes(one, one.nx, 2) }) + 7) / 8;
        visit([](uint32_t& v) { v = mark; });
    }
    bool untouched()
    {
        bool same = true;
        visit([&](uint32_t& v) { same = same && v == mark; });
        return same;
    }
    template<class F>
    void visit(F&& f)
    {
        for (const auto& part : { std::make_pair(s_mesh, mesh), std::make_pair(s_line, line) })
        {
            uint32_t* bits = reinterpret_cast<uint32_t*>(part.first);
            for (size_t i = 2 * part.second; i < 2 * all; ++i) f(bits[i]);
        }
    }
};
#else
struct BehindTheBlock // a GPU stops by itself
{
    BehindTheBlock(const AaPmeSizes&, const fft::Plan&) {}
    bool untouched() { return true; }
};
#endif

int main(int argc, char** argv)
{
    const bool real = argc == 4; // a run input file
    if (!real && argc < 13) return 2;
    AaSystem sys;
    if (real) sys = aaLoadTpr(argv[2]);
    const int sites = real ? sys.water.sites : std::atoi(argv[2]), nw = real ? sys.nWaters : std::atoi(argv[3]), ns = real ? sys.nSolute : std::atoi(argv[4]);
    const int nx = real ? sys.params.pmeNx : std::atoi(argv[8]), ny = real ? sys.params.pmeNy : std::atoi(argv[9]), nz = real ? sys.params.pmeNz : std::atoi(argv[10]);
    const float bx = real ? sys.box.box.x : float(std::atof(argv[5])), by = real ? sys.box.box.y : float(std::atof(argv[6])), bz = real ? sys.box.box.z : float(std::atof(argv[7]));
    const AaMeshMode wish = AaMeshMode(std::atoi(argv[real ? 3 : 11]));
    std::mt19937     rng(unsigned(real ? 1 : std::atoi(argv[12])));
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::normal_distribution<double>       n01;

    // ------------------------------------------------------------------------------------------------------------- system
    if (!real)
    {
        sys.nWaters = nw, sys.nSolute = ns;
        sys.params       = makeDefaultDdaoParams(nw);
        sys.params.pmeNx = nx, sys.params.pmeNy = ny, sys.params.pmeNz = nz;
        sys.box          = makeAaBoxState(bx, by, bz);
        if (const char* tilt = std::getenv("TILT"))
        {
            if (std::sscanf(tilt, "%f %f %f", &sys.tilt.xy, &sys.tilt.xz, &sys.tilt.yz) != 3) return 2;
        }
        sys.water.sites  = sites;
        sys.water.a      = sites == 4 ? 0.1477224f : 0.0f; // OPC or TIP3P
        sys.water.qH     = sites == 4 ? 0.679142f : 0.417f;
        sys.water.q0     = -2.0f * sys.water.qH;
    }
    if (real) {}
    else if (const char* name = std::getenv("SYSTEM"))
    {
        FILE* in = std::fopen(name, "rb");
        float head[5]; // beta, a, q0, qH, fc; then O, H1, H2 and the other atoms as float4
        if (!in || std::fread(head, 4, 5, in) != 5) return 2;
        sys.params.ewaldBeta = head[0], sys.water.a = head[1], sys.water.q0 = head[2], sys.water.qH = head[3], sys.params.fc = head[4];
        sys.wO.resize(size_t(nw)), sys.wH1.resize(size_t(nw)), sys.wH2.resize(size_t(nw)), sys.solXQ.resize(size_t(ns));
        for (auto* v : { &sys.wO, &sys.wH1, &sys.wH2, &sys.solXQ })
        {
            if (std::fread(v->data(), 16, v->size(), in) != v->size()) return 2;
        }
        std::fclose(in);
    }
    else
    {
        const double dOH = sites == 4 ? 0.08724 : 0.09572, half = (sites == 4 ? 103.6 : 104.52) * kPi / 360;
        struct Water
        {
            float4 at[3];
        };
        std::vector<Water> waters((size_t(nw)));
        for (Water& w : waters)
        {
            // any place, so some stick out of the box, and any direction: two unit vectors a and b at right angles
            const double o[3] = { u(rng) * bx, u(rng) * by, u(rng) * bz };
            double       a[3] = { n01(rng), n01(rng), n01(rng) }, b[3] = { n01(rng), n01(rng), n01(rng) };
            const auto   unit = [](double (&v)[3]) {
                const double l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                for (double& c : v) c /= l;
            };
            unit(a);
            const double ab = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            for (int d = 0; d < 3; ++d) b[d] -= ab * a[d];
            unit(b);
            float h[2][3];
            for (int d = 0; d < 3; ++d)
            {
                h[0][d] = float(o[d] + dOH * (std::cos(half) * a[d] + std::sin(half) * b[d]));
                h[1][d] = float(o[d] + dOH * (std::cos(half) * a[d] - std::sin(half) * b[d]));
            }
            w.at[0] = make_float4(float(o[0]), float(o[1]), float(o[2]), 0);
            w.at[1] = make_float4(h[0][0], h[0][1], h[0][2], 0);
            w.at[2] = make_float4(h[1][0], h[1][1], h[1][2], 0);
        }
        for (const Water& w : waters)
        {
            sys.wO.push_back(w.at[0]), sys.wH1.push_back(w.at[1]), sys.wH2.push_back(w.at[2]);
        }
        const float edge[] = { 0.0f, 0.99999994f, 1.0f, -1e-9f, 0.5f, 1e-7f };
        for (int i = 0; i < ns; ++i)
        {
            double x[3] = { u(rng), u(rng), u(rng) };
            if (i % 5 == 1) // other periodic images
            {
                for (double& v : x) v += double(int(u(rng) * 5) - 2);
            }
            if (i < 36) x[0] = edge[i % 6], x[1] = edge[i / 6], x[2] = edge[(i + i / 6) % 6];
            const float q = i % 7 == 3 ? 0.0f : i % 11 == 0 ? 1.0f : float(u(rng) * 1.6 - 0.8);
            sys.solXQ.push_back(make_float4(float(x[0] * bx), float(x[1] * by), float(x[2] * bz), q));
        }
    }

    if (std::getenv("SORTED"))
    {
        std::vector<std::pair<long, size_t>> order;
        for (const float4& o : sys.wO)
        {
            const auto cell = [](float x) { return long(std::floor(x / 0.8f)) + 1000; };
            order.push_back({ (cell(o.x) << 20 | cell(o.y)) << 20 | cell(o.z), order.size() });
        }
        std::sort(order.begin(), order.end());
        for (auto* v : { &sys.wO, &sys.wH1, &sys.wH2 })
        {
            const std::vector<float4> was = *v;
            for (size_t w = 0; w < order.size(); ++w) (*v)[w] = was[order[w].second];
        }
    }

    // ------------------------------------------------------------------------------------------------------------- device
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    AaCard                card;
    cudaDeviceProp        prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    card.sharedBytes = std::getenv("SHARED") ? size_t(std::atol(std::getenv("SHARED"))) : size_t(prop.sharedMemPerBlockOptin);
    AaMesh mesh;
    try
    {
        mesh.allocate(sys, card, wish);
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "%s\n", e.what());
        return 4;
    }
    AaWaterArrays  W{};
    AaSoluteArrays S{};
    W.nWaters = nw, S.nSolute = ns;
    W.wO = up(sys.wO), W.wH1 = up(sys.wH1), W.wH2 = up(sys.wH2), S.xq = up(sys.solXQ);
    const std::vector<float4> none(size_t(std::max(nw, ns)), make_float4(1e30f, 1e30f, 1e30f, 1e30f));
    W.fPmeO = up(none), W.fPmeH1 = up(none), W.fPmeH2 = up(none), S.fPme = up(none);
    AaBoxState*       d_box = up(std::vector<AaBoxState>{ sys.box });
    AaAccumulatorsV3* d_acc = up(std::vector<AaAccumulatorsV3>(1));
    const AaPmeSizes& size  = mesh.sizes();
    const bool        joint = std::getenv("JOINT") && mesh.fitsInto(2 * fft::lineThreads, card.sharedBytes);
    const auto        one   = mesh.phases<false>(joint, d_box, d_acc, 0, 0); // only for its sizes, which are the same for both kinds of boxes
    BehindTheBlock    behind(size, joint ? one.p.f : size.f);
    const AaPmeDev&   dev   = mesh.device();
    const auto        locate = [&] { mesh.locate(W, S, d_box, [&](const auto& guest) { aaPmeLocateKernel<<<guest.blocks(), kMeshGuestBlock, 0, stream>>>(guest); }); };
    const auto        step   = [&](bool energies) {
        AaStepV3 k;
        k.energies = energies;
        locate();
        if (joint && !energies)
            mesh.phases(true, d_box, d_acc, 0, 0, [&](const auto& all) { phasesKernel<<<all.blocks(), 2 * fft::lineThreads, card.sharedBytes, stream>>>(all); });
        else mesh.enqueue(k, W, S, d_box, d_acc, stream);
        if (!energies) aaPmeStoreKernel<<<(nw + ns + 127) / 128, 128, 0, stream>>>(mesh.forces(), W, S);
    };
    const auto clear = [&] {
        CHECK(cudaStreamSynchronize(stream));
        CHECK(cudaMemset(d_acc, 0, sizeof(AaAccumulatorsV3)));
    };

    // ------------------------------------------------------------------------------------------------ what must stop a run
    if (std::getenv("OVERFLOW"))
    {
        // 'before' and 'after' the charges are sorted: numbers of charges in the first list, at its front and, with beams, at its end
        int        bad  = 0;
        const auto stop = [&](const char* what, std::vector<int> before, std::vector<int> after, int wanted) {
            const auto put = [&](const std::vector<int>& n) { CHECK(cudaMemcpy(dev.d_count, n.data(), n.size() * 4, cudaMemcpyHostToDevice)); };
            clear();
            CHECK(cudaMemset(dev.d_flags, 0, 4));
            if (dev.d_count && !before.empty()) put(before);
            locate();
            CHECK(cudaStreamSynchronize(stream));
            if (dev.d_count && !after.empty()) put(after);
            AaStepV3 k;
            k.energies = true;
            mesh.enqueue(k, W, S, d_box, d_acc, stream);
            CHECK(cudaStreamSynchronize(stream));
            const int flags = down(d_acc, 1)[0].base.overflowFlags;
            std::printf("%s %s raises flags %d\n", flags == wanted ? "ok  " : "FAIL", what, flags);
            bad += flags != wanted;
        };
        stop("a full list", { size.capacity - 5 }, {}, kFlagListOverflow);
        if (size.mode == AaMeshMode::Beams) // charges that start in the beam stand at the front, those that only reach into it at the end
        {
            stop("a list that is full from its end", { 0, size.capacity - 5 }, {}, kFlagListOverflow);
            stop("a list whose two parts meet", {}, { size.capacity - 2, 5 }, kFlagListOverflow);
        }
        stop("the same without a full list", {}, {}, 0);
        const float4 wrong = make_float4(1.0f, NAN, 1.0f, 0.5f);
        CHECK(cudaMemcpy(S.xq, &wrong, 16, cudaMemcpyHostToDevice));
        stop("a position that is no number", {}, {}, kFlagNonFinite);
        return bad != 0;
    }

    // ------------------------------------------------------------------------------------- three evaluations and the result
    if (std::getenv("OTHER_BOX")) // the tables of the frequencies must follow the box
    {
        const AaBoxState other = makeAaBoxState(bx * 1.03f, by * 0.98f, bz * 1.01f);
        CHECK(cudaMemcpy(d_box, &other, sizeof(other), cudaMemcpyHostToDevice));
        step(false);
        CHECK(cudaStreamSynchronize(stream));
        CHECK(cudaMemcpy(d_box, &sys.box, sizeof(other), cudaMemcpyHostToDevice));
    }
    int                 bad = 0;
    std::vector<float4> f[4], before[4];
    AaAccumulators      acc{};
    for (int turn = 0; turn < 3; ++turn)
    {
        clear();
        step(turn != 1); // with energies, without, with
        CHECK(cudaStreamSynchronize(stream));
        acc  = down(d_acc, 1)[0].base;
        f[0] = down(W.fPmeO, size_t(nw)), f[1] = down(W.fPmeH1, size_t(nw)), f[2] = down(W.fPmeH2, size_t(nw)), f[3] = down(S.fPme, size_t(ns));
        if (acc.overflowFlags)
        {
            std::fprintf(stderr, "flags %d\n", acc.overflowFlags);
            return 6;
        }
        bool same = true;
        for (int k = 0; k < 4; ++k)
        {
            same      = same && (turn == 0 || std::memcmp(before[k].data(), f[k].data(), f[k].size() * sizeof(float4)) == 0);
            before[k] = f[k];
        }
        if (!same && size.mode != AaMeshMode::CuFft) // sums in FP32 on the mesh of cuFFT depend on the order of the threads
        {
            std::printf("FAIL evaluation %d: the forces differ from the one before\n", turn);
            bad = 1;
        }
    }
    // the energy from the potential at the charges: a second way to the same number
    const auto part = down(dev.d_part, size_t(size.parts()) * size.places());
    double     sum  = 0;
    for (const int at : down(dev.d_where, size.charges()))
    {
        for (int k = 0; k < size.parts(); ++k) sum += part[size_t(k) * size.places() + size_t(at)].w;
    }
    const double energy = acc.energy[kEnerPmeRecip];
    if (std::fabs(sum / energy - 1) > 2e-6)
    {
        std::printf("FAIL energy %.6f from the spectrum, %.6f from the charges\n", energy, sum);
        bad = 1;
    }
    for (const int c : down(dev.d_count, size_t(size.lists) * kMeshCounterStep))
    {
        if (c != 0 && size.mode != AaMeshMode::CuFft) bad = 1, std::printf("FAIL a list is not empty after the step\n");
    }
    if (!behind.untouched())
    {
        std::printf("FAIL a kernel has written behind the shared memory of its block\n");
        bad = 1;
    }
    static const char* names[] = { "planes", "beams", "cuFFT" };
    std::printf("%s%s, mesh %d x %d x %d, %d lists of %d, %.1f MB, energy %.4f\n", names[int(size.mode)], joint ? " in one launch" : "", nx, ny, nz, size.lists, size.capacity, double(mesh.deviceBytes()) / 1048576, energy);
    if (FILE* out = std::fopen(argv[1], "wb"))
    {
        const int   head[6] = { sites, nw, ns, nx, ny, nz };
        const float real[8] = { bx, by, bz, sys.water.a, sys.water.q0, sys.water.qH, sys.params.ewaldBeta, sys.params.fc };
        std::fwrite(head, 4, 6, out), std::fwrite(real, 4, 8, out);
        std::fwrite(&energy, 8, 1, out), std::fwrite(acc.virialPme, 8, 6, out);
        for (const auto* v : { &sys.wO, &sys.wH1, &sys.wH2, &sys.solXQ, &f[0], &f[1], &f[2], &f[3] }) std::fwrite(v->data(), 16, v->size(), out);
        std::fclose(out);
    }

    // ------------------------------------------------------------------------------------------------------------- timing
    if (const char* n = std::getenv("STEPS"))
    {
        constexpr int perGraph = 20; // graphs of many steps, as in the engine
        const int     graphs   = std::max(1, std::atoi(n) / perGraph), steps = graphs * perGraph;
        const auto    time     = [&](auto&& work) {
            cudaGraph_t     graph;
            cudaGraphExec_t exec;
            CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int i = 0; i < perGraph; ++i) work();
            CHECK(cudaStreamEndCapture(stream, &graph));
            CHECK(cudaGraphInstantiate(&exec, graph, 0));
            const auto run = [&](int count) {
                for (int i = 0; i < count; ++i) CHECK(cudaGraphLaunch(exec, stream));
                CHECK(cudaStreamSynchronize(stream));
            };
            run(graphs / 4 + 1);
            const auto start = std::chrono::steady_clock::now();
            run(graphs);
            const double t = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / steps;
            CHECK(cudaGraphExecDestroy(exec));
            CHECK(cudaGraphDestroy(graph));
            return t;
        };
        AaStepV3     k;
        const double both  = time([&] { locate(), mesh.enqueue(k, W, S, d_box, d_acc, stream); });
        const double all   = time([&] { step(false); });
        const double full  = time([&] { step(true); });
        std::printf("%d steps on %s: lists and mesh %.2f us, with the forces per atom %.2f us, with energies %.2f us\n", steps, prop.name, both, all, full);
    }
    return bad;
}
