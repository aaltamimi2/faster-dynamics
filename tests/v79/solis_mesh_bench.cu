// Time per step of the mesh and of the direct sum of solis_v79_mesh.cuh, in CUDA graphs of many steps as in the step loop, for the constants of meshTime() and
// directTime() in solis_v79_mesh_plan.hpp.                 solis_mesh_bench [REPEATS]
#include "solis_v79_mesh.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>

using namespace gmx5x::v79;

static void need(cudaError_t e, int line)
{
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "CUDA error %d (%s) in line %d\n", int(e), cudaGetErrorString(e), line);
    std::exit(3);
}
#define NEED(x) need(x, __LINE__)
template<class T>
static T* up(const std::vector<T>& v)
{
    T* d = nullptr;
    NEED(cudaMalloc(&d, v.size() * sizeof(T)));
    NEED(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
struct Row
{
    double charges, points, us;
};
// us per step of a plan, and of the same steps with energies and virial
static bool measure(const System& s, const ChargePlan& plan, const Card& card, int way, int repeats, double (&us)[2], std::string& path)
{
    const int                                n = s.size(), kSteps = 40;
    std::mt19937                             rng(7);
    std::vector<int>                         slotOf(static_cast<size_t>(n)), inputOf(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) slotOf[size_t(i)] = i;
    std::shuffle(slotOf.begin(), slotOf.end(), rng);
    for (int i = 0; i < n; ++i) inputOf[size_t(slotOf[size_t(i)])] = i;
    std::vector<uint4> p(static_cast<size_t>(n));
    for (uint4& v : p) v = make_uint4(rng(), rng(), rng(), 0u);
    State st{};
    st.n = n, st.tilt = s.box.tilt, st.tilted = s.box.tilted();
    st.slotOfInput = up(slotOf), st.inputOfSlot = up(inputOf), st.p = up(p), st.f = up(std::vector<float4>(size_t(n)));
    double*  d_box = up(std::vector<double>{ s.box.edge[0], s.box.edge[1], s.box.edge[2] });
    int64_t* d_epoch = up(std::vector<int64_t>{ 0 });
    st.box = d_box, st.epochStart = d_epoch, st.acc = up(std::vector<Accumulators>(1));
    cudaStream_t stream;
    NEED(cudaStreamCreate(&stream));
    bool good = true;
    {
        Mesh mesh(s, plan, card, Room{}, way);
        path = mesh.path();
        mesh.remap(stream, st);
        for (int kind = 0; kind < 2; ++kind)
        {
            Step now{};
            now.energies = now.couple.pressure = kind == 1;
            mesh.forces(stream, st, now); // the tables of the box
            cudaGraph_t     graph;
            cudaGraphExec_t exec;
            NEED(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            for (int k = 0; k < kSteps; ++k) mesh.forces(stream, st, now);
            NEED(cudaStreamEndCapture(stream, &graph));
            NEED(cudaGraphInstantiate(&exec, graph, 0));
            std::vector<double> t;
            for (int r = -2; r < repeats; ++r)
            {
                const auto a = std::chrono::steady_clock::now();
                for (int k = 0; k < 4; ++k) NEED(cudaGraphLaunch(exec, stream));
                NEED(cudaStreamSynchronize(stream));
                if (r >= 0) t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / (4 * kSteps));
            }
            std::sort(t.begin(), t.end());
            us[kind] = t[t.size() / 2];
            NEED(cudaGraphExecDestroy(exec));
            NEED(cudaGraphDestroy(graph));
        }
        Accumulators acc;
        NEED(cudaMemcpy(&acc, st.acc, sizeof(acc), cudaMemcpyDeviceToHost));
        if (acc.flags) std::printf("flags %x\n", acc.flags), good = false;
    }
    for (void* a : { (void*)st.slotOfInput, (void*)st.inputOfSlot, (void*)st.p, (void*)st.f, (void*)d_box, (void*)d_epoch, (void*)st.acc }) NEED(cudaFree(a));
    NEED(cudaStreamDestroy(stream));
    return good;
}
// Least squares for us = a + b x + c y with relative errors
static void fit(const char* name, const std::vector<Row>& rows)
{
    double m[3][4] = {};
    for (const Row& r : rows)
    {
        const double v[4] = { 1.0, r.charges, r.points, r.us };
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 4; ++j) m[i][j] += v[i] * v[j] / (r.us * r.us);
    }
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k)
        {
            if (k == i) continue;
            const double f = m[k][i] / m[i][i];
            for (int j = 0; j < 4; ++j) m[k][j] -= f * m[i][j];
        }
    std::printf("fit %-14s us = %.3g + %.3g charges + %.3g x\n", name, m[0][3] / m[0][0], m[1][3] / m[1][1], m[2][3] / m[2][2]);
}
int main(int argc, char** argv)
{
    const int      repeats = argc > 1 ? std::atoi(argv[1]) : 15;
    cudaDeviceProp prop{};
    NEED(cudaGetDeviceProperties(&prop, 0));
    Card card;
    card.arch = prop.major * 10 + prop.minor, card.sms = prop.multiProcessorCount, card.sharedBytes = int(prop.sharedMemPerBlockOptin), card.memory = prop.totalGlobalMem;
    std::printf("%s sm_%d, %d multiprocessors, %d bytes per block, %d repeats, medians in us per step; second number: with energies and virial\n", prop.name, card.arch, card.sms, card.sharedBytes, repeats);
    std::vector<Row> rows[3];
    bool             good = true;
    // rc: for the direct sum. The cutoff that belongs to a mesh follows from its spacing.
    const auto       one = [&](int charges, const std::array<int, 3>& points, double rc, int way, bool tilted, double edge = 12.0) {
        System s;
        s.box.edge = { edge, edge, edge };
        if (tilted) s.box.tilt = { 0.0f, 0.5f, 0.5f };
        const size_t n = size_t(charges) * 4;
        s.el.form = Coulomb::Ewald, s.el.epsfac = 9.2624, s.el.rc = 1.1, s.el.beta = 2.839;
        s.charge.assign(n, 0.0f), s.word.assign(n, 0u), s.x.resize(n);
        for (size_t i = 0; i < size_t(charges); ++i) s.charge[4 * i] = i % 2 ? 1.0f : -1.0f;
        ChargePlan p;
        p.form = Coulomb::Ewald, p.direct = way == 3, p.mesh = points, p.order = p.direct ? 0 : 6;
        const auto vectors = ewald::lengths(s.box);
        p.beta = p.direct ? ewald::kBetaRc / rc : ewald::kBetaSpacing * points[0] / *std::max_element(vectors.begin(), vectors.end()), p.rc = ewald::kBetaRc / p.beta;
        if (p.direct) p.mesh = { ewald::sizeClass(edge), ewald::sizeClass(edge), ewald::sizeClass(edge) };
        double      us[2];
        std::string path;
        try
        {
            good = measure(s, p, card, way == 3 ? 0 : way, repeats, us, path) && good;
        }
        catch (const NoRoom& e)
        {
            std::printf("%6d charges: %s\n", charges, e.what());
            return;
        }
        const double x = p.direct ? charges * ewald::wavesFor(p.beta, edge * edge * edge) : double(points[0]) * points[1] * points[2];
        std::printf("%6d charges%s %8.2f %8.2f   %s\n", charges, tilted ? " tilted" : "       ", us[0], us[1], path.c_str());
        std::fflush(stdout);
        if (!tilted) rows[way - 1].push_back({ double(charges), x, us[0] });
    };
    for (int m : { 100, 1000, 10000, 50000 })
        for (int e : { 28, 36, 48, 64, 96, 128, 192, 256 })
            for (int way : { 1, 2 })
            {
                if ((way == 1 && e > 128) || (way == 2 && e < 64)) continue;
                one(m, { e, e, e }, 0.0, way, false);
                if (m == 10000 && (e == 36 || e == 96)) one(m, { e, e, e }, 0.0, way, true);
            }
    for (int m : { 64, 256, 1000, 3000 })
        for (double rc : { 5.4, 4.8, 4.3 }) one(m, {}, rc, 3, false);
    one(1000, {}, 4.8, 3, true);
    for (int m : { 64, 256, 1000 })
        for (double e : { 25.0, 35.0 }) one(m, {}, 7.0, 3, false, e); // long columns
    fit("planes, points", rows[0]), fit("beams, points", rows[1]), fit("direct, waves*m", rows[2]);
    std::printf(good ? "done\n" : "PROBLEMS\n");
    return !good;
}
