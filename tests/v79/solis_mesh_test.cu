// The mesh and the direct sum of solis_v79_mesh.cuh with random charges among random uncharged beads, in rectangular and tilted boxes, neutral or not. The same
// program runs on a GPU and on the CPU (tests/cuda_on_cpu/build.sh). Every case is compared with
//   - the same mesh in FP64 (solis_mesh_reference.hpp): what the kernels do in FP32 and with integers must differ from it by rounding only
//   - the exact sum over all waves: the error of the method, next to that of stock's usual settings (order 4, 0.12 nm, rcoulomb 1.1 nm, rtol 1e-5)
// The virial of the reference is checked by the change of its energy when the box is strained, so the order of its elements and its signs are right.
//   solis_mesh_test [FROM [TO]]     WRONG=1..6 plants a mistake (6: in the plans, case -1), then the test must fail. HASH=1 prints a number that belongs to the bits of all forces.
#include "solis_mesh_reference.hpp"
#include "solis_v79_mesh.cuh"

#include <chrono>
#include <cstdio>
#include <random>

using namespace gmx5x::v79;
using reference::Matrix;
using reference::Vec;

static void need(cudaError_t e, int line)
{
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "CUDA error %d (%s) in line %d\n", int(e), cudaGetErrorString(e), line);
    std::exit(3);
}
#define NEED(x) need(x, __LINE__)
template<class T>
T* up(const std::vector<T>& v)
{
    T* d = nullptr;
    NEED(cudaMalloc(&d, std::max<size_t>(1, v.size()) * sizeof(T)));
    NEED(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template<class T>
std::vector<T> down(const T* d, size_t n)
{
    std::vector<T> v(n);
    NEED(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

struct Case
{
    const char* name;
    int         charges;
    double      edge[3], tilt[3];
    double      net;    // e
    int         way;    // 0: as planned, 1: planes, 2: beams, 3: direct sum
    int         mesh[3]; // 0: as planned
    double      rc;     // 0: as planned
    double      big;    // largest charge, 0: 1 e
};
static const Case kCases[] = {
    { "cube, planned", 1500, { 9.0, 9.0, 9.0 }, { 0, 0, 0 }, 0, 0, { 0, 0, 0 }, 0, 0 },
    { "cube, planes", 1200, { 9.0, 9.0, 9.0 }, { 0, 0, 0 }, 0, 1, { 0, 0, 0 }, 3.0, 0 },
    { "slab, planes, net charge", 900, { 8.0, 7.0, 14.0 }, { 0, 0, 0 }, 17, 1, { 0, 0, 0 }, 2.5, 0 },
    { "dodecahedron, planes", 1200, { 9.0, 9.0, 6.36396 }, { 0, 0.5, 0.5 }, 0, 1, { 0, 0, 0 }, 2.2, 0 },
    { "octahedron, planes, net charge", 1000, { 9.0, 8.4853, 7.3485 }, { 0.333333, -0.333333, 0.5 }, -9, 1, { 0, 0, 0 }, 2.6, 0 },
    { "hexagon, beams", 1100, { 8.0, 6.9282, 10.0 }, { 0.5, 0, 0 }, 3, 2, { 0, 0, 0 }, 2.4, 0 },
    { "cube, beams", 1500, { 9.0, 9.0, 9.0 }, { 0, 0, 0 }, 0, 2, { 40, 48, 42 }, 2.6, 0 },
    { "odd factors, beams", 700, { 9.0, 9.0, 9.0 }, { 0, 0, 0 }, 0, 2, { 64, 42, 70 }, 2.6, 0 },
    { "column, beams", 500, { 8.0, 8.0, 50.0 }, { 0.2, 0, 0 }, 0, 2, { 40, 40, 256 }, 2.6, 0 },
    { "long x, beams", 400, { 110.0, 8.0, 8.0 }, { 0, 0, 0 }, 0, 2, { 0, 0, 0 }, 3.0, 0 },
    { "long y, beams, net charge", 400, { 8.0, 110.0, 8.0 }, { 0.05, 0, 0.2 }, 5, 2, { 0, 0, 0 }, 3.0, 0 },
    { "long x, planes", 400, { 120.0, 7.0, 7.0 }, { 0, 0, 0 }, 0, 1, { 512, 32, 30 }, 3.0, 0 },
    { "odd factors, planes", 700, { 9.0, 9.0, 9.0 }, { 0, 0.1, -0.2 }, 0, 1, { 50, 54, 56 }, 2.6, 0 },
    { "small box, large charges", 300, { 4.0, 4.0, 4.0 }, { 0, 0, 0 }, 0, 1, { 28, 28, 28 }, 1.8, 21 },
    { "cube, direct", 600, { 8.0, 8.0, 8.0 }, { 0, 0, 0 }, 0, 3, { 0, 0, 0 }, 0, 0 },
    { "slab, direct, net charge", 500, { 7.0, 8.0, 14.0 }, { 0, 0, 0 }, 11, 3, { 0, 0, 0 }, 0, 0 },
    { "dodecahedron, direct", 500, { 9.0, 9.0, 6.36396 }, { 0, 0.5, 0.5 }, -4, 3, { 0, 0, 0 }, 0, 0 },
    { "octahedron, direct", 400, { 9.0, 8.4853, 7.3485 }, { 0.333333, -0.333333, 0.5 }, 0, 3, { 0, 0, 0 }, 2.55, 0 },
    { "large box, direct, net charge", 100, { 30.0, 30.0, 30.0 }, { 0, 0.5, 0.5 }, 6, 3, { 0, 0, 0 }, 7.0, 0 },
    { "hexagon, direct, two charges", 2, { 8.0, 6.9282, 5.0 }, { 0.5, 0, 0 }, 0, 3, { 0, 0, 0 }, 0, 0 },
};

#ifdef CUDA_ON_CPU
struct Fence // what lies behind the shared memory of a block must not be read (the forces would be no numbers) or written
{
    static constexpr uint32_t mark = 0x7fc01234u; // not a number
    size_t                    a, b, c;
    explicit Fence(const Mesh& m)
    {
        const fft::Plan& f = m.device().f;
        const bool       mesh = f.nx > 0;
        a = mesh ? fft::planeBytes(f) : 0, b = mesh ? std::max(fft::lineBytes(f, f.nx, 2), fft::beams(f) ? fft::lineBytes(f, f.ny, 1) : 0) : 0, c = mesh ? 0 : m.alone().c.n > 0 ? m.alone().shared() : m.waves().shared();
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
        const auto part = [&](void* at, size_t from, size_t to) {
            for (size_t i = (from + 3) / 4; i < to / 4; ++i) f(static_cast<uint32_t*>(at)[i]);
        };
        part(ewald::s_mesh, a, sizeof(ewald::s_mesh)), part(ewald::s_line, b, sizeof(ewald::s_line)), part(ewald::s_wave, c, sizeof(ewald::s_wave));
    }
};
#else
struct Fence // a GPU stops by itself
{
    explicit Fence(const Mesh&) {}
    bool untouched() { return true; }
};
#endif

static int bad = 0;
static bool verdict(bool ok)
{
    bad += !ok;
    return ok;
}
static uint64_t hash = 1469598103934665603ull;

static Matrix matrixOf(const Box& b)
{
    // straight from the ratios, as the device has them
    return { { { b.edge[0], 0.0, 0.0 }, { double(b.tilt.xy) * b.edge[0], b.edge[1], 0.0 }, { double(b.tilt.xz) * b.edge[0], double(b.tilt.yz) * b.edge[1], b.edge[2] } } };
}
struct Device
{
    State        st{};
    Accumulators host{};
    double*      d_box = nullptr;
    int64_t*     d_epoch = nullptr;
};

static void run(const Case& k, int number, int wrong, const Card& card)
{
    std::mt19937                           rng(unsigned(1000 + number));
    std::uniform_real_distribution<double> u(0.0, 1.0);
    System                                 s;
    const size_t                           nq = size_t(k.charges), n = 3 * nq + 5;
    s.box.edge = { k.edge[0], k.edge[1], k.edge[2] };
    s.box.tilt = { float(k.tilt[0]), float(k.tilt[1]), float(k.tilt[2]) };
    s.el.form = Coulomb::Ewald, s.el.epsfac = 138.935458 / 15.0, s.el.rc = 1.1, s.el.beta = 2.839;
    s.charge.assign(n, 0.0f), s.mass.assign(n, 72.0f), s.word.assign(n, 0u);
    std::vector<size_t> who(n);
    for (size_t i = 0; i < n; ++i) who[i] = i;
    std::shuffle(who.begin(), who.end(), rng);
    std::vector<size_t> charged(who.begin(), who.begin() + long(nq));
    std::sort(charged.begin(), charged.end());
    const int plus = int(nq) / 2 + int(k.net) / 2;
    for (size_t i = 0; i < nq; ++i) s.charge[charged[i]] = i < size_t(plus) ? 1.0f : -1.0f;
    if (k.big > 0) s.charge[charged[0]] = float(k.big), s.charge[charged[nq - 1]] = -float(k.big);
    if (nq > 20) s.charge[charged[1]] += 0.25f, s.charge[charged[nq - 2]] -= 0.25f;
    for (float q : s.charge) s.el.net += q, s.el.sumQ2 += double(q) * q;
    s.x.resize(n), s.v.resize(n);
    for (size_t i = 0; i < n; ++i)
    {
        Vec f{ u(rng), u(rng), u(rng) };
        if (i % 2) f[2] = 0.45 + 0.1 * f[2]; // half of them in a layer
        const Matrix h = matrixOf(s.box);
        const Vec    x = reference::combine(h, f);
        s.x[i] = { float(x[0]), float(x[1]), float(x[2]) };
    }
    const Frame frame{ s.box, &s.x };
    ewald::Wish wish;
    wish.method = k.way == 3 ? 2 : k.way ? 1 : 0, wish.rc = k.rc;
    ChargePlan plan = planCharges(s, frame, [](double) { return true; }, card, wish);
    if (k.mesh[0]) plan.mesh = { k.mesh[0], k.mesh[1], k.mesh[2] };
    if (wrong == 1) plan.beta *= 1.0001;
    System told = s;
    if (wrong == 2) told.box.tilt = {};
    if (wrong == 3) told.el.net = 0.0;
    Mesh mesh(told, plan, card, Room{}, k.way == 3 ? 0 : k.way);
    if (wrong == 1) plan.beta /= 1.0001;

    // device state, in a random order
    Device            d;
    std::vector<int>  slotOf(n), inputOf(n);
    for (size_t i = 0; i < n; ++i) inputOf[i] = int(i);
    std::shuffle(inputOf.begin(), inputOf.end(), rng);
    for (size_t i = 0; i < n; ++i) slotOf[size_t(inputOf[i])] = int(i);
    d.st.n = int(n), d.st.tilt = s.box.tilt, d.st.tilted = s.box.tilted();
    d.st.slotOfInput = up(slotOf), d.st.inputOfSlot = up(inputOf);
    d.st.f = up(std::vector<float4>(n)), d.st.p = up(std::vector<uint4>(n)), d.st.x = up(std::vector<float4>(n));
    d.d_box = up(std::vector<double>(3)), d.d_epoch = up(std::vector<int64_t>(1, 0));
    d.st.box = d.d_box, d.st.epochStart = d.d_epoch, d.st.acc = up(std::vector<Accumulators>(1));
    cudaStream_t stream = nullptr;
    NEED(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); // like the loop's: it doesn't wait for copies of the default stream
    const auto arrived = [] { NEED(cudaStreamSynchronize(nullptr)); };
    Fence fence(mesh);

    std::vector<Vec>    fraction(nq);
    std::vector<double> q(nq);
    for (size_t i = 0; i < nq; ++i) q[i] = s.charge[charged[i]];
    std::vector<uint4> p(n);
    const auto         place = [&](const Box& b, int step) { // beads with random moves, whole boxes included
        NEED(cudaMemcpy(d.d_box, b.edge.data(), 3 * sizeof(double), cudaMemcpyHostToDevice));
        const Matrix h = matrixOf(b);
        const Matrix r = reference::reciprocal(matrixOf(s.box));
        const Packer pack_ = makePacker(b.edge.data(), b.tilt);
        for (size_t i = 0; i < n; ++i)
        {
            const size_t bead = size_t(inputOf[i]);
            Vec          x{ s.x[bead][0], s.x[bead][1], s.x[bead][2] };
            Vec          at{};
            for (size_t c = 0; c < 3; ++c) at[c] = x[0] * r[c][0] + x[1] * r[c][1] + x[2] * r[c][2] + double(int(rng() % 3) - 1) + step * 0.01 * (u(rng) - 0.5);
            x = reference::combine(h, at);
            const float4 v = make_float4(float(x[0]), float(x[1]), float(x[2]), 0.0f);
            p[i] = d.st.tilted ? pack<true>(v, pack_) : pack<false>(v, pack_);
        }
        for (size_t i = 0; i < nq; ++i)
        {
            const uint4 v = p[size_t(slotOf[charged[i]])];
            fraction[i] = { v.x * 0x1p-32, v.y * 0x1p-32, v.z * 0x1p-32 };
        }
        NEED(cudaMemcpy(d.st.p, p.data(), n * sizeof(uint4), cudaMemcpyHostToDevice));
    };
    const auto launch = [&](const Mesh& which, const Step& now, std::vector<Vec>& f, Accumulators& acc, uint32_t allowed = 0) {
        std::vector<float4> before(n);
        for (size_t i = 0; i < n; ++i) before[i] = make_float4(float(i % 7), -3.0f, float(i % 3), 1.0f);
        NEED(cudaMemcpy(d.st.f, before.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
        NEED(cudaMemset(d.st.acc, 0, sizeof(Accumulators)));
        arrived();
        which.forces(stream, d.st, now);
        NEED(cudaStreamSynchronize(stream));
        const auto after = down(d.st.f, n);
        acc = down(d.st.acc, 1)[0];
        f.assign(nq, Vec{});
        bool others = true;
        for (size_t i = 0; i < n; ++i)
        {
            const size_t bead = size_t(inputOf[i]);
            if (s.charge[bead] == 0.0f) others = others && after[i].x == before[i].x && after[i].y == before[i].y && after[i].z == before[i].z;
            else
            {
                const size_t c = size_t(std::lower_bound(charged.begin(), charged.end(), bead) - charged.begin());
                f[c] = { double(after[i].x) - before[i].x, double(after[i].y) - before[i].y, double(after[i].z) - before[i].z };
            }
            uint32_t bits[3];
            std::memcpy(bits, &after[i], sizeof(bits));
            if (!allowed) for (uint32_t b : bits) hash = (hash ^ b) * 1099511628211ull;
        }
        double sums[7] = { acc.energy[kEnCoulRecip] };
        for (int c = 0; c < 6; ++c) sums[c + 1] = acc.sums.virialMesh[c];
        uint32_t words[14];
        std::memcpy(words, sums, sizeof(words));
        if (!allowed) for (uint32_t b : words) hash = (hash ^ b) * 1099511628211ull;
        if (!others) std::printf("FAIL beads without charge have got a force\n"), ++bad;
        if (acc.flags & ~allowed) std::printf("FAIL flags %x\n", acc.flags), ++bad;
    };

    std::printf("%-32s %5d charges  %s\n", k.name, k.charges, mesh.path().c_str());
    arrived();
    mesh.remap(stream, d.st);
    Step plain{}, whole{};
    whole.couple.pressure = true, whole.energies = true;
    // The waves of the direct sum: those of its columns, one of m and -m, and all that matter must be there. The shorter columns of unitsKernel end at other waves beyond these
    std::vector<reference::Wave> own_, units;
    for (const bool shorter : { false, true })
    {
        if (!plan.direct || (shorter && mesh.alone().units == 0)) continue;
        auto&      own     = shorter ? units : own_;
        const auto columns = shorter ? down(mesh.alone().d_unit, size_t(mesh.alone().units)) : down(mesh.waves().d_column, size_t(mesh.waves().columns));
        const int  axis    = mesh.waves().axis;
        for (const auto& c : columns)
            for (int t = c.top < 0 ? 1 : -c.top; t <= std::abs(c.top); ++t)
            {
                reference::Wave w{ c.x, c.y, c.z };
                w[size_t(axis)] += t;
                if (w < reference::Wave{ 0, 0, 0 }) for (int& x : w) x = -x;
                own.push_back(w);
            }
        std::sort(own.begin(), own.end());
        bool twice = std::adjacent_find(own.begin(), own.end()) != own.end(), missing = false;
        for (double size : { 0.985, 1.0, ewald::growthOf(plan) })
        {
            Box b = s.box;
            for (double& e : b.edge) e *= size;
            for (reference::Wave w : reference::wavesUpTo(matrixOf(b), ewald::kWavesOfBeta * plan.beta))
            {
                if (w < reference::Wave{ 0, 0, 0 }) for (int& x : w) x = -x;
                missing = missing || !std::binary_search(own.begin(), own.end(), w);
            }
        }
        if (!verdict(!twice && !missing)) std::printf("FAIL waves of the direct sum: %s\n", twice ? "one twice" : "some are missing");
    }
    double most[4] = {}, away = 0.0, rounding = 0.0;
    std::array<double, 3> method{}, usual{};
    for (int step = 0; step < 3; ++step)
    {
        Box b = s.box;
        for (double& e : b.edge) e *= step == 1 ? ewald::growthOf(plan) - 0.005 : step == 2 ? 0.99 : 1.0; // the plan has to be good for this
        place(b, step);
        if (wrong == 4 && step) { Box other = b; other.edge[0] *= 1.0001; NEED(cudaMemcpy(d.d_box, other.edge.data(), 3 * sizeof(double), cudaMemcpyHostToDevice)); }
        std::vector<Vec> f1, f2, f3;
        Accumulators     a1, a2, a3;
        launch(mesh, plain, f1, a1), launch(mesh, whole, f2, a2), launch(mesh, plain, f3, a3);
        bool same = true;
        for (size_t i = 0; i < nq; ++i) same = same && f1[i] == f3[i];
        if (!verdict(same)) std::printf("FAIL the same step twice gives other bits\n");
        const Matrix            h = matrixOf(b);
        const double            v = reference::volume(h), net = s.el.net;
        const reference::Result exact = reference::exact(h, fraction, q, s.el.epsfac, plan.beta);
        const reference::Result ideal = plan.direct ? reference::overWaves(h, fraction, q, s.el.epsfac, plan.beta, own_) : reference::mesh(h, fraction, q, s.el.epsfac, plan.beta, plan.mesh, ewald::kOrder, false);
        const reference::Result full  = units.empty() ? ideal : reference::overWaves(h, fraction, q, s.el.epsfac, plan.beta, units); // for the step with virial and energies
        const auto   e1 = reference::difference(f1, ideal.force), e2 = reference::difference(f2, full.force);
        const double own = 0.5 * reference::pi * s.el.epsfac * net * net / (plan.beta * plan.beta), stock = 0.5 * reference::pi * s.el.epsfac * net * net / (s.el.beta * s.el.beta);
        const double energy = full.energy - own / v, extra = 0.5 * own / v + (stock / (v * v) - 0.5 * stock / v);
        double       scale = 0.0, off = 0.0;
        static const int pair[6][2] = { { 0, 0 }, { 1, 1 }, { 2, 2 }, { 0, 1 }, { 0, 2 }, { 1, 2 } };
        for (int c = 0; c < 6; ++c)
        {
            const size_t a = size_t(pair[c][0]), e = size_t(pair[c][1]);
            const double want = full.virial[a][e] + (a == e ? extra : 0.0), got = a2.sums.virialMesh[wrong == 5 && c > 3 ? 9 - c : c];
            scale = std::max(scale, std::fabs(want)), off = std::max(off, std::fabs(got - want));
            away = std::max(away, std::fabs(ideal.virial[a][e] - exact.virial[a][e]) * 2.0 * 16.6054 / v);
            if (std::getenv("SHOW")) std::printf("  step %d virial %d: %.8g, FP64 %.8g, exact %.8g; energy %.9g\n", step, c, got, want, exact.virial[a][e] + (a == e ? extra : 0.0), energy);
        }
        const double energyOff = std::fabs(a2.energy[kEnCoulRecip] - energy) / std::fabs(energy);
        // unitsKernel rounds the forces of each block to 2^-11, as the shared launch does on all other steps, and the pieces of the waves round their sum. Only what is beyond that counts here
        const double grain = plan.direct ? std::sqrt(std::max(1, mesh.alone().units > 0 ? mesh.alone().blocks() : 1) / 12.0) / 2048.0 / e2[2] : 0.0, once = plan.direct ? std::sqrt(1.0 / 12.0) / 2048.0 / e1[2] : 0.0;
        rounding = std::max(rounding, grain);
        // The rms of so many independent roundings (the forces add up to zero) exceeds its expected value by this factor once in 30,000 times. One rounding alone never exceeds sqrt(3)
        const double byChance = std::pow(1.0 + 4.0 * std::sqrt(2.0 / (9.0 * std::max(3.0, 3.0 * double(nq) - 3.0))), 1.5);
        most[0] = std::max({ most[0], e1[0] - std::min(byChance, std::sqrt(3.0)) * once, e2[0] - byChance * grain }), most[1] = std::max({ most[1], e1[1] - 6.0 * once, e2[1] - 6.0 * grain }), most[2] = std::max(most[2], energyOff), most[3] = std::max(most[3], off / std::max(scale, 0.1 * std::fabs(full.energy)));
        if (!verdict(a1.energy[kEnCoulRecip] == 0.0 && a1.sums.virialMesh[0] == 0.0)) std::printf("FAIL a plain step has added to the sums\n");
        if (step == 1) method = reference::difference(ideal.force, exact.force);
        if (step == 0)
        {
            // total forces against the truth: ours, and stock's usual settings
            const auto sum = [](std::vector<Vec> a, const std::vector<Vec>& c) {
                for (size_t i = 0; i < a.size(); ++i)
                    for (size_t j = 0; j < 3; ++j) a[i][j] += c[i][j];
                return a;
            };
            const double least = ewald::smallestHeight(b), sure = 6.0 / (0.49 * least);
            if (nq <= 1000 && reference::volume(h) < 8000.0) // stock's mesh would take too much memory in larger boxes
            {
                const auto truth = sum(reference::exact(h, fraction, q, s.el.epsfac, sure).force, reference::pairs(h, fraction, q, s.el.epsfac, sure, 0.49 * least));
                const auto ours  = sum(f1, reference::pairs(h, fraction, q, s.el.epsfac, plan.beta, plan.rc));
                std::array<int, 3> n4{};
                const auto         l = ewald::lengths(b);
                for (size_t c = 0; c < 3; ++c) // the next number without factors but 2, 3 and 5
                    for (n4[c] = int(std::ceil(l[c] / 0.12)); ; ++n4[c])
                    {
                        int rest = n4[c];
                        for (int f : { 2, 3, 5 }) while (rest % f == 0) rest /= f;
                        if (rest == 1) break;
                    }
                const auto theirs = sum(reference::mesh(h, fraction, q, s.el.epsfac, s.el.beta, n4, 4, true).force, reference::pairs(h, fraction, q, s.el.epsfac, s.el.beta, 1.1));
                const auto a = reference::difference(ours, truth), c = reference::difference(theirs, truth);
                usual = { a[0], c[0], a[2] };
            }
            // the virial of the reference: 1/2 dE/d(strain)
            if (plan.direct && nq > 10 && nq <= 500)
            {
                double worst = 0.0;
                for (size_t a = 0; a < 3; ++a)
                    for (size_t c = 0; c < 3; ++c)
                    {
                        double e[2];
                        for (int sign = 0; sign < 2; ++sign)
                        {
                            Matrix g = h;
                            for (size_t row = 0; row < 3; ++row) g[row][a] += (sign ? -1e-4 : 1e-4) * h[row][c]; // x_a -> x_a + eps x_c
                            e[sign] = reference::exact(g, fraction, q, s.el.epsfac, plan.beta, 2.2, false).energy;
                        }
                        worst = std::max(worst, std::fabs((e[0] - e[1]) / 4e-4 - exact.virial[c][a]));
                    }
                if (!verdict(worst < 1e-5 * scale)) std::printf("FAIL virial of the reference: off by %.1e of %.1e\n", worst, scale);
            }
        }
    }
    // Limits. The forces of two charges are small beside the parts that they are made of, and a few large charges carry large ones: `few`.
    // In long boxes the potential is large beside the forces: with the same sum in FP32, scipy's transforms are off by 5e-6 to 7e-6 (rms) there: `thin`.
    // The virial of two charges is about 1 kJ/mol, and each of its 300 sums is rounded to 2^-24. Each component is a difference of parts that are half as large as the energy: in the large
    // box with 100 charges 13 kJ/mol are left of 116, so the energy sets the scale there.
    // The method: relative to the rms force, which is small in dilute boxes; two box vectors at 20 degrees to each other cost another factor of 1.6.
    const auto   edges = std::minmax({ k.edge[0], k.edge[1], k.edge[2] });
    const double few = nq < 10 || k.big > 0.0 ? 10.0 : 1.0, thin = edges.second > 10.0 * edges.first ? 3.5 : 1.0;
    const bool   ok  = most[0] < 2e-6 * few * thin && most[1] < 2e-5 * few * thin && most[2] < 1e-6 && most[3] < (nq < 10 ? 1e-5 : 1e-6) && method[0] < 1e-4 * few && away < 0.01 * few;
    verdict(ok);
    std::printf("%s   against FP64: forces rms %.1e largest %.1e, energy %.1e, virial %.1e;  method, largest box: %.1e, %.0e bar", ok ? "ok  " : "FAIL", most[0], most[1], most[2], most[3], method[0], away);
    if (rounding > 0.0) std::printf(";  without %.1e for the rounding of %d blocks", rounding, std::max(1, mesh.alone().units > 0 ? mesh.alone().blocks() : 1));
    if (usual[1] > 0.0) std::printf(";  total forces against the truth: ours %.1e, stock's usual %.1e (of rms %.0f)", usual[0], usual[1], usual[2]);
    std::printf("\n");
    if (!verdict(fence.untouched())) std::printf("FAIL something behind the shared memory of a block was written\n");
    if (!plan.direct && !wrong && nq > 10)
    {
        // Lists that are too small: they must say so. With more and more room, as the loop gives it, the forces come back bit for bit.
        std::vector<Vec> want, got;
        Accumulators     acc;
        Step             search{};
        search.search = true;
        launch(mesh, search, want, acc);
        const fft::Plan& f     = mesh.device().f;
        const int        fullest = acc.fill[kFillOther];
        if (!fft::beams(f))
        {
            std::vector<int> count(size_t(f.nx), 0);
            for (size_t i = 0; i < nq; ++i) ++count[size_t(ewald::firstPoint(p[size_t(slotOf[charged[i]])].x, f.nx))];
            if (!verdict(fullest == *std::max_element(count.begin(), count.end()))) std::printf("FAIL the fullest plane has %d charges, not %d\n", *std::max_element(count.begin(), count.end()), fullest);
        }
        Room room;
        room.charges = float(fullest / 4.5 / (fft::beams(f) ? ewald::kBeamList : ewald::kPlaneList));
        int tries = 0;
        for (bool full = true; full; ++tries, room.charges *= 1.5f)
        {
            const Mesh other(told, plan, card, room, k.way);
            arrived();
            other.remap(stream, d.st);
            launch(other, plain, got, acc, kRoomCharges);
            full = acc.flags;
            if (!verdict(full == (other.device().capacity < fullest) && (full || got == want) && tries <= 4))
            {
                std::printf("FAIL lists with %d places for %d charges: flags %x, forces %s, try %d\n", other.device().capacity, fullest, acc.flags, got == want ? "same" : "other", tries);
                break;
            }
        }
        // Capacities are whole blocks of 32. With at most 32 charges in the fullest list none can be too small.
        if (!verdict(tries > 1 || fullest <= 32)) std::printf("FAIL no list was too small\n");
    }
    for (void* a : { (void*)d.st.slotOfInput, (void*)d.st.inputOfSlot, (void*)d.st.f, (void*)d.st.p, (void*)d.st.x, (void*)d.d_box, (void*)d.d_epoch, (void*)d.st.acc }) cudaFree(a);
    cudaStreamDestroy(stream);
}

// What the planner chooses must be possible on every card. Random boxes, rectangular and tilted, and numbers of charges, with a rough stand-in for chargesFit()
static void plans()
{
    std::mt19937                           rng(79), crowds(97);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    int                                    wrong = 0, count[2][2] = {}, none = 0, moved = 0, forced[3] = {}, wrongForced = 0;
    size_t                                 shared = 0;
    Card kinds[4]; // V100, RTX 2070, RTX 4000 Ada, H100
    kinds[0].arch = 70, kinds[0].sms = 80, kinds[1].arch = 75, kinds[1].sms = 36, kinds[2].arch = 89, kinds[2].sms = 48, kinds[3].arch = 90, kinds[3].sms = 132;
    kinds[0].sharedBytes = 98304, kinds[1].sharedBytes = 65536, kinds[2].sharedBytes = 101376, kinds[3].sharedBytes = 232448;
    for (int i = 0; i < 4000; ++i)
    {
        const Card& card = kinds[i / 2 % 4];
        System s;
        for (double& e : s.box.edge) e = 5.0 * std::pow(12.0, u(rng));
        if (i % 3 == 0) s.box.tilt = { float(u(rng) - 0.5), float(u(rng) - 0.5), float(u(rng) - 0.5) };
        const double volume = s.box.volume();
        const size_t n = size_t(std::min(2e6, 8.0 * volume)), m = std::min(n / 4, size_t(std::pow(10.0, 5.0 * u(rng))));
        s.el.form = Coulomb::Ewald, s.el.rc = 1.1, s.el.beta = 2.839;
        s.x.resize(n), s.charge.assign(n, 0.0f);
        for (size_t k = 0; k < m; ++k) s.charge[k] = 1.0f;
        int        asked = 0;
        const auto fits = [&](double rc) { return ++asked, ewald::partnersOf(double(m), rc + 0.25, volume) <= 300.0 && rc < 0.44 * ewald::smallestHeight(s.box); };
        for (double size : { 1.0, 0.991, 1.03 }) // the box of later plans
        {
            Box now = s.box;
            for (double& e : now.edge) e *= size;
            const Frame frame{ now, &s.x };
            const double height = ewald::smallestHeight(now);
            ChargePlan p;
            try { p = planCharges(s, frame, fits, card, ewald::Wish{}); }
            catch (const NoRoom&) { ++none; continue; }
            bool ok = p.form == Coulomb::Ewald && p.rc <= (m <= size_t(ewald::kMostAllPairs) ? 0.48501 : 0.4501) * height && std::fabs(p.beta * p.rc - ewald::kBetaRc) < 1e-12 && !(m <= 384 && asked);
            if (p.direct)
            {
                const auto h = ewald::boxOfWaves(p, now.tilt).heights();
                const int  axis = h[2] <= h[0] && h[2] <= h[1] ? 2 : h[1] <= h[0] ? 1 : 0;
                ok = ok && m <= size_t(ewald::kMostDirect);
                for (const auto& c : ewald::waveColumns(ewald::boxOfWaves(p, now.tilt), ewald::kWavesOfBeta * ewald::kGrowth * p.beta, axis)) ok = ok && std::abs(c.top) <= ewald::kMostAlong;
                ewald::Waves w;
                w.c.n = int(m), w.keep = ewald::roomForPieces(w, size_t(card.sharedBytes));
                ok = ok && (!w.keep || 4 * (w.shared() + 2048) <= size_t(card.sharedBytes)), shared = std::max(shared, w.shared());
            }
            else
            {
                const auto l = ewald::lengths(now);
                for (size_t d = 0; d < 3; ++d) ok = ok && l[d] / p.mesh[d] * p.beta <= ewald::kBetaSpacing * (1 + 1e-12);
                for (int bytes : { 65536, 98304, 232448 })
                {
                    try { ok = ok && ewald::meshSizes(p.mesh, int(m), bytes, 1.0).capacity > 0; }
                    catch (const NoRoom& e) { std::printf("FAIL %s\n", e.what()), ok = false; }
                }
            }
            // GMX5X_CHARGES=bricks where the charges have crowded together: the same plan if its cutoff fits or the box is so small that nobody asks, otherwise one that fits, if there is any
            {
                ewald::Wish bricks;
                bricks.charges = true, bricks.pairs = i % 2;
                const bool   asks    = i % 2 || n > size_t(ewald::kAllPairsBeads);
                const double crowd   = std::pow(20.0, u(crowds));
                const auto   crowded = [&](double rc) { return crowd * ewald::partnersOf(double(m), rc + 0.25, volume) <= 300.0 && rc < 0.44 * ewald::smallestHeight(s.box); };
                const auto   plan    = [&](const ewald::Wish& w) { try { return planCharges(s, frame, crowded, card, w); } catch (const NoRoom&) { return ChargePlan{}; } };
                const ChargePlan r = plan(ewald::Wish{}), q = plan(bricks);
                const bool       planned = r.form == Coulomb::Ewald;
                const auto points = [&](double rc) { const auto g = ewald::meshFor(now, ewald::kBetaRc / rc); return g[0] && g[1] && g[2]; }; // else more than 512
                bool             any     = false;
                for (const Box& b : { s.box, now })
                    for (const ewald::Way& w : ewald::ways(double(n), double(m), b, ewald::shareOf(card), bricks)) any = any || (w.rc <= 0.45 * height && (w.direct || points(w.rc)) && crowded(w.rc));
                const int kind = !planned || !asks || crowded(r.rc) ? 0 : any ? 1 : 2;
                ++forced[kind];
                const bool good = kind == 1 ? crowded(q.rc) && q.rc <= 0.4501 * height && !(q == r) : q == r;
                if (!good && ++wrongForced < 5) std::printf("FAIL GMX5X_CHARGES=bricks, %zu charges in a box of %.2f nm: cutoff %.3f, without the switch %.3f, case %d\n", m, now.edge[0], q.rc, r.rc, kind);
            }
            static ChargePlan first;
            if (size == 1.0) first = p, ++count[p.direct][s.box.tilted()];
            else moved += p.rc != first.rc || p.direct != first.direct;
            if (!ok && ++wrong < 5) std::printf("FAIL plan for %zu charges in %.2f x %.2f x %.2f nm: %s, rc %.3f, mesh %d %d %d\n", m, now.edge[0], now.edge[1], now.edge[2], p.direct ? "direct" : "mesh", p.rc, p.mesh[0], p.mesh[1], p.mesh[2]);
        }
    }
    std::printf("%s plans for 4000 boxes: mesh %d + %d tilted, direct sum %d + %d tilted, no plan %d times; another cutoff in a box 1 %% smaller or 3 %% larger %d times; most shared memory of the direct sum %zu\n",
                verdict(!wrong && !none && shared + 2048 <= 48 * 1024) ? "ok  " : "FAIL", count[0][0], count[0][1], count[1][0], count[1][1], none, moved, shared);
    std::printf("%s with GMX5X_CHARGES=bricks: the same plan %d times, another one whose cutoff fits %d times, no cutoff fits %d times\n", verdict(!wrongForced && forced[1] > 0 && forced[2] > 0) ? "ok  " : "FAIL", forced[0], forced[1], forced[2]);
}

// Boxes that breathe, shrink and grow. As long as a plan is in use, its waves have to reach as far as in FP64 and no pair may have two images within the cutoff; and it may not have many more waves
// than a new one. The loop asks when a height has left the range from 0.98 to growthOf() of what it was when the plan was made or kept
static void holds(bool onlyHeights) // onlyHeights: a planted mistake
{
    std::mt19937                           rng(80);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    Card                                   card;
    card.arch = 89, card.sms = 48, card.sharedBytes = 102400;
    int kept = 0, renewed = 0, wrong = 0, sums = 0, checked = 0;
    const auto wavesOf = [](const ChargePlan& p, const Box& box) {
        const auto h     = ewald::boxOfWaves(p, box.tilt).heights();
        long long  count = 0;
        for (const auto& c : ewald::waveColumns(ewald::boxOfWaves(p, box.tilt), ewald::kWavesOfBeta * ewald::kGrowth * p.beta, h[2] <= h[0] && h[2] <= h[1] ? 2 : h[1] <= h[0] ? 1 : 0)) count += c.top < 0 ? -c.top : 2 * c.top + 1;
        return double(count);
    };
    // How many waves that this box needs are not in the plan? Counted one by one, with reciprocal vectors from cross products and not with the formula of the planner
    const auto packed = [](int x, int y, int z) { return ((x + 1024LL) << 40) + ((y + 1024LL) << 20) + (z + 1024LL); };
    std::vector<long long> have;
    const auto             collect = [&](const ChargePlan& p, const Tilt& tilt) {
        const Box b = ewald::boxOfWaves(p, tilt);
        have.clear();
        for (const auto& c : ewald::waveColumns(b, ewald::kWavesOfBeta * ewald::kGrowth * p.beta, 2))
            for (int k = c.top < 0 ? 1 : -c.top; k <= std::abs(c.top); ++k) have.push_back(packed(c.x, c.y, c.z + k));
        std::sort(have.begin(), have.end());
    };
    const auto missing = [&](const ChargePlan& p, const Box& box) {
        const auto   v      = box.matrix();
        const double volume = v[0][0] * v[1][1] * v[2][2], most = ewald::kWavesOfBeta * p.beta;
        double       r[3][3];
        int          reach[3], lost = 0;
        for (int d = 0; d < 3; ++d)
        {
            const auto &a = v[size_t(d + 1) % 3], &b = v[size_t(d + 2) % 3];
            for (int k = 0; k < 3; ++k) r[d][k] = (a[size_t(k + 1) % 3] * b[size_t(k + 2) % 3] - a[size_t(k + 2) % 3] * b[size_t(k + 1) % 3]) / volume;
            reach[d] = int(most * std::sqrt(v[size_t(d)][0] * v[size_t(d)][0] + v[size_t(d)][1] * v[size_t(d)][1] + v[size_t(d)][2] * v[size_t(d)][2])) + 1;
        }
        const auto in = [&](int x, int y, int z) { return std::binary_search(have.begin(), have.end(), packed(x, y, z)); };
        for (int x = 0; x <= reach[0]; ++x)
            for (int y = x ? -reach[1] : 0; y <= reach[1]; ++y)
                for (int z = x || y ? -reach[2] : 1; z <= reach[2]; ++z)
                {
                    double q = 0.0;
                    for (int k = 0; k < 3; ++k) q += std::pow(x * r[0][k] + y * r[1][k] + z * r[2][k], 2);
                    lost += q <= most * most && !in(x, y, z) && !in(-x, -y, -z);
                }
        return lost;
    };
    int  counted = 0, short_ = 0;
    bool stale   = true;
    for (int i = 0; i < 300; ++i)
    {
        System s;
        for (double& e : s.box.edge) e = 5.0 * std::pow(6.0, u(rng));
        if (i % 3 == 0) s.box.tilt = { float(u(rng) - 0.5), float(u(rng) - 0.5), float(u(rng) - 0.5) };
        const double volume = s.box.volume();
        const size_t n = size_t(std::min(2e5, 8.0 * volume)), m = std::min(n / 4, size_t(std::pow(10.0, 3.3 * u(rng))));
        s.el.form = Coulomb::Ewald, s.el.rc = 1.1, s.el.beta = 2.839;
        s.x.resize(n), s.charge.assign(n, 0.0f);
        for (size_t k = 0; k < m; ++k) s.charge[k] = 1.0f;
        const auto fits = [&](double rc) { return ewald::partnersOf(double(m), rc + 0.25, volume) <= 300.0 && rc < 0.44 * ewald::smallestHeight(s.box); };
        ChargePlan p = planCharges(s, Frame{ s.box, &s.x }, fits, card, ewald::Wish{});
        sums += p.direct, stale = true;
        Box        now  = s.box;
        auto       from = now.heights();
        double     drift[3];
        for (double& d : drift) d = 0.006 * (u(rng) - 0.5);
        for (int step = 0; step < 80; ++step)
        {
            for (size_t d = 0; d < 3; ++d) now.edge[d] *= 1.0 + drift[d] + 0.008 * (u(rng) - 0.5);
            const auto h = now.heights();
            bool       outside = false, good = true;
            for (size_t d = 0; d < 3; ++d) outside = outside || h[d] < 0.98 * from[d] || h[d] > ewald::growthOf(p) * from[d];
            if (!onlyHeights) outside = outside || !chargesReach(p, now);
            if (!outside)
            {
                if (!p.direct) continue;
                ++checked;
                for (size_t d = 0; d < 3; ++d) good = good && 2.0 * p.rc < h[d];
                if (checked % 20 == 0 || now.edge[0] > 1.028 * ewald::edgeOfClass(p.mesh[0]) || now.edge[1] > 1.028 * ewald::edgeOfClass(p.mesh[1]))
                {
                    if (stale) collect(p, now.tilt), stale = false;
                    const int lost = missing(p, now);
                    ++counted, short_ += lost > 0, good = good && lost == 0;
                }
            }
            else
            {
                const bool       hold = chargesHold(s, Frame{ now, &s.x }, p, fits, card, ewald::Wish{});
                const ChargePlan q    = planCharges(s, Frame{ now, &s.x }, fits, card, ewald::Wish{});
                good = hold ? p.direct == q.direct && p.rc == q.rc && (p.direct ? wavesOf(p, now) < 1.2 * wavesOf(q, now) + 10.0 : p == q) : !(p == q);
                hold ? ++kept : ++renewed;
                if (!hold) p = q, stale = true;
                from = h;
            }
            if (!good && ++wrong < 5) std::printf("FAIL %s plan of box %d in step %d: %s, rc %.3f, box %.3f x %.3f x %.3f\n", outside ? "new or kept" : "used", i, step, p.direct ? "direct" : "mesh", p.rc, now.edge[0], now.edge[1], now.edge[2]);
        }
    }
    std::printf("%s 300 boxes that change, %d with a direct sum: %d plans kept, %d made anew; %d looks between them, all waves counted in %d of these: some are missing in %d\n", verdict(!wrong && kept > 100 && renewed > 100 && counted > 500) ? "ok  " : "FAIL", sums, kept, renewed, checked, counted, short_);
}

int main(int argc, char** argv)
{
    setenv("GMX5X_CHARGES", "bricks", 1);
    const ewald::Wish read = ewald::Wish::fromEnvironment();
    setenv("GMX5X_CHARGES", "all", 1);
    std::printf("%s the wish reads GMX5X_CHARGES\n", verdict(read.charges && !read.pairs && !ewald::Wish::fromEnvironment().charges) ? "ok  " : "FAIL");
    unsetenv("GMX5X_CHARGES");
    const int from = argc > 1 ? std::atoi(argv[1]) : -1, to = argc > 2 ? std::atoi(argv[2]) : argc > 1 ? from : 1000; // -1: the plans
    const int wrong = std::getenv("WRONG") ? std::atoi(std::getenv("WRONG")) : 0;
    cudaDeviceProp prop{};
    NEED(cudaGetDeviceProperties(&prop, 0));
    Card card;
    card.arch = prop.major * 10 + prop.minor, card.sms = prop.multiProcessorCount, card.sharedBytes = int(prop.sharedMemPerBlockOptin), card.memory = prop.totalGlobalMem;
    std::printf("%s, %d bytes of shared memory per block\n", prop.name, card.sharedBytes);
    const auto start = std::chrono::steady_clock::now();
    if (from < 0) plans(), holds(wrong == 6);
    for (int i = 0; i < int(sizeof(kCases) / sizeof(kCases[0])); ++i)
        if (from <= i && i <= to) run(kCases[i], i, wrong, card);
    std::printf("%s, %.0f s", bad ? "PROBLEMS" : "all good", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    if (std::getenv("HASH")) std::printf(", hash %016llx", (unsigned long long)hash);
    std::printf("\n");
    return bad != 0;
}
