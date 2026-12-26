// Thermostat, barostats and removal of centre-of-mass motion of CG-V79 against the compiled code of stock GROMACS (SOLIS):
//   solis_coupling_test.sh        builds and runs this for the CPU
// solis_coupling_test [runs] [steps] ; exit code 0 = all good. Two trajectories of a random gas side by side, with the same random forces and virials:
// one with couplingKernel and moveKernel, one with the functions of libgromacs.so. In the middle of each run ours goes through a checkpoint, with the
// same bits as without it. Next to every launch another one makes its random numbers itself, with the same bits. WRONG=1..12 plants a mistake, then the
// test must fail. SHOW=RUN prints a run step by step.
#include "solis_v79_coupling.cuh"
#include "solis_stock_coupling.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace gmx5x::v79;
using coupling::kBoltz;
using coupling::kPresfac;

static int  bad = 0;
static void report(const char* what, double worst, double limit)
{
    std::printf("%s %-66s %.1e (limit %.1e)\n", worst <= limit ? "ok  " : "FAIL", what, worst, limit);
    bad += !(worst <= limit);
}
static uint32_t wordOf(float w)
{
    uint32_t u;
    std::memcpy(&u, &w, 4);
    return u;
}

// What the step loop would write: the energy that belongs to this step
struct EnergyRecord
{
    const CouplingSettings* d_p;
    double*                 d_energy;
    __device__ void operator()(int lane, const CouplingShared& now) const
    {
        if (lane == 0) *d_energy = couplingEnergy(*d_p, now.thermostatWork, now.barostatWork, now.nextBox, now.boxVelocity);
    }
};

// couplingKernel with the numbers of the table and, on copies, with numbers of its own: 1 if any bit differs
template<class Writer>
static int bothWays(cudaStream_t stream, const Step& s, const CouplingSettings& p, const State& st, CouplingState& cs, Move& move, const CouplingNumbers& numbers, const Writer& writer)
{
    struct Copy
    {
        CouplingState cs;
        Accumulators  acc;
        Move          move;
    };
    static Copy own; // zeros between the members in both
    std::memcpy(&own.cs, &cs, sizeof cs), std::memcpy(&own.acc, st.acc, sizeof own.acc), std::memcpy(&own.move, &move, sizeof move);
    State other = st;
    other.box = own.cs.box, other.acc = &own.acc;
    couplingKernel<NoRecord><<<1, coupling::kThreads, 0, stream>>>(s, &p, other, &own.cs, &own.move, nullptr, NoRecord{});
    couplingKernel<Writer><<<1, coupling::kThreads, 0, stream>>>(s, &p, st, &cs, &move, numbers.table(), writer);
    if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(3);
    return std::memcmp(&own.cs, &cs, sizeof cs) != 0 || std::memcmp(&own.acc, st.acc, sizeof own.acc) != 0 || std::memcmp(&own.move, &move, sizeof move) != 0;
}

struct Worst
{
    int    runs = 0;
    double box = 0, speed = 0, x = 0, v = 0, energy = 0, pressure = 0, lambda = 0, change = 0;
};

int main(int argc, char** argv)
{
    const int turns = argc > 1 ? std::atoi(argv[1]) : 400, steps = argc > 2 ? std::atoi(argv[2]) : 120;
    const int wrong = std::getenv("WRONG") ? std::atoi(std::getenv("WRONG")) : 0, show = std::getenv("SHOW") ? std::atoi(std::getenv("SHOW")) : -1;
    static const char* const kinds[4] = { "no barostat", "Berendsen", "C-rescale", "Parrinello-Rahman" };
    static const char* const types[4] = { "isotropic", "semi-isotropic", "anisotropic", "surface tension" };
    std::mt19937_64                        rng(79);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::normal_distribution<double>       normal;
    const auto   pick = [&](std::initializer_list<int> list) { return *(list.begin() + size_t(u(rng) * double(list.size()))); };
    Worst        worst[4][4][2];
    int          stopped = 0, restarts = 0, otherBits = 0, leftovers = 0, otherWay = 0;
    cudaStream_t stream;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return 3;

    for (int turn = 0; turn < turns; ++turn)
    {
        // ---- a random run
        const int   n = 60 + int(u(rng) * 300);
        StockInput  in;
        const float ref = float(250 + 100 * u(rng));
        in.dt = double(float(pick({ 2, 5, 10, 20, 30 }) * 0.001)), in.seed = int64_t(rng() >> pick({ 1, 20, 40 }));
        in.barostat = turn % 4, in.boxCoupling = in.barostat ? turn / 4 % 4 : 0;
        if (in.barostat == 2 && in.boxCoupling == 2) in.boxCoupling = 1;
        const bool angles = in.barostat != 3 || in.boxCoupling < 2, tilted = angles && turn / 16 % 2, iso = in.boxCoupling == 0, aniso = in.boxCoupling == 2, tension = in.boxCoupling == 3;
        in.nTc = 1 + turn % 8, in.nCom = turn % 5;
        in.nsttcouple = pick({ 1, 2, 5, 10, 20 }), in.nstpcouple = in.barostat ? pick({ 1, 2, 5, 10 }) : 0, in.nstcomm = in.nCom ? pick({ 1, 3, 10, 50 }) : 0;
        in.ensembleT = ref, in.tauP = float(1 + 4 * u(rng));
        for (int g = 0; g < in.nTc; ++g) in.refT[g] = in.barostat ? ref : float(250 + 100 * u(rng)), in.tauT[g] = turn % 7 == 3 && g == 1 ? -1.0f : turn % 9 == 0 && g == 0 ? 0.0f : float(0.05 + u(rng));
        double box[3] = { 6 + 6 * u(rng), 6 + 6 * u(rng), 6 + 6 * u(rng) };
        for (int d = 0; d < 3; ++d) in.box[d][d] = float(box[d]);
        if (tilted)
        {
            const bool standard = turn / 32 % 2; // a rhombic dodecahedron, hexagon in the xy plane
            in.box[1][0] = float(box[0] * (standard ? 0.5 : u(rng) - 0.5)), in.box[2][0] = float(box[0] * (standard ? 0.5 : u(rng) - 0.5)), in.box[2][1] = float(box[1] * (standard ? 1.0 / 3 : u(rng) - 0.5));
        }
        const double volume = box[0] * box[1] * box[2], gas = 1.5 * n * kBoltz * ref; // kinetic energy
        const double bar = 2 * kPresfac * gas / 3 / volume;                           // and its pressure
        const double strength = in.barostat == 3 ? 0.03 * in.tauP * in.tauP * 100 / volume / 13 : 0.004 * in.tauP / (std::max(1, in.nstpcouple) * in.dt); // relative change per step of about 1e-3
        for (int d = 0; d < 3; ++d)
        {
            in.refP[d]     = d == 1 && !aniso ? in.refP[0] : d == 2 && iso ? in.refP[0] : float(bar * (2 * u(rng) - 0.5) * (tension && d == 0 ? box[2] : 1.0));
            in.compress[d] = d == 1 && !aniso ? in.compress[0] : d == 2 && iso ? in.compress[0] : turn % 13 == 0 && d == 2 ? 0.0f : float(strength / bar * (0.3 + u(rng)));
        }
        in.tailPressure = turn % 3 ? 0.0 : -0.5 * bar * volume * volume * u(rng);
        std::vector<int> size(8, 0);
        for (int i = 0; i < n; ++i)
        {
            const float m = float(20 + 60 * u(rng));
            in.mass.push_back(m), in.tc.push_back((unsigned short)(i % 11 == 0 ? in.nTc - 1 : int(u(rng) * in.nTc)));
            in.com.push_back((unsigned short)(in.nCom == 0 ? 0 : in.nCom == 1 && turn % 2 ? 0 : i % 17 == 0 ? 4 : int(u(rng) * in.nCom)));
            in.frozen.push_back((unsigned short)(turn % 4 == 1 && turn % 3 == 0 && i % 10 == 0 ? 1 + i / 10 % 7 : 0));
            ++size[in.tc.back()];
            for (int d = 0; d < 3; ++d)
            {
                in.x.push_back(float(box[d] * u(rng)));
                in.v.push_back(in.frozen.back() >> d & 1 ? 0.0f : float(std::sqrt(kBoltz * ref / m) * normal(rng) + 0.3 * in.com.back()));
            }
        }
        for (int g = 0; g < in.nTc; ++g) in.nrdf[g] = turn % 6 == 0 && g == 2 ? 0.0f : turn % 5 == 0 && g == 1 ? float(2 + turn % 2) : float(std::max(3.0, 3.0 * size[size_t(g)] - 2.5));

        // ---- the same run for CG-V79
        CouplingSettings p;
        p.dt = in.dt, p.seed = in.seed + (wrong == 5), p.nTc = in.nTc, p.nCom = in.nCom, p.nsttcouple = in.nsttcouple, p.nstpcouple = in.nstpcouple, p.nstcomm = in.nstcomm;
        for (int g = 0; g < 8; ++g) p.nrdf[g] = in.nrdf[g], p.refT[g] = in.refT[g], p.tauT[g] = in.tauT[g];
        p.barostat = Barostat(in.barostat), p.boxCoupling = BoxCoupling(in.boxCoupling), p.tauP = in.tauP, p.ensembleT = in.ensembleT;
        for (int d = 0; d < 3; ++d) p.refP[d] = in.refP[d], p.compress[d] = in.compress[d];
        const double ax = in.box[0][0], by = in.box[1][1], cz = in.box[2][2], ratio[3] = { in.box[1][0] / ax, in.box[2][0] / ax, in.box[2][1] / by };
        for (int d = 0; d < 3; ++d) p.tilt[d] = wrong == 2 ? 0.0 : ratio[d];
        p.shape[0] = by / ax, p.shape[1] = cz / ax, p.tailPressure = wrong == 6 ? 0.0 : in.tailPressure;
        checkCoupling(p);
        std::vector<float4> x((size_t(n))), v((size_t(n)));
        std::vector<uint4>  pack4((size_t(n)));
        Accumulators        acc{};
        for (size_t i = 0; i < size_t(n); ++i)
        {
            const uint32_t word = uint32_t(rng() & 0xfff) | uint32_t(in.tc[i]) << bead::kTcShift | uint32_t(wrong == 4 && in.com[i] == 4 ? 0 : in.com[i]) << bead::kComShift | in.frozen[i] * bead::kFrozenX;
            float          w;
            std::memcpy(&w, &word, 4);
            x[i] = make_float4(in.x[3 * i], in.x[3 * i + 1], in.x[3 * i + 2], w), v[i] = make_float4(in.v[3 * i], in.v[3 * i + 1], in.v[3 * i + 2], 1.0f / in.mass[i]);
        }
        const auto kinetic = [&](double (&sum)[kMaxTcGroups][6]) {
            for (size_t i = 0; i < size_t(n); ++i)
            {
                const double a = v[i].x, b = v[i].y, c = v[i].z, h = 0.5 * in.mass[i], e[6] = { h * a * a, h * b * b, h * c * c, h * a * b, h * a * c, h * b * c };
                for (int k = 0; k < 6; ++k) sum[in.tc[i]][k] += e[k];
            }
        };
        Box start;
        start.edge = { ax, by, cz }, start.tilt = { float(ratio[0]), float(ratio[1]), float(ratio[2]) };
        CouplingCheckpoint nothing;
        kinetic(nothing.half);
        CouplingState cs   = startCoupling(start, nothing);
        int64_t       step = turn % 2 ? int64_t(u(rng) * 1e10) : 0;
        State         st;
        st.n = n, st.x = x.data(), st.v = v.data(), st.p = pack4.data(), st.box = cs.box, st.tilt = start.tilt, st.tilted = tilted, st.epochStart = &step, st.acc = &acc;
        Move       move{};
        double     energy = 0;
        CouplingSettings else_ = p; // for the numbers only
        else_.seed += wrong == 10;
        CouplingNumbers numbers(else_, stream);
        const auto      launch = [&](const Step& s) { otherWay += bothWays(stream, s, p, st, cs, move, numbers, EnergyRecord{ &p, &energy }); };
        // the first launch of a run: what the update of the first step needs
        const auto begin = [&] {
            numbers.reach(stream, wrong == 10 ? &else_ : &p, step, true);
            const CouplingStep last = couplingStep(p, step - 1, false, false);
            Step               s;
            s.offset = -1, s.couple.thermostat = last.thermostat, s.couple.boxSpeed = last.boxSpeed;
            launch(s);
            if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(3); // before the host reads lambda or changes the step, both are in its memory
        };
        begin();
        StockCoupling* stock = stockStart(in);
        Worst&         w     = worst[in.barostat][in.boxCoupling][tilted];
        StockOutput    out;
        const int      nstenergy = pick({ 1, 7, 20 });
        const bool     planar = turn / 2 % 2; // use what CouplingStep::planar allows
        if (turn == show)
            std::printf("run %d: %d beads, dt %g, %s %s, tau-p %g, periods %d %d %d, box %g %g %g, tilt %g %g %g, p %g %g %g, compressibility %g %g %g, tail %g, step %lld\n", turn, n, p.dt, kinds[in.barostat],
                        types[in.boxCoupling], p.tauP, p.nsttcouple, p.nstpcouple, p.nstcomm, ax, by, cz, p.tilt[0], p.tilt[1], p.tilt[2], p.refP[0], p.refP[1], p.refP[2], p.compress[0], p.compress[1],
                        p.compress[2], p.tailPressure, (long long)step);
        ++w.runs;
        for (int t = 0; t < steps; ++t, ++step)
        {
            if (t % CouplingNumbers::kSteps == 0) numbers.reach(stream, &p, step);
            std::vector<float> f(3 * size_t(n));
            for (float& a : f) a = float(300 * normal(rng));
            double fv[6], cv[6], outside[9] = {}; // outside: a pull or a bias on some axes only, not symmetric
            for (int c = 0; c < 6; ++c) fv[c] = gas / 3 * (c < 3 ? 2 * u(rng) - 0.6 : 1.5 * u(rng) - 0.75), cv[c] = gas / 3 * (c < 3 ? 0.6 * u(rng) - 0.2 : 0.2 * u(rng) - 0.1);
            if (turn % 3 != 1) for (int c = 0; c < 9; ++c) outside[c] = turn / 8 % 2 && c % 3 < 2 ? 0.0 : gas / 3 * (u(rng) - 0.5);
            const bool         middle = t == steps / 2;
            const CouplingStep before = couplingStep(p, step - 1, false, false);
            Step               s;
            s.couple                  = couplingStep(p, step, step % nstenergy == 0, middle || (step + 1) % nstenergy == 0);
            const CouplingStep& k     = s.couple;
            // the update as KIRA writes it
            for (size_t i = 0; i < size_t(n); ++i)
            {
                const float lambda = before.thermostat ? cs.lambda[in.tc[i]] : 1.0f;
                float *     a = &x[i].x, *b = &v[i].x;
                for (int d = 0; d < 3; ++d)
                {
                    const float inverse = in.frozen[i] >> d & 1 ? 0.0f : v[i].w, rub = before.boxSpeed && wrong != 3 ? cs.friction[d] : 0.0f;
                    b[d] = lambda * b[d] + f[3 * i + size_t(d)] * inverse * float(p.dt) - rub * b[d];
                    a[d] += b[d] * float(p.dt);
                }
            }
            CouplingSums& sums = acc.sums;
            if (k.kinetic) kinetic(sums.kinetic);
            if (k.stopCom)
                for (size_t i = 0; i < size_t(n); ++i)
                    if (const int g = bead::comGroup(wordOf(x[i].w)); g < kMaxComGroups)
                    {
                        double* c = sums.com[g];
                        c[0] += double(in.mass[i]) * v[i].x, c[1] += double(in.mass[i]) * v[i].y, c[2] += double(in.mass[i]) * v[i].z, c[3] += in.mass[i];
                    }
            const bool sumsOnly = planar && k.planar;
            if (k.pressure)
            {
                for (int c = 0; c < 6; ++c)
                {
                    const int to = wrong == 1 && c < 3 ? 2 - c : c;
                    sums.virialForces[to] = 0.75 * fv[c], sums.virialMesh[to] = 0.25 * fv[c], sums.virialConstraints[to] = cv[c];
                }
                for (int c = 0; c < 9; ++c)
                {
                    const int to = wrong == 8 ? c % 3 * 3 + c / 3 : c; // the matrix the other way round
                    sums.virialPull[to] = 0.4 * outside[c], sums.virialBias[to] = 0.6 * outside[c];
                }
                if (sumsOnly)
                {
                    sums.virialForces[0] += sums.virialForces[1];
                    sums.virialForces[1] = sums.virialForces[3] = sums.virialForces[4] = sums.virialForces[5] = 0.0;
                }
            }
            acc.energy[kEnBond] = 1.0, acc.constraintSum[1] = 1.0;
            if (wrong == 7) std::memcpy(cs.half, sums.kinetic, sizeof(cs.half));
            if (k.any())
            {
                launch(s);
                if (k.moves())
                {
                    if (tilted) moveKernel<true><<<(n + 255) / 256, 256, 0, stream>>>(s, st, &move);
                    else moveKernel<false><<<(n + 255) / 256, 256, 0, stream>>>(s, st, &move);
                }
                if (cudaStreamSynchronize(stream) != cudaSuccess) return 3;
                for (size_t c = 0; c < offsetof(Accumulators, flags) / 8; ++c) leftovers += reinterpret_cast<const double*>(&acc)[c] != 0.0;
                if (k.scaleBox)
                    for (size_t i = 0; i < size_t(n); ++i)
                    {
                        const uint4 now = tilted ? pack<true>(x[i], makePacker(cs.box, st.tilt)) : pack<false>(x[i], makePacker(cs.box, st.tilt));
                        bad += std::memcmp(&now, &pack4[i], sizeof now) != 0;
                    }
            }
            stockStep(*stock, step, f, fv, outside, cv, out);
            if (acc.flags & kFlagsStop)
            {
                ++stopped;
                break;
            }
            // ---- compare
            const double mine[6] = { cs.box[0], cs.box[1], cs.box[2], cs.box[0] * ratio[0], cs.box[0] * ratio[1], cs.box[1] * ratio[2] };
            const double there[6] = { out.box[0][0], out.box[1][1], out.box[2][2], out.box[1][0], out.box[2][0], out.box[2][1] };
            if (turn == show)
                std::printf("%3d%s%s%s  pressure %.7g %.7g %.7g / %.7g %.7g %.7g  box %.8g %.8g %.8g / %.8g %.8g %.8g  speed %.6g %.6g %.6g / %.6g %.6g %.6g  energy %.8g / %.8g\n", t, k.boxSpeed ? " s" : "  ",
                            k.scaleBox ? "b" : " ", k.record ? "e" : " ", cs.pressure[0], cs.pressure[4], cs.pressure[8], out.pres[0][0], out.pres[1][1], out.pres[2][2], cs.box[0], cs.box[1], cs.box[2],
                            out.box[0][0], out.box[1][1], out.box[2][2], cs.boxVelocityBefore[0], cs.boxVelocityBefore[1], cs.boxVelocityBefore[2], out.boxv[0][0], out.boxv[1][1], out.boxv[2][2], energy, out.energy);
            for (int c = 0; c < 6; ++c) w.box = std::max(w.box, std::fabs(mine[c] - there[c]) / box[0]);
            for (int d = 0; d < 3; ++d) w.speed = std::max(w.speed, std::fabs((k.boxSpeed ? cs.boxVelocityBefore[d] : cs.boxVelocity[d]) - out.boxv[d][d]));
            if (k.scaleBox) w.change = std::max(w.change, std::max(std::fabs(double(move.mu.x) - 1.0), std::fabs(double(move.mu.z) - 1.0)));
            if (k.pressure && sumsOnly) w.pressure = std::max({ w.pressure, std::fabs(cs.pressure[0] + cs.pressure[4] - out.pres[0][0] - out.pres[1][1]) / bar, std::fabs(cs.pressure[8] - out.pres[2][2]) / bar });
            else if (k.pressure) for (int c = 0; c < 9; ++c) w.pressure = std::max(w.pressure, std::fabs(cs.pressure[c] - out.pres[c / 3][c % 3]) / bar);
            if (k.record) w.energy = std::max(w.energy, std::fabs(energy - out.energy) / (gas + std::fabs(out.energy)));
            for (int g = 0; g < in.nTc; ++g) w.lambda = std::max(w.lambda, std::fabs(double(out.lambda[g]) - 1.0));
            for (size_t i = 0; i < size_t(n); ++i)
                for (int d = 0; d < 3; ++d)
                {
                    w.x = std::max(w.x, std::fabs(double((&x[i].x)[d]) - out.x[3 * i + size_t(d)]));
                    w.v = std::max(w.v, std::fabs(double((&v[i].x)[d]) - out.v[3 * i + size_t(d)]));
                }
            for (size_t i = 0; i < size_t(n); ++i) bad += bead::tcGroup(wordOf(x[i].w)) != in.tc[i] || v[i].w != 1.0f / in.mass[i];
            // ---- a checkpoint after this step: write it, read it, and go on with what was read
            if (middle)
            {
                const CouplingState went = cs;
                CouplingCheckpoint  c    = saveCoupling(cs);
                Box                 now  = start;
                for (int d = 0; d < 3; ++d) now.edge[size_t(d)] = double(float(cs.box[d]) * (wrong == 9 ? 1.0000001f : 1.0f));
                cs = startCoupling(now, c);
                ++step, begin(), --step; // begins with the step after this one
                const auto same = [&](const auto& a, const auto& b) { otherBits += std::memcmp(&a, &b, sizeof a) != 0; };
                same(went.box, cs.box), same(went.boxVelocity, cs.boxVelocity), same(went.pressure, cs.pressure), same(went.half, cs.half), same(went.barostatWork, cs.barostatWork);
                same(went.thermostatWork, cs.thermostatWork), same(went.thermostatWorkBefore, cs.thermostatWorkBefore), same(went.boxVelocityBefore, cs.boxVelocityBefore);
                if (k.any()) same(went.lambda, cs.lambda), same(went.friction, cs.friction);
                ++restarts;
            }
        }
    }
    Worst all;
    std::printf("largest differences from stock after up to %d steps\n%-18s %-16s %-7s %5s %8s %9s %9s %9s %9s %9s %9s\n", steps, "barostat", "box coupling", "box", "runs", "mu - 1", "pressure", "edge", "edge vel.", "x nm", "v nm/ps", "energy");
    for (int b = 0; b < 4; ++b) for (int c = 0; c < 4; ++c) for (int t = 0; t < 2; ++t)
    {
        const Worst& w = worst[b][c][t];
        if (!w.runs) continue;
        std::printf("%-18s %-16s %-7s %5d %8.1e %9.1e %9.1e %9.1e %9.1e %9.1e %9.1e\n", kinds[b], b ? types[c] : "", t ? "tilted" : "right", w.runs, w.change, w.pressure, w.box, w.speed, w.x, w.v, w.energy);
        all.box = std::max(all.box, w.box), all.speed = std::max(all.speed, w.speed), all.x = std::max(all.x, w.x), all.v = std::max(all.v, w.v), all.energy = std::max(all.energy, w.energy);
        all.pressure = std::max(all.pressure, w.pressure), all.lambda = std::max(all.lambda, w.lambda);
    }
    std::printf("largest change of velocities by the thermostat %.1e\n", all.lambda);
    // Both sides round the box to floats, stock also everything else: about 1e-7 per step, a random walk. Largest of 400 runs after 15, 30, 60 and 120 steps:
    // box 0.5, 1.0, 1.1, 6.0e-6, pressure 0.7, 1.5, 2.3, 3.1e-5. The limits grow with the root of the steps.
    const double walk = std::sqrt(double(steps));
    report("pressure tensor, against the pressure of the gas", all.pressure, 5e-6 * walk);
    report("box vectors, against ax", all.box, 1e-6 * walk);
    report("box velocity, nm/ps", all.speed, 5e-6);
    report("positions, nm", all.x, 1e-4);
    report("velocities, nm/ps", all.v, 5e-5);
    report("energy of thermostat and barostat, against the kinetic energy", all.energy, 2e-5);
    report("runs that were stopped", stopped, 0);
    report("sums that were not cleared", leftovers, 0);
    report("launches with other bits than with their own random numbers", otherWay, 0);
    std::printf("%d checkpoints\n", restarts);
    report("parts of the state with other bits after a checkpoint", otherBits, 0);

    // ---- the table of random numbers as the loop uses it: graphs of 1 to 128 steps, now and then back to an earlier step
    int graphs = 0, made = 0, back = 0, differs = 0, flagged = 0, thermostats = 0, barostats = 0;
    uint32_t which = 0;
    for (int turn = 0; turn < turns / 4; ++turn)
    {
        CouplingSettings p;
        p.dt = 0.02, p.seed = int64_t(rng()), p.nTc = 1 + turn % 8, p.nCom = 0, p.barostat = Barostat(pick({ 0, 1, 2, 2, 2, 3 })), p.boxCoupling = BoxCoupling(pick({ 0, 1, 3 })), p.tauP = 4, p.ensembleT = 300;
        p.nsttcouple = pick({ 1, 1, 2, 3, 7, 10, 20, 100, 1000 }), p.nstpcouple = pick({ 1, 1, 2, 3, 7, 10, 20, 100, 1000 });
        for (int g = 0; g < p.nTc; ++g) p.nrdf[g] = pick({ 0, 1, 2, 3, 4, 57, 30000 }), p.refT[g] = 300, p.tauT[g] = turn % 7 == 3 ? -1 : 1;
        for (int d = 0; d < 3; ++d) p.refP[d] = 1, p.compress[d] = 3e-4 / p.nstpcouple; // soft enough for every period
        Box box;
        box.edge = { 10, 10, 10 };
        CouplingState cs = startCoupling(box, CouplingCheckpoint{});
        Accumulators acc{};
        Move         move{};
        int64_t      epoch = 0, step = turn % 3 ? int64_t(u(rng) * 1e10) : 0, table = INT64_MIN;
        State        st;
        st.box = cs.box, st.epochStart = &epoch, st.acc = &acc;
        CouplingNumbers numbers(p, stream);
        const auto      launch = [&](int from, int to) {
            for (int i = from; i < to; ++i)
            {
                Step s;
                s.offset = i, s.couple = couplingStep(p, epoch + i, false, false);
                if (!s.couple.any()) continue;
                for (auto& sum : acc.sums.kinetic) sum[0] = 1000 * u(rng) + 1, sum[1] = 500;
                differs += bothWays(stream, s, p, st, cs, move, numbers, NoRecord{});
                for (float a : cs.lambda) thermostats += a != 1.0f;
                barostats += p.barostat == Barostat::CRescale && move.mu.x != 1.0f && move.mu.z != 1.0f;
                cs.box[0] = cs.box[1] = cs.box[2] = 10; // the walk of the box isn't what this is about
                flagged += (acc.flags & ~uint32_t(kWarnScaling)) != 0, which |= acc.flags, acc.flags = 0;
            }
        };
        const auto reach = [&](bool anew) {
            if (wrong != 11 || anew) numbers.reach(stream, &p, step, anew);
            if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(3);
            if (const CouplingAhead* a = numbers.table()) made += a->first[0] + a->first[1] != table, table = a->first[0] + a->first[1];
        };
        reach(true), epoch = step, launch(-1, 0);
        for (int k = 0; k < 40; ++k)
        {
            if (u(rng) < 0.1) step = std::max<int64_t>(0, step - int64_t(300 * u(rng))), reach(true), ++back;
            const int n = u(rng) < 0.3 ? CouplingNumbers::kSteps : 1 + int(u(rng) * CouplingNumbers::kSteps);
            reach(false), epoch = step, launch(0, n), step += n, ++graphs;
        }
    }
    std::printf("%d graphs, %d times back, thermostat %d times, C-rescale %d times, table made %d times, flags %x\n", graphs, back, thermostats, barostats, made, which);
    bad += thermostats < 1000 || barostats < 1000;
    report("coupling steps with other bits than with their own random numbers", differs, 0);
    report("coupling steps without their random numbers", flagged, 0);

    // ---- a step that the table doesn't have must be seen, whatever is in the memory
    for (const Barostat kind : { Barostat::None, Barostat::CRescale })
        for (int what = 0; what < 4; ++what)
        {
            static const char* const text[4] = { "that nobody has made", "beyond the end of the table", "before its beginning", "with an entry of another step" };
            CouplingSettings p;
            p.dt = 0.02, p.nCom = 0, p.nsttcouple = p.nstpcouple = 10, p.barostat = kind, p.tauP = 4, p.ensembleT = 300, p.nrdf[0] = 1000, p.refT[0] = 300, p.tauT[0] = kind == Barostat::None ? 1 : -1;
            for (int d = 0; d < 3; ++d) p.refP[d] = 1, p.compress[d] = 3e-4;
            Box box;
            box.edge = { 10, 10, 10 };
            CouplingState cs = startCoupling(box, CouplingCheckpoint{});
            Accumulators acc{};
            acc.sums.kinetic[0][0] = 1000;
            Move         move{};
            int64_t      step = 5000 + (what == 1 ? 2560 : what == 2 ? -10 : 0);
            State        st;
            st.box = cs.box, st.epochStart = &step, st.acc = &acc;
            CouplingNumbers numbers(p, stream);
            if (what) numbers.reach(stream, &p, 5000);
            if (cudaStreamSynchronize(stream) != cudaSuccess) return 3;
            CouplingAhead* const table = const_cast<CouplingAhead*>(numbers.table());
            if (what == 3) table->thermostat[0][0].step += 10, table->barostat[0][1].step += 10;
            Step s;
            s.couple = couplingStep(p, step, false, false);
            couplingKernel<NoRecord><<<1, coupling::kThreads, 0, stream>>>(s, &p, st, &cs, &move, wrong == 12 ? nullptr : table, NoRecord{});
            if (cudaStreamSynchronize(stream) != cudaSuccess) return 3;
            const bool good = acc.flags == kOrder && cs.lambda[0] == 1.0f && cs.thermostatWork[0] == 0.0 && (what == 3 || (cs.box[0] == 10 && cs.box[1] == 10 && cs.box[2] == 10));
            std::printf("%s %s: a step %s raises a flag\n", good ? "ok  " : "FAIL", kind == Barostat::None ? "thermostat" : "C-rescale", text[what]);
            bad += !good;
        }

    // ---- runs that must stop, and settings that must be refused
    const auto stops = [&](Barostat kind, double virial, uint32_t flag, const char* what) {
        CouplingSettings p;
        p.dt = 0.02, p.nstcomm = 100, p.nstpcouple = 10, p.barostat = kind, p.tauP = 4, p.ensembleT = 300, p.nrdf[0] = 1000, p.refT[0] = 300, p.tauT[0] = -1;
        for (int d = 0; d < 3; ++d) p.refP[d] = 1, p.compress[d] = 3e-4;
        Box box;
        box.edge = { 10, 10, 10 };
        CouplingState cs = startCoupling(box, CouplingCheckpoint{});
        Accumulators  acc{};
        Move          move{};
        int64_t       step = 0;
        State         st;
        st.box = cs.box, st.epochStart = &step, st.acc = &acc;
        for (int d = 0; d < 3; ++d) acc.sums.virialForces[d] = virial;
        Step s;
        s.offset = 20, s.couple = couplingStep(p, 20, false, false);
        couplingKernel<NoRecord><<<1, coupling::kThreads, 0, stream>>>(s, &p, st, &cs, &move, nullptr, NoRecord{});
        if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(3);
        const bool good = acc.flags == flag && cs.box[0] == 10 && cs.box[2] == 10 && move.mu.x == 1.0f && move.invMu.z == 1.0f && cs.friction[0] == 0.0f && cs.boxVelocity[1] == 0.0;
        std::printf("%s %s\n", good ? "ok  " : "FAIL", what);
        if (!good) std::printf("     flags %x, box %g %g, mu %g, friction %g, speed %g\n", acc.flags, cs.box[0], cs.box[2], move.mu.x, cs.friction[0], cs.boxVelocity[1]);
        bad += !good;
    };
    for (const Barostat kind : { Barostat::Berendsen, Barostat::CRescale, Barostat::ParrinelloRahman })
    {
        const std::string name = kinds[int(kind)];
        stops(kind, NAN, kNonFinite, (name + ": a pressure that is no number stops the run, box unchanged").c_str());
        stops(kind, -1e8, kBoxJump, (name + ": a much too high pressure stops the run, box unchanged").c_str());
    }
    const auto refuses = [&](auto change, const char* what) {
        CouplingSettings p;
        p.dt = 0.02, p.nstcomm = 100, p.nsttcouple = p.nstpcouple = 10, p.barostat = Barostat::CRescale, p.boxCoupling = BoxCoupling::SemiIsotropic, p.tauP = 4, p.ensembleT = 300, p.nrdf[0] = 1000, p.refT[0] = 300;
        checkCoupling(p); // fine as it is
        change(p);
        try { checkCoupling(p); std::printf("FAIL not refused: %s\n", what), ++bad; } catch (const Refusal& e) { std::printf("ok   refused, %s\n", e.what()); }
    };
    refuses([](CouplingSettings& p) { p.boxCoupling = BoxCoupling::Anisotropic; }, "anisotropic C-rescale");
    refuses([](CouplingSettings& p) { p.ensembleT = -1; }, "no ensemble temperature");
    refuses([](CouplingSettings& p) { p.nTc = 9; }, "nine groups");
    refuses([](CouplingSettings& p) { p.nCom = 5; }, "five groups");
    refuses([](CouplingSettings& p) { p.compress[1] = 1; }, "x and y differ");
    refuses([](CouplingSettings& p) { p.boxCoupling = BoxCoupling::Isotropic, p.refP[2] = 1; }, "z differs");
    refuses([](CouplingSettings& p) { p.barostat = Barostat::ParrinelloRahman, p.boxCoupling = BoxCoupling::Anisotropic, p.tilt[2] = 0.3; }, "angles change");
    // Degrees of freedom of a small temperature group: below three whole numbers only, but any number in a group without a thermostat
    for (const double few : { 0.5, 1.3, 2.7, 2.999, 2.9998 }) refuses([=](CouplingSettings& p) { p.nTc = 2, p.nrdf[1] = few, p.refT[1] = 300, p.tauT[1] = 1; }, "not a whole number of degrees of freedom");
    for (const auto& [few, tau] : { std::pair{ 0.0, 1.0 }, { 1.0, 1.0 }, { 2.0, 1.0 }, { 2.99995, 1.0 }, { 3.0, 1.0 }, { 3.0002, 1.0 }, { 3.7, 1.0 }, { 2.7, -1.0 } })
    {
        CouplingSettings p;
        p.dt = 0.02, p.nstcomm = 100, p.nsttcouple = 10, p.nTc = 2, p.nrdf[0] = 1000, p.nrdf[1] = few, p.refT[0] = p.refT[1] = 300, p.tauT[1] = tau;
        try { checkCoupling(p); std::printf("ok   %g degrees of freedom, tau-t %g\n", few, tau); } catch (const Refusal& e) { std::printf("FAIL refused: %s\n", e.what()), ++bad; }
    }
    std::printf(bad ? "%d problems\n" : "all good\n", bad);
    return bad != 0;
}
