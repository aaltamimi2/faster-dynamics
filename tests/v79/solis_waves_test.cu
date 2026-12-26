// The direct Ewald sum in blocks of 1,024 threads (wavesPart in solis_v79_waves.cuh), without and with energy and virial, against the same waves in FP64: every way of dividing the blocks
// that has room, all three axes, straight and tilted boxes, 1 to 2,000 charges. On the CPU or a card:
//   V79_SRC=SOURCES cuda_on_cpu/build.sh solis_waves_test.cu OUT && OUT        MOST=bytes of shared memory for a block (98304), WRONG=1 or 2: a planted mistake in both kernels or in the one with energies, must fail
#include "solis_v79_waves.cuh"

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
T* up(const std::vector<T>& v)
{
    T* d = nullptr;
    NEED(cudaMalloc(&d, std::max<size_t>(1, v.size()) * sizeof(T)));
    NEED(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
__global__ void __launch_bounds__(ewald::kGuestThreads, 1) aloneKernel(const ewald::WaveGuest g) { g.place(); }
struct Case
{
    int    n, axis;
    double a, b, c, xy, xz, yz, rc;
};
int main(int argc, char** argv) // I N: only every N-th case, from number I on
{
    const int from = argc > 2 ? std::atoi(argv[1]) : 0, every = argc > 2 ? std::atoi(argv[2]) : 1;
    int       number = 0;
    const char * e = std::getenv("MOST"), *w = std::getenv("WRONG");
    const size_t most = (e ? std::atoi(e) : 98304) - 1024;
    const bool   wrong = w && std::atoi(w) == 1, wrong2 = w && std::atoi(w) == 2;
    std::mt19937_64 rng(20261226);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    int bad = 0, ways = 0;
    for (const Case& k : { Case{ 1, 2, 5.0, 5.2, 5.4, 0, 0, 0, 2.1 }, Case{ 31, 0, 6.0, 5.2, 5.0, 0, 0, 0, 2.2 }, Case{ 33, 1, 5.0, 6.0, 5.4, 0.3, -0.2, 0.1, 2.0 }, Case{ 64, 2, 5.3, 5.3, 5.3, 0, 0, 0, 2.29 },
                           Case{ 432, 2, 9.0, 9.0, 10.9, 0, 0, 0, 3.7 }, Case{ 504, 0, 11.2, 9.0, 9.0, 0.5, 0.5, 0.5, 3.4 }, Case{ 640, 1, 8.3, 12.5, 10.4, 0, 0, 0, 3.6 }, Case{ 1025, 2, 7.0, 7.5, 9.0, -0.4, 0.1, 0.3, 2.9 },
                           Case{ 2000, 2, 7.0, 7.0, 7.0, 0, 0, 0, 3.0 } })
    {
        if (number++ % every != from) continue;
        const int           n = k.n, slots = n + 57;
        std::vector<uint4>  p(slots);
        std::vector<float>  q(n);
        std::vector<int>    slot(slots);
        std::vector<double> box = { k.a, k.b, k.c };
        for (int i = 0; i < slots; ++i) p[i] = make_uint4(uint32_t(rng()), uint32_t(rng()), uint32_t(rng()), 7u), slot[i] = i;
        std::shuffle(slot.begin(), slot.end(), rng), slot.resize(n);
        for (int i = 0; i < n; ++i) q[i] = float(uniform(rng) < 0.5 ? -1.0 : 1.0) * (i % 7 ? 1.0f : 0.25f);
        Box b;
        b.edge = { k.a, k.b, k.c }, b.tilt.xy = float(k.xy), b.tilt.xz = float(k.xz), b.tilt.yz = float(k.yz);
        const double beta = ewald::kBetaRc / k.rc, volume = k.a * k.b * k.c, strength = 138.935458 / 15.0 / ewald::kPi, piBeta2 = ewald::kPi * ewald::kPi / (beta * beta);
        const auto   units = ewald::waveColumns(b, ewald::kWavesOfBeta * ewald::kGrowth * beta, k.axis, ewald::kUnitAlong);
        // The same waves in FP64. m solves H m = (nx, ny, nz), where the rows of H are the box vectors: see Box::matrix()
        std::vector<std::array<double, 3>> want(n, { 0.0, 0.0, 0.0 });
        std::vector<double>                c(n), s(n);
        double                             size = 0.0, sums[7] = {}; // energy, virial xx yy zz xy xz yz
        long long                          waves = 0;
        for (const auto& u : units)
            for (int i = u.top < 0 ? 1 : -u.top; i <= std::abs(u.top); ++i)
            {
                const int nx = u.x + (k.axis == 0 ? i : 0), ny = u.y + (k.axis == 1 ? i : 0), nz = u.z + (k.axis == 2 ? i : 0);
                if (!nx && !ny && !nz) continue;
                const double mx = nx / k.a, my = (ny - double(b.tilt.xy) * k.a * mx) / k.b, mz = (nz - double(b.tilt.xz) * k.a * mx - double(b.tilt.yz) * k.b * my) / k.c;
                const double m2 = mx * mx + my * my + mz * mz, weight = strength / volume * std::exp(-piBeta2 * m2) / m2;
                double       re = 0.0, im = 0.0;
                ++waves;
                for (int j = 0; j < n; ++j)
                {
                    const uint4 x = p[slot[j]];
                    const double angle = 2.0 * ewald::kPi * double(uint32_t(nx) * x.x + uint32_t(ny) * x.y + uint32_t(nz) * x.z) / 4294967296.0;
                    c[j] = std::cos(angle), s[j] = std::sin(angle), re += q[j] * c[j], im += q[j] * s[j];
                }
                const double part = weight * (re * re + im * im), g2 = part * (1.0 / m2 + piBeta2), m3[3] = { mx, my, mz };
                sums[0] += part;
                for (int e = 0; e < 6; ++e) sums[e + 1] += g2 * m3[e < 3 ? e : e == 5 ? 1 : 0] * m3[e < 3 ? e : e == 3 ? 1 : 2] - (e < 3 ? 0.5 * part : 0.0);
                for (int j = 0; j < n; ++j)
                {
                    const double g = -4.0 * ewald::kPi * weight * q[j] * (c[j] * im - s[j] * re);
                    want[j][0] += g * mx, want[j][1] += g * my, want[j][2] += g * mz;
                }
            }
        for (const auto& f : want) size += f[0] * f[0] + f[1] * f[1] + f[2] * f[2];
        size = std::sqrt(size / (3.0 * n));
        std::vector<Accumulators> acc(1);
        std::vector<float4>       zero(slots, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        ewald::WaveGuest          g;
        State                     st;
        st.n = slots, st.p = up(p), st.f = up(zero), st.box = up(box), st.tilt = b.tilt, st.tilted = k.xy != 0 || k.xz != 0 || k.yz != 0, st.acc = up(acc);
        g.c.n = n, g.c.d_q = up(q), g.c.d_slot = up(slot), g.d_unit = up(units), g.units = int(units.size()), g.axis = k.axis, g.strength = float(strength), g.piBeta2 = float(wrong ? 1.001 * piBeta2 : piBeta2);
        g.rc = float(k.rc), g.st = st;
        for (int d = 0; d < 3; ++d) g.largest[d] = float(box[size_t(d)] * 1.06);
        const ewald::Background ground{ 3.0 * volume, 5.0 * volume }; // energy -3, virial -1 + 5 / volume each: only once in a launch
        sums[0] += ground.energy(volume);
        for (int d = 1; d < 4; ++d) sums[d] += ground.virial(volume);
        g.background = ground;
        const double largestSum = std::fabs(*std::max_element(sums, sums + 7, [](double x, double y) { return std::fabs(x) < std::fabs(y); }));
        double worst = 0.0, high = 0.0, away = 0.0;
        int    count = 0;
        std::string which;
        for (g.shift = 0; g.shift <= 5; ++g.shift)
            for (const int atOnce : { 1, 2, 3, 5, 8, 12, 16, 32 })
            {
                g.atOnce = atOnce;
                if (atOnce << g.shift > 32 || g.shared() > most) break;
                NEED(cudaMemcpy(st.f, zero.data(), size_t(slots) * sizeof(float4), cudaMemcpyHostToDevice));
                NEED(cudaMemset(st.acc, 0, sizeof(Accumulators)));
                NEED(cudaFuncSetAttribute(aloneKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(g.shared())));
                aloneKernel<<<g.blocks(), ewald::kGuestThreads, g.shared()>>>(g);
                NEED(cudaGetLastError());
                std::vector<float4> f(slots), again(slots);
                NEED(cudaMemcpy(f.data(), st.f, size_t(slots) * sizeof(float4), cudaMemcpyDeviceToHost));
                NEED(cudaMemcpy(acc.data(), st.acc, sizeof(Accumulators), cudaMemcpyDeviceToHost));
                const bool clean = !acc[0].flags && acc[0].energy[kEnCoulRecip] == 0.0 && acc[0].sums.virialMesh[0] == 0.0;
                // with energy and virial: forces and sums of FP64, and the same bits once more. The forces of the two kernels may differ in the last bits, nvcc fuses a * b + c where it likes
                Step whole{};
                whole.couple.pressure = true, whole.energies = true;
                NEED(cudaFuncSetAttribute(ewald::unitsKernel<>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(g.shared())));
                ewald::WaveGuest          h = g;
                std::vector<float4>       repeated(slots);
                std::vector<Accumulators> accRepeated(1);
                if (wrong2) h.piBeta2 *= 1.001f;
                for (int time = 0; time < 2; ++time)
                {
                    NEED(cudaMemcpy(st.f, zero.data(), size_t(slots) * sizeof(float4), cudaMemcpyHostToDevice));
                    NEED(cudaMemset(st.acc, 0, sizeof(Accumulators)));
                    ewald::unitsKernel<><<<h.blocks(), ewald::kGuestThreads, h.shared()>>>(h, whole);
                    NEED(cudaGetLastError());
                    NEED(cudaMemcpy((time ? repeated : again).data(), st.f, size_t(slots) * sizeof(float4), cudaMemcpyDeviceToHost));
                    NEED(cudaMemcpy((time ? accRepeated : acc).data(), st.acc, sizeof(Accumulators), cudaMemcpyDeviceToHost));
                }
                const bool repeats = !std::memcmp(again.data(), repeated.data(), size_t(slots) * sizeof(float4)) && !std::memcmp(acc.data(), accRepeated.data(), sizeof(Accumulators));
                double     sumOff  = std::fabs(acc[0].energy[kEnCoulRecip] - sums[0]);
                for (int e = 0; e < 6; ++e) sumOff = std::max(sumOff, std::fabs(acc[0].sums.virialMesh[e] - sums[e + 1]));
                const double sumLimit = 1e-6 * largestSum + 0x1p-28 * double(waves); // FP32, and at most 2^-25 for each wave, not all in the same direction
                away = std::max(away, sumOff / sumLimit);
                double off[2] = {}, all = 0.0; // of the two kernels; what beads without a charge got
                for (int kernel = 0; kernel < 2; ++kernel)
                {
                    const std::vector<float4>& have = kernel ? again : f;
                    double                     sum  = 0.0;
                    for (int j = 0; j < n; ++j)
                    {
                        const float4 v = have[size_t(slot[j])];
                        const double d[3] = { v.x - want[j][0], v.y - want[j][1], v.z - want[j][2] };
                        for (const double x : d) sum += x * x;
                        all -= std::fabs(v.x) + std::fabs(v.y) + std::fabs(v.z);
                    }
                    for (const float4& v : have) all += std::fabs(v.x) + std::fabs(v.y) + std::fabs(v.z);
                    off[kernel] = std::sqrt(sum / (3.0 * n));
                }
                const double largest = std::isfinite(off[0] + off[1]) ? std::max(off[0], off[1]) : INFINITY;
                // one rounding to 2^-11 for each block, and FP32: at most 1e-6 of the forces
                const double limit = 1.3 * std::sqrt(double(g.blocks()) / 12.0) / 2048.0 + 1.0e-6 * size;
                ++ways, ++count, worst = std::max(worst, largest / limit), high = std::max(high, largest);
                if (!(largest < limit) || !(sumOff < sumLimit) || !repeats || !clean || acc[0].flags || std::fabs(all) > 1e-3)
                    ++bad, which += " shift " + std::to_string(g.shift) + " units " + std::to_string(atOnce) + " off " + std::to_string(off[0]) + " and with energies " + std::to_string(off[1]) + " limit " + std::to_string(limit) + " sums off " + std::to_string(sumOff) + (repeats ? "" : " other bits when repeated") + (clean ? "" : " energies without being asked") + " flags " + std::to_string(acc[0].flags);
            }
        std::printf("%4d charges, axis %d, %s: %5lld waves in %4zu units, %2d ways to divide them, rms force %.3g, largest error %.2g (%.2f of the limit), energy and virial %.2f of the limit%s%s\n", n, k.axis, st.tilted ? "tilted  " : "straight", waves, units.size(), count, size,
                    high, worst, away, which.empty() ? "" : "  BAD:", which.c_str());
        for (void* v : { (void*)st.p, (void*)st.f, (void*)st.box, (void*)st.acc, (void*)g.c.d_q, (void*)g.c.d_slot, (void*)g.d_unit }) cudaFree(v);
    }
    std::printf("%s: %d ways, %d bad\n", bad ? "FAIL" : "PASS", ways, bad);
    return bad ? 1 : 0;
}
