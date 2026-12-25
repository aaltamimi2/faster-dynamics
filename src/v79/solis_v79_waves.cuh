// CG-V79: the smooth part of the Ewald sum as a plain sum over waves, in one launch, for boxes with few charges (SOLIS). After solis_direct_sum.cuh of V78,
// but without the pairs (ATLAS's lists have them), and for tilted boxes.
//
//   E = f / (pi V) sum over half of all waves m of exp(-(pi m / beta)^2) / m^2 |S(m)|^2,   S(m) = sum of q exp(2 pi i m x),   m = H^-T (three whole numbers)
//
// The phase m x is a sum of whole numbers times the fractions State::p, modulo one turn: exact in 32 bits, and the angles of the box play no part in it.
// Each block takes one column of waves: two wave numbers are fixed, the third one runs along the axis with the smallest height. It does both sums for all
// charges and adds its part of the forces to sums of integers, so the order of the blocks doesn't matter. The last block adds these to the forces of the beads.
#ifndef GMX5X_SOLIS_V79_WAVES_CUH
#define GMX5X_SOLIS_V79_WAVES_CUH

#include "orion_v79_state.cuh"
#include "solis_v79_mesh_plan.hpp"

namespace gmx5x
{
namespace v79
{
namespace ewald
{

constexpr int kWaveThreads = 128, kWaveWarps = kWaveThreads / 32;
constexpr int kWaveSums = 4 * kMostAlong + 2; // real sums of a column

// The charged beads, in input order
struct Charges
{
    int          n      = 0;
    const int*   d_bead = nullptr; // [n] number in the input
    const float* d_q    = nullptr; // [n] charge / unit
    int*         d_slot = nullptr; // [n] of the present order, see remapKernel
};
// The correction for a net charge Q: the neutralizing background has the energy -pi f Q^2 / (2 beta^2 V) and half of the opposite in each diagonal element of
// the virial. Stock adds pi f Q^2 / (2 beta^2 V^2) there instead, which isn't a virial (ewald_charge_correction). Its pressure is ours but for that
// difference, taken at stock's beta. We want the pressure of stock, whatever our own beta is.
struct Background
{
    double own = 0.0, stock = 0.0; // pi f Q^2 / (2 beta^2) with the beta of the plan and that of the run input
    __host__ __device__ double energy(double volume) const { return -own / volume; }
    __host__ __device__ double virial(double volume) const { return (0.5 * (own - stock) + stock / volume) / volume; }
};
inline Background backgroundOf(const Electrostatics& el, double beta)
{
    const double c = 0.5 * kPi * el.epsfac * el.net * el.net;
    return { c / (beta * beta), c / (el.beta * el.beta) };
}

struct WaveColumn
{
    int x, y, z; // the middle of the column
    int top;     // the waves are the middle -top ... top times the axis; negative: only 1 ... -top, for the column through the origin
};
// Half of all waves with |m| <= most in this box, as columns along `axis`, each of them at most 2 kMostAlong + 1 long. None may occur twice, a few more do no harm.
inline std::vector<WaveColumn> waveColumns(const Box& box, double most, int axis)
{
    const double         ax = box.edge[0], by = box.edge[1], cz = box.edge[2], xy = box.tilt.xy, xz = box.tilt.xz, yz = box.tilt.yz;
    const int            u = axis == 0 ? 1 : 0, w = axis == 2 ? 1 : 2;
    const auto           m2 = [&](const std::array<double, 3>& n) {
        const double y = n[1] - xy * n[0], z = n[2] - xz * n[0] - yz * y;
        return n[0] * n[0] / (ax * ax) + y * y / (by * by) + z * z / (cz * cz);
    };
    const auto           length = lengths(box);
    const int            mostU = int(most * length[size_t(u)]) + 1, mostW = int(most * length[size_t(w)]) + 1;
    std::array<double, 3> unit{};
    unit[size_t(axis)] = 1.0;
    std::vector<WaveColumn> all;
    for (int i = 0; i <= mostU; ++i)
    {
        for (int j = i ? -mostW : 0; j <= mostW; ++j)
        {
            // m2 along the column is a parabola c + b t + a t^2
            std::array<double, 3> n{};
            n[size_t(u)] = i, n[size_t(w)] = j;
            const double a = m2(unit), c = m2(n);
            n[size_t(axis)] = 1.0;
            const double b = m2(n) - c - a, root = b * b - 4.0 * a * (c - most * most);
            if (root < 0.0) continue;
            const int low = int(std::ceil((-b - std::sqrt(root)) / (2.0 * a))), high = int(std::floor((-b + std::sqrt(root)) / (2.0 * a)));
            if (low > high) continue;
            const auto add = [&](int middle, int top) {
                WaveColumn k{ 0, 0, 0, top };
                int*       at[3] = { &k.x, &k.y, &k.z };
                *at[u] = i, *at[w] = j, *at[axis] = middle;
                all.push_back(k);
            };
            int from = low;
            if (i == 0 && j == 0)
            {
                if (high > 0) add(0, -std::min(high, kMostAlong));
                from = kMostAlong + 1;
            }
            for (; from <= high; from += 2 * kMostAlong + 1)
            {
                const int top = std::min(kMostAlong, (high - from + 1) / 2);
                add(from + top, top);
            }
        }
    }
    std::stable_sort(all.begin(), all.end(), [](const WaveColumn& p, const WaveColumn& q) { return std::abs(p.top) > std::abs(q.top); });
    return all;
}

#ifdef __CUDACC__
#    ifdef CUDA_ON_CPU
inline float4 s_wave[1 << 14]; // the shared memory of a block, see tests/cuda_on_cpu
#    endif

struct Waves
{
    Charges            c{};
    int                columns = 0, axis = 2;
    const WaveColumn*  d_column   = nullptr;
    int64_t*           d_force    = nullptr; // [3][n] dE/ds in units of 2^-24 kJ/mol, zero between the launches
    int*               d_finished = nullptr; // blocks, zero between the launches
    float              strength = 0.0f;      // f / pi, times the square of the unit of charge
    float              piBeta2  = 0.0f;      // pi^2 / beta^2
    float              largest[3] = {};      // edges of the largest box that these waves are good for
    float              rc = 0.0f;
    Background         background{};

    __host__ __device__ int    partsAt() const { return c.n; } // in s_wave: charges, then the sums of the warps, then the weighted sums
    __host__ __device__ int    weightedAt() const { return c.n + (kWaveWarps * kWaveSums + 3) / 4; }
    __host__ __device__ size_t shared() const { return sizeof(float4) * size_t(weightedAt() + (kWaveSums + 3) / 4); }
};

// Slots of the charges after a new order of the beads. lists: counters to be cleared, see Mesh
static __global__ void __launch_bounds__(128) remapKernel(const Charges c, const State st, int* d_count, const int counts)
{
    const int i = blockIdx.x * 128 + threadIdx.x;
    if (i < c.n) c.d_slot[i] = st.slotOfInput[c.d_bead[i]];
    if (i < counts) d_count[i] = 0;
}

// The box must hold the cutoff twice, and must not have grown out of the plan. One thread per launch.
__device__ inline void checkBox(const State& st, float rc, const float (&largest)[3])
{
    const float3 inv = inverse(edges(st.box));
    // the rows of the inverse box have the lengths 1 / height
    const float3 a = make_float3(inv.x, -st.tilt.xy * inv.y, (st.tilt.xy * st.tilt.yz - st.tilt.xz) * inv.z);
    const float3 b = make_float3(0.0f, inv.y, -st.tilt.yz * inv.z);
    const float  most = fmaxf(fmaxf(a.x * a.x + a.y * a.y + a.z * a.z, b.y * b.y + b.z * b.z), inv.z * inv.z);
    const bool   good = 4.0f * rc * rc * most < 1.0f && float(st.box[0]) <= largest[0] && float(st.box[1]) <= largest[1] && float(st.box[2]) <= largest[2];
    if (!good) atomicOr(&st.acc->flags, uint32_t(isfinite(most) ? kRoomBox : kNonFinite));
}

// Sine and cosine of 2 pi phase / 2^32, good to 1e-7
__device__ __forceinline__ void waveOf(uint32_t phase, float& sine, float& cosine)
{
    const uint32_t quarter = phase + 0x20000000u;                             // its two highest bits: the nearest quarter of a turn
    const float    a = float(int(phase << 2)) * 0x1.921fb6p-32f, q = a * a;   // the angle from there, at most pi / 4
    const float    s = fmaf(fmaf(fmaf(-1.95152959e-4f, q, 8.33216087e-3f), q, -1.66666546e-1f) * q, a, a);
    const float    c = fmaf(fmaf(fmaf(fmaf(2.44331571e-5f, q, -1.38873162e-3f), q, 4.16666457e-2f), q, -0.5f), q, 1.0f);
    const bool     odd = quarter & 0x40000000u;
    sine   = __uint_as_float(__float_as_uint(odd ? c : s) ^ (quarter & 0x80000000u));
    cosine = __uint_as_float(__float_as_uint(odd ? s : c) ^ ((quarter + 0x40000000u) & 0x80000000u));
}
// From e^(i t z) and e^(i (t - 1) z) to the next one. For high t the last digits get lost, but the weights of these waves are tiny.
__device__ __forceinline__ void nextWave(float c1, float& c, float& s, float& c0, float& s0)
{
    const float c2 = fmaf(2.0f * c1, c, -c0), s2 = fmaf(2.0f * c1, s, -s0);
    c0 = c, s0 = s, c = c2, s = s2;
}
// Adds up v[N] over the lanes of a warp. Then v[h] of lane i is the sum number r + 32 h, where r is i with its bits in reverse order.
template<int N, int Bit = 16>
__device__ __forceinline__ void sumOverWarp(float* v)
{
    const bool upper = threadIdx.x & Bit;
#    pragma unroll
    for (int i = 0; i < (N + 1) / 2; ++i)
    {
        const float a = v[2 * i], b = 2 * i + 1 < N ? v[2 * i + 1] : 0.0f;
        v[i] = (upper ? b : a) + __shfl_xor_sync(~0u, upper ? a : b, Bit);
    }
    if constexpr (Bit > 1) sumOverWarp<(N + 1) / 2, Bit / 2>(v);
}
// Units of 2^-24, exact up to 2^30. In steps of 32 bits: conversions with 64 bits are slow on many cards.
constexpr float   kMostPart = 0x1p26f;        // of one column in kJ/mol: 4,096 of them fit into a sum
constexpr int64_t kMostSum  = int64_t(1) << 54; // 2^30 kJ/mol
__device__ __forceinline__ int64_t fixedPoint(float x)
{
    const int high = __float2int_rn(x), low = __float2int_rn((x - float(high)) * 0x1p24f);
    return int64_t(high) * 0x1000000 + low;
}
__device__ __forceinline__ void addFixed(int64_t* to, float x) // CUDA adds 64 bits only without a sign, which gives the same bits
{
    atomicAdd(reinterpret_cast<unsigned long long*>(to), static_cast<unsigned long long>(fixedPoint(x)));
}
__device__ __forceinline__ float fromFixed(int64_t v)
{
    return fmaf(float(int(v >> 24)), 1.0f, float(uint32_t(v) & 0xffffffu) * 0x1p-24f);
}
// Virial: also energy and virial of the waves
template<bool Virial>
__global__ void __launch_bounds__(kWaveThreads) wavesKernel(const Waves w, const State st, const Step now)
{
    extern __shared__ float4 s_wave[];
    __shared__ int           s_last;
    const int                t = threadIdx.x, n = w.c.n;
    const WaveColumn         k = w.d_column[blockIdx.x];
    const int                top = k.top < 0 ? -k.top : k.top;
    float* const             s_part = reinterpret_cast<float*>(s_wave + w.partsAt()); // [warp][sum]
    float4* const            s_weighted = s_wave + w.weightedAt();
    if (blockIdx.x == 0 && t == 0) checkBox(st, w.rc, w.largest);

    // 1. With p = q e^(i phase of the middle) and e^(i t z): the sums of re p cos, im p sin, im p cos and re p sin give the waves for t and -t.
    float v[kWaveSums];
#    pragma unroll
    for (int i = 0; i < kWaveSums; ++i) v[i] = 0.0f;
    constexpr int kRound = 4; // reads on their way at the same time
    for (int first = t; first < n; first += kRound * kWaveThreads)
    {
        int   slot[kRound];
        float q[kRound];
        uint4 p[kRound];
#    pragma unroll
        for (int g = 0; g < kRound; ++g)
        {
            const int j = first + g * kWaveThreads;
            slot[g] = j < n ? w.c.d_slot[j] : -1;
            q[g]    = j < n ? w.c.d_q[j] : 0.0f;
        }
#    pragma unroll
        for (int g = 0; g < kRound; ++g) p[g] = slot[g] >= 0 ? st.p[slot[g]] : make_uint4(0u, 0u, 0u, 0u);
        for (int g = 0; g < kRound && first + g * kWaveThreads < n; ++g)
        {
            float re, im, c1, s1;
            waveOf(w.axis == 0 ? p[g].x : w.axis == 1 ? p[g].y : p[g].z, s1, c1);
            waveOf(uint32_t(k.x) * p[g].x + uint32_t(k.y) * p[g].y + uint32_t(k.z) * p[g].z, im, re);
            re *= q[g], im *= q[g];
            s_wave[first + g * kWaveThreads] = make_float4(re, im, c1, s1);
            v[0] += re, v[1] += im;
            float c = c1, s = s1, c0 = 1.0f, s0 = 0.0f;
#    pragma unroll
            for (int i = 1; i <= kMostAlong; ++i)
            {
                if (i % 2 && i > top) break; // more waves than the column has do no harm: their weights are zero
                float* a = v + 4 * i - 2;
                a[0] = fmaf(re, c, a[0]), a[1] = fmaf(im, s, a[1]), a[2] = fmaf(im, c, a[2]), a[3] = fmaf(re, s, a[3]);
                nextWave(c1, c, s, c0, s0);
            }
        }
    }
    sumOverWarp<kWaveSums>(v);
    {
        const int r = int(__brev(t & 31) >> 27), row = t / 32 * kWaveSums;
#    pragma unroll
        for (int h = 0; h < (kWaveSums + 31) / 32; ++h)
            if (r + 32 * h < kWaveSums) s_part[row + r + 32 * h] = v[h];
    }
    __syncthreads();

    // 2. The waves times their weights: thread i has those for i and -i.
    float ev[7] = {}; // energy, virial xx yy zz xy xz yz
    if (t <= kMostAlong)
    {
        const auto sum = [&](int at) {
            float all = s_part[at];
#    pragma unroll
            for (int u = 1; u < kWaveWarps; ++u) all += s_part[u * kWaveSums + at];
            return all;
        };
        const float3 inv = inverse(edges(st.box));
        const float  strength = w.strength * inv.x * inv.y * inv.z;
        const auto   weigh = [&](int along, float re, float im, float& outRe, float& outIm) { // of the wave middle + along
            const float3 m = fromGradient(make_float3(float(k.x + (w.axis == 0 ? along : 0)), float(k.y + (w.axis == 1 ? along : 0)), float(k.z + (w.axis == 2 ? along : 0))), inv, st.tilt);
            const float m2 = fmaf(m.x, m.x, fmaf(m.y, m.y, m.z * m.z)), one = m2 > 0.0f ? 1.0f / m2 : 0.0f;
            const float weight = strength * expf(-w.piBeta2 * m2) * one;
            outRe = re * weight, outIm = im * weight;
            if constexpr (Virial)
            {
                const float e = fmaf(re, outRe, im * outIm), g = e * (one + w.piBeta2);
                ev[0] += e;
                ev[1] += fmaf(g, m.x * m.x, -0.5f * e), ev[2] += fmaf(g, m.y * m.y, -0.5f * e), ev[3] += fmaf(g, m.z * m.z, -0.5f * e);
                ev[4] += g * m.x * m.y, ev[5] += g * m.x * m.z, ev[6] += g * m.y * m.z;
            }
        };
        float* const out = reinterpret_cast<float*>(s_weighted);
        if (t == 0)
        {
            float re = 0.0f, im = 0.0f;
            if (k.top > 0 || (k.top == 0 && (k.x || k.y || k.z))) weigh(0, sum(0), sum(1), re, im);
            out[0] = re, out[1] = im;
        }
        else
        {
            float upRe = 0.0f, upIm = 0.0f, downRe = 0.0f, downIm = 0.0f;
            if (t <= top)
            {
                const float a = sum(4 * t - 2), b = sum(4 * t - 1), c = sum(4 * t), d = sum(4 * t + 1);
                weigh(t, a - b, c + d, upRe, upIm);
                if (k.top > 0) weigh(-t, a + b, c - d, downRe, downIm);
            }
            out[4 * t - 2] = upRe + downRe, out[4 * t - 1] = upIm - downIm, out[4 * t] = upIm + downIm, out[4 * t + 1] = upRe - downRe;
        }
    }
    if constexpr (Virial)
    {
        __shared__ double s_ev[7][kMostAlong + 1];
        if (t <= kMostAlong)
        {
#    pragma unroll
            for (int i = 0; i < 7; ++i) s_ev[i][t] = double(ev[i]);
        }
        __syncthreads();
        if (t < 7)
        {
            double all = 0.0;
#    pragma unroll
            for (int i = 0; i <= kMostAlong; ++i) all += s_ev[t][i];
            if (blockIdx.x == 0 && t < 4)
            {
                const double volume = st.box[0] * st.box[1] * st.box[2];
                all += t ? w.background.virial(volume) : w.background.energy(volume);
            }
            if (t) addExactly(&st.acc->sums.virialMesh[t - 1], all);
            else if (now.energies) addExactly(&st.acc->energy[kEnCoulRecip], all);
        }
    }
    else __syncthreads();

    // 3. What the waves of this column do to each charge, as dE/ds
#    pragma unroll
    for (int i = 0; i < kWaveSums; i += 4)
    {
        const float4 four = s_weighted[i / 4];
        v[i] = four.x, v[i + 1] = four.y;
        if (i + 2 < kWaveSums) v[i + 2] = four.z, v[i + 3] = four.w;
    }
    for (int j = t; j < n; j += kWaveThreads)
    {
        const float4 r = s_wave[j];
        float        ar = v[0], ai = v[1], br = 0.0f, bi = 0.0f;
        float        c = r.z, s = r.w, c0 = 1.0f, s0 = 0.0f;
#    pragma unroll
        for (int i = 1; i <= kMostAlong; ++i)
        {
            if (i % 2 && i > top) break;
            const float* a = v + 4 * i - 2;
            ar = fmaf(a[0], c, fmaf(a[1], s, ar));
            ai = fmaf(a[2], c, fmaf(-a[3], s, ai));
            br = fmaf(float(i), fmaf(a[3], c, a[2] * s), br);
            bi = fmaf(float(i), fmaf(a[1], c, -(a[0] * s)), bi);
            nextWave(r.z, c, s, c0, s0);
        }
        constexpr float turn = 4.0f * float(kPi);
        const float     side = turn * fmaf(r.x, ai, -(r.y * ar)), along = turn * fmaf(r.x, bi, -(r.y * br));
        const float3    g = make_float3(fmaf(float(k.x), side, w.axis == 0 ? along : 0.0f), fmaf(float(k.y), side, w.axis == 1 ? along : 0.0f),
                                     fmaf(float(k.z), side, w.axis == 2 ? along : 0.0f));
        if (!(fabsf(g.x) + fabsf(g.y) + fabsf(g.z) < kMostPart)) atomicOr(&st.acc->flags, uint32_t(kNonFinite));
        addFixed(w.d_force + j, g.x);
        addFixed(w.d_force + size_t(n) + j, g.y);
        addFixed(w.d_force + 2 * size_t(n) + j, g.z);
    }

    // 4. The last block adds the sums to the forces of the beads and clears them. No other block writes any more.
    __threadfence();
    __syncthreads();
    if (t == 0)
    {
        __threadfence(); // for the sums of all threads of this block
        s_last = atomicAdd(w.d_finished, 1) == int(gridDim.x) - 1;
        __threadfence();
    }
    __syncthreads();
    if (!s_last) return;
    if (t == 0) *w.d_finished = 0;
    const float3 inv = inverse(edges(st.box));
    for (int first = t; first < n; first += kRound * kWaveThreads)
    {
        int     slot[kRound];
        int64_t g[kRound][3];
#    pragma unroll
        for (int i = 0; i < kRound; ++i)
        {
            const int j = first + i * kWaveThreads;
            slot[i] = j < n ? w.c.d_slot[j] : -1;
#    pragma unroll
            for (int d = 0; d < 3; ++d)
            {
                int64_t* at = w.d_force + size_t(d) * n + j;
                g[i][d] = j < n ? *at : 0;
                if (j < n) *at = 0;
            }
        }
#    pragma unroll
        for (int i = 0; i < kRound; ++i)
        {
            if (slot[i] < 0) continue;
            for (int d = 0; d < 3; ++d)
                if (g[i][d] > kMostSum || g[i][d] < -kMostSum) atomicOr(&st.acc->flags, uint32_t(kNonFinite));
            const float3 f = fromGradient(make_float3(-fromFixed(g[i][0]), -fromFixed(g[i][1]), -fromFixed(g[i][2])), inv, st.tilt);
            float4       all = st.f[slot[i]];
            all.x += f.x, all.y += f.y, all.z += f.z;
            st.f[slot[i]] = all;
        }
    }
}
#endif // __CUDACC__

} // namespace ewald
} // namespace v79
} // namespace gmx5x

#endif // GMX5X_SOLIS_V79_WAVES_CUH
