// CG-V79: the smooth part of the Ewald sum as a plain sum over waves, in one launch, for boxes with few charges (SOLIS). After solis_direct_sum.cuh of V78,
// but without the pairs (ATLAS's lists have them), and for tilted boxes.
//
//   E = f / (pi V) sum over half of all waves m of exp(-(pi m / beta)^2) / m^2 |S(m)|^2,   S(m) = sum of q exp(2 pi i m x),   m = H^-T (three whole numbers)
//
// The phase m x is a sum of whole numbers times the fractions State::p, modulo one turn: exact in 32 bits, and the angles of the box play no part in it.
// A piece of the work is one or two columns of waves: two wave numbers are fixed, the third one runs along the axis with the smallest height. It does both sums for all
// charges and adds its part of the forces to sums of integers, so the order of the pieces doesn't matter. The last piece adds these to the forces of the beads.
// Pieces take 128 threads and ride in the launch of the bonded terms (WaveWork). WaveGuest further down is the same sum in blocks of 1,024 threads.
#ifndef GMX5X_SOLIS_V79_WAVES_CUH
#define GMX5X_SOLIS_V79_WAVES_CUH

#include "solis_v79_sums.cuh"
#include "solis_v79_mesh_plan.hpp"

namespace gmx5x
{
namespace v79
{
namespace ewald
{

constexpr int kWaveThreads = 128, kWaveWarps = kWaveThreads / 32;
constexpr int kWaveSums = 4 * kMostAlong + 2; // real sums of a column
constexpr int kPiecesAtOnce = 4;              // on a multiprocessor: a thread has 128 registers then, and two columns take about 110

// The charged beads, in input order
struct Charges
{
    int          n      = 0;
    const int*   d_bead = nullptr; // [n] number in the input
    const float* d_q    = nullptr; // [n] charge / unit
    int*         d_slot = nullptr; // [n] of the present order, see remapKernel
    const int*   d_chargeOfInput = nullptr; // [beads] beside a direct sum: number of the charge of a bead of the input, -1 if it has none
    int*         d_chargeOfSlot = nullptr;  // [beads] the same for the present order
    uint4*       d_point = nullptr;         // [n] beside a direct sum: State::p of the beads, and the charge as the bits of a float, see State::pointOfCharge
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
// Half of all waves with |m| <= most in this box, as columns along `axis`, each of them at most 2 along + 1 long. None may occur twice, a few more do no harm.
inline std::vector<WaveColumn> waveColumns(const Box& box, double most, int axis, int along = kMostAlong)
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
                if (high > 0) add(0, -std::min(high, along));
                from = along + 1;
            }
            for (; from <= high; from += 2 * along + 1)
            {
                const int top = std::min(along, (high - from + 1) / 2);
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
    int                each = 2;             // columns in a piece, 1 or 2. Two share the steps along the axis and add their forces up, one has half as far to go
    bool               keep = true;          // a piece keeps the charges in shared memory from its first sum to the second one, or it reads and turns them again, see roomForPieces()
    const WaveColumn*  d_column   = nullptr;
    ChargeSums         to{};                 // the forces on the charges
    float              strength = 0.0f;      // f / pi, times the square of the unit of charge
    float              piBeta2  = 0.0f;      // pi^2 / beta^2
    float              largest[3] = {};      // edges of the largest box that these waves are good for
    float              rc = 0.0f;
    Background         background{};

    // shared memory of a piece in units of 16 bytes: the sums of the warps, the weighted sums, and with `keep` the charges: q times the wave in the middle of each column, one step along them
    __host__ __device__ static constexpr int weightedAt(int columnsOfPiece) { return (kWaveWarps * columnsOfPiece * kWaveSums + 3) / 4; }
    __host__ __device__ static constexpr int pointsAt(int columnsOfPiece) { return weightedAt(columnsOfPiece) + (columnsOfPiece * kWaveSums + 3) / 4; }
    __host__ __device__ int    pieces() const { return (columns + each - 1) / each; }
    __host__ __device__ size_t shared() const { return sizeof(float4) * size_t((each == 1 ? kOneAt : kTwoAt) + (!keep ? 0 : each == 1 ? c.n : c.n + (c.n + 1) / 2)); }

private:
    static constexpr int kOneAt = (kWaveWarps * kWaveSums + 3) / 4 + (kWaveSums + 3) / 4, kTwoAt = (kWaveWarps * 2 * kWaveSums + 3) / 4 + (2 * kWaveSums + 3) / 4;
};
// Do all charges fit into shared memory while kPiecesAtOnce blocks run on a multiprocessor? All blocks of a launch get as much of it as the pieces, the other parts have up to
// 2 KB of their own. Above 48 KB each kernel would have to be asked for it. Without it a piece has a fifth more to do, but any number of charges is possible.
inline bool roomForPieces(const Waves& w, size_t sharedBytes) { return w.shared() + 2048 <= std::min(sharedBytes / kPiecesAtOnce, size_t(48) * 1024); }

// Slots of the charges after a new order of the beads. lists: counters to be cleared, see Mesh
static __global__ void __launch_bounds__(128) remapKernel(const Charges c, const State st, int* d_count, const int counts)
{
    const int i = blockIdx.x * 128 + threadIdx.x;
    if (i < c.n)
    {
        const int slot = c.d_slot[i] = st.slotOfInput[c.d_bead[i]];
        if (c.d_point)
        {
            uint4 p = st.p[slot];
            p.w     = __float_as_uint(c.d_q[i]);
            c.d_point[i] = p;
        }
    }
    if (i < st.n && c.d_chargeOfSlot) c.d_chargeOfSlot[i] = c.d_chargeOfInput[st.inputOfSlot[i]];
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
template<int N, int Bit = 16, class T = float>
__device__ __forceinline__ void sumOverWarp(T* v)
{
    const bool upper = threadIdx.x & Bit;
#    pragma unroll
    for (int i = 0; i < (N + 1) / 2; ++i)
    {
        const T a = v[2 * i], b = 2 * i + 1 < N ? v[2 * i + 1] : T(0);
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
// A charge q at p: q times the wave in the middle of each column, and one step along them
template<int Each>
__device__ __forceinline__ void wavePoint(const int axis, const WaveColumn (&k)[Each], const uint4 p, const float q, float (&re)[Each], float (&im)[Each], float& c, float& s)
{
    waveOf(axis == 0 ? p.x : axis == 1 ? p.y : p.z, s, c);
#    pragma unroll
    for (int e = 0; e < Each; ++e)
    {
        waveOf(uint32_t(k[e].x) * p.x + uint32_t(k[e].y) * p.y + uint32_t(k[e].z) * p.z, im[e], re[e]);
        re[e] *= q, im[e] *= q;
    }
}
// One or two columns of waves in a block of kWaveThreads threads. Two take the same steps along the axis, so they share them. The other blocks of the launch may do anything that
// only adds to f with atomics. Turn: so many charges a thread calculates in turns, because one alone would make it wait for its own results; the bits are the same.
// Virial: also energy and virial of the waves.
template<int Each, int Turn, bool Virial>
__device__ __forceinline__ void columnsPiece(const Waves& w, const State& st, const int piece, const bool energies)
{
    static_assert(Each * Turn <= 2, "a thread has no registers for more");
    extern __shared__ float4 s_wave[];
    __shared__ float3        s_inv; // 1 / edges
    constexpr int            kAll = Each * kWaveSums, kRound = Each == 1 ? 8 : 4; // sums; charges whose reads are on their way at the same time
    const int                t = threadIdx.x, n = w.c.n;
    float* const             s_part = reinterpret_cast<float*>(s_wave);                          // [warp][column][sum]
    float* const             s_weighted = reinterpret_cast<float*>(s_wave + Waves::weightedAt(Each)); // [column][sum]
    float4* const            s_point = s_wave + Waves::pointsAt(Each);                           // [n], with keep. One column: also the step along it
    float2* const            s_turn = reinterpret_cast<float2*>(s_point + n);                    // [n], two columns: the step along them
    WaveColumn               k[Each];
#    pragma unroll
    for (int e = 0; e < Each; ++e) k[e] = Each * piece + e < w.columns ? w.d_column[Each * piece + e] : WaveColumn{ 0, 0, 0, 0 }; // an odd number of columns: all weights of this one are zero
    const int top = max(abs(k[0].top), abs(k[Each - 1].top));
    if (piece == 0 && t == 0) checkBox(st, w.rc, w.largest);
    if (t == 0) s_inv = inverse(edges(st.box)); // conversions from 64 bits are slow on many cards: one thread is enough

    // 1. With p = q e^(i phase of the middle) and e^(i t z): the sums of re p cos, im p sin, im p cos and re p sin give the waves for t and -t.
    float v[kAll];
#    pragma unroll
    for (int i = 0; i < kAll; ++i) v[i] = 0.0f;
    const auto point = [&](int at) { return at < n ? __ldg(w.to.d_point + at) : make_uint4(0u, 0u, 0u, 0u); };
    uint4      ring[kRound]; // charges whose reads are on their way
#    pragma unroll
    for (int g = 0; g < kRound; ++g) ring[g] = point(t + g * kWaveThreads);
    for (int first = t; first < n; first += kRound * kWaveThreads)
    {
#    pragma unroll
        for (int g = 0; g < kRound; g += Turn)
        {
            const int j = first + g * kWaveThreads;
            if (j >= n) break;
            float re[Turn][Each], im[Turn][Each], c1[Turn], s1[Turn], c[Turn], s[Turn], c0[Turn], s0[Turn];
#    pragma unroll
            for (int u = 0; u < Turn; ++u)
            {
                const int   at   = j + u * kWaveThreads;
                const uint4 here = ring[g + u];
                ring[g + u]      = point(at + kRound * kWaveThreads);
                wavePoint(w.axis, k, here, __uint_as_float(here.w), re[u], im[u], c1[u], s1[u]); // behind the last charge: one of zero, which adds nothing
                if (w.keep && at < n)
                {
                    s_point[at] = Each == 1 ? make_float4(re[u][0], im[u][0], c1[u], s1[u]) : make_float4(re[u][0], im[u][0], re[u][Each - 1], im[u][Each - 1]);
                    if constexpr (Each == 2) s_turn[at] = make_float2(c1[u], s1[u]);
                }
                c[u] = c1[u], s[u] = s1[u], c0[u] = 1.0f, s0[u] = 0.0f;
#    pragma unroll
                for (int e = 0; e < Each; ++e) v[e * kWaveSums] += re[u][e], v[e * kWaveSums + 1] += im[u][e];
            }
#    pragma unroll
            for (int i = 1; i <= kMostAlong; ++i)
            {
                if (i % 2 && i > top) break; // more waves than the columns have do no harm: their weights are zero
#    pragma unroll
                for (int u = 0; u < Turn; ++u)
                {
#    pragma unroll
                    for (int e = 0; e < Each; ++e)
                    {
                        float* a = v + e * kWaveSums + 4 * i - 2;
                        a[0] = fmaf(re[u][e], c[u], a[0]), a[1] = fmaf(im[u][e], s[u], a[1]), a[2] = fmaf(im[u][e], c[u], a[2]), a[3] = fmaf(re[u][e], s[u], a[3]);
                    }
                    if (i < kMostAlong) nextWave(c1[u], c[u], s[u], c0[u], s0[u]);
                }
            }
        }
    }
    sumOverWarp<kAll>(v);
    {
        const int r = int(__brev(t & 31) >> 27), row = t / 32 * kAll;
#    pragma unroll
        for (int h = 0; h < (kAll + 31) / 32; ++h)
            if (r + 32 * h < kAll) s_part[row + r + 32 * h] = v[h];
    }
    __syncthreads();

    // 2. The waves times their weights: a thread has those for i and -i of a column.
    long long     ev[Virial ? 8 : 1] = {}; // energy, virial xx yy zz xy xz yz: each wave counts in whole units of 2^-24
    constexpr int kEach = kMostAlong + 1;
    if (t < Each * kEach)
    {
        const WaveColumn own = t < kEach ? k[0] : k[Each - 1];
        const int        i = t % kEach, from = t < kEach ? 0 : kWaveSums, reach = abs(own.top);
        const int3       h = make_int3(own.x, own.y, own.z);
        const bool       mirrored = own.top >= 0; // the column through the origin has only the waves 1 ... reach
        const auto       sum = [&](int at) {
            float all = s_part[from + at];
#    pragma unroll
            for (int u = 1; u < kWaveWarps; ++u) all += s_part[u * kAll + from + at];
            return all;
        };
        const float3    inv = s_inv;
        constexpr float turn = 4.0f * float(kPi);
        const float     strength = turn * w.strength * inv.x * inv.y * inv.z;
        const auto      weigh = [&](int along, float re, float im, float& outRe, float& outIm) { // of the wave middle + along
            const float3 m = fromGradient(make_float3(float(h.x + (w.axis == 0 ? along : 0)), float(h.y + (w.axis == 1 ? along : 0)), float(h.z + (w.axis == 2 ? along : 0))), inv, st.tilt);
            const float  m2 = fmaf(m.x, m.x, fmaf(m.y, m.y, m.z * m.z)), one = m2 > 0.0f ? 1.0f / m2 : 0.0f;
            const float  weight = strength * expf(-w.piBeta2 * m2) * one;
            outRe = re * weight, outIm = im * weight;
            if constexpr (Virial)
            {
                const float e = fmaf(re, outRe, im * outIm) * (1.0f / turn), g = e * (one + w.piBeta2);
                ev[0] += fixedPoint(e);
                ev[1] += fixedPoint(fmaf(g, m.x * m.x, -0.5f * e)), ev[2] += fixedPoint(fmaf(g, m.y * m.y, -0.5f * e)), ev[3] += fixedPoint(fmaf(g, m.z * m.z, -0.5f * e));
                ev[4] += fixedPoint(g * m.x * m.y), ev[5] += fixedPoint(g * m.x * m.z), ev[6] += fixedPoint(g * m.y * m.z);
            }
        };
        float* const out = s_weighted + from;
        if (i == 0)
        {
            float re = 0.0f, im = 0.0f;
            if (mirrored && (reach > 0 || h.x || h.y || h.z)) weigh(0, sum(0), sum(1), re, im);
            out[0] = re, out[1] = im;
        }
        else
        {
            float upRe = 0.0f, upIm = 0.0f, downRe = 0.0f, downIm = 0.0f;
            if (i <= reach)
            {
                const float a = sum(4 * i - 2), b = sum(4 * i - 1), c = sum(4 * i), d = sum(4 * i + 1);
                weigh(i, a - b, c + d, upRe, upIm);
                if (mirrored) weigh(-i, a + b, c - d, downRe, downIm);
            }
            out[4 * i - 2] = upRe + downRe, out[4 * i - 1] = upIm - downIm, out[4 * i] = upIm + downIm, out[4 * i + 1] = upRe - downRe;
        }
    }
    if constexpr (Virial)
    {
        if (t < 32)
        {
            sumOverWarp<8>(ev);
            const int r = int(__brev(t) >> 27);
            if (r < 7)
            {
                double all = double(ev[0]) * 0x1p-24;
                if (piece == 0 && r < 4)
                {
                    const double volume = st.box[0] * st.box[1] * st.box[2];
                    all += r ? w.background.virial(volume) : w.background.energy(volume);
                }
                if (r) addExactly(&st.acc->sums.virialMesh[r - 1], all);
                else if (energies) addExactly(&st.acc->energy[kEnCoulRecip], all);
            }
        }
    }
    __syncthreads();

    // 3. The force of the waves on each charge
    const float3 inv = s_inv;
#    pragma unroll
    for (int i = 0; i < kAll; i += 4)
    {
        const float4 four = reinterpret_cast<const float4*>(s_weighted)[i / 4];
        v[i] = four.x, v[i + 1] = four.y;
        if (i + 2 < kAll) v[i + 2] = four.z, v[i + 3] = four.w;
    }
    float3 wave[Each];
#    pragma unroll
    for (int e = 0; e < Each; ++e) wave[e] = make_float3(float(k[e].x), float(k[e].y), float(k[e].z));
    // Without keep: the reads of the next charges are on their way while a thread works on these
    uint4 p[Turn];
    const auto read = [&](int u, int at) { p[u] = !w.keep && at < n ? __ldg(w.to.d_point + at) : make_uint4(0u, 0u, 0u, 0u); };
#    pragma unroll
    for (int u = 0; u < Turn; ++u) read(u, t + u * kWaveThreads);
    for (int j = t; j < n; j += Turn * kWaveThreads)
    {
        float re[Turn][Each], im[Turn][Each], c1[Turn], s1[Turn];
        if (w.keep)
        {
#    pragma unroll
            for (int u = 0; u < Turn; ++u)
            {
                const int    at = min(j + u * kWaveThreads, n - 1); // behind the last charge: this one again, for nothing
                const float4 r  = s_point[at];
                re[u][0] = r.x, im[u][0] = r.y;
                if constexpr (Each == 1) c1[u] = r.z, s1[u] = r.w;
                else
                {
                    const float2 a = s_turn[at];
                    re[u][1] = r.z, im[u][1] = r.w, c1[u] = a.x, s1[u] = a.y;
                }
            }
        }
        else
        {
            uint4 here[Turn];
#    pragma unroll
            for (int u = 0; u < Turn; ++u) here[u] = p[u], read(u, j + (Turn + u) * kWaveThreads);
#    pragma unroll
            for (int u = 0; u < Turn; ++u) wavePoint(w.axis, k, here[u], __uint_as_float(here[u].w), re[u], im[u], c1[u], s1[u]);
        }
        float ar[Turn][Each], ai[Turn][Each], br[Turn][Each], bi[Turn][Each], c[Turn], s[Turn], c0[Turn], s0[Turn];
#    pragma unroll
        for (int u = 0; u < Turn; ++u)
        {
            c[u] = c1[u], s[u] = s1[u], c0[u] = 1.0f, s0[u] = 0.0f;
#    pragma unroll
            for (int e = 0; e < Each; ++e) ar[u][e] = v[e * kWaveSums], ai[u][e] = v[e * kWaveSums + 1], br[u][e] = 0.0f, bi[u][e] = 0.0f;
        }
#    pragma unroll
        for (int i = 1; i <= kMostAlong; ++i)
        {
            if (i % 2 && i > top) break;
#    pragma unroll
            for (int u = 0; u < Turn; ++u)
            {
#    pragma unroll
                for (int e = 0; e < Each; ++e)
                {
                    const float* a = v + e * kWaveSums + 4 * i - 2;
                    ar[u][e] = fmaf(a[0], c[u], fmaf(a[1], s[u], ar[u][e])), ai[u][e] = fmaf(a[2], c[u], fmaf(-a[3], s[u], ai[u][e]));
                    br[u][e] = fmaf(float(i), fmaf(a[3], c[u], a[2] * s[u]), br[u][e]), bi[u][e] = fmaf(float(i), fmaf(a[1], c[u], -(a[0] * s[u])), bi[u][e]);
                }
                if (i < kMostAlong) nextWave(c1[u], c[u], s[u], c0[u], s0[u]);
            }
        }
#    pragma unroll
        for (int u = 0; u < Turn; ++u)
        {
            const int at = j + u * kWaveThreads;
            if (at >= n) break;
            float g[Each], along = 0.0f;
#    pragma unroll
            for (int e = 0; e < Each; ++e) g[e] = fmaf(re[u][e], ai[u][e], -(im[u][e] * ar[u][e])), along += fmaf(re[u][e], bi[u][e], -(im[u][e] * br[u][e]));
            float x = w.axis == 0 ? along : 0.0f, y = w.axis == 1 ? along : 0.0f, z = w.axis == 2 ? along : 0.0f;
#    pragma unroll
            for (int e = 0; e < Each; ++e) x = fmaf(wave[e].x, g[e], x), y = fmaf(wave[e].y, g[e], y), z = fmaf(wave[e].z, g[e], z);
            if (!(fabsf(x) + fabsf(y) + fabsf(z) < kMostPart)) atomicOr(&st.acc->flags, uint32_t(kNonFinite));
            const float3 f = fromGradient(make_float3(-x, -y, -z), inv, st.tilt);
            w.to.add(at, f.x, f.y, f.z);
        }
    }

    w.to.finish(w.pieces(), st.f);
}
template<bool Virial = false>
__device__ __forceinline__ void wavesPiece(const Waves& w, const State& st, const int piece, const bool energies = false)
{
    if (w.each == 1) columnsPiece<1, 2, Virial>(w, st, piece, energies);
    else columnsPiece<2, 1, Virial>(w, st, piece, energies);
}
template<bool Virial>
__global__ void __launch_bounds__(kWaveThreads, kPiecesAtOnce) wavesKernel(const Waves w, const State st, const bool energies)
{
    wavesPiece<Virial>(w, st, int(blockIdx.x), energies);
}
// The waves as small work for the launch of the bonded terms, see moreKernel in orion_v79_loop.cuh, on steps without energies. The launch needs shared() bytes for each block, and should allow for
// kPiecesAtOnce blocks on a multiprocessor.
template<bool Virial = false>
struct WaveWork
{
    Waves w{};
    State st{};
    __host__ __device__ int    blocks() const { return w.pieces(); }
    __host__ __device__ size_t shared() const { return w.pieces() > 0 ? w.shared() : 0; }
    __device__ __forceinline__ void run(int piece) const { wavesPiece<Virial>(w, st, piece); }
};
// Waves and pairs of one launch add to the same sums. Both number the charges by their beads in the input. Without waves, or with lists of the charges, the pairs keep their own way
template<bool Virial, class Pairs>
void shareSums(WaveWork<Virial>& waves, Pairs& pairs)
{
    if (waves.blocks() == 0 || pairs.adding() == 0 || pairs.d.n != waves.w.c.n) return;
    pairs.sums = waves.w.to, pairs.sums.others = waves.w.pieces(), waves.w.to.others = pairs.adding();
}
// ------------------------------------------------------------------- the same in blocks of 1,024 threads
// Inside the launch of the forces between the charges on steps without virial and energies, and in unitsKernel on the others. A thread has 64 registers, so a block works on several short columns at a time
// (units). Each unit has 1, 2, 4 ... warps, and a lane has every (32 * warps)-th charge. The block adds up the forces of its units before it gives them to the
// beads: fewer atomics than with one column at a time, and no last block that has to wait for all others. onGrid() makes the sums independent of the order.
constexpr int kGuestThreads = 1024;
constexpr int kUnitAlong = 7, kUnitWaves = kUnitAlong + 1, kUnitSums = 4 * kUnitAlong + 2; // waves on each side of the middle; a float4 for each of them and the middle; real sums
struct WaveGuest
{
    Charges           c{};
    State             st{};
    const WaveColumn* d_unit = nullptr;
    int               units = 0, axis = 2;
    int               shift = 0, atOnce = 1; // 2^shift warps for a unit, so many units in a block
    int               others = 0;            // blocks of the pairs. They come first, because they take longer
    float             strength = 0.0f, piBeta2 = 0.0f, rc = 0.0f, largest[3] = {}; // as in Waves
    Background        background{};

    // shared memory of a block in units of 16 bytes: inverse box and strength, energy and virial, units, weighted sums, sums of the warps, then the charges: places, and five or
    // more numbers each
    static constexpr int kVirialAt = 1, kUnitsAt = kVirialAt + 4, kWeightedAt = kUnitsAt + 32, kSumsAt = kWeightedAt + 32 * 2 * kUnitWaves, kPlacesAt = kSumsAt + 32 * kUnitWaves;
    __host__ __device__ int    blocks() const { return (units + atOnce - 1) / atOnce; }
    __host__ __device__ size_t shared() const { return sizeof(float4) * size_t(kPlacesAt + c.n) + 4 * size_t(3 + 2 * atOnce) * size_t(c.n); }
    __device__ __forceinline__ int place() const;
};
// Virial: also energy and virial of the waves. Each wave counts in whole units of 2^-24, so it doesn't matter how the block is divided.
template<bool Virial = false>
__device__ __forceinline__ void wavesPart(const WaveGuest& w, const int block, const bool energies = false)
{
    extern __shared__ float4 s_wave[];
    long long* const  s_sum   = reinterpret_cast<long long*>(s_wave + WaveGuest::kVirialAt); // [7] energy, virial xx yy zz xy xz yz
    float4* const     s_unit  = s_wave + WaveGuest::kUnitsAt; // WaveColumn in floats: small whole numbers, and conversions are slow
    uint4* const      s_place = reinterpret_cast<uint4*>(s_wave + WaveGuest::kPlacesAt); // [n] position and charge
    const State&      st      = w.st;
    const int         n = w.c.n, t = threadIdx.x, warp = t >> 5, u = warp >> w.shift;    // u: unit of this warp in the block
    float2* const     s_axis  = reinterpret_cast<float2*>(s_place + n);                  // [n] cosine and sine of one step along the columns
    int* const        s_slot  = reinterpret_cast<int*>(s_axis + n);                      // [n]
    float* const      s_part  = reinterpret_cast<float*>(s_slot + n);                    // [2][atOnce][n] first q times the wave in the middle of the unit, then its force across and along
    const bool        busy    = u < w.atOnce;
    // 1. Box, units and charges
    if (t == 0)
    {
        if (block == 0) checkBox(st, w.rc, w.largest);
        const float3 inv = inverse(edges(st.box));
        s_wave[0]        = make_float4(inv.x, inv.y, inv.z, w.strength * inv.x * inv.y * inv.z);
    }
    if constexpr (Virial)
    {
        if (t < 7) s_sum[t] = 0;
    }
    WaveColumn k{ 0, 0, 0, 0 };
    if (busy)
    {
        const int unit = block * w.atOnce + u;
        if (unit < w.units) k = w.d_unit[unit];
        if ((t & ((32 << w.shift) - 1)) == 0) s_unit[u] = make_float4(float(k.x), float(k.y), float(k.z), float(k.top));
    }
    for (int j = t; j < n; j += kGuestThreads)
    {
        const int   slot = w.c.d_slot[j];
        const float q    = w.c.d_q[j];
        const uint4 p    = st.p[slot];
        float       sine, cosine;
        waveOf(w.axis == 0 ? p.x : w.axis == 1 ? p.y : p.z, sine, cosine);
        s_place[j] = make_uint4(p.x, p.y, p.z, __float_as_uint(q)), s_axis[j] = make_float2(cosine, sine), s_slot[j] = slot;
    }
    __syncthreads();
    // 2. The sums over the charges, as in wavesKernel
    const int    step = 32 << w.shift, first = (warp & ((1 << w.shift) - 1)) * 32 + (t & 31), row = w.atOnce * n;
    const int    reach = k.top < 0 ? -k.top : k.top; // waves on each side of the middle, on average two thirds of kUnitAlong. All lanes of a warp agree
    float* const own = s_part + u * n;
    if (busy)
    {
        float v[kUnitSums];
#    pragma unroll
        for (int i = 0; i < kUnitSums; ++i) v[i] = 0.0f;
        for (int j = first; j < n; j += step)
        {
            const uint4  p = s_place[j];
            const float2 a = s_axis[j];
            float        re, im, c = a.x, s = a.y, c0 = 1.0f, s0 = 0.0f;
            waveOf(uint32_t(k.x) * p.x + uint32_t(k.y) * p.y + uint32_t(k.z) * p.z, im, re);
            re *= __uint_as_float(p.w), im *= __uint_as_float(p.w);
            own[j] = re, own[row + j] = im;
            v[0] += re, v[1] += im;
#    pragma unroll
            for (int i = 1; i <= kUnitAlong; ++i)
            {
                if (i > reach) break;
                float* b = v + 4 * i - 2;
                b[0] = fmaf(re, c, b[0]), b[1] = fmaf(im, s, b[1]), b[2] = fmaf(im, c, b[2]), b[3] = fmaf(re, s, b[3]);
                if (i < kUnitAlong) nextWave(a.x, c, s, c0, s0);
            }
        }
        sumOverWarp<kUnitSums>(v);
        const int r = int(__brev(t & 31) >> 27);
        if (r < kUnitSums) reinterpret_cast<float*>(s_wave + WaveGuest::kSumsAt)[warp * 4 * kUnitWaves + (r < 2 ? r : r + 2)] = v[0];
    }
    __syncthreads();
    // 3. The waves times their weights: a thread has the waves i and -i of a unit
    long long ev[Virial ? 8 : 1] = {};
    if (t / kUnitWaves < w.atOnce)
    {
        const int i   = t % kUnitWaves, unit = t / kUnitWaves;
        float4    sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f), out = sum;
        for (int part = 0; part < 1 << w.shift; ++part)
        {
            const float4 a = s_wave[WaveGuest::kSumsAt + ((unit << w.shift) + part) * kUnitWaves + i];
            sum.x += a.x, sum.y += a.y, sum.z += a.z, sum.w += a.w;
        }
        const float4     h   = s_unit[unit]; // behind the loop, which needs all registers of sm_75 and sm_80 once the compiler has unrolled it
        const float4     inv = s_wave[0];
        const auto weigh = [&](float along, float re, float im) { // of the wave middle + along
            const float3 m = fromGradient(make_float3(h.x + (w.axis == 0 ? along : 0.0f), h.y + (w.axis == 1 ? along : 0.0f), h.z + (w.axis == 2 ? along : 0.0f)),
                                          make_float3(inv.x, inv.y, inv.z), st.tilt);
            const float  m2 = fmaf(m.x, m.x, fmaf(m.y, m.y, m.z * m.z)), one = m2 > 0.0f ? 1.0f / m2 : 0.0f, weight = inv.w * expf(-w.piBeta2 * m2) * one;
            const float2 to = make_float2(re * weight, im * weight);
            if constexpr (Virial)
            {
                const float e = fmaf(re, to.x, im * to.y), g = e * (one + w.piBeta2);
                ev[0] += fixedPoint(e);
                ev[1] += fixedPoint(fmaf(g, m.x * m.x, -0.5f * e)), ev[2] += fixedPoint(fmaf(g, m.y * m.y, -0.5f * e)), ev[3] += fixedPoint(fmaf(g, m.z * m.z, -0.5f * e));
                ev[4] += fixedPoint(g * m.x * m.y), ev[5] += fixedPoint(g * m.x * m.z), ev[6] += fixedPoint(g * m.y * m.z);
            }
            return to;
        };
        if (i == 0)
        {
            if (h.w > 0.0f || (h.w == 0.0f && (h.x != 0.0f || h.y != 0.0f || h.z != 0.0f)))
            {
                const float2 a = weigh(0.0f, sum.x, sum.y);
                out.x = a.x, out.y = a.y;
            }
        }
        else if (float(i) <= fabsf(h.w))
        {
            const float2 up = weigh(float(i), sum.x - sum.y, sum.z + sum.w), down = h.w > 0.0f ? weigh(-float(i), sum.x + sum.y, sum.z - sum.w) : make_float2(0.0f, 0.0f);
            out = make_float4(up.x + down.x, up.y - down.y, up.y + down.y, up.x - down.x);
        }
        float4* const to = s_wave + WaveGuest::kWeightedAt + unit * 2 * kUnitWaves + i;
        to[0]            = out;
#    if __CUDA_ARCH__ < 860
        to[kUnitWaves] = make_float4(float(i) * out.x, float(i) * out.y, float(i) * out.z, float(i) * out.w);
#    endif
    }
    if constexpr (Virial)
    {
        if (warp * 32 < w.atOnce * kUnitWaves)
        {
            sumOverWarp<8>(ev);
            const int r = int(__brev(t & 31) >> 27);
            if (r < 7) atomicAdd(reinterpret_cast<unsigned long long*>(s_sum + r), static_cast<unsigned long long>(ev[0]));
        }
    }
    __syncthreads();
    if constexpr (Virial)
    {
        if (t < 7)
        {
            double all = double(s_sum[t]) * 0x1p-24;
            if (block == 0 && t < 4)
            {
                const double volume = st.box[0] * st.box[1] * st.box[2];
                all += t ? w.background.virial(volume) : w.background.energy(volume);
            }
            if (t) addExactly(&st.acc->sums.virialMesh[t - 1], all);
            else if (energies) addExactly(&st.acc->energy[kEnCoulRecip], all);
        }
    }
    // 4. What each unit does to each charge, as dE/ds / 4 pi. Two charges at a time: from sm_86 on, loads from shared memory take longer than the arithmetic. There the
    // sums aren't loaded again times their number either, that is cheaper to calculate.
    if (busy)
    {
        const float4* const h    = s_wave + WaveGuest::kWeightedAt + u * 2 * kUnitWaves;
        const auto          some = [&](auto together, const int from) __attribute__((always_inline)) {
            constexpr int N = decltype(together)::value;
            float         c1[N], ar[N], ai[N], br[N], bi[N], c[N], s[N], c0[N], s0[N];
#    pragma unroll
            for (int e = 0; e < N; ++e)
            {
                const float2 a = s_axis[from + e * step];
                c1[e] = c[e] = a.x, s[e] = a.y, c0[e] = 1.0f, s0[e] = 0.0f, ar[e] = h[0].x, ai[e] = h[0].y, br[e] = 0.0f, bi[e] = 0.0f;
            }
#    pragma unroll
            for (int i = 1; i <= kUnitAlong; ++i)
            {
                if (i > reach) break;
                const float4 b = h[i];
#    if __CUDA_ARCH__ < 860
                const float4 d = h[kUnitWaves + i];
#    endif
#    pragma unroll
                for (int e = 0; e < N; ++e)
                {
                    ar[e] = fmaf(b.x, c[e], fmaf(b.y, s[e], ar[e])), ai[e] = fmaf(b.z, c[e], fmaf(-b.w, s[e], ai[e]));
#    if __CUDA_ARCH__ < 860
                    br[e] = fmaf(d.w, c[e], fmaf(d.z, s[e], br[e])), bi[e] = fmaf(d.y, c[e], fmaf(-d.x, s[e], bi[e]));
#    else
                    br[e] = fmaf(float(i), fmaf(b.w, c[e], b.z * s[e]), br[e]), bi[e] = fmaf(float(i), fmaf(b.y, c[e], -b.x * s[e]), bi[e]);
#    endif
                    if (i < kUnitAlong) nextWave(c1[e], c[e], s[e], c0[e], s0[e]);
                }
            }
#    pragma unroll
            for (int e = 0; e < N; ++e)
            {
                const int   j  = from + e * step;
                const float re = own[j], im = own[row + j], side = fmaf(re, ai[e], -(im * ar[e])), along = fmaf(re, bi[e], -(im * br[e]));
                own[j] = side, own[row + j] = along; // side times the wave in the middle of the unit, along times the axis
            }
        };
        int j = first;
        for (; j + step < n; j += 2 * step) some(std::integral_constant<int, 2>{}, j);
        if (j < n) some(std::integral_constant<int, 1>{}, j);
    }
    __syncthreads();
    // 5. The sums over the units of this block, for the beads
    const float4 inv = s_wave[0];
    for (int j = t; j < n; j += kGuestThreads)
    {
        float3 g   = make_float3(0.0f, 0.0f, 0.0f);
        float  all = 0.0f;
        for (int unit = 0; unit < w.atOnce; ++unit)
        {
            const float* a = s_part + unit * n + j;
            const float4 m = s_unit[unit];
            const float  side = a[0];
            g.x = fmaf(m.x, side, g.x), g.y = fmaf(m.y, side, g.y), g.z = fmaf(m.z, side, g.z), all += a[row];
        }
        (w.axis == 0 ? g.x : w.axis == 1 ? g.y : g.z) += all;
        constexpr float turn = -4.0f * float(kPi);
        const float3    f = fromGradient(make_float3(turn * g.x, turn * g.y, turn * g.z), make_float3(inv.x, inv.y, inv.z), st.tilt);
        if (!(fabsf(f.x) + fabsf(f.y) + fabsf(f.z) < 3.0e38f)) atomicOr(&st.acc->flags, uint32_t(kNonFinite));
        float4* to = st.f + s_slot[j];
        atomicAdd(&to->x, onGrid(f.x)), atomicAdd(&to->y, onGrid(f.y)), atomicAdd(&to->z, onGrid(f.z));
    }
}
// For steps with virial and energies. wavesKernel<true> is the second way to do the same sum: GMX5X_MESH_VIRIAL=0
template<int = 0>
__global__ void __launch_bounds__(kGuestThreads) unitsKernel(const WaveGuest w, const Step now)
{
    wavesPart<true>(w, blockIdx.x, now.energies);
}
__device__ __forceinline__ int WaveGuest::place() const // -1, or the number of the block among those of the pairs
{
    const int b = blockIdx.x;
    if (b < others) return b;
    wavesPart(*this, b - others);
    return -1;
}
// The waves and small work of another part, in practice the excluded pairs, as guests of the same launch: without a mesh and without bonded terms of their own the step then needs
// no small launch at all. More::run(n) has to manage with blocks of any size, and its forces go to the beads with atomics like those of the waves.
template<class More>
struct WavesAnd
{
    WaveGuest w;
    More      more;
    __host__ __device__ int blocks() const { return w.blocks() + more.blocks(); }
    __host__ __device__ size_t shared() const { return w.shared(); }
    __device__ __forceinline__ int place() const
    {
        const int b = int(blockIdx.x) - (w.others + w.blocks());
        if (b < 0) return w.place();
        more.run(b);
        return -1;
    }
};
// When a launch is through that has `first` blocks of `a` cycles and then `next` > 0 blocks of `b` cycles, on a card that runs `slots` blocks at a time: it takes them in this order,
// each where it finds room first.
inline double through(int first, double a, int next, double b, int slots)
{
    const int full = first / slots, rest = first % slots; // the first blocks take `full` turns, and `rest` multiprocessors have one more of them
    double    early = full * a + b, late = early + a, end = 0.0;
    while (next > 0)
    {
        const bool now = early <= late;
        next -= now ? slots - rest : rest, end = now ? early : late;
        (now ? early : late) += b;
    }
    return std::max(end, (full + (rest > 0)) * a);
}
// How a block is divided, for a card that runs `slots` blocks at a time. The last bits of the forces depend on the answer, so it may only use the plan and the card: then a
// restarted run finds the same one. False: no room for so many charges in `most` bytes of shared memory. As long as nobody has said how many blocks the pairs have
// (others), all pairs of charges count, 32 to a block. alone: in unitsKernel, without pairs.
// The cycles come from 180 measured divisions on V100, RTX 4000 SFF Ada and H100 in six boxes (64 to 1,928 charges); its choice costs at most 0.6 us of a step more than the best one in any of them.
// A block of pairs takes 1000 + 1800 for each 32 partners of its 32 charges, one of waves 2000 + 820 for each round of its warps, 77 a warp from 11 warps on.
// For measurements: GMX5X_WAVES=S,U gives each unit 2^S warps, and a block U units.
inline bool shareWaves(WaveGuest& w, int slots, size_t most, bool alone = false)
{
    int    shift = -1, atOnce = 0, wish[2] = { -1, -1 };
    double best = 0.0;
    if (const char* e = std::getenv("GMX5X_WAVES")) std::sscanf(e, "%d,%d", wish, wish + 1);
    const int    rows = (w.c.n + 31) / 32, pairs = alone ? 0 : w.others > 0 ? w.others : rows;
    const double pair = pairs > 0 ? 1000.0 + 1800.0 * std::ceil(double(rows) * rows / pairs) : 0.0;
    for (w.shift = 0; w.shift <= 5; ++w.shift)
    {
        for (w.atOnce = 1; w.atOnce << w.shift <= 32; ++w.atOnce)
        {
            if (w.shared() > most) break;
            const double rounds = std::ceil(w.c.n / double(32 << w.shift)), warps = w.atOnce << w.shift;
            const double cycles = through(pairs, pair, w.blocks(), 2000.0 + (rounds + 1.25) * std::max(820.0, 77.0 * warps), slots) + 0.06 * w.blocks() * w.c.n;
            const bool   wished = w.shift == wish[0] && w.atOnce == wish[1];
            if (shift < 0 || cycles < best || wished) best = wished ? 0.0 : cycles, shift = w.shift, atOnce = w.atOnce;
        }
    }
    w.shift = std::max(shift, 0), w.atOnce = std::max(atOnce, 1);
    return shift >= 0;
}
#endif // __CUDACC__

} // namespace ewald
} // namespace v79
} // namespace gmx5x

#endif // GMX5X_SOLIS_V79_WAVES_CUH
