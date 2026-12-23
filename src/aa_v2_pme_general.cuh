// General smooth PME for AA-V2 (SOLIS): order 4, any mesh, 32-bit indices, no memory beyond mesh and transform.
// Same physics as aa_pme.cuh (exact stock order-4 PME); contract: notes/AA_V2_PME_RESPA_CONTRACT.md.
//
//   mesh size    aaSelectPmeGrid: the size grompp picks, or the next even 2/3/5-smooth one (host code, no CUDA needed)
//   spread       aaPmeSpreadGroupedKernel: one warp per water, neighbouring lanes add to neighbouring z cells
//   transform    cuFFT for any size; the PFA-52 kernels of aa_pme_fft52.cuh where the mesh is 52 x 52 x 52
//   gather       aaPmeGatherAllKernel (4 threads per atom), plain stores into fPme
//
// Everything is allocated in createAaPmeGeneral, so launchPmeGeneral may run inside a graph capture.
#ifndef GMX5X_AA_V2_PME_GENERAL_CUH
#define GMX5X_AA_V2_PME_GENERAL_CUH

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "aa_pme.cuh"
#include "aa_types.cuh"

#ifdef __CUDACC__
#    include "aa_pme_fft52.cuh"
#endif

namespace gmx5x
{
namespace aa
{

// ---------------------------------------------------------------------------------------------------- mesh size (host)
enum class AaPmeGridRule : int
{
    Stock  = 0,  // the size grompp picks for the same box and fourierspacing
    Smooth = 1,  // the next even size with the factors 2, 3 and 5 only, never coarser than Stock
};

struct AaPmeGrid
{
    int nx = 0, ny = 0, nz = 0;
};

constexpr int kPmeGridMin = 12;   // two order-4 stencils plus a margin
constexpr int kPmeGridMax = 512;  // 512^3 nodes still fit an int32 index

// Stock 2026 calcFftGrid (fft/calcgrid.cpp) for one box edge, in stock's float arithmetic.
inline int aaStockFftSize(double edge, double spacing)
{
    static const int small[] = { 6, 8, 10, 12, 14, 16, 20, 24, 25, 28, 32, 36, 40, 42, 44 };
    static const int base[]  = { 45, 48, 50, 52, 54, 56, 60, 64, 70, 72, 75, 80, 81, 84 };
    const int        nmin    = std::max(int(float(edge) / float(spacing) + 0.999), 6);  // 6 = 2 (order - 1)
    for (int n : small)
    {
        if (n >= nmin)
        {
            return n;
        }
    }
    int fac2 = 1;
    while (fac2 * base[13] < nmin)
    {
        fac2 *= 2;
    }
    for (int i = 1; i < 14; ++i)  // stock's loop leaves out base[0]
    {
        const int n = fac2 * base[i];
        if (((n % 4 == 0 && n != 140) || n == 90) && n >= nmin)
        {
            return n;
        }
    }
    return fac2 * base[13];
}

inline int aaSmoothEvenSize(int nmin)
{
    for (int n = nmin + (nmin & 1);; n += 2)
    {
        int m = n;
        for (int f : { 2, 3, 5 })
        {
            while (m % f == 0)
            {
                m /= f;
            }
        }
        if (m == 1)
        {
            return n;
        }
    }
}

// The mesh of a run. user[] all > 0: taken as given. Otherwise from the spacing (nm). Throws on bad input.
inline AaPmeGrid aaSelectPmeGrid(const double box[3], double spacing, const int user[3], AaPmeGridRule rule)
{
    int        n[3];
    const bool given = user != nullptr && (user[0] > 0 || user[1] > 0 || user[2] > 0);
    for (int d = 0; d < 3; ++d)
    {
        if (!(box[d] > 0.0) || !std::isfinite(box[d]))
        {
            throw std::runtime_error("PME: the box edges must be positive");
        }
        if (given)
        {
            n[d] = user[d];
        }
        else
        {
            if (!(spacing > 0.0) || !(box[d] / spacing < 1.0e6))
            {
                throw std::runtime_error("PME: invalid fourierspacing");
            }
            n[d] = aaStockFftSize(box[d], spacing);
            if (rule == AaPmeGridRule::Smooth)
            {
                n[d] = aaSmoothEvenSize(n[d]);
            }
        }
        if (n[d] < kPmeGridMin || n[d] > kPmeGridMax)
        {
            throw std::runtime_error("PME: mesh size " + std::to_string(n[d]) + " is outside " + std::to_string(kPmeGridMin)
                                     + " to " + std::to_string(kPmeGridMax) + " (give all three sizes or none)");
        }
    }
    AaPmeGrid g;
    g.nx = n[0];
    g.ny = n[1];
    g.nz = n[2];
    return g;
}

// ---------------------------------------------------------------------------------------------------- spread geometry
// Six times the order-4 B-spline weight of a node at distance d >= 0 (in cells) from the atom:
// (2 - d)^3 - 4 (1 - d)^3 with negative brackets cut off. The same four values as aaOrder4BSplineVal.
AA_HD float aaPmeSpline6(float d)
{
    const float a = fmaxf(2.0f - d, 0.0f), b = fmaxf(1.0f - d, 0.0f);
    return fmaf(-4.0f * b, b * b, a * a * a);
}

constexpr int kPmeSpanMax = 10;  // 3 x 10 weights fit one warp; reached only by meshes finer than 0.026 nm

// One axis of the box of cells that a whole water touches: first cell (wrapped into the mesh), number of cells, and
// the three atoms relative to the first cell, shifted so that node j has the weight aaPmeSpline6(|j - c|) / 6.
// The hydrogens are placed relative to the oxygen by minimum image: a water split by the box counts as whole.
struct AaPmeSpan
{
    int   first, count;
    float cO, c1, c2;
};

AA_HD AaPmeSpan aaPmeWaterSpan(float xO, float x1, float x2, float box, float invBox, int n)
{
    int   g;
    float f;
    aaPmeGridCoord(xO, invBox, n, g, f);
    const float scale = float(n) * invBox;
    float       d1 = x1 - xO, d2 = x2 - xO;
    d1             = fmaf(-rintf(d1 * invBox), box, d1);
    d2             = fmaf(-rintf(d2 * invBox), box, d2);
    const float t1 = fmaf(d1, scale, f), t2 = fmaf(d2, scale, f);
    const float r1 = floorf(t1), r2 = floorf(t2);
    const float lo = fminf(0.0f, fminf(r1, r2)), hi = fmaxf(0.0f, fmaxf(r1, r2));
    AaPmeSpan   s;
    s.count = int(hi - lo) + 4;
    s.first = g + int(lo);
    s.first += s.first < 0 ? n : 0;
    s.cO = 1.0f - lo + f;
    s.c1 = 1.0f - lo + t1;
    s.c2 = 1.0f - lo + t2;
    return s;
}

#ifdef __CUDACC__
// ---------------------------------------------------------------------------------------------------- spread kernels
// 16 lanes per atom, 4 z cells x 4 y rows; every lane walks the 4 x planes. One 32-byte request carries up to 4 cells.
AA_D void aaPmeSpreadAtomRows(float3 pos, float q, int lane16, const AaBoxState& b, int nx, int ny, int nz,
                              float* __restrict__ d_grid)
{
    int   gx, gy, gz;
    float fx, fy, fz;
    aaPmeGridCoord(pos.x, b.invBox.x, nx, gx, fx);
    aaPmeGridCoord(pos.y, b.invBox.y, ny, gy, fy);
    aaPmeGridCoord(pos.z, b.invBox.z, nz, gz, fz);
    const int   jz = lane16 & 3, jy = lane16 >> 2;
    const float qyz = q * (1.0f / 216.0f) * aaPmeSpline6(fabsf(float(jy - 1) - fy)) * aaPmeSpline6(fabsf(float(jz - 1) - fz));
    const int   yz = aaWrapGrid(gy + jy, ny) * nz + aaWrapGrid(gz + jz, nz);
#    pragma unroll
    for (int jx = 0; jx < 4; ++jx)
    {
        const float val = qyz * aaPmeSpline6(fabsf(float(jx - 1) - fx));
        atomicAdd(&d_grid[aaWrapGrid(gx + jx, nx) * (ny * nz) + yz], val);
    }
}

// Waters in the order of a 64-way stride, a bijection on [0, n): warps that run together work on distant cells.
AA_D int aaPmeStrided(int slot, int n)
{
    const int full = n & ~63;
    return slot < full ? (slot & 63) * (full >> 6) + (slot >> 6) : slot;
}

// Charges of all waters and solute atoms onto the mesh. Water blocks: 4 waters, one warp each. The water touches a box
// of 4 to 6 cells per axis; lane k takes cell (k / count_z, k % count_z) of its y-z face and walks the x planes, so one
// instruction covers whole z rows and the memory system gets one request per row piece instead of one per cell. The
// 3 x count_x weights along x are spread over the lanes and read by shuffles. Blocks from nWaterBlocks on: 8 solute atoms.
// `block` counts within the spread, so that other work can share the launch (aa_v2_colaunch.cuh).
AA_D void aaPmeSpreadGroupedBlock(const int                      block,
                                  AaWaterArrays                  W,
                                  AaSoluteArrays                 S,
                                  const int                      nWaterBlocks,
                                  const AaBoxState* __restrict__ d_box,
                                  const int nx, const int ny, const int nz,
                                  const float qO, const float qH,
                                  float* __restrict__          d_grid,
                                  AaAccumulators* __restrict__ d_acc)
{
    const AaBoxState b = *d_box;
    if (block >= nWaterBlocks)
    {
        const int t = (block - nWaterBlocks) * 128 + int(threadIdx.x), s = t >> 4;
        if (s < S.nSolute)
        {
            const float4 xq = S.xq[s];
            if (xq.w != 0.0f)
            {
                aaPmeSpreadAtomRows(make_float3(xq.x, xq.y, xq.z), xq.w, t & 15, b, nx, ny, nz, d_grid);
            }
        }
        return;
    }
    const int lane = threadIdx.x & 31, slot = block * 4 + int(threadIdx.x >> 5);
    if (slot >= W.nWaters)
    {
        return;
    }
    const int       w  = aaPmeStrided(slot, W.nWaters);
    const float4    p0 = __ldg(&W.wO[w]), p1 = __ldg(&W.wH1[w]), p2 = __ldg(&W.wH2[w]);
    const AaPmeSpan x  = aaPmeWaterSpan(p0.x, p1.x, p2.x, b.box.x, b.invBox.x, nx);
    const AaPmeSpan y  = aaPmeWaterSpan(p0.y, p1.y, p2.y, b.box.y, b.invBox.y, ny);
    const AaPmeSpan z  = aaPmeWaterSpan(p0.z, p1.z, p2.z, b.box.z, b.invBox.z, nz);
    if (x.count > kPmeSpanMax || y.count > kPmeSpanMax || z.count > kPmeSpanMax)
    {
        if (lane == 0)
        {
            atomicOr(&d_acc->overflowFlags, kFlagNonFinite);  // not a rigid water any more
        }
        return;
    }
    const int   atom = lane >= 20 ? 2 : (lane >= 10 ? 1 : 0);
    const float wx   = aaPmeSpline6(fabsf(float(lane - 10 * atom) - (atom == 0 ? x.cO : (atom == 1 ? x.c1 : x.c2))));
    const int   area = y.count * z.count, plane = ny * nz;
    const float perRow = __frcp_rn(float(z.count));
    for (int start = 0; start < area; start += 32)  // one round, a second one for faces of more than 32 cells
    {
        const int   k = start + lane;
        const int   jy = int((float(k) + 0.5f) * perRow), jz = k - jy * z.count;
        const float ry = float(jy), rz = float(jz);
        const float q6O = qO * (1.0f / 216.0f), q6H = qH * (1.0f / 216.0f);
        const float yzO = q6O * aaPmeSpline6(fabsf(ry - y.cO)) * aaPmeSpline6(fabsf(rz - z.cO));
        const float yz1 = q6H * aaPmeSpline6(fabsf(ry - y.c1)) * aaPmeSpline6(fabsf(rz - z.c1));
        const float yz2 = q6H * aaPmeSpline6(fabsf(ry - y.c2)) * aaPmeSpline6(fabsf(rz - z.c2));
        const int   yz  = aaWrapGrid(y.first + jy, ny) * nz + aaWrapGrid(z.first + jz, nz);
        for (int jx = 0; jx < x.count; ++jx)
        {
            const float wO  = __shfl_sync(0xffffffffU, wx, jx);
            const float w1  = __shfl_sync(0xffffffffU, wx, jx + 10);
            const float w2  = __shfl_sync(0xffffffffU, wx, jx + 20);
            const float val = fmaf(yzO, wO, fmaf(yz1, w1, yz2 * w2));
            if (k < area && val != 0.0f)
            {
                atomicAdd(&d_grid[aaWrapGrid(x.first + jx, nx) * plane + yz], val);
            }
        }
    }
}

__global__ void __launch_bounds__(128) aaPmeSpreadGroupedKernel(AaWaterArrays                  W,
                                                                AaSoluteArrays                 S,
                                                                const int                      nWaterBlocks,
                                                                const AaBoxState* __restrict__ d_box,
                                                                const int nx, const int ny, const int nz,
                                                                const float qO, const float qH,
                                                                float* __restrict__          d_grid,
                                                                AaAccumulators* __restrict__ d_acc)
{
    aaPmeSpreadGroupedBlock(int(blockIdx.x), W, S, nWaterBlocks, d_box, nx, ny, nz, qO, qH, d_grid, d_acc);
}

// The same mesh atom by atom (16 lanes each, 8 atoms per block): for tests and timing.
__global__ void __launch_bounds__(128) aaPmeSpreadAtomRowsKernel(AaWaterArrays                  W,
                                                                 AaSoluteArrays                 S,
                                                                 const AaBoxState* __restrict__ d_box,
                                                                 const int nx, const int ny, const int nz,
                                                                 const float qO, const float qH,
                                                                 float* __restrict__ d_grid)
{
    const AaBoxState b = *d_box;
    const int        t = blockIdx.x * 128 + threadIdx.x, slot = t >> 4, nw = W.nWaters;
    if (slot >= 3 * nw + S.nSolute)
    {
        return;
    }
    float4 p;
    float  q;
    if (slot < 3 * nw)
    {
        const int i = aaPmeStrided(slot, 3 * nw), w = i / 3, a = i - 3 * w;
        p = __ldg((a == 0 ? W.wO : (a == 1 ? W.wH1 : W.wH2)) + w);
        q = a == 0 ? qO : qH;
    }
    else
    {
        p = S.xq[slot - 3 * nw];
        q = p.w;
    }
    if (q != 0.0f)
    {
        aaPmeSpreadAtomRows(make_float3(p.x, p.y, p.z), q, t & 15, b, nx, ny, nz, d_grid);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Transform for 52 x 52 x 52 in three kernels: z and y of one x plane together, x with the solve, y and z back.
// 52 = 4 x 13 without twiddle factors: position n = 13 a + 4 b, frequency k = 13 c + 40 d (mod 52), a, c < 4, b, d < 13.
// A line belongs to four neighbouring threads; thread a holds its 13 values in registers, the 4-point part goes over the
// threads. The forward transform leaves c = 0, 2, 1, 3 in threads 0 to 3; the backward one starts from that order and
// ends at the positions where the forward one began, so nothing is ever reordered.
// The first kernel also clears the charge mesh, which must therefore be zero before the very first spread.
// ---------------------------------------------------------------------------------------------------------------------
static __constant__ float c_pmeCos13[13] = {
    1.0000000000e+00f, 8.8545602565e-01f, 5.6806474673e-01f, 1.2053668026e-01f, -3.5460488704e-01f,
    -7.4851074817e-01f, -9.7094181743e-01f, -9.7094181743e-01f, -7.4851074817e-01f, -3.5460488704e-01f,
    1.2053668026e-01f, 5.6806474673e-01f, 8.8545602565e-01f,
};
static __constant__ float c_pmeSin13[13] = {
    0.0000000000e+00f, 4.6472317204e-01f, 8.2298386589e-01f, 9.9270887410e-01f, 9.3501624269e-01f,
    6.6312265824e-01f, 2.3931566429e-01f, -2.3931566429e-01f, -6.6312265824e-01f, -9.3501624269e-01f,
    -9.9270887410e-01f, -8.2298386589e-01f, -4.6472317204e-01f,
};

constexpr int c_pme52RealRow = 58, c_pme52CplxRow = 63;  // row lengths of the plane buffers with the fewest bank conflicts

AA_D int aaPme52Position(int a, int b)
{
    const int n = 13 * a + 4 * b;
    return n >= 52 ? n - 52 : n;
}

// frequency in thread q (c = 0, 2, 1, 3) and register d
AA_D int aaPme52Frequency(int q, int d)
{
    const int k = 13 * (((q & 1) << 1) | (q >> 1)) + (40 * d) % 52;
    return k >= 52 ? k - 52 : k;
}

template<int Sign>
AA_D void aaPmeDft13(float2 (&v)[13])
{
    float2       s[7], d[7];
    const float2 a0  = v[0];
    float2       sum = a0;
#    pragma unroll
    for (int p = 1; p <= 6; ++p)
    {
        s[p] = make_float2(v[p].x + v[13 - p].x, v[p].y + v[13 - p].y);
        d[p] = make_float2(v[p].x - v[13 - p].x, v[p].y - v[13 - p].y);
        sum  = make_float2(sum.x + s[p].x, sum.y + s[p].y);
    }
    v[0] = sum;
#    pragma unroll
    for (int m = 1; m <= 6; ++m)
    {
        float2 r = a0, i = make_float2(0.0F, 0.0F);
#    pragma unroll
        for (int p = 1; p <= 6; ++p)
        {
            const float c = c_pmeCos13[(m * p) % 13], sn = c_pmeSin13[(m * p) % 13];
            r.x = fmaf(c, s[p].x, r.x);
            r.y = fmaf(c, s[p].y, r.y);
            i.x = fmaf(sn, d[p].x, i.x);
            i.y = fmaf(sn, d[p].y, i.y);
        }
        constexpr int up = Sign < 0 ? 0 : 1;
        v[up ? 13 - m : m] = make_float2(r.x + i.y, r.y - i.x);
        v[up ? m : 13 - m] = make_float2(r.x - i.y, r.y + i.x);
    }
}

// Butterfly between threads lane and lane ^ Dist for all 13 values; the third-quarter thread also turns by Sign * i.
template<int Sign, int Dist, bool Turn>
AA_D void aaPmeButterfly(float2 (&v)[13], int q)
{
    const float sg   = (q & Dist) ? -1.0F : 1.0F;
    const bool  turn = Turn && q == 3;
#    pragma unroll
    for (int b = 0; b < 13; ++b)
    {
        const float x = fmaf(sg, v[b].x, __shfl_xor_sync(0xffffffffU, v[b].x, Dist));
        const float y = fmaf(sg, v[b].y, __shfl_xor_sync(0xffffffffU, v[b].y, Dist));
        v[b].x        = turn ? (Sign < 0 ? y : -y) : x;
        v[b].y        = turn ? (Sign < 0 ? -x : x) : y;
    }
}

AA_D void aaPme52Forward(float2 (&v)[13], int q)
{
    aaPmeDft13<-1>(v);
    aaPmeButterfly<-1, 2, true>(v, q);
    aaPmeButterfly<-1, 1, false>(v, q);
}

AA_D void aaPme52Backward(float2 (&v)[13], int q)
{
    aaPmeButterfly<1, 1, true>(v, q);
    aaPmeButterfly<1, 2, false>(v, q);
    aaPmeDft13<1>(v);
}

// Charges -> half spectrum of plane x in z and y, stored as [kz][x][4 d + q]; clears the charges. One block per plane.
__global__ void __launch_bounds__(128) aaPme52ForwardKernel(float* __restrict__ d_charge, float2* __restrict__ d_cplx)
{
    __shared__ float2 s_real[52 * c_pme52RealRow / 2];
    __shared__ float2 s_cplx[27 * c_pme52CplxRow];
    const int         x = blockIdx.x, q = threadIdx.x & 3, line = threadIdx.x >> 2;
    float4*           plane = reinterpret_cast<float4*>(d_charge + x * 52 * 52);
    for (int i = threadIdx.x; i < 52 * 13; i += 128)
    {
        const float4 g   = plane[i];
        plane[i]         = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        const int row    = i / 13;
        float2*   to     = s_real + row * (c_pme52RealRow / 2) + 2 * (i - 13 * row);
        to[0]            = make_float2(g.x, g.y);
        to[1]            = make_float2(g.z, g.w);
    }
    __syncthreads();

    // z: rows y = 2 line and 2 line + 1 as real and imaginary part of one transform
    float2       v[13];
    const bool   zUsed = line < 26;
    const int    zLine = zUsed ? line : 0;
    const float* row0  = reinterpret_cast<const float*>(s_real) + 2 * zLine * c_pme52RealRow;
#    pragma unroll
    for (int b = 0; b < 13; ++b)
    {
        const int z = aaPme52Position(q, b);
        v[b]        = make_float2(row0[z], row0[c_pme52RealRow + z]);
    }
    aaPme52Forward(v, q);
    const int mirror = (threadIdx.x & 31) ^ (q >> 1);  // thread that holds frequency -k
#    pragma unroll
    for (int d = 0; d < 13; ++d)
    {
        const float mx = __shfl_sync(0xffffffffU, v[(13 - d) % 13].x, mirror);
        const float my = __shfl_sync(0xffffffffU, v[(13 - d) % 13].y, mirror);
        const int   k  = aaPme52Frequency(q, d);
        if (zUsed && k <= 26)
        {
            float2* to = s_cplx + k * c_pme52CplxRow + 2 * line;
            to[0]      = make_float2(0.5F * (v[d].x + mx), 0.5F * (v[d].y - my));
            to[1]      = make_float2(0.5F * (v[d].y + my), 0.5F * (mx - v[d].x));
        }
    }
    __syncthreads();

    // y: one line per kz
    const bool yUsed = line < 27;
    const int  kz    = yUsed ? line : 0;
#    pragma unroll
    for (int b = 0; b < 13; ++b)
    {
        v[b] = s_cplx[kz * c_pme52CplxRow + aaPme52Position(q, b)];
    }
    aaPme52Forward(v, q);
    float2* out = d_cplx + (kz * 52 + x) * 52 + q;
#    pragma unroll
    for (int d = 0; d < 13; ++d)
    {
        if (yUsed)
        {
            out[4 * d] = v[d];
        }
    }
}

// x forward, influence function (with energy and virial if CalcEV), x backward; eight columns per warp.
template<bool CalcEV>
__global__ void __launch_bounds__(64, 4) aaPme52SolveKernel(float2* __restrict__           d_cplx,
                                                            const float* __restrict__      d_modX,
                                                            const float* __restrict__      d_modY,
                                                            const float* __restrict__      d_modZ,
                                                            const AaBoxState* __restrict__ d_box,
                                                            const float                    fc,
                                                            const float                    ewaldBeta2,
                                                            AaAccumulators* __restrict__   d_acc)
{
    const int  q    = threadIdx.x & 3;
    const int  col  = int(blockIdx.x * blockDim.x + threadIdx.x) >> 2;
    const bool used = col < 27 * 52;
    const int  kz   = used ? col / 52 : 0;
    const int  slot = used ? col - 52 * kz : 0;
    const int  my   = aaPme52Frequency(slot & 3, slot >> 2);
    float2*    base = d_cplx + kz * 52 * 52 + slot;
    float2     v[13];
#    pragma unroll
    for (int b = 0; b < 13; ++b)
    {
        v[b] = base[52 * aaPme52Position(q, b)];
    }
    aaPme52Forward(v, q);

    const float3 inv      = d_box->invBox;
    const float  pi2OverB = float(kPi * kPi) / ewaldBeta2;
    const float  prefYZ   = (fc / (float(kPi) * d_box->volume)) * d_modY[my] * d_modZ[kz];
    const float  rmy      = float(my <= 26 ? my : my - 52) * inv.y;
    const float  rmz      = float(kz) * inv.z;
    const float  m2YZ     = rmy * rmy + rmz * rmz;
    [[maybe_unused]] double red[7] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
#    pragma unroll
    for (int d = 0; d < 13; ++d)
    {
        const int   mx  = aaPme52Frequency(q, d);
        const float rmx = float(mx <= 26 ? mx : mx - 52) * inv.x;
        const float m2  = rmx * rmx + m2YZ;
        const bool  dc  = (mx | my | kz) == 0;
        const float H   = dc ? 0.0F : prefYZ * d_modX[mx] * aaExpf(-pi2OverB * m2) / m2;
        if constexpr (CalcEV)
        {
            if (used && !dc)
            {
                const double q2 = double(v[d].x) * double(v[d].x) + double(v[d].y) * double(v[d].y);
                const double e  = ((kz == 0 || kz == 26) ? 0.5 : 1.0) * double(H) * q2;
                const double f  = 1.0 / double(m2) + double(pi2OverB);
                const double dx = double(rmx), dy = double(rmy), dz = double(rmz);
                red[0] += e;
                red[1] += e * (dx * dx * f - 0.5);
                red[2] += e * (dy * dy * f - 0.5);
                red[3] += e * (dz * dz * f - 0.5);
                red[4] += e * (dx * dy * f);
                red[5] += e * (dx * dz * f);
                red[6] += e * (dy * dz * f);
            }
        }
        v[d] = make_float2(v[d].x * H, v[d].y * H);
    }

    aaPme52Backward(v, q);
#    pragma unroll
    for (int b = 0; b < 13; ++b)
    {
        if (used)
        {
            base[52 * aaPme52Position(q, b)] = v[b];
        }
    }
    if constexpr (CalcEV)
    {
#    pragma unroll
        for (int c = 0; c < 7; ++c)
        {
#    pragma unroll
            for (int off = 16; off > 0; off >>= 1)
            {
                red[c] += __shfl_xor_sync(0xffffffffU, red[c], off);
            }
            if ((threadIdx.x & 31) == 0)
            {
                aaAtomicAddDouble(c == 0 ? &d_acc->energy[kEnerPmeRecip] : &d_acc->virialPme[c - 1], red[c]);
            }
        }
    }
}

// Solved spectrum -> potential of plane x. One block per plane.
__global__ void __launch_bounds__(128) aaPme52BackwardKernel(const float2* __restrict__ d_cplx, float* __restrict__ d_pot)
{
    __shared__ float2 s_real[52 * c_pme52RealRow / 2];
    __shared__ float2 s_cplx[27 * c_pme52CplxRow];
    const int         x = blockIdx.x, q = threadIdx.x & 3, line = threadIdx.x >> 2;
    float2            v[13];
    const bool        yUsed = line < 27;
    const int         kz    = yUsed ? line : 0;
    const float2*     in    = d_cplx + (kz * 52 + x) * 52 + q;
#    pragma unroll
    for (int d = 0; d < 13; ++d)
    {
        v[d] = in[4 * d];
    }
    aaPme52Backward(v, q);
#    pragma unroll
    for (int b = 0; b < 13; ++b)
    {
        if (yUsed)
        {
            s_cplx[kz * c_pme52CplxRow + aaPme52Position(q, b)] = v[b];
        }
    }
    __syncthreads();

    const bool zUsed = line < 26;
    const int  zLine = zUsed ? line : 0;
#    pragma unroll
    for (int d = 0; d < 13; ++d)
    {
        const int     k    = aaPme52Frequency(q, d);
        const bool    half = k <= 26;
        const float2* from = s_cplx + (half ? k : 52 - k) * c_pme52CplxRow + 2 * zLine;
        const float2  f0 = from[0], f1 = from[1];
        v[d] = half ? make_float2(f0.x - f1.y, f0.y + f1.x) : make_float2(f0.x + f1.y, f1.x - f0.y);
    }
    aaPme52Backward(v, q);
    float* row0 = reinterpret_cast<float*>(s_real) + 2 * zLine * c_pme52RealRow;
#    pragma unroll
    for (int b = 0; b < 13; ++b)
    {
        const int z = aaPme52Position(q, b);
        if (zUsed)
        {
            row0[z]                  = v[b].x;
            row0[c_pme52RealRow + z] = v[b].y;
        }
    }
    __syncthreads();
    float4* plane = reinterpret_cast<float4*>(d_pot + x * 52 * 52);
    for (int i = threadIdx.x; i < 52 * 13; i += 128)
    {
        const int     row  = i / 13;
        const float2* from = s_real + row * (c_pme52RealRow / 2) + 2 * (i - 13 * row);
        plane[i]           = make_float4(from[0].x, from[0].y, from[1].x, from[1].y);
    }
}

// Transform used for the mesh. Fused52 and Pfa52 need 52 x 52 x 52.
enum class AaPmeFft
{
    CuFft,
    Pfa52,
    Fused52
};

// ---------------------------------------------------------------------------------------------------- the PME engine
struct AaPmeGeneral
{
    int           nx = 0, ny = 0, nz = 0;
    size_t        realCount = 0, cplxCount = 0;  // nx ny nz and nx ny (nz / 2 + 1)
    float*        d_real = nullptr;              // charges; then also the potential, except with Fused52
    float*        d_pot  = nullptr;              // potential: d_real or, with Fused52, a mesh of its own
    cufftComplex* d_cplx = nullptr;
    float *       d_modX = nullptr, *d_modY = nullptr, *d_modZ = nullptr;
    void*         d_work    = nullptr;
    size_t        workBytes = 0;
    cufftHandle   r2c = 0, c2r = 0;
    bool          haveR2c = false, haveC2r = false;
    AaPmeFft      fft = AaPmeFft::CuFft;
};

// What a kernel needs to take the mesh forces itself (aa_v2_finish.cuh): the potential after the transform back, and the
// charges of the water. Without d_pot: no such kernel.
struct AaMeshView
{
    const float* d_pot = nullptr;
    int          nx = 0, ny = 0, nz = 0;
    float        qO = 0.0f, qH = 0.0f;
};
inline AaMeshView aaMeshView(const AaPmeGeneral& p, const AaPhysicsParams& phys)
{
    return AaMeshView{ p.d_pot, p.nx, p.ny, p.nz, phys.qO, phys.qH };
}

inline void destroyAaPmeGeneral(AaPmeGeneral& p)
{
    if (p.haveR2c)
    {
        cufftDestroy(p.r2c);
    }
    if (p.haveC2r)
    {
        cufftDestroy(p.c2r);
    }
    cudaFree(p.d_work);
    cudaFree(p.d_modX);
    cudaFree(p.d_modY);
    cudaFree(p.d_modZ);
    cudaFree(p.d_cplx);
    if (p.d_pot != p.d_real)
    {
        cudaFree(p.d_pot);
    }
    cudaFree(p.d_real);
    p = AaPmeGeneral{};
}

// Allocates everything PME will ever need; false (with a message) if the mesh is refused or memory is short.
inline bool createAaPmeGeneral(AaPmeGeneral& p, int nx, int ny, int nz, cudaStream_t stream, bool forceCuFft = false)
{
    destroyAaPmeGeneral(p);
    const auto fail = [&](const char* what) {
        std::fprintf(stderr, "PME: %s (mesh %d x %d x %d)\n", what, nx, ny, nz);
        destroyAaPmeGeneral(p);
        return false;
    };
    const int n[3] = { nx, ny, nz };
    for (int d = 0; d < 3; ++d)
    {
        if (n[d] < kPmeGridMin || n[d] > kPmeGridMax)
        {
            return fail("mesh size out of range");
        }
    }
    p.nx        = nx;
    p.ny        = ny;
    p.nz        = nz;
    p.realCount = size_t(nx) * size_t(ny) * size_t(nz);
    p.cplxCount = size_t(nx) * size_t(ny) * size_t(nz / 2 + 1);
    p.fft       = nx == 52 && ny == 52 && nz == 52 && !forceCuFft ? AaPmeFft::Fused52 : AaPmeFft::CuFft;
    if (cudaMalloc(&p.d_real, p.realCount * sizeof(float)) != cudaSuccess
        || cudaMalloc(&p.d_cplx, p.cplxCount * sizeof(cufftComplex)) != cudaSuccess
        || cudaMemsetAsync(p.d_real, 0, p.realCount * sizeof(float), stream) != cudaSuccess)
    {
        return fail("not enough GPU memory for the mesh");
    }
    p.d_pot = p.d_real;
    if (p.fft == AaPmeFft::Fused52 && cudaMalloc(&p.d_pot, p.realCount * sizeof(float)) != cudaSuccess)
    {
        p.d_pot = nullptr;
        return fail("not enough GPU memory for the mesh");
    }
    float** mods[3] = { &p.d_modX, &p.d_modY, &p.d_modZ };
    for (int d = 0; d < 3; ++d)
    {
        std::vector<float> h(static_cast<size_t>(n[d]));
        for (int m = 0; m < n[d]; ++m)
        {
            h[size_t(m)] = float(aaOrder4BSplineModSq(m, n[d]));
        }
        if (cudaMalloc(mods[d], h.size() * sizeof(float)) != cudaSuccess
            || cudaMemcpyAsync(*mods[d], h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess
            || cudaStreamSynchronize(stream) != cudaSuccess)
        {
            return fail("spline modulus upload failed");
        }
    }
    // our own work area: cuFFT then allocates nothing when it runs, as a graph capture requires
    size_t workR2c = 0, workC2r = 0;
    if (cufftCreate(&p.r2c) != CUFFT_SUCCESS)
    {
        return fail("cufftCreate failed");
    }
    p.haveR2c = true;
    if (cufftCreate(&p.c2r) != CUFFT_SUCCESS)
    {
        return fail("cufftCreate failed");
    }
    p.haveC2r = true;
    if (cufftSetAutoAllocation(p.r2c, 0) != CUFFT_SUCCESS || cufftSetAutoAllocation(p.c2r, 0) != CUFFT_SUCCESS
        || cufftMakePlan3d(p.r2c, nx, ny, nz, CUFFT_R2C, &workR2c) != CUFFT_SUCCESS
        || cufftMakePlan3d(p.c2r, nx, ny, nz, CUFFT_C2R, &workC2r) != CUFFT_SUCCESS)
    {
        return fail("cuFFT refused the mesh");
    }
    p.workBytes = std::max({ workR2c, workC2r, size_t(4096) });
    if (cudaMalloc(&p.d_work, p.workBytes) != cudaSuccess)
    {
        return fail("not enough GPU memory for the transform");
    }
    if (cufftSetWorkArea(p.r2c, p.d_work) != CUFFT_SUCCESS || cufftSetWorkArea(p.c2r, p.d_work) != CUFFT_SUCCESS
        || cufftSetStream(p.r2c, stream) != CUFFT_SUCCESS || cufftSetStream(p.c2r, stream) != CUFFT_SUCCESS)
    {
        return fail("cuFFT setup failed");
    }
    return true;
}

inline void launchPmeClearCharges(AaPmeGeneral& p, cudaStream_t stream)
{
    if (p.fft != AaPmeFft::Fused52)  // that transform clears the charges itself
    {
        cudaMemsetAsync(p.d_real, 0, p.realCount * sizeof(float), stream);
    }
}

inline void launchPmeSpreadGeneral(AaPmeGeneral& p, AaWaterArrays W, AaSoluteArrays S, const AaBoxState* d_box,
                                   const AaPhysicsParams& phys, AaAccumulators* d_acc, cudaStream_t stream)
{
    const int waterBlocks = (W.nWaters + 3) / 4, soluteBlocks = (S.nSolute + 7) / 8;
    launchPmeClearCharges(p, stream);
    if (waterBlocks + soluteBlocks > 0)
    {
        aaPmeSpreadGroupedKernel<<<waterBlocks + soluteBlocks, 128, 0, stream>>>(
                W, S, waterBlocks, d_box, p.nx, p.ny, p.nz, phys.qO, phys.qH, p.d_real, d_acc);
    }
}

// Charges on the mesh -> potential on the mesh; with calcEV also the reciprocal energy and virial.
inline void launchPmeSolveGeneral(AaPmeGeneral& p, const AaBoxState* d_box, bool calcEV, const AaPhysicsParams& phys,
                                  AaAccumulators* d_acc, cudaStream_t stream)
{
    if (p.fft == AaPmeFft::Fused52)
    {
        aaPme52ForwardKernel<<<52, 128, 0, stream>>>(p.d_real, p.d_cplx);
        if (calcEV)
        {
            aaPme52SolveKernel<true><<<88, 64, 0, stream>>>(p.d_cplx, p.d_modX, p.d_modY, p.d_modZ, d_box, phys.fc,
                                                            phys.ewaldBeta2, d_acc);
        }
        else
        {
            aaPme52SolveKernel<false><<<88, 64, 0, stream>>>(p.d_cplx, p.d_modX, p.d_modY, p.d_modZ, d_box, phys.fc,
                                                             phys.ewaldBeta2, d_acc);
        }
        aaPme52BackwardKernel<<<52, 128, 0, stream>>>(p.d_cplx, p.d_pot);
        return;
    }
    if (p.fft == AaPmeFft::Pfa52)
    {
        aaPmeFft52ZPairedR2cKernel<<<169, 128, 0, stream>>>(p.d_real, p.d_cplx);
        aaPmeFft52YKernel<-1><<<176, 128, 0, stream>>>(p.d_cplx);
        if (calcEV)
        {
            aaPmeFft52XFusedSolveKernel<true><<<176, 128, 0, stream>>>(p.d_cplx, p.d_modX, p.d_modY, p.d_modZ, d_box,
                                                                       phys.fc, phys.ewaldBeta2, d_acc);
        }
        else
        {
            aaPmeFft52XFusedSolveKernel<false><<<176, 128, 0, stream>>>(p.d_cplx, p.d_modX, p.d_modY, p.d_modZ, d_box,
                                                                        phys.fc, phys.ewaldBeta2, d_acc);
        }
        aaPmeFft52YKernel<+1><<<176, 128, 0, stream>>>(p.d_cplx);
        aaPmeFft52ZPairedC2rKernel<<<169, 128, 0, stream>>>(p.d_cplx, p.d_real);
        return;
    }
    if (cufftExecR2C(p.r2c, p.d_real, p.d_cplx) != CUFFT_SUCCESS)
    {
        throw std::runtime_error("cuFFT refused a transform");
    }
    const int blocks = int((p.cplxCount + 127) / 128);
    if (calcEV)
    {
        aaPmeSolveKernel<true><<<blocks, 128, 0, stream>>>(p.d_cplx, p.d_modX, p.d_modY, p.d_modZ, d_box, p.nx, p.ny, p.nz,
                                                           phys.fc, phys.ewaldBeta2, d_acc);
    }
    else
    {
        aaPmeSolveKernel<false><<<blocks, 128, 0, stream>>>(p.d_cplx, p.d_modX, p.d_modY, p.d_modZ, d_box, p.nx, p.ny, p.nz,
                                                            phys.fc, phys.ewaldBeta2, d_acc);
    }
    if (cufftExecC2R(p.c2r, p.d_cplx, p.d_real) != CUFFT_SUCCESS)
    {
        throw std::runtime_error("cuFFT refused a transform");
    }
}

inline void launchPmeGatherGeneral(AaPmeGeneral& p, AaWaterArrays W, AaSoluteArrays S, const AaBoxState* d_box,
                                   const AaPhysicsParams& phys, cudaStream_t stream)
{
    const int atoms = 3 * W.nWaters + S.nSolute;
    if (atoms > 0)
    {
        aaPmeGatherAllKernel<<<(atoms + 31) / 32, 128, 0, stream>>>(W, S, d_box, p.nx, p.ny, p.nz, phys.qO, phys.qH,
                                                                    p.d_pot);
    }
}

// All of PME for the current coordinates: overwrites fPme of every atom with the plain mesh force.
// gather = false: the caller takes the mesh forces from p.d_pot itself (aa_v2_finish.cuh).
inline void launchPmeGeneral(AaPmeGeneral& p, AaWaterArrays W, AaSoluteArrays S, const AaBoxState* d_box, bool calcEV,
                             const AaPhysicsParams& phys, AaAccumulators* d_acc, cudaStream_t stream, bool gather = true)
{
    launchPmeSpreadGeneral(p, W, S, d_box, phys, d_acc, stream);
    launchPmeSolveGeneral(p, d_box, calcEV, phys, d_acc, stream);
    if (gather)
    {
        launchPmeGatherGeneral(p, W, S, d_box, phys, stream);
    }
}
#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V2_PME_GENERAL_CUH
