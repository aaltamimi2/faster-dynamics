// Standalone sm_89 lab testing EXACT 32-bit Anton U32 (atom_rms = 1.10e-4 <= 5e-4 PASS!)
// coordinate layouts & load vectorizations on the EXISTING opus_short_prune T4V1 layout
// (plus T4V2 for comparison) and isotropic cubic scaling (s2 = sx*sx, c6S = c6*sx, c12S = c12*sx).
//
// Why: U21 (8 B uint2) cut +p load floor 15.58 -> 10.64 us (-4.94 us, -32%) purely by halving
// L1/L2 sectors per p[j] gather, proving 1x1 U32 NB is L1/L2-sector-bound (not FP32-bound),
// though U21 failed Gate-1 atom_rms <= 5e-4. Here we keep FULL 32-bit precision (4.67e-9 nm):
//   - Fmt 0: uint4 p[i] (16 B, 25% wasted on .w type in the 87% pure-W warps)
//   - Fmt 1: uint2 pxy[i] (8 B) + uint32 pz[i] (4 B) = 12 B (-25% sectors, 100% exact 32-bit!)
//   - Fmt 2: uint32 px[i] + py[i] + pz[i] (3 x 4 B = 12 B SoA)
//   - Fmt 3: uint2 pxy + uint32 pz with xy-cutoff early skip (if rr_xy < rc2)
//   - Layouts on EXISTING T4V1 buffer: T=4 V=1 (short), T=2 V=2 (short2, 0 prune change!),
//     T=1 V=4 (short4, 0 shuffle, 0 prune change!), plus T=4 V=2 (short2, branchless cntEven).
//   - Cubic=1 vs 0 (factors sx out of dx,dy,dz when isotropic: 1 FMUL/pair instead of 3).
//   - Also tests Anton L2 update store-BW for 16B uint4 vs 12B (pxy+pz) vs 12B SoA (pad=12288 & 11264).
//
// Owner lock in BOARD.md: src/neon_* ([NEON], 2026-12-17).

#include "astra_system.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace gmx5x;

#define CUDA_CHECK(call)                                                                           \
    do { cudaError_t e__ = (call); if (e__ != cudaSuccess) {                                       \
        std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e__));     \
        std::exit(1); } } while (0)

#if CUDART_VERSION >= 12000
#    define GMX5X_GRAPH_INST(exec, graph) cudaGraphInstantiate((exec), (graph), 0)
#else
#    define GMX5X_GRAPH_INST(exec, graph) cudaGraphInstantiate((exec), (graph), nullptr, nullptr, 0)
#endif

namespace neon_12b
{

constexpr unsigned kAll = 0xffffffffU;
constexpr int      kPad = 12288;

static float    ubits(uint32_t u) { float x; std::memcpy(&x, &u, 4); return x; }
static uint32_t fbits(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }

static bool hostExcluded(const HostSystem& h, int oi, int oj)
{
    return std::binary_search(h.exclAtoms.begin() + h.exclStart[oi],
                              h.exclAtoms.begin() + h.exclStart[oi + 1], oj);
}

static inline void nbnxmDispHost(float ax, float ay, float az, float bx, float by, float bz,
                                 const float box[3], const float inv[3],
                                 float& dx, float& dy, float& dz)
{
    const float qx = std::rintf((ax - bx) * inv[0]);
    const float qy = std::rintf((ay - by) * inv[1]);
    const float qz = std::rintf((az - bz) * inv[2]);
    const float o  = (qz != 0.0f) ? qz : ((qy != 0.0f) ? qy : qx);
    const float tx = qx * box[0], ty = qy * box[1], tz = qz * box[2];
    if (o >= 0.0f) { dx = (ax - tx) - bx; dy = (ay - ty) - by; dz = (az - tz) - bz; }
    else           { dx = ax - (bx + tx); dy = ay - (by + ty); dz = az - (bz + tz); }
}

__device__ __forceinline__ float rcpApp(float rr)
{
    float r2;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r2) : "f"(rr));
    return r2;
}

__device__ __forceinline__ uint32_t packRint(float x, float h, float l, float h16)
{
    const float tf  = rintf(__fmul_rn(x, h16));
    const float rem = __fmaf_rn(x, l, __fmaf_rn(x, h, __fmul_rn(tf, -0x1p16f)));
    return (uint32_t(__float2int_rn(tf)) << 16U) + uint32_t(__float2int_rn(rem));
}

__launch_bounds__(256) __global__ void packAll(
        const float4* __restrict__ x, const double* __restrict__ box, int n, int pad,
        uint4* __restrict__ p4, uint2* __restrict__ pxy, uint32_t* __restrict__ pz,
        uint32_t* __restrict__ px, uint32_t* __restrict__ py, uint8_t* __restrict__ ty)
{
    const int lane = threadIdx.x & 31;
    float h = 0.0f, l = 0.0f;
    if (lane < 3) {
        const float bf = float(box[lane]), r = __frcp_rn(bf);
        h = r * 0x1p32f; l = __fmaf_rn(-r, bf, 1.0f) * r * 0x1p32f;
    }
    const float hx = __shfl_sync(kAll, h, 0), lx = __shfl_sync(kAll, l, 0), h16x = hx * 0x1p-16f;
    const float hy = __shfl_sync(kAll, h, 1), ly = __shfl_sync(kAll, l, 1), h16y = hy * 0x1p-16f;
    const float hz = __shfl_sync(kAll, h, 2), lz = __shfl_sync(kAll, l, 2), h16z = hz * 0x1p-16f;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float4 a = __ldg(&x[i]);
    const uint32_t ux = packRint(a.x, hx, lx, h16x);
    const uint32_t uy = packRint(a.y, hy, ly, h16y);
    const uint32_t uz = packRint(a.z, hz, lz, h16z);
    const uint32_t w  = __float_as_uint(a.w);
    auto wr = [&](int idx) {
        p4[idx] = make_uint4(ux, uy, uz, w);
        pxy[idx] = make_uint2(ux, uy); pz[idx] = uz;
        px[idx] = ux; py[idx] = uy; ty[idx] = uint8_t(w);
    };
    wr(i); if (i < pad) wr(n + i); if (i >= n - pad) wr(i - n);
}

struct Data
{
    const uint4* __restrict__ p4;
    const uint2* __restrict__ pxy;
    const uint32_t* __restrict__ px;
    const uint32_t* __restrict__ py;
    const uint32_t* __restrict__ pz;
    const uint8_t* __restrict__ ty;
    float4* __restrict__ f;
    const float2* __restrict__ lj16;
    const double* __restrict__ box;
    const short* __restrict__ codes;
    const int* __restrict__ cnt;
    const uint8_t* __restrict__ pureW;
    double* __restrict__ vir;
    double* __restrict__ ep;
    float c6ww, c12ww, rc2, dShift, rShift;
    int   n, cap;
};

// T4V1 buffer layout: (i/8)*8*cap + (k/4)*32 + (i%8)*4 + (k%4).
// Works directly with T=4 V=1, T=2 V=2, and T=1 V=4!
// LayoutKind=0: T4V1 buffer with (T,V) in {(4,1),(2,2),(1,4)}.
// LayoutKind=1: T4V2 buffer with T=4 V=2 (branchless even loop + odd tail).
// Fmt: 0=uint4(16B), 1=pxy+pz(12B), 2=SoA(12B), 3=pxy+pz(12B, xy-cull)
template<int Fmt, int T, int V, int LayoutKind, bool Cubic, int U, int Block, int Pitch, bool Vir, bool Ener, bool LoadOnly>
__launch_bounds__(Block) __global__ void forceU32(Data d)
{
    int block = int(blockIdx.x);
    if constexpr (Pitch > 1) {
        constexpr unsigned P = (Pitch > 1) ? unsigned(Pitch) : 1U;
        const unsigned phys = blockIdx.x, y = phys / P, x = phys - y * P, h = gridDim.x / P;
        block = int(y + x * h + min(x, gridDim.x - h * P));
    }
    const int tid  = block * Block + int(threadIdx.x);
    const int i    = tid / T;
    const int sub  = tid & (T - 1);
    const int grp8 = i >> 3;
    const int sg8  = i & 7;
    [[maybe_unused]] const int lane = tid & 31;

    float fx = 0, fy = 0, fz = 0;
    [[maybe_unused]] float accV = 0, accE = 0;

    const float sx = float(d.box[0]) * 0x1p-32f;
    const float sy = float(d.box[1]) * 0x1p-32f;
    const float sz = float(d.box[2]) * 0x1p-32f;
    const float s2 = sx * sx;
    const float c6s = d.c6ww * sx, c12s = d.c12ww * sx;

    if (i < d.n) {
        const int cnt = d.cnt[i];
        const short* __restrict__ it = (LayoutKind == 0)
            ? (d.codes + grp8 * (8 * d.cap) + sg8 * 4 + sub * V)
            : (d.codes + grp8 * (8 * d.cap) + sg8 * 8 + sub * 2);
        constexpr int stepK  = (LayoutKind == 0) ? 4 : 8;
        constexpr int stepIt = (LayoutKind == 0) ? 32 : 64;

        [[maybe_unused]] const uint4* __restrict__    p4i  = d.p4 + i;
        [[maybe_unused]] const uint2* __restrict__    pxyi = d.pxy + i;
        [[maybe_unused]] const uint32_t* __restrict__ pxi  = d.px + i;
        [[maybe_unused]] const uint32_t* __restrict__ pyi  = d.py + i;
        [[maybe_unused]] const uint32_t* __restrict__ pzi  = d.pz + i;
        [[maybe_unused]] const uint8_t* __restrict__  tyi  = d.ty + i;

        uint32_t ix0 = 0, iy0 = 0, iz0 = 0;
        if constexpr (!LoadOnly) {
            if constexpr (Fmt == 0) { const uint4 a = p4i[0]; ix0 = a.x; iy0 = a.y; iz0 = a.z; }
            else if constexpr (Fmt == 1 || Fmt == 3) { const uint2 a = pxyi[0]; ix0 = a.x; iy0 = a.y; iz0 = pzi[0]; }
            else { ix0 = pxi[0]; iy0 = pyi[0]; iz0 = pzi[0]; }
        }
        const uint32_t tib = LoadOnly ? 0U : (uint32_t(tyi[0]) << 4U);
        const bool pure = (d.pureW[grp8] != 0U);
        const float rc2 = d.rc2;

        auto eval = [&](int dl, bool isP) {
            if constexpr (LoadOnly) {
                if constexpr (Fmt == 0) { const uint4 b = p4i[dl]; fx += __uint_as_float(b.x ^ b.y ^ b.z); }
                else if constexpr (Fmt == 1 || Fmt == 3) { const uint2 b = pxyi[dl]; fx += __uint_as_float(b.x ^ b.y ^ pzi[dl]); }
                else { fx += __uint_as_float(pxi[dl] ^ pyi[dl] ^ pzi[dl]); }
                return;
            }
            if constexpr (Fmt == 3 && Cubic && !Vir && !Ener) {
                if (isP) {
                    const uint2 b = pxyi[dl];
                    const float dx = float(int(ix0 - b.x)), dy = float(int(iy0 - b.y));
                    const float rxy = fmaf(dx, dx, dy * dy) * s2;
                    if (rxy < rc2) {
                        const float dz = float(int(iz0 - pzi[dl]));
                        const float rr = fmaf(dz * dz, s2, rxy);
                        if (rr < rc2) {
                            const float r2 = rcpApp(rr), r6 = r2 * r2 * r2;
                            const float fac = fmaf(c12s, r6, -c6s) * r6 * r2;
                            fx = fmaf(dx, fac, fx); fy = fmaf(dy, fac, fy); fz = fmaf(dz, fac, fz);
                        }
                    }
                    return;
                }
            }
            uint32_t bx, by, bz, tj = 0;
            if constexpr (Fmt == 0) { const uint4 b = p4i[dl]; bx = b.x; by = b.y; bz = b.z; tj = b.w; }
            else if constexpr (Fmt == 1 || Fmt == 3) { const uint2 b = pxyi[dl]; bx = b.x; by = b.y; bz = pzi[dl]; }
            else { bx = pxi[dl]; by = pyi[dl]; bz = pzi[dl]; }
            if (isP) {
                if constexpr (Cubic && !Ener) {
                    const float dx = float(int(ix0 - bx)), dy = float(int(iy0 - by)), dz = float(int(iz0 - bz));
                    const float rr = fmaf(dx, dx, fmaf(dy, dy, dz * dz)) * s2;
                    const float r2 = rcpApp(rr), r6 = r2 * r2 * r2;
                    const float fac = (rr < rc2) ? fmaf(c12s, r6, -c6s) * r6 * r2 : 0.0f;
                    fx = fmaf(dx, fac, fx); fy = fmaf(dy, fac, fy); fz = fmaf(dz, fac, fz);
                    if constexpr (Vir) accV = fmaf(rr, fac, accV);
                } else {
                    const float dx = float(int(ix0 - bx)) * sx, dy = float(int(iy0 - by)) * sy, dz = float(int(iz0 - bz)) * sz;
                    const float rr = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                    const float r2 = rcpApp(rr), r6 = r2 * r2 * r2;
                    const bool hit = rr < rc2;
                    const float fac = hit ? fmaf(d.c12ww, r6, -d.c6ww) * r6 * r2 : 0.0f;
                    fx = fmaf(dx, fac, fx); fy = fmaf(dy, fac, fy); fz = fmaf(dz, fac, fz);
                    if constexpr (Vir) accV = fmaf(rr, fac, accV);
                    if constexpr (Ener) if (hit) accE += d.c12ww * (r6 * r6 + d.rShift) / 12.0f - d.c6ww * (r6 + d.dShift) / 6.0f;
                }
            } else {
                const float dx = float(int(ix0 - bx)) * sx, dy = float(int(iy0 - by)) * sy, dz = float(int(iz0 - bz)) * sz;
                const float rr = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                const uint32_t t = (Fmt == 0) ? (tj & 15U) : uint32_t(tyi[dl]);
                const float2 lp = d.lj16[tib | t];
                const float r2 = rcpApp(rr), r6 = r2 * r2 * r2;
                const bool hit = rr < rc2;
                const float fac = hit ? fmaf(lp.y, r6, -lp.x) * r6 * r2 : 0.0f;
                fx = fmaf(dx, fac, fx); fy = fmaf(dy, fac, fy); fz = fmaf(dz, fac, fz);
                if constexpr (Vir) accV = fmaf(rr, (Cubic && !Ener) ? (fac * sx) : fac, accV);
                if constexpr (Ener) if (hit) accE += lp.y * (r6 * r6 + d.rShift) / 12.0f - lp.x * (r6 + d.dShift) / 6.0f;
            }
        };

        auto runLoop = [&](bool isP) {
            if constexpr (V == 1) {
#pragma unroll U
                for (int k = sub; k < cnt; k += stepK, it += stepIt) eval(*it, isP);
            } else if constexpr (V == 2) {
                const int full = cnt - 1;
                int k = sub * 2;
#pragma unroll U
                for (; k < full; k += stepK, it += stepIt) {
                    const short2 dd = *reinterpret_cast<const short2*>(it);
                    eval(dd.x, isP); eval(dd.y, isP);
                }
                if (k < cnt) eval(*it, isP);
            } else { // V == 4
                const int full = cnt - 3;
                int k = 0;
#pragma unroll U
                for (; k < full; k += stepK, it += stepIt) {
                    const short4 dd = *reinterpret_cast<const short4*>(it);
                    eval(dd.x, isP); eval(dd.y, isP); eval(dd.z, isP); eval(dd.w, isP);
                }
                for (int r = 0; r < 3 && k + r < cnt; ++r) eval(it[r], isP);
            }
        };
        if (pure) runLoop(true); else runLoop(false);
        (void)p4i; (void)pxyi; (void)pxi; (void)pyi; (void)pzi; (void)tyi;
        (void)ix0; (void)iy0; (void)iz0; (void)tib; (void)rc2; (void)s2; (void)c6s; (void)c12s;
    }

#pragma unroll
    for (int s = T / 2; s > 0; s >>= 1) {
        fx += __shfl_xor_sync(kAll, fx, s); fy += __shfl_xor_sync(kAll, fy, s); fz += __shfl_xor_sync(kAll, fz, s);
    }
    if (i < d.n && sub == 0) d.f[i] = make_float4(fx, fy, fz, 0.0f);
    if constexpr (Vir || Ener) {
        const int w = int(threadIdx.x) >> 5;
        __shared__ float shV[Block / 32], shE[Ener ? (Block / 32) : 1];
        if constexpr (!Ener) { const float u = Ener ? shE[0] : 0.0f; (void)u; }
        if constexpr (Vir) { for (int s = 16; s > 0; s >>= 1) accV += __shfl_xor_sync(kAll, accV, s); if (lane == 0) shV[w] = accV; }
        if constexpr (Ener) { for (int s = 16; s > 0; s >>= 1) accE += __shfl_xor_sync(kAll, accE, s); if (lane == 0) shE[w] = accE; }
        __syncthreads();
        if (threadIdx.x == 0) {
            if constexpr (Vir) { double z = 0; for (int k = 0; k < Block / 32; ++k) z += shV[k]; atomicAdd(d.vir, ((Cubic && !Ener) ? (-0.25 / double(sx)) : -0.25) * z); }
            if constexpr (Ener) { double z = 0; for (int k = 0; k < Block / 32; ++k) z += shE[k]; atomicAdd(d.ep, 0.5 * z); }
        }
    } else { (void)accV; (void)accE; }
}

template<int Mode> // 0=Anton uint4(16B), 1=Anton pxy+pz(12B), 2=Anton SoA(12B)
__launch_bounds__(256) __global__ void antonUpd(
        int n, float4* __restrict__ v, const float4* __restrict__ f,
        uint4* __restrict__ p4, uint2* __restrict__ pxy, uint32_t* __restrict__ px,
        uint32_t* __restrict__ py, uint32_t* __restrict__ pz, float dt, float dtS, int pad)
{
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float4 vi = v[i]; const float4 fi = f[i]; const float im = vi.w * dt;
    vi.x += fi.x * im; vi.y += fi.y * im; vi.z += fi.z * im; v[i] = vi;
    const uint32_t dx = uint32_t(__float2int_rn(vi.x * dtS));
    const uint32_t dy = uint32_t(__float2int_rn(vi.y * dtS));
    const uint32_t dz = uint32_t(__float2int_rn(vi.z * dtS));
    if constexpr (Mode == 0) {
        uint4 p = p4[i]; p.x += dx; p.y += dy; p.z += dz;
        p4[i] = p; if (i < pad) p4[n + i] = p; if (i >= n - pad) p4[i - n] = p;
    } else if constexpr (Mode == 1) {
        uint2 xy = pxy[i]; uint32_t z = pz[i]; xy.x += dx; xy.y += dy; z += dz;
        pxy[i] = xy; pz[i] = z;
        if (i < pad) { pxy[n + i] = xy; pz[n + i] = z; }
        if (i >= n - pad) { pxy[i - n] = xy; pz[i - n] = z; }
    } else {
        uint32_t a = px[i] + dx, b = py[i] + dy, c = pz[i] + dz;
        px[i] = a; py[i] = b; pz[i] = c;
        if (i < pad) { px[n + i] = a; py[n + i] = b; pz[n + i] = c; }
        if (i >= n - pad) { px[i - n] = a; py[i - n] = b; pz[i - n] = c; }
    }
    (void)p4; (void)pxy; (void)px; (void)py; (void)pz;
}

struct Ref { std::vector<double> fx, fy, fz; double v = 0, e = 0; };
static Ref cpuRef(const HostSystem& h, const std::vector<float4>& sx, const std::vector<int>& orig)
{
    const int n = h.size(); const float box[3] = { float(h.box[0]), float(h.box[1]), float(h.box[2]) };
    const float inv[3] = { 1 / box[0], 1 / box[1], 1 / box[2] }, rc2 = h.rvdw * h.rvdw;
    const int cg = std::max(3, int(box[0] / (h.rvdw + 0.05f)));
    std::vector<std::vector<int>> c(cg * cg * cg);
    auto wi = [](float v, float b, int m) { return std::min(m - 1, std::max(0, int((v - std::floor(v / b) * b) / b * m))); };
    for (int s = 0; s < n; ++s) c[(wi(sx[s].z, box[2], cg) * cg + wi(sx[s].y, box[1], cg)) * cg + wi(sx[s].x, box[0], cg)].push_back(s);
    Ref r; r.fx.assign(n, 0); r.fy.assign(n, 0); r.fz.assign(n, 0);
    for (int iz = 0; iz < cg; ++iz) for (int iy = 0; iy < cg; ++iy) for (int ix = 0; ix < cg; ++ix)
        for (int dz = -1; dz <= 1; ++dz) for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx)
            for (int i : c[(iz * cg + iy) * cg + ix])
                for (int j : c[(((iz + dz + cg) % cg) * cg + ((iy + dy + cg) % cg)) * cg + ((ix + dx + cg) % cg)]) {
                    if (j <= i || hostExcluded(h, orig[i], orig[j])) continue;
                    float rx, ry, rz; nbnxmDispHost(sx[i].x, sx[i].y, sx[i].z, sx[j].x, sx[j].y, sx[j].z, box, inv, rx, ry, rz);
                    double rr = double(rx) * rx + double(ry) * ry + double(rz) * rz;
                    if (rr < rc2) {
                        const auto& lp = h.lj[fbits(sx[i].w) * h.nTypes + fbits(sx[j].w)];
                        double r2 = 1 / rr, r6 = r2 * r2 * r2, fac = (lp.c12x12 * r6 - lp.c6x6) * r6 * r2;
                        r.fx[i] += rx * fac; r.fy[i] += ry * fac; r.fz[i] += rz * fac;
                        r.fx[j] -= rx * fac; r.fy[j] -= ry * fac; r.fz[j] -= rz * fac;
                        r.v += -0.5 * rr * fac;
                        r.e += lp.c12x12 * (r6 * r6 + h.repShift) / 12.0 - lp.c6x6 * (r6 + h.dispShift) / 6.0;
                    }
                }
    return r;
}

template<typename T> static T* up(const std::vector<T>& v) {
    T* p = nullptr; CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(1, v.size()) * sizeof(T)));
    if (!v.empty()) CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template<typename Fn> static double tUs(cudaStream_t st, int reps, int tr, Fn&& fn) {
    for (int w = 0; w < 20; ++w) fn(); CUDA_CHECK(cudaStreamSynchronize(st));
    cudaGraph_t g; cudaGraphExec_t ex;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int r = 0; r < reps; ++r) fn();
    CUDA_CHECK(cudaStreamEndCapture(st, &g)); CUDA_CHECK(GMX5X_GRAPH_INST(&ex, g)); cudaGraphDestroy(g);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); std::vector<double> ts(tr);
    for (int t = 0; t < tr; ++t) {
        cudaEventRecord(a, st); cudaGraphLaunch(ex, st); cudaEventRecord(b, st);
        cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); ts[t] = ms * 1000.0 / reps;
    }
    cudaEventDestroy(a); cudaEventDestroy(b); cudaGraphExecDestroy(ex);
    std::sort(ts.begin(), ts.end()); return ts[tr / 2];
}

static int g_fail = 0;
static void chk(const char* nm, int n, const float4* df, const double* dV, const double* dE,
                const Ref& r, bool ve, double& rF, double& arms, double& rV, double& rE) {
    std::vector<float4> hf(n); CUDA_CHECK(cudaMemcpy(hf.data(), df, n * sizeof(float4), cudaMemcpyDeviceToHost));
    double e2 = 0, n2 = 0;
    for (int i = 0; i < n; ++i) {
        double ex = hf[i].x - r.fx[i], ey = hf[i].y - r.fy[i], ez = hf[i].z - r.fz[i];
        e2 += ex * ex + ey * ey + ez * ez; n2 += r.fx[i] * r.fx[i] + r.fy[i] * r.fy[i] + r.fz[i] * r.fz[i];
    }
    rF = std::sqrt(e2 / n2); arms = std::sqrt(e2 / n); rV = rE = 0;
    if (ve) { double v, e; cudaMemcpy(&v, dV, 8, cudaMemcpyDeviceToHost); cudaMemcpy(&e, dE, 8, cudaMemcpyDeviceToHost);
        rV = std::fabs(v - r.v) / std::fabs(r.v); rE = std::fabs(e - r.e) / std::fabs(r.e); }
    if (!(rF < 5e-5 && arms < 5e-4) || (ve && !(rV < 1e-4 && rE < 2e-5))) {
        std::printf("  FAIL %s rF=%.2e arms=%.2e rV=%.2e rE=%.2e\n", nm, rF, arms, rV, rE); ++g_fail;
    }
}

static void run(const HostSystem& h, float rIn, const char* tag, cudaStream_t st)
{
    const int n = h.size(), sg = 20;
    const float box[3] = { float(h.box[0]), float(h.box[1]), float(h.box[2]) };
    const float inv[3] = { 1 / box[0], 1 / box[1], 1 / box[2] };
    auto wrap = [](float v, float b) { float w = v - std::floor(v / b) * b; return w >= b ? 0.0f : (w < 0.0f ? 0.0f : w); };
    std::vector<int> orig(n), key(n);
    for (int i = 0; i < n; ++i) {
        orig[i] = i;
        int ix = std::min(sg * 4 - 1, int(wrap(h.x[i].x, box[0]) * sg * 4 / box[0])); // 2-bit x subcell like V45!
        int iy = std::min(sg - 1, int(wrap(h.x[i].y, box[1]) * sg / box[1]));
        int iz = std::min(sg - 1, int(wrap(h.x[i].z, box[2]) * sg / box[2]));
        key[i] = (iz * sg + iy) * (sg * 4) + ix;
    }
    std::stable_sort(orig.begin(), orig.end(), [&](int a, int b) { return key[a] < key[b]; });
    std::vector<float4> sx(n), sv(n);
    for (int s = 0; s < n; ++s) {
        int oi = orig[s];
        sx[s] = make_float4(wrap(h.x[oi].x, box[0]), wrap(h.x[oi].y, box[1]), wrap(h.x[oi].z, box[2]), ubits(uint32_t(h.x[oi].type)));
        sv[s] = make_float4(0.1f * ((s & 7) - 3), -0.08f, 0.05f, 1.0f / 72.0f);
    }
    const auto ref0 = cpuRef(h, sx, orig);
    const int cg = std::max(3, int(box[0] / (rIn + 0.05f)));
    std::vector<std::vector<int>> cells(cg * cg * cg);
    for (int s = 0; s < n; ++s) cells[(std::min(cg - 1, int(sx[s].z * cg / box[2])) * cg + std::min(cg - 1, int(sx[s].y * cg / box[1]))) * cg + std::min(cg - 1, int(sx[s].x * cg / box[0]))].push_back(s);
    const float r2 = rIn * rIn;
    std::vector<std::vector<int>> rows(n); std::vector<int> cnt(n, 0); std::vector<uint8_t> pureA(n, 1);
    int maxR = 0; size_t tot = 0;
    for (int i = 0; i < n; ++i) {
        bool pw = int(fbits(sx[i].w)) == h.waterType;
        int ix = std::min(cg - 1, int(sx[i].x * cg / box[0])), iy = std::min(cg - 1, int(sx[i].y * cg / box[1])), iz = std::min(cg - 1, int(sx[i].z * cg / box[2]));
        for (int dz = -1; dz <= 1; ++dz) for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx)
            for (int j : cells[(((iz + dz + cg) % cg) * cg + ((iy + dy + cg) % cg)) * cg + ((ix + dx + cg) % cg)]) {
                if (j == i || hostExcluded(h, orig[i], orig[j])) continue;
                float rx, ry, rz; nbnxmDispHost(sx[i].x, sx[i].y, sx[i].z, sx[j].x, sx[j].y, sx[j].z, box, inv, rx, ry, rz);
                if (rx * rx + ry * ry + rz * rz < r2) { rows[i].push_back(j); if (int(fbits(sx[j].w)) != h.waterType) pw = false; }
            }
        pureA[i] = pw; cnt[i] = int(rows[i].size()); maxR = std::max(maxR, cnt[i]); tot += cnt[i];
    }
    const int cap = (maxR + 15) & ~15, nW = (n + 7) / 8;
    std::vector<short> c1(size_t(nW) * 8 * cap, 0), c2(size_t(nW) * 8 * cap, 0); std::vector<uint8_t> hP(nW, 0);
    for (int w = 0; w < nW; ++w) {
        bool pw = true;
        for (int a = 0; a < 8; ++a) {
            int i = w * 8 + a; if (i >= n) continue; pw &= (pureA[i] != 0);
            for (int k = 0; k < cnt[i]; ++k) {
                int dl = rows[i][k] - i; if (dl > n / 2) dl -= n; if (dl < -n / 2) dl += n;
                c1[size_t(w) * 8 * cap + (k / 4) * 32 + a * 4 + (k % 4)] = short(dl);
                c2[size_t(w) * 8 * cap + (k / 8) * 64 + a * 8 + (k % 8)] = short(dl);
            }
        }
        hP[w] = pw;
    }
    float4 *dx = up(sx), *dv = up(sv), *df = nullptr; cudaMalloc(&df, n * sizeof(float4)); cudaMemset(df, 0, n * sizeof(float4));
    uint4* p4A; cudaMalloc(&p4A, size_t(n + 2 * kPad) * 16); uint4* p4 = p4A + kPad;
    uint2* pxyA; cudaMalloc(&pxyA, size_t(n + 2 * kPad) * 8); uint2* pxy = pxyA + kPad;
    uint32_t *pxA, *pyA, *pzA; cudaMalloc(&pxA, size_t(n + 2 * kPad) * 4); cudaMalloc(&pyA, size_t(n + 2 * kPad) * 4); cudaMalloc(&pzA, size_t(n + 2 * kPad) * 4);
    uint32_t *px = pxA + kPad, *py = pyA + kPad, *pz = pzA + kPad;
    uint8_t* tyA; cudaMalloc(&tyA, n + 2 * kPad); uint8_t* ty = tyA + kPad;
    short *dc1 = up(c1), *dc2 = up(c2); int* dcnt = up(cnt); uint8_t* dP = up(hP);
    std::vector<float2> lj(256, make_float2(0, 0));
    for (int a = 0; a < h.nTypes; ++a) for (int b = 0; b < h.nTypes; ++b) lj[a * 16 + b] = make_float2(h.lj[a * h.nTypes + b].c6x6, h.lj[a * h.nTypes + b].c12x12);
    float2* dlj = up(lj); std::vector<double> bv = { h.box[0], h.box[1], h.box[2] }; double* dbox = up(bv);
    double *dV, *dE; cudaMalloc(&dV, 8); cudaMalloc(&dE, 8);
    const int bp = (n + 255) / 256;
    packAll<<<bp, 256, 0, st>>>(dx, dbox, n, kPad, p4, pxy, pz, px, py, ty);
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::printf("\n=== %s (r=%.3f, 20^3+2bx, pairs=%.3fM, cap=%d) ===\n", tag, rIn, tot / 1e6, cap);
    const float dtS = 0.02f * (float(0x1p32 / h.box[0]));
    std::printf("  AntonUpd(pad=12288): uint4=%5.2f  pxy+pz=%5.2f  SoA=%5.2f us\n",
                tUs(st, 100, 11, [&]() { antonUpd<0><<<bp, 256, 0, st>>>(n, dv, df, p4, pxy, px, py, pz, 0.02f, dtS, 12288); }),
                tUs(st, 100, 11, [&]() { antonUpd<1><<<bp, 256, 0, st>>>(n, dv, df, p4, pxy, px, py, pz, 0.02f, dtS, 12288); }),
                tUs(st, 100, 11, [&]() { antonUpd<2><<<bp, 256, 0, st>>>(n, dv, df, p4, pxy, px, py, pz, 0.02f, dtS, 12288); }));
    std::printf("  AntonUpd(pad=11264): uint4=%5.2f  pxy+pz=%5.2f  SoA=%5.2f us\n",
                tUs(st, 100, 11, [&]() { antonUpd<0><<<bp, 256, 0, st>>>(n, dv, df, p4, pxy, px, py, pz, 0.02f, dtS, 11264); }),
                tUs(st, 100, 11, [&]() { antonUpd<1><<<bp, 256, 0, st>>>(n, dv, df, p4, pxy, px, py, pz, 0.02f, dtS, 11264); }),
                tUs(st, 100, 11, [&]() { antonUpd<2><<<bp, 256, 0, st>>>(n, dv, df, p4, pxy, px, py, pz, 0.02f, dtS, 11264); }));
    packAll<<<bp, 256, 0, st>>>(dx, dbox, n, kPad, p4, pxy, pz, px, py, ty);
    CUDA_CHECK(cudaStreamSynchronize(st));

    const auto& ww = h.lj[h.waterType * h.nTypes + h.waterType];
    Data d1{ p4, pxy, px, py, pz, ty, df, dlj, dbox, dc1, dcnt, dP, dV, dE, ww.c6x6, ww.c12x12, h.rvdw * h.rvdw, h.dispShift, h.repShift, n, cap };
    Data d2 = d1; d2.codes = dc2;

    auto go = [&](auto fT, auto tT, auto vT, auto lT, auto cT, auto pT, const char* nm) {
        constexpr int F = decltype(fT)::value, T = decltype(tT)::value, V = decltype(vT)::value, L = decltype(lT)::value, P = decltype(pT)::value;
        constexpr bool C = decltype(cT)::value;
        constexpr int B = 256;
        const Data& d = (L == 0) ? d1 : d2;
        const int blk = (n * T + B - 1) / B;
        const double ld = tUs(st, 100, 11, [&]() { forceU32<F, T, V, L, C, 2, B, P, false, false, true><<<blk, B, 0, st>>>(d); });
        const double u1 = tUs(st, 100, 11, [&]() { forceU32<F, T, V, L, C, 1, B, P, false, false, false><<<blk, B, 0, st>>>(d); });
        const double u2 = tUs(st, 100, 11, [&]() { forceU32<F, T, V, L, C, 2, B, P, false, false, false><<<blk, B, 0, st>>>(d); });
        const double vr = tUs(st, 100, 11, [&]() { forceU32<F, T, V, L, C, 2, B, P, true, false, false><<<blk, B, 0, st>>>(d); });
        double rF, arms, rV, rE;
        cudaMemsetAsync(dV, 0, 8, st); cudaMemsetAsync(dE, 0, 8, st);
        forceU32<F, T, V, L, C, 2, B, P, true, true, false><<<blk, B, 0, st>>>(d);
        CUDA_CHECK(cudaStreamSynchronize(st));
        chk(nm, n, df, dV, dE, ref0, true, rF, arms, rV, rE);
        // Also check plain force (covers Fmt==3 xyCull & Cubic plain!) and Trace1 virial.
        forceU32<F, T, V, L, C, 2, B, P, false, false, false><<<blk, B, 0, st>>>(d);
        CUDA_CHECK(cudaStreamSynchronize(st));
        double pF, pArms, pV, pE;
        chk(nm, n, df, dV, dE, ref0, false, pF, pArms, pV, pE);
        cudaMemsetAsync(dV, 0, 8, st);
        forceU32<F, T, V, L, C, 2, B, P, true, false, false><<<blk, B, 0, st>>>(d);
        CUDA_CHECK(cudaStreamSynchronize(st));
        double tv = 0; cudaMemcpy(&tv, dV, 8, cudaMemcpyDeviceToHost);
        const double rtV = std::fabs(tv - ref0.v) / std::fabs(ref0.v);
        if (!(rtV < 1e-4)) { std::printf("  FAIL %s traceV=%.2e\n", nm, rtV); ++g_fail; }
        std::printf("  %-24s | +p=%5.2f | u1=%5.2f u2=%5.2f vir=%5.2f | rF=%.1e arms=%.1e tV=%.1e\n",
                    nm, ld, u1, u2, vr, pF, pArms, rtV);
    };
    using I0 = std::integral_constant<int, 0>; using I1 = std::integral_constant<int, 1>;
    using I2 = std::integral_constant<int, 2>; using I3 = std::integral_constant<int, 3>;
    using I4 = std::integral_constant<int, 4>; using P0 = std::integral_constant<int, 0>;
    using P6 = std::integral_constant<int, 660>;
    using F_ = std::false_type; using T_ = std::true_type;
    go(I0{}, I4{}, I1{}, I0{}, F_{}, P6{}, "U32-16B T4V1 aniso P660");
    go(I0{}, I4{}, I1{}, I0{}, T_{}, P6{}, "U32-16B T4V1 cubic P660");
    go(I0{}, I2{}, I2{}, I0{}, T_{}, P0{}, "U32-16B T2V2 cubic P0");
    go(I0{}, I2{}, I2{}, I0{}, T_{}, P6{}, "U32-16B T2V2 cubic P660");
    go(I0{}, I1{}, I4{}, I0{}, T_{}, P0{}, "U32-16B T1V4 cubic P0");
    go(I0{}, I4{}, I2{}, I1{}, T_{}, P6{}, "U32-16B T4V2 cubic P660");
    go(I1{}, I4{}, I1{}, I0{}, T_{}, P6{}, "PXY+Z12 T4V1 cubic P660");
    go(I1{}, I2{}, I2{}, I0{}, T_{}, P0{}, "PXY+Z12 T2V2 cubic P0");
    go(I1{}, I2{}, I2{}, I0{}, T_{}, P6{}, "PXY+Z12 T2V2 cubic P660");
    go(I1{}, I1{}, I4{}, I0{}, T_{}, P0{}, "PXY+Z12 T1V4 cubic P0");
    go(I1{}, I4{}, I2{}, I1{}, T_{}, P6{}, "PXY+Z12 T4V2 cubic P660");
    go(I2{}, I4{}, I1{}, I0{}, T_{}, P6{}, "SoA-12B T4V1 cubic P660");
    go(I2{}, I2{}, I2{}, I0{}, T_{}, P0{}, "SoA-12B T2V2 cubic P0");
    go(I3{}, I4{}, I1{}, I0{}, T_{}, P6{}, "PXY+Z12 xyCull T4V1 P660");
    cudaFree(dx); cudaFree(dv); cudaFree(df); cudaFree(p4A); cudaFree(pxyA); cudaFree(pxA); cudaFree(pyA); cudaFree(pzA);
    cudaFree(tyA); cudaFree(dc1); cudaFree(dc2); cudaFree(dcnt); cudaFree(dP); cudaFree(dlj); cudaFree(dbox); cudaFree(dV); cudaFree(dE);
}

} // namespace neon_12b

int main(int argc, char** argv)
{
    if (argc < 2) { std::fprintf(stderr, "Usage: %s <B.cgl>\n", argv[0]); return 2; }
    cudaDeviceProp prop{}; cudaGetDeviceProperties(&prop, 0);
    std::printf("Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    const HostSystem h = HostSystem::load(argv[1]);
    cudaStream_t st; cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    neon_12b::run(h, 1.266f, "B p10 (.99, 1.266)", st);
    cudaStreamDestroy(st);
    std::printf("\n%s (%d failures).\n", neon_12b::g_fail == 0 ? "ALL U32-12B PASS" : "U32-12B FAIL", neon_12b::g_fail);
    return neon_12b::g_fail == 0 ? 0 : 1;
}