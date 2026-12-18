// Compiler probe for the seam audit: does Box's 1.0f/L compile to IEEE RN, and does subcell's
// t - floorf(t) stay a separate rounding (no FFMA contraction)? It copies the V71.2 subcell, the V71.3
// subcell and the V71.3 cellDimension verbatim (astra_device_list.cu, bcbe3416).
//
// Build with the native objects' flags (-O3, no fast-math). On the VM use -arch=sm_89. S is any scratch dir.
//   nvcc -O3 -arch=sm_86 -ptx   src/opus_seam_ptx_probe.cu -o $S/probe.ptx
//   grep -E "rcp|div|cvt.rmi|sub.f32|fma.rn.f32|max.f32" $S/probe.ptx
//   nvcc -O3 -arch=sm_86 -cubin src/opus_seam_ptx_probe.cu -o $S/probe.cubin
//   cuobjdump -sass $S/probe.cubin | grep -E "Function|MUFU|FRND|FADD|FFMA|FMNMX|F2I"
// Expected (CUDA 11.4 sm_86, 2026-12-18):
//   - rcp.rn.f32: SASS MUFU.RCP + Newton FFMA + FFMA.RM/FFMA.RP exactness check, with a slow path. That is IEEE RN.
//   - div.rn.f32 for the cellDimension quotient, and max.f32 then add.f32 for rEff (no contraction).
//   - cvt.rmi.f32.f32 then a separate sub.f32 (SASS FRND.FLOOR then FADD, not FFMA).
//   With -use_fast_math the reciprocal becomes rcp.approx.ftz.f32 instead (see src/opus_seam_fastmath.py).
// The same check on the production object (the V71.3 makeKeys kernel):
//   cuobjdump -sass -fun _ZN5gmx5x9list_impl8makeKeysENS_7CgSlotsEPKdNS_12CgListConfigENS0_7ScratchEPi \
//       <build>/astra_device_list.o | grep -E "MUFU|FRND|F2I|FMNMX|FADD"
__device__ __forceinline__ int subcellV712(float t, int n)
{
    return min(__float2int_rd((t - floorf(t)) * (32 * n)), 32 * n - 1);
}

__device__ __forceinline__ int subcellV713(float t, float x, float length, int n)
{
    const float fraction = (x >= 0.0f && x < length) ? t : t - floorf(t);
    return min(__float2int_rd(fraction * (32 * n)), 32 * n - 1);
}

__device__ __forceinline__ int cellDimensionV713(float side, float r, int ratio)
{
    if (!(side > 2 * r && side < 512 * r)) return 0;
    const float rEff = r + fmaxf(1.e-4f, side * 0x1p-19f);
    return max(2 * ratio, __float2int_rd((side * ratio) / rEff));
}

__global__ void probeV712(const float4* x, const double* box, int n, int* out)
{
    const float L   = static_cast<float>(box[1]);
    const float inv = 1.0f / L;
    const int   i   = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = subcellV712(x[i].y * inv, n);
}

__global__ void probeV713(const float4* x, const double* box, int n, int* out)
{
    const float L   = static_cast<float>(box[1]);
    const float inv = 1.0f / L;
    const int   i   = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = subcellV713(x[i].y * inv, x[i].y, L, n);
}

__global__ void probeDim(const double* box, float outer, int ratio, int* out)
{
    out[threadIdx.x] = cellDimensionV713(static_cast<float>(box[threadIdx.x % 3]), outer, ratio);
}
