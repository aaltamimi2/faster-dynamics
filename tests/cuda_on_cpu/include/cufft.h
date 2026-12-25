// stand-in for cuFFT with FP64 transforms (libfftw3 without its header): the reference for own FP32 transforms (ORION)
#pragma once
#include <cuda_runtime.h>
#include <vector>
extern "C" { typedef struct fftw_plan_s* fftw_plan; typedef double fftw_complex[2];
fftw_plan fftw_plan_dft_r2c_3d(int, int, int, double*, fftw_complex*, unsigned); fftw_plan fftw_plan_dft_c2r_3d(int, int, int, fftw_complex*, double*, unsigned); void fftw_execute(const fftw_plan); void fftw_destroy_plan(fftw_plan); void* fftw_malloc(size_t); void fftw_free(void*); }
using cufftComplex = float2;
enum cufftType { CUFFT_R2C, CUFFT_C2R };
enum cufftResult { CUFFT_SUCCESS, CUFFT_INVALID_PLAN };
struct cufftPlan { std::size_t real = 0, half = 0; cufftType type{}; cudaStream_t stream = nullptr; fftw_plan plan = nullptr; double* r = nullptr; fftw_complex* c = nullptr; };
using cufftHandle = cufftPlan*;
inline cufftResult cufftCreate(cufftHandle* h) { *h = new cufftPlan; return CUFFT_SUCCESS; }
inline cufftResult cufftSetAutoAllocation(cufftHandle, int) { return CUFFT_SUCCESS; }
inline cufftResult cufftSetWorkArea(cufftHandle, void*) { return CUFFT_SUCCESS; }
inline cufftResult cufftSetStream(cufftHandle h, cudaStream_t s) { h->stream = s; return CUFFT_SUCCESS; }
inline cufftResult cufftMakePlan3d(cufftHandle h, int nx, int ny, int nz, cufftType type, std::size_t* bytes)
{
    h->type = type; h->real = std::size_t(nx) * ny * nz; h->half = std::size_t(nx) * ny * (nz / 2 + 1); h->r = static_cast<double*>(fftw_malloc(h->real * 8)); h->c = static_cast<fftw_complex*>(fftw_malloc(h->half * 16));
    h->plan = type == CUFFT_R2C ? fftw_plan_dft_r2c_3d(nx, ny, nz, h->r, h->c, 64U) : fftw_plan_dft_c2r_3d(nx, ny, nz, h->c, h->r, 64U); *bytes = 256; return h->plan ? CUFFT_SUCCESS : CUFFT_INVALID_PLAN;
}
inline cufftResult cufftExecR2C(cufftHandle h, float* in, cufftComplex* out) { cuda_on_cpu::submit(h->stream, [=] { for (std::size_t i = 0; i < h->real; ++i) h->r[i] = in[i]; fftw_execute(h->plan); for (std::size_t i = 0; i < h->half; ++i) out[i] = make_float2(float(h->c[i][0]), float(h->c[i][1])); }); return CUFFT_SUCCESS; }
inline cufftResult cufftExecC2R(cufftHandle h, cufftComplex* in, float* out) { cuda_on_cpu::submit(h->stream, [=] { for (std::size_t i = 0; i < h->half; ++i) h->c[i][0] = in[i].x, h->c[i][1] = in[i].y; fftw_execute(h->plan); for (std::size_t i = 0; i < h->real; ++i) out[i] = float(h->r[i]); }); return CUFFT_SUCCESS; }
inline cufftResult cufftDestroy(cufftHandle h) { if (h) { cuda_on_cpu::flush(); fftw_destroy_plan(h->plan); fftw_free(h->r); fftw_free(h->c); delete h; } return CUFFT_SUCCESS; }
