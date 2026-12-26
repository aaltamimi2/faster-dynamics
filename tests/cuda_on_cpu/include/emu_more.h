// what the AA sources need beyond cuda_runtime.h of the emulation
#pragma once
inline int __float2int_rz(float v) { return cudaSaturate<int>(std::trunc(v)); }
inline cudaError_t cudaDeviceSynchronize() { cuda_on_cpu::flush(); return cudaStreamSynchronize(nullptr); }
// shuffles inside groups of `width` lanes; a lane without a partner keeps its value
template<typename T> inline T __shfl_xor_sync(unsigned m, T v, int o, int width) { const int l = cuda_on_cpu::machine().current & 31, s = l ^ o; return cuda_on_cpu::shuffle(m, v, s / width == l / width ? s : -1); }
template<typename T> inline T __shfl_down_sync(unsigned m, T v, int o, int width) { const int l = cuda_on_cpu::machine().current & 31, s = l + o; return cuda_on_cpu::shuffle(m, v, s / width == l / width ? s : -1); }
template<typename T> inline T __shfl_up_sync(unsigned m, T v, int o, int width) { const int l = cuda_on_cpu::machine().current & 31, s = l - o; return cuda_on_cpu::shuffle(m, v, s >= 0 && s / width == l / width ? s : -1); }
template<typename T> inline T __shfl_sync(unsigned m, T v, int lane, int width) { const int l = cuda_on_cpu::machine().current & 31; return cuda_on_cpu::shuffle(m, v, l / width * width + lane % width); }
template<typename T> inline unsigned __match_any_sync(unsigned m, T v) // the lanes with the same value
{
    unsigned same = 0;
    for (int l = 0; l < 32; ++l)
    {
        if (!(m >> l & 1)) continue;
        const T other = cuda_on_cpu::shuffle(m, v, l);
        if (std::memcmp(&other, &v, sizeof(T)) == 0) same |= 1u << l;
    }
    return same;
}
#ifndef __noinline__
#define __noinline__
#endif
#ifndef __constant__
#define __constant__
#endif
// for the step loop (ORION)
#include "cuda_runtime_api.h"
constexpr unsigned cudaHostAllocDefault = 0;
inline cudaError_t cudaHostAlloc(void** p, std::size_t n, unsigned) { return cudaMallocHost(p, n); }
// One root per stream that takes part, and more as soon as an event is recorded or waited for: then the graph is no longer one chain.
inline cudaError_t cudaGraphGetRootNodes(cudaGraph_t g, cudaGraphNode_t*, std::size_t* count)
{
    std::vector<cudaStream_t> streams;
    std::size_t               events = 0;
    for (const auto& op : g->ops)
    {
        if (std::find(streams.begin(), streams.end(), op.stream) == streams.end()) streams.push_back(op.stream);
        events += op.kind != cuda_on_cpu::Op::Run;
    }
    *count = streams.size() + events;
    return cudaSuccess;
}
// the card, as far as the engine asks for it: a RTX 4080 with one thread
struct cudaDeviceProp
{
    char        name[256]              = "CPU";
    int         major                  = 8, minor = 9, multiProcessorCount = 76;
    std::size_t sharedMemPerBlockOptin = 0, totalGlobalMem = std::size_t(16) << 30;
};
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int)
{
    *p                        = cudaDeviceProp{};
    p->sharedMemPerBlockOptin = std::size_t(cudaEmuShared());
    if (const char* a = std::getenv("EMU_ARCH")) p->major = std::atoi(a) / 10, p->minor = std::atoi(a) % 10; // 70: a V100 with EMU_SM=80 EMU_SHARED=98304
    if (const char* m = std::getenv("EMU_SM")) p->multiProcessorCount = std::atoi(m);
    return cudaSuccess;
}
inline cudaError_t cudaMemGetInfo(std::size_t* unused, std::size_t* total) { return *unused = *total = cudaDeviceProp{}.totalGlobalMem, cudaSuccess; }
// only compiled, never called on the CPU: the copy reports an error (ORION, for the whole program)
constexpr unsigned cudaEventBlockingSync = 1;
inline cudaError_t cudaMemcpy2DAsync(void*, std::size_t, const void*, std::size_t, std::size_t, std::size_t, cudaMemcpyKind, cudaStream_t) { return cudaErrorInvalidValue; }
