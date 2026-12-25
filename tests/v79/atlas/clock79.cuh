// Time of a launch as the step loop has it (ATLAS): inside a graph, where a kernel does not wait for the host.
#ifndef ATLAS_V79_CLOCK_CUH
#define ATLAS_V79_CLOCK_CUH
#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

inline void clockOk(cudaError_t e)
{
    if (e != cudaSuccess) throw std::runtime_error(std::string("clock: ") + cudaGetErrorString(e));
}
// A chain of `many` launches, median of seven runs, us per launch
template<typename Launch>
double inGraph(Launch&& launch, int many, cudaStream_t stream)
{
    cudaGraph_t     g{};
    cudaGraphExec_t e{};
    launch(); // whatever the first call has to prepare
    clockOk(cudaStreamSynchronize(stream));
    clockOk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int q = 0; q < many; ++q) launch();
    clockOk(cudaStreamEndCapture(stream, &g));
    clockOk(cudaGraphInstantiate(&e, g, 0));
    std::vector<double> t;
    for (int r = 0; r < 8; ++r)
    {
        const auto from = std::chrono::steady_clock::now();
        clockOk(cudaGraphLaunch(e, stream)), clockOk(cudaStreamSynchronize(stream));
        if (r) t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - from).count() / many); // the first launch uploads the graph
    }
    clockOk(cudaGraphExecDestroy(e)), clockOk(cudaGraphDestroy(g));
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}
#endif // ATLAS_V79_CLOCK_CUH
