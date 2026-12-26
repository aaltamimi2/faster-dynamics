// late_check.cu: CUDA_ON_CPU_ORDER=latest shows what a card may do later than the host expects. Each mistake once made and once avoided; without the switch none of them is seen (ORION)
#include <cstdio>
#include <vector>
__global__ void copyKernel(const int* from, int* to) { *to = *from; }
template<int Which> __global__ void sharedKernel(int* to) { *to = 10 + Which; }
int main()
{
    const char* how  = std::getenv("CUDA_ON_CPU_ORDER");
    const bool  late = how && std::string(how) == "latest";
    int         bad  = 0;
    const auto  say  = [&](const char* what, int seen, int right, bool mistake) {
        const bool found = seen != right, ok = found == (mistake && late);
        std::printf("%-4s %-86s %s\n", ok ? "ok" : "FAIL", what, found ? "wrong number seen" : "right number");
        bad += !ok;
    };
    cudaStream_t q;
    cudaEvent_t  e, f;
    cudaStreamCreateWithFlags(&q, cudaStreamNonBlocking), cudaEventCreateWithFlags(&e, cudaEventDisableTiming), cudaEventCreateWithFlags(&f, cudaEventDisableTiming);
    int *pinned = nullptr, *card = nullptr, *other = nullptr, *back = nullptr;
    cudaHostAlloc(reinterpret_cast<void**>(&pinned), 2 * sizeof(int), cudaHostAllocDefault), cudaHostAlloc(reinterpret_cast<void**>(&back), 2 * sizeof(int), cudaHostAllocDefault);
    cudaMalloc(&card, 2 * sizeof(int)), cudaMalloc(&other, 2 * sizeof(int));
    const auto read = [&](const int* p) { int v = 0; cudaStreamSynchronize(q), cudaMemcpy(&v, p, sizeof v, cudaMemcpyDeviceToHost); return v; };

    for (bool wait : { false, true })
    {
        *pinned = 1;
        copyKernel<<<1, 1, 0, q>>>(pinned, card);
        cudaEventRecord(e, q);
        if (wait) cudaEventSynchronize(e);
        *pinned = 2;
        say(wait ? "pinned memory written after waiting for the launch that reads it" : "pinned memory written while the card still has to read it", read(card), 1, !wait);
    }
    for (bool wait : { false, true })
    {
        *pinned = 3, *back = 0;
        copyKernel<<<1, 1, 0, q>>>(pinned, back);
        cudaEventRecord(e, q);
        if (wait) cudaEventSynchronize(e);
        say(wait ? "result read after waiting for its event" : "result read before the card has written it", *back, 3, !wait);
        cudaStreamSynchronize(q);
    }
    for (bool right : { false, true })
    { // the event of an earlier launch says nothing about a later one
        *pinned = 4, *back = 0;
        copyKernel<<<1, 1, 0, q>>>(pinned, card);
        cudaEventRecord(e, q);
        copyKernel<<<1, 1, 0, q>>>(pinned, back);
        cudaEventRecord(f, q);
        cudaEventSynchronize(right ? f : e);
        say(right ? "waited for the event behind the launch" : "waited for an event in front of the launch", *back, 4, !right);
        cudaStreamSynchronize(q);
    }
    for (bool wait : { false, true })
    {
        const int zero = 0;
        cudaMemcpy(card, &zero, sizeof zero, cudaMemcpyHostToDevice), cudaStreamSynchronize(nullptr);
        std::vector<int> ordinary = { 5 };
        cudaMemcpy(card, ordinary.data(), sizeof(int), cudaMemcpyHostToDevice);
        ordinary[0] = 6; // allowed: the driver has its own copy by now
        if (wait) cudaStreamSynchronize(nullptr);
        copyKernel<<<1, 1, 0, q>>>(card, other);
        cudaStreamSynchronize(q);
        cudaStreamSynchronize(nullptr);
        say(wait ? "launch after waiting for the default stream" : "launch in a non-blocking stream behind cudaMemcpy from ordinary memory", read(other), 5, !wait);
    }
    for (bool wait : { false, true })
    {
        *pinned = 7;
        cudaMemcpy(card, pinned, sizeof(int), cudaMemcpyHostToDevice);
        cudaMemset(card, 0, sizeof(int));
        if (wait) cudaStreamSynchronize(nullptr);
        copyKernel<<<1, 1, 0, q>>>(card, other);
        cudaStreamSynchronize(q);
        cudaStreamSynchronize(nullptr);
        say(wait ? "launch after waiting for the default stream" : "launch in a non-blocking stream behind cudaMemset", read(other), 0, !wait);
    }
    // What a card refuses, in both orders: the limit of shared memory belongs to the kernel, and an error stays until somebody reads it
    const auto is = [&](const char* what, bool ok) { std::printf("%-4s %s\n", ok ? "ok" : "FAIL", what), bad += !ok; };
    const auto launched = [&](int which, bool byName, std::size_t bytes) {
        const auto kernel = which ? sharedKernel<1> : sharedKernel<0>;
        *back = 0;
        if (!byName) kernel<<<1, 1, bytes, q>>>(back);
        else if (which) sharedKernel<1><<<1, 1, bytes, q>>>(back);
        else sharedKernel<0><<<1, 1, bytes, q>>>(back);
        cudaStreamSynchronize(q);
        return *back == 10 + which;
    };
    const auto limit = [&](int which, int bytes) { return cudaFuncSetAttribute(which ? sharedKernel<1> : sharedKernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess; };
    is("without a limit of its own a kernel gets 40,000 bytes, but not 60,000", launched(0, true, 40000) && !launched(0, true, 60000) && cudaGetLastError() != cudaSuccess);
    is("with a limit of 60,000 it gets them, by name and by a pointer", limit(0, 60000) && launched(0, true, 60000) && launched(0, false, 60000) && cudaGetLastError() == cudaSuccess);
    is("another kernel of the same template doesn't, by name and by a pointer", !launched(1, true, 60000) && !launched(1, false, 60000) && cudaGetLastError() != cudaSuccess);
    is("the last limit counts, also if it is lower", limit(0, 50000) && !launched(0, true, 60000) && launched(0, true, 50000));
    is("the error is still there after a launch that has run, and gone when it has been read", cudaGetLastError() != cudaSuccess && cudaGetLastError() == cudaSuccess);
    is("a limit beyond the memory of the card is refused, and the old one stays", !limit(0, 1 << 24) && launched(0, true, 50000) && cudaGetLastError() != cudaSuccess);
    void* huge = nullptr;
    is("an array that doesn't fit is an error, too, and stays until it is read", cudaMalloc(&huge, std::size_t(1) << 62) == cudaErrorMemoryAllocation && launched(0, true, 0) && cudaPeekAtLastError() == cudaErrorMemoryAllocation
                                                                                          && cudaGetLastError() == cudaErrorMemoryAllocation && cudaGetLastError() == cudaSuccess);
    setenv("EMU_ERRORS", "twice", 1); // the planted mistake: somebody forgets to read an error. A second refused array must not hide the first
    const auto refusedAndRead = [&] { return cudaMalloc(&huge, std::size_t(1) << 62) == cudaErrorMemoryAllocation && cudaGetLastError() == cudaErrorMemoryAllocation; };
    is("EMU_ERRORS=twice: read once, an error is still there, after one refused array and after two",
       refusedAndRead() && cudaGetLastError() != cudaSuccess && cudaGetLastError() == cudaSuccess && refusedAndRead() && refusedAndRead() && cudaGetLastError() != cudaSuccess && cudaGetLastError() == cudaSuccess);
    unsetenv("EMU_ERRORS");
    std::printf(bad ? "%d of 18 not as expected\n" : "18 of 18 as expected\n", bad);
    return bad != 0;
}
