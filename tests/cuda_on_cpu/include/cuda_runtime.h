// Single-threaded CPU stand-in for the CUDA runtime, for host tests of the real kernels and engine. Never shipped.
//
// tests/cuda_to_cpu.py rewrites  kernel<<<grid, block, shmem, stream>>>(args)  to
//   ::cuda_on_cpu::Launch(grid, block, shmem, stream).call("kernel", kernel, [](auto... a) { kernel(a...); })(args)
// (the lambda keeps the default arguments of the kernel)
// and the including file defines __CUDACC__ after the standard headers. Each thread of a block is a fiber, so
// __syncthreads() and all warp operations really wait for the other threads. Blocks run one after another in index
// order, hence atomics are plain updates and results are deterministic. A deadlock, a thread that ends while others
// wait at a barrier it has not reached, a free of a dead pointer and a blocking call during graph capture abort.
// Fresh memory is poisoned.
//
// Scatter: with CUDA_ON_CPU_SCATTER=SEED the blocks of every kernel, and the threads of every block between two barriers, run in a
// random order. Atomic sums then round differently in every run, and atomic counters hand out other places, as on a GPU.
//
// Blocks that wait for other blocks of the launch: a wait loop has to call __nanosleep(). The block then ends there and starts again from its first
// line after all the others, so it must not have written anything before. If every block that is left waits, the program aborts.
//
// Streams: with CUDA_ON_CPU_ORDER unset, work runs when it is submitted. With "main-last", "side-last" or
// "random:SEED", work on all streams waits until the host synchronizes and then runs in another order that the event
// records and waits allow, one kernel at a time. A missing wait between two streams then changes the result.
#ifndef KIRA_CUDA_ON_CPU_RUNTIME_H
#define KIRA_CUDA_ON_CPU_RUNTIME_H

#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__ static
#define __launch_bounds__(...)
#define __align__(n) __attribute__((aligned(n)))
#define CUDART_VERSION 11040

struct alignas(8) float2 { float x, y; };
struct float3 { float x, y, z; };
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) int2 { int x, y; };
struct int3 { int x, y, z; };
struct alignas(16) int4 { int x, y, z, w; };
struct alignas(8) uint2 { unsigned x, y; };
struct uint3 { unsigned x, y, z; };
struct alignas(4) short2 { short x, y; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
struct double3 { double x, y, z; };
struct dim3
{
    unsigned x, y, z;
    constexpr dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
inline float2 make_float2(float x, float y) { return { x, y }; }
inline float3 make_float3(float x, float y, float z) { return { x, y, z }; }
inline float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }
inline int2   make_int2(int x, int y) { return { x, y }; }
inline int4   make_int4(int x, int y, int z, int w) { return { x, y, z, w }; }
inline uint2  make_uint2(unsigned x, unsigned y) { return { x, y }; }
inline uint3  make_uint3(unsigned x, unsigned y, unsigned z) { return { x, y, z }; }
inline uint4  make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return { x, y, z, w }; }
inline int3   make_int3(int x, int y, int z) { return { x, y, z }; }
inline double3 make_double3(double x, double y, double z) { return { x, y, z }; }

inline dim3 threadIdx, blockIdx, blockDim, gridDim;

namespace cuda_on_cpu
{
inline const char* g_kernelName = "none"; // running now
[[noreturn]] inline void die(const char* what)
{
    std::fprintf(stderr, "cuda_on_cpu: %s (kernel %s, block %u thread %u)\n", what, g_kernelName, blockIdx.x, threadIdx.x);
    std::fflush(nullptr);
    std::_Exit(134); // like abort(), but without a core dump
}
//! A card refuses a launch with more threads per block than the kernel's __launch_bounds__. cuda_to_cpu.py puts this in front of every kernel that has them
inline void withinBounds(int most)
{
    if (int(blockDim.x * blockDim.y * blockDim.z) > most) { die("more threads per block than __launch_bounds__ allows"); }
}

constexpr int         c_maxThreads = 1024;
constexpr std::size_t c_stack      = 96 * 1024;

// x86-64: saves the callee-saved registers and swaps stacks. swapcontext() makes a system call per switch.
extern "C" void cuda_on_cpu_switch(void** save, void* load);
__asm__(".text\n.weak cuda_on_cpu_switch\n.type cuda_on_cpu_switch,@function\ncuda_on_cpu_switch:\n"
        "pushq %rbp\npushq %rbx\npushq %r12\npushq %r13\npushq %r14\npushq %r15\n"
        "movq %rsp,(%rdi)\nmovq %rsi,%rsp\n"
        "popq %r15\npopq %r14\npopq %r13\npopq %r12\npopq %rbx\npopq %rbp\nret\n");

struct Barrier
{
    int  arrived = 0;
    long generation = 0;
};
struct Fiber
{
    void*                   sp = nullptr;
    std::unique_ptr<char[]> stack;
    bool                    alive = false;
    const Barrier*          wait  = nullptr; // blocked while wait->generation == generation
    long                    generation = 0;
};
//! State of the warp operations of one lane mask. Lanes may still be on their way to an operation of a smaller mask
//! while others already wait in one of a larger mask, so each mask of a warp has its own state.
struct WarpOp
{
    unsigned      mask = 0;
    Barrier       barrier;
    unsigned      ballot[2] = {};
    double        value[2][32][2];
};
using Work = std::function<void()>;
struct Machine
{
    std::vector<Fiber>    fibers = std::vector<Fiber>(c_maxThreads);
    std::vector<std::vector<WarpOp>> warpOps = std::vector<std::vector<WarpOp>>(c_maxThreads / 32, std::vector<WarpOp>(64));
    Barrier               block;
    void*                 scheduler = nullptr;
    Work                  body;
    int                   threads = 0, current = -1;
    long                  launches = 0;
    std::vector<std::pair<const void*, int>> log; // kernel address, grid
    bool                  keepLog = true;
    std::map<void*, std::size_t> live;
    long                  allocations = 0;
    char*                 sharedBase = nullptr; // __cvta_generic_to_shared
    bool                  scatter = false;
    std::mt19937          rng;
    std::vector<int>      turn; // order of the threads
    bool                  putOff = false; // the running block waits for another one
    long                  putOffs = 0;
    Machine()
    {
        if (const char* seed = std::getenv("CUDA_ON_CPU_SCATTER")) { scatter = true; rng.seed(std::stoul(seed)); }
    }
    //! 0 ... n-1, shuffled only with scatter
    void order(std::vector<int>& list, long n)
    {
        list.resize(n);
        std::iota(list.begin(), list.end(), 0);
        if (scatter) { std::shuffle(list.begin(), list.end(), rng); }
    }
};
inline Machine& machine()
{
    static Machine m;
    return m;
}

inline void waitFor(const Barrier& b, long generation)
{
    auto&  m = machine();
    Fiber& f = m.fibers[m.current];
    f.wait = &b;
    f.generation = generation;
    cuda_on_cpu_switch(&f.sp, m.scheduler);
}
[[noreturn]] inline void entry()
{
    auto& m = machine();
    m.body();
    Fiber& f = m.fibers[m.current];
    f.alive = false;
    if (m.block.arrived) { die("a thread ended while others wait at __syncthreads"); }
    cuda_on_cpu_switch(&f.sp, m.scheduler);
    std::fflush(nullptr);
    std::_Exit(134); // like abort(), but without a core dump
}
inline void waitForOtherBlocks()
{
    auto& m  = machine();
    m.putOff = true;
    ++m.putOffs;
    cuda_on_cpu_switch(&m.fibers[m.current].sp, m.scheduler);
}
inline void blockBarrier()
{
    auto&      m = machine();
    const long g = m.block.generation;
    if (++m.block.arrived == m.threads)
    {
        m.block.arrived = 0;
        ++m.block.generation;
    }
    else { waitFor(m.block, g); }
}
//! All lanes in mask deposit a value and a predicate; returns the operation and which of its buffers to read
inline std::pair<const WarpOp*, int> warpOp(unsigned mask, const void* value, std::size_t size, bool predicate)
{
    auto&     m    = machine();
    const int lane = m.current & 31, base = m.current & ~31;
    if (!(mask >> lane & 1U)) { die("calling lane is not in the mask of a warp operation"); }
    if (base + 32 - __builtin_clz(mask) > m.threads) { die("warp operation in a partial warp"); }
    auto&      ops = m.warpOps[base / 32];
    auto       it  = ops.begin();
    while (it != ops.end() && it->mask && it->mask != mask) { ++it; }
    if (it == ops.end()) { die("too many different lane masks"); }
    WarpOp&    op = *it;
    op.mask       = mask;
    const long g  = op.barrier.generation;
    const int  b  = g & 1;
    if (op.barrier.arrived == 0) { op.ballot[b] = 0; }
    if (size) { std::memcpy(op.value[b][lane], value, size); }
    op.ballot[b] |= unsigned(predicate) << lane;
    if (++op.barrier.arrived == __builtin_popcount(mask))
    {
        op.barrier.arrived = 0;
        ++op.barrier.generation;
    }
    else { waitFor(op.barrier, g); }
    return { &op, b };
}
template<typename T>
inline T shuffle(unsigned mask, T value, int from)
{
    static_assert(sizeof(T) <= 16);
    const auto [op, b] = warpOp(mask, &value, sizeof(T), false);
    if (from < 0 || from > 31) { return value; }
    if (!(mask >> from & 1U)) { die("shuffle from a lane outside the mask"); }
    T result;
    std::memcpy(&result, op->value[b][from], sizeof(T));
    return result;
}

inline void runBlock(int threads)
{
    auto& m         = machine();
    m.threads       = threads;
    m.block.arrived = 0;
    for (int t = 0; t < threads; ++t)
    {
        Fiber& f = m.fibers[t];
        if (!f.stack) { f.stack.reset(new char[c_stack]); }
        auto top = reinterpret_cast<std::uintptr_t>(f.stack.get() + c_stack) & ~std::uintptr_t(63);
        auto sp  = reinterpret_cast<void**>(top) - 2; // entry() starts with the alignment of a called function
        *sp      = reinterpret_cast<void*>(&entry);
        f.sp     = sp - 6; // six registers, any values
        f.alive  = true;
        f.wait   = nullptr;
        if (t % 32 == 0)
        {
            for (WarpOp& op : m.warpOps[t / 32])
            {
                if (!op.mask) { break; }
                op.mask            = 0;
                op.barrier.arrived = 0;
            }
        }
    }
    if (m.scatter || int(m.turn.size()) != threads) { m.order(m.turn, threads); }
    for (int left = threads; left > 0;)
    {
        bool progress = false;
        left          = 0;
        for (const int t : m.turn)
        {
            Fiber& f = m.fibers[t];
            if (!f.alive) { continue; }
            if (f.wait && f.wait->generation == f.generation)
            {
                ++left;
                continue;
            }
            f.wait      = nullptr;
            m.current   = t;
            threadIdx.x = t % blockDim.x;
            threadIdx.y = t / blockDim.x % blockDim.y;
            threadIdx.z = t / blockDim.x / blockDim.y;
            cuda_on_cpu_switch(&m.scheduler, f.sp);
            if (m.putOff) { return; }
            progress = true;
            left += f.alive;
        }
        if (left && !progress)
        {
            int atBlock = 0;
            for (int t = 0; t < threads; ++t) { atBlock += m.fibers[t].alive && m.fibers[t].wait == &m.block; }
            std::fprintf(stderr, "cuda_on_cpu: of %d threads, %d ended, %d wait at __syncthreads, %d in warp operations\n", threads,
                         threads - left, atBlock, left - atBlock);
            die("deadlock");
        }
    }
}
} // namespace cuda_on_cpu

// ---- Streams, events and graphs ----------------------------------------------------------------
struct CUstream_st { int id; };
struct CUevent_st { long executed = 0, recorded = 0; };
using cudaStream_t = CUstream_st*;
using cudaEvent_t  = CUevent_st*;

namespace cuda_on_cpu
{
struct Op
{
    enum Kind { Run, Record, Wait } kind;
    cudaStream_t stream;
    Work         work;
    cudaEvent_t  event = nullptr;
};
struct Queue
{
    std::vector<Op>  pending;
    std::vector<Op>  late; // Latest: what the default stream still has to do
    std::vector<Op>* capture = nullptr;
    int              streams = 0;
    // Latest: everything runs as late as the calls of the host allow. cudaEventSynchronize only gets what stands in front of the event. The default stream has its own queue: cudaMemset and
    // copies from pageable memory to the card return before they have arrived there, and a non-blocking stream doesn't wait for them (CUDA 12.2, "API synchronization behavior").
    // Submit, the default, is the other end: the card is always faster than the host.
    enum { Submit, MainLast, SideLast, Random, Latest } order = Submit;
    std::mt19937     rng;
    Queue()
    {
        const char* text = std::getenv("CUDA_ON_CPU_ORDER");
        const std::string o = text ? text : "";
        if (o == "main-last") { order = MainLast; }
        else if (o == "side-last") { order = SideLast; }
        else if (o.rfind("random:", 0) == 0) { order = Random; rng.seed(std::stoul(o.substr(7))); }
        else if (o == "latest") { order = Latest; }
        else if (!o.empty() && o != "submit") { die("unknown CUDA_ON_CPU_ORDER"); }
    }
};
inline Queue& queue()
{
    static Queue q;
    return q;
}
//! Runs a list of operations in one legal order
inline void execute(const std::vector<Op>& ops)
{
    auto& q = queue();
    if (q.order == Queue::Submit || q.order == Queue::Latest)
    {
        for (const Op& op : ops)
        {
            if (op.kind == Op::Run) { op.work(); }
        }
        return;
    }
    const int                             n = int(ops.size());
    std::vector<int>                      need(n, -1); // the record that a wait depends on
    std::vector<char>                     done(n, 0);
    std::map<cudaEvent_t, int>            last;
    std::map<int, std::vector<int>>       lanes; // stream id -> operations
    std::map<int, std::size_t>            next;
    for (int i = 0; i < n; ++i)
    {
        lanes[ops[i].stream->id].push_back(i);
        if (ops[i].kind == Op::Record) { last[ops[i].event] = i; }
        else if (ops[i].kind == Op::Wait && last.count(ops[i].event)) { need[i] = last[ops[i].event]; }
    }
    for (int left = n; left > 0; --left)
    {
        std::vector<int> ready; // stream ids in ascending order; the engine's main stream has the lowest id
        for (const auto& [id, list] : lanes)
        {
            if (next[id] < list.size() && (need[list[next[id]]] < 0 || done[need[list[next[id]]]])) { ready.push_back(id); }
        }
        if (ready.empty()) { die("stream deadlock"); }
        const int id = q.order == Queue::MainLast ? ready.back()
                       : q.order == Queue::SideLast ? ready.front() : ready[q.rng() % ready.size()];
        const int i  = lanes[id][next[id]++];
        if (ops[i].kind == Op::Run) { ops[i].work(); }
        done[i] = 1;
    }
}
inline void flush()
{
    auto& q = queue();
    if (q.capture) { die("blocking call during graph capture"); }
    std::vector<Op> ops;
    ops.swap(q.pending);
    execute(ops);
    for (const Op& op : ops)
    {
        if (op.kind == Op::Record) { ++op.event->executed; }
    }
}
inline void flushDefault() // the default stream catches up
{
    std::vector<Op> ops;
    ops.swap(queue().late);
    for (const Op& op : ops)
    {
        if (op.kind == Op::Run) { op.work(); }
        if (op.kind == Op::Record) { ++op.event->executed; }
    }
}
inline void waitFor(cudaEvent_t e) // of Latest: the last record of this event and what stands in front of it
{
    auto& q = queue();
    if (q.capture) { die("blocking call during graph capture"); }
    const auto here = [&](const Op& op) { return op.kind == Op::Record && op.event == e; };
    if (std::any_of(q.late.begin(), q.late.end(), here)) { flushDefault(); }
    std::size_t n = 0;
    for (std::size_t i = 0; i < q.pending.size(); ++i)
    {
        if (here(q.pending[i])) { n = i + 1; }
    }
    const std::vector<Op> ops(q.pending.begin(), q.pending.begin() + long(n));
    q.pending.erase(q.pending.begin(), q.pending.begin() + long(n));
    execute(ops);
    for (const Op& op : ops)
    {
        if (op.kind == Op::Record) { ++op.event->executed; }
    }
}
inline bool forgets(const char* what) // EMU_FORGET=events or default: these waits do nothing, as if the program had forgotten them (a planted mistake for tests of Latest); streams: one stream doesn't wait for another (for MainLast, SideLast, Random)
{
    static const std::string all = std::getenv("EMU_FORGET") ? std::getenv("EMU_FORGET") : "";
    return all == what;
}
inline bool isLate() { return queue().order == Queue::Latest && !queue().capture; }
inline bool isOurs(const void* p) // pinned memory or memory of the card, not ordinary memory of the host
{
    const auto& live = machine().live;
    auto        next = live.upper_bound(const_cast<void*>(p));
    return next != live.begin() && (--next, static_cast<const char*>(p) < static_cast<const char*>(next->first) + next->second);
}
inline void submit(Op op)
{
    auto& q = queue();
    if (q.capture)
    {
        if (!op.stream) { die("default stream used during graph capture"); }
        q.capture->push_back(std::move(op));
        return;
    }
    if (op.kind == Op::Record) { ++op.event->recorded; }
    if (!op.stream && q.order == Queue::Latest)
    {
        q.late.push_back(std::move(op));
        return;
    }
    if (!op.stream || q.order == Queue::Submit) // the default stream does not wait for non-blocking streams
    {
        if (op.kind == Op::Run) { op.work(); }
        if (op.kind == Op::Record) { ++op.event->executed; }
        return;
    }
    q.pending.push_back(std::move(op));
}
inline void submit(cudaStream_t stream, Work work) { submit(Op{ Op::Run, stream, std::move(work) }); }

//! CUDA_ON_CPU_SIGNAL=kernel:n:signal[,...] raises a signal in front of the n-th run of a kernel, e.g. pullKernel:138:9
inline void tripwire(const char* name)
{
    struct Wire { std::string kernel; long left; int signal; };
    static std::vector<Wire> wires = [] {
        std::vector<Wire> list;
        const char*       text = std::getenv("CUDA_ON_CPU_SIGNAL");
        for (std::string rest = text ? text : ""; !rest.empty();)
        {
            const std::string one = rest.substr(0, rest.find(','));
            rest                  = one.size() < rest.size() ? rest.substr(one.size() + 1) : "";
            const auto a = one.find(':'), b = one.rfind(':');
            if (a == std::string::npos || a == b) { die("malformed CUDA_ON_CPU_SIGNAL"); }
            list.push_back({ one.substr(0, a), std::stol(one.substr(a + 1)), std::stoi(one.substr(b + 1)) });
        }
        return list;
    }();
    for (Wire& w : wires)
    {
        if (w.left > 0 && std::string(name).find(w.kernel) != std::string::npos && --w.left == 0) { std::raise(w.signal); }
    }
}

inline bool (*&blockFilter())(const char*, long) { static bool (*f)(const char*, long) = nullptr; return f; }
inline std::size_t& sharedBytes() { static std::size_t n = 0; return n; } //!< dynamic shared memory of the running launch
//! What cudaGetLastError() is going to say: the last error of any call, also of one whose error somebody has dealt with, until it is read. A call that succeeds doesn't clear it
inline int& lastError() { static thread_local int e = 0; return e; }
inline bool& errorRead() { static thread_local bool once = false; return once; } // EMU_ERRORS=twice: somebody has read this error once
inline void failed(int e) { lastError() = e, errorRead() = false; }
//! The most dynamic shared memory that a launch of this kernel may ask for. The last cudaFuncSetAttribute counts, whoever has made it. A launch that asks for more doesn't run
template<typename F> const void* addressOf(F* kernel) { return reinterpret_cast<const void*>(kernel); }
inline std::size_t& sharedLimit(const void* kernel) { static std::map<const void*, std::size_t> all; return all.emplace(kernel, 47360).first->second; }
template<typename Body>
struct Bound
{
    dim3         grid, block;
    cudaStream_t stream;
    std::size_t  shared;
    const void*  kernel;
    const char*  name;
    Body         body;
    template<typename... Args>
    void operator()(Args... args) const
    {
        const long blocks = long(grid.x) * grid.y * grid.z, threads = long(block.x) * block.y * block.z;
        if (blocks <= 0 || blocks > (1L << 31) || threads <= 0 || threads > c_maxThreads) { die("invalid launch configuration"); }
        if (shared > sharedLimit(kernel)) { std::fprintf(stderr, "EMU: %s asks for %zu bytes of shared memory, %zu are allowed: not launched\n", name, shared, sharedLimit(kernel)); failed(1); return; }
        submit(stream, [=, run = body, g = grid, t = block, id = kernel, label = name, bytes = shared] {
            sharedBytes() = bytes;
            auto& m = machine();
            ++m.launches;
            if (m.keepLog) { m.log.emplace_back(id, int(blocks)); }
            g_kernelName = label;
            tripwire(label);
            blockDim = t;
            gridDim  = g;
            m.body   = [&] { run(args...); };
            std::vector<int> order;
            m.order(order, blocks);
            for (std::size_t i = 0, last = 0; i < order.size(); ++i) // last: behind the last block that has done its work
            {
                const long b = order[i];
                if (blockFilter() && !blockFilter()(label, b)) continue;
                blockIdx = dim3(b % g.x, b / g.x % g.y, b / g.x / g.y);
                runBlock(int(threads));
                if (!m.putOff) { last = order.size(); continue; }
                m.putOff = false;
                if (last && i >= last) { die("every block that is left waits for another one"); }
                if (!last) { last = order.size(); }
                order.push_back(int(b));
            }
        });
    }
};
struct Launch
{
    dim3         grid, block;
    cudaStream_t stream;
    std::size_t  shared;
    Launch(dim3 g, dim3 b, std::size_t bytes = 0, cudaStream_t s = nullptr) : grid(g), block(b), stream(s), shared(bytes) {}
    template<typename Kernel, typename Body>
    Bound<Body> call(const char* name, Kernel* kernel, Body body) const
    {
        return { grid, block, stream, shared, reinterpret_cast<const void*>(kernel), name, body };
    }
};
inline long launchesOf(const void* kernel)
{
    long n = 0;
    for (const auto& entry : machine().log) { n += entry.first == kernel; }
    return n;
}
} // namespace cuda_on_cpu

inline void __syncthreads() { cuda_on_cpu::blockBarrier(); }
inline void __syncwarp(unsigned mask = 0xffffffffU) { cuda_on_cpu::warpOp(mask, nullptr, 0, false); }
inline void __threadfence() {}
inline void __threadfence_system() {}
#define CUDA_ON_CPU_WAITS 1
inline void __nanosleep(unsigned) { cuda_on_cpu::waitForOtherBlocks(); }
//! Every lane reports itself as the only active one, a legal outcome that takes the slow path of its callers
inline unsigned __activemask() { return 1U << (cuda_on_cpu::machine().current & 31); }
inline unsigned __ballot_sync(unsigned mask, bool p)
{
    const auto [op, b] = cuda_on_cpu::warpOp(mask, nullptr, 0, p);
    return op->ballot[b];
}
inline int __any_sync(unsigned mask, bool p) { return __ballot_sync(mask, p) != 0; }
inline int __all_sync(unsigned mask, bool p) { return __ballot_sync(mask, p) == mask; }
template<typename T>
inline T __shfl_sync(unsigned mask, T v, int lane) { return cuda_on_cpu::shuffle(mask, v, lane & 31); }
template<typename T>
inline T __shfl_xor_sync(unsigned mask, T v, int o) { return cuda_on_cpu::shuffle(mask, v, (cuda_on_cpu::machine().current & 31) ^ o); }
template<typename T>
inline T __shfl_down_sync(unsigned mask, T v, int o) { return cuda_on_cpu::shuffle(mask, v, (cuda_on_cpu::machine().current & 31) + o); }
template<typename T>
inline T __shfl_up_sync(unsigned mask, T v, int o) { return cuda_on_cpu::shuffle(mask, v, (cuda_on_cpu::machine().current & 31) - o); }

//! The types that the headers of CUDA 12.2 know for each function. int64_t and uint64_t aren't among them: these are long and unsigned long here, so cast the pointer
template<typename T, typename... Known>
constexpr bool c_isOneOf = (std::is_same_v<T, Known> || ...);
#define CUDA_ON_CPU_KNOWN(...) static_assert(c_isOneOf<T, __VA_ARGS__>, "nvcc has no such atomic function for this type")
template<typename T, typename U>
inline T atomicAdd(T* p, U v) { CUDA_ON_CPU_KNOWN(int, unsigned, unsigned long long, float, double); const T old = *p; *p = T(old + T(v)); return old; }
template<typename T, typename U>
inline T atomicOr(T* p, U v) { CUDA_ON_CPU_KNOWN(int, unsigned, long long, unsigned long long); const T old = *p; *p = T(old | T(v)); return old; }
template<typename T, typename U>
inline T atomicMin(T* p, U v) { CUDA_ON_CPU_KNOWN(int, unsigned, long long, unsigned long long); const T old = *p; *p = std::min(old, T(v)); return old; }
template<typename T, typename U>
inline T atomicMax(T* p, U v) { CUDA_ON_CPU_KNOWN(int, unsigned, long long, unsigned long long); const T old = *p; *p = std::max(old, T(v)); return old; }
template<typename T, typename U>
inline T atomicExch(T* p, U v) { CUDA_ON_CPU_KNOWN(int, unsigned, unsigned long long, float); const T old = *p; *p = T(v); return old; }
template<typename T, typename U, typename V>
inline T atomicCAS(T* p, U compare, V v) { CUDA_ON_CPU_KNOWN(int, unsigned, unsigned long long, unsigned short); const T old = *p; if (old == T(compare)) { *p = T(v); } return old; }
#undef CUDA_ON_CPU_KNOWN
inline float    rsqrtf(float v) { return float(1.0 / std::sqrt(double(v))); }
inline double   rsqrt(double v) { return 1.0 / std::sqrt(v); }
inline float    __fmul_rn(float a, float b) { return a * b; }
inline float    __fadd_rn(float a, float b) { return a + b; }
inline float    __fsub_rn(float a, float b) { return a - b; }
inline float    __fdiv_rn(float a, float b) { return a / b; }
inline float    __frcp_rn(float a) { return 1.0F / a; }
inline float    __fmaf_rn(float a, float b, float c) { return std::fmaf(a, b, c); }
inline int      __clz(int v) { return v ? __builtin_clz(unsigned(v)) : 32; }
inline int      __ffs(int v) { return __builtin_ffs(v); }
inline int      __popc(unsigned v) { return __builtin_popcount(v); }
inline unsigned __brev(unsigned v) { unsigned r = 0; for (int i = 0; i < 32; ++i) { r = r << 1 | (v >> i & 1U); } return r; }
inline int      __popcll(unsigned long long v) { return __builtin_popcountll(v); }
inline int      __ffsll(long long v) { return __builtin_ffsll(v); }
inline float    __fdividef(float a, float b) { return a / b; }
inline float    __int2float_rn(int v) { return float(v); }
inline float    __saturatef(float v) { return v > 0.0F ? (v < 1.0F ? v : 1.0F) : 0.0F; } // NaN gives 0
//! hi:lo shifted left (right) by s mod 32, or by min(s, 32) for the c forms; the upper (lower) word
inline unsigned __funnelshift_l(unsigned lo, unsigned hi, unsigned s) { return unsigned((((std::uint64_t(hi) << 32) | lo) << (s & 31)) >> 32); }
inline unsigned __funnelshift_lc(unsigned lo, unsigned hi, unsigned s) { return unsigned((((std::uint64_t(hi) << 32) | lo) << (s < 32 ? s : 32)) >> 32); }
inline unsigned __funnelshift_rc(unsigned lo, unsigned hi, unsigned s) { return unsigned(((std::uint64_t(hi) << 32) | lo) >> (s < 32 ? s : 32)); }
//! Four bytes picked from y:x by the low three bits of the four selector nibbles at bits 0, 4, 8 and 12
inline unsigned __byte_perm(unsigned x, unsigned y, unsigned s)
{
    const std::uint64_t v = (std::uint64_t(y) << 32) | x;
    unsigned            r = 0;
    for (int q = 0; q < 4; ++q) { r |= unsigned(v >> (8 * ((s >> (4 * q)) & 7)) & 0xff) << (8 * q); }
    return r;
}
inline unsigned __dp4a(unsigned a, unsigned b, unsigned c)
{
    for (int q = 0; q < 4; ++q) { c += (a >> (8 * q) & 0xff) * (b >> (8 * q) & 0xff); }
    return c;
}
inline unsigned __umulhi(unsigned a, unsigned b) { return unsigned((std::uint64_t(a) * b) >> 32); }
inline float    __int_as_float(int v) { float r; std::memcpy(&r, &v, 4); return r; }
inline float    __uint_as_float(unsigned v) { float r; std::memcpy(&r, &v, 4); return r; }
inline int      __float_as_int(float v) { int r; std::memcpy(&r, &v, 4); return r; }
inline unsigned __float_as_uint(float v) { unsigned r; std::memcpy(&r, &v, 4); return r; }
//! Saturating conversions, NaN gives 0
template<typename I, typename R>
inline I cudaSaturate(R v)
{
    if (!(v == v)) { return 0; }
    if (v <= R(std::numeric_limits<I>::min())) { return std::numeric_limits<I>::min(); }
    if (v >= R(std::numeric_limits<I>::max())) { return std::numeric_limits<I>::max(); }
    return I(v);
}
inline int       __float2int_rn(float v) { return cudaSaturate<int>(std::nearbyint(v)); }
inline int       __float2int_rd(float v) { return cudaSaturate<int>(std::floor(v)); }
inline unsigned  __float2uint_rn(float v) { return cudaSaturate<unsigned>(std::nearbyint(v)); }
inline long long __float2ll_rn(float v) { return cudaSaturate<long long>(std::nearbyint(v)); }
inline long long __double2ll_rn(double v) { return cudaSaturate<long long>(std::nearbyint(v)); }
inline void      sincospif(float a, float* s, float* c) { *s = float(sin(M_PI * double(a))); *c = float(cos(M_PI * double(a))); }
template<typename T>
inline T __ldg(const T* p) { return *p; }
template<typename T>
inline T __ldcg(const T* p) { return *p; }
//! Shared memory as seen by the converted inline assembly: an offset from the array passed last
inline unsigned long __cvta_generic_to_shared(void* p) { cuda_on_cpu::machine().sharedBase = static_cast<char*>(p) - 64; return 64; }
using std::isfinite;
using std::max;
using std::min;
inline int      min(int a, unsigned b) { return int(unsigned(a) < b ? unsigned(a) : b); }

// ---- Runtime ---------------------------------------------------------------------------------
enum cudaError_t { cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaErrorMemoryAllocation = 2, cudaErrorNotReady = 600 };
using cudaErr = cudaError_t;
enum cudaMemcpyKind { cudaMemcpyHostToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
inline int cudaEmuShared() { static const int n = std::getenv("EMU_SHARED") ? std::atoi(std::getenv("EMU_SHARED")) : 101376; return n; } // most dynamic shared memory of a block (ORION)
enum cudaDeviceAttr { cudaDevAttrMultiProcessorCount, cudaDevAttrComputeCapabilityMajor, cudaDevAttrComputeCapabilityMinor, cudaDevAttrMaxSharedMemoryPerBlockOptin };
enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize = 1 };
constexpr unsigned cudaGraphInstantiateFlagUseNodePriority = 8;
enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal, cudaStreamCaptureModeThreadLocal };
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone, cudaStreamCaptureStatusActive };
constexpr unsigned cudaStreamNonBlocking = 1, cudaEventDisableTiming = 2;
struct cudaFuncAttributes { int maxThreadsPerBlock = 1024; int maxDynamicSharedSizeBytes = 47360; std::size_t sharedSizeBytes = std::getenv("EMU_OWN") ? std::size_t(std::atol(std::getenv("EMU_OWN"))) : 0; }; // EMU_OWN: static shared memory of every kernel, for rules that count what fits on a processor (ORION)
struct CUgraph_st { std::vector<cuda_on_cpu::Op> ops; };
using cudaGraph_t = CUgraph_st*;
struct CUgraphExec_st { std::vector<cuda_on_cpu::Op> ops; };
using cudaGraphExec_t = CUgraphExec_st*;

inline const char* cudaGetErrorString(cudaError_t e) { return e == cudaSuccess ? "success" : "error"; }
template<typename Kernel>
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* a, Kernel k) { *a = {}; a->maxDynamicSharedSizeBytes = int(cuda_on_cpu::sharedLimit(reinterpret_cast<const void*>(k))); return cudaSuccess; }
inline cudaError_t cudaEmuFailed(cudaError_t e) { cuda_on_cpu::failed(int(e)); return e; }
inline cudaError_t cudaPeekAtLastError() { return cudaError_t(cuda_on_cpu::lastError()); }
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaDriverGetVersion(int* v) { *v = 12020; return cudaSuccess; } // not a 580 driver (13000)
inline cudaError_t cudaGetLastError() // EMU_ERRORS=twice: only the second call clears an error, as if somebody who has dealt with it had forgotten to read it (for tests)
{
    const bool        twice = std::getenv("EMU_ERRORS") && std::string(std::getenv("EMU_ERRORS")) == "twice";
    const cudaError_t e     = cudaPeekAtLastError();
    if (twice && e != cudaSuccess && !cuda_on_cpu::errorRead()) { cuda_on_cpu::errorRead() = true; }
    else { cuda_on_cpu::failed(0); }
    return e;
}
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int)
{
    *v = a == cudaDevAttrComputeCapabilityMajor ? 8 : a == cudaDevAttrComputeCapabilityMinor ? 9 : a == cudaDevAttrMaxSharedMemoryPerBlockOptin ? cudaEmuShared() : (std::getenv("EMU_SM") ? std::atoi(std::getenv("EMU_SM")) : 66);
    return cudaSuccess;
}
template<typename Kernel>
inline cudaError_t cudaFuncSetAttribute(Kernel k, cudaFuncAttribute, int bytes)
{
    if (bytes < 0 || bytes > cudaEmuShared()) { return cudaEmuFailed(cudaErrorInvalidValue); }
    cuda_on_cpu::sharedLimit(reinterpret_cast<const void*>(k)) = std::size_t(bytes);
    return cudaSuccess;
}
inline cudaError_t cudaDeviceGetStreamPriorityRange(int* least, int* greatest) { *least = 0; *greatest = -5; return cudaSuccess; }

inline cudaError_t cudaMallocBytes(void** p, std::size_t n)
{
    if (cuda_on_cpu::queue().capture) { cuda_on_cpu::die("allocation during graph capture"); }
    auto& m = cuda_on_cpu::machine();
    static const std::size_t card = std::getenv("EMU_MEMORY") ? std::size_t(std::atoll(std::getenv("EMU_MEMORY"))) << 20 : ~std::size_t(0); // MB of the card that are free
    std::size_t used = n;
    for (const auto& a : m.live) used += a.second;
    if (used > card)
    {
        std::fprintf(stderr, "EMU: an array of %zu MB doesn't fit, %zu MB are in use\n", n >> 20, (used - n) >> 20);
        return cudaEmuFailed(cudaErrorMemoryAllocation);
    }
    static std::size_t most = 0;
    if (used > most + (std::size_t(64) << 20) && std::getenv("EMU_MEMORY")) most = used, std::fprintf(stderr, "EMU: %zu MB in use\n", used >> 20);
    void* const own = std::aligned_alloc(256, (n + 255) / 256 * 256);
    if (!own && n) // like a card without room, and *p stays as it was
    {
        std::fprintf(stderr, "EMU: the host has no room for an array of %zu MB, %zu MB are in use\n", n >> 20, (used - n) >> 20);
        return cudaEmuFailed(cudaErrorMemoryAllocation);
    }
    *p = own;
    std::memset(*p, 0xFF, n); // NaN in every floating-point type, -1 in every integer
    m.live[*p] = n;
    ++m.allocations;
    return cudaSuccess;
}
template<typename T>
inline cudaError_t cudaMalloc(T** p, std::size_t n) { return cudaMallocBytes(reinterpret_cast<void**>(p), n); }
template<typename T>
inline cudaError_t cudaMallocHost(T** p, std::size_t n) { return cudaMallocBytes(reinterpret_cast<void**>(p), n); }
inline cudaError_t cudaFree(void* p)
{
    if (!p) { return cudaSuccess; }
    cuda_on_cpu::flush(), cuda_on_cpu::flushDefault(); // cudaFree waits for the device
    if (!cuda_on_cpu::machine().live.erase(p)) { cuda_on_cpu::die("cudaFree of a pointer that is not live"); }
    std::free(p);
    return cudaSuccess;
}
inline cudaError_t cudaFreeHost(void* p) { return cudaFree(p); }
inline cudaError_t cudaMemsetAsync(void* p, int v, std::size_t n, cudaStream_t s = nullptr)
{
    cuda_on_cpu::submit(s, [=] { std::memset(p, v, n); });
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, std::size_t n, cudaMemcpyKind, cudaStream_t stream = nullptr)
{
    cuda_on_cpu::submit(stream, [=] { std::memcpy(d, s, n); });
    return cudaSuccess;
}
inline cudaError_t cudaMemset(void* p, int v, std::size_t n) { return cudaMemsetAsync(p, v, n); }
inline cudaError_t cudaMemcpy(void* d, const void* s, std::size_t n, cudaMemcpyKind k)
{
    if (cuda_on_cpu::isLate() && k == cudaMemcpyHostToDevice && !cuda_on_cpu::isOurs(s)) // returns as soon as the driver has its own copy
    {
        const auto own = std::make_shared<std::vector<char>>(static_cast<const char*>(s), static_cast<const char*>(s) + n);
        cuda_on_cpu::submit(nullptr, [=] { std::memcpy(d, own->data(), n); });
        return cudaSuccess;
    }
    const cudaError_t e = cudaMemcpyAsync(d, s, n, k);
    if (k != cudaMemcpyDeviceToDevice) { cuda_on_cpu::flushDefault(); }
    return e;
}

inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned)
{
    *s = new CUstream_st{ cuda_on_cpu::queue().streams++ };
    return cudaSuccess;
}
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { return cudaStreamCreateWithFlags(s, 0); }
inline cudaError_t cudaStreamCreateWithPriority(cudaStream_t* s, unsigned flags, int) { return cudaStreamCreateWithFlags(s, flags); }
template<typename T>
inline cudaError_t cudaMemcpyFromSymbol(void* d, const T& symbol, std::size_t n) { std::memcpy(d, &symbol, n); return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t s)
{
    if (s) { cuda_on_cpu::flush(); }
    else if (cuda_on_cpu::queue().capture) { cuda_on_cpu::die("blocking call during graph capture"); }
    else if (!cuda_on_cpu::forgets("default")) { cuda_on_cpu::flushDefault(); }
    return cudaSuccess;
}
// A host that waits for something that a running launch writes asks now and then whether the card is still at work. Here everything runs then, so the answer is always yes, done
inline cudaError_t cudaStreamQuery(cudaStream_t s) { return cudaStreamSynchronize(s); }
inline cudaError_t cudaStreamDestroy(cudaStream_t s) { cuda_on_cpu::flush(); delete s; return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { *e = new CUevent_st; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { cuda_on_cpu::flush(); delete e; return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s) { cuda_on_cpu::submit({ cuda_on_cpu::Op::Record, s, {}, e }); return cudaSuccess; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned = 0) { if (!cuda_on_cpu::forgets("streams")) { cuda_on_cpu::submit({ cuda_on_cpu::Op::Wait, s, {}, e }); } return cudaSuccess; }
inline cudaError_t cudaEventQuery(cudaEvent_t e) { return e->executed == e->recorded ? cudaSuccess : cudaErrorNotReady; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t e)
{
    if (e->executed != e->recorded && !cuda_on_cpu::forgets("events")) { cuda_on_cpu::queue().order == cuda_on_cpu::Queue::Latest ? cuda_on_cpu::waitFor(e) : cuda_on_cpu::flush(); }
    return cudaSuccess;
}

inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s)
{
    *s = cuda_on_cpu::queue().capture ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone;
    return cudaSuccess;
}
inline cudaError_t cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode)
{
    auto& q = cuda_on_cpu::queue();
    if (q.capture) { return cudaErrorInvalidValue; }
    q.capture = new std::vector<cuda_on_cpu::Op>;
    return cudaSuccess;
}
inline cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t* g)
{
    auto& q = cuda_on_cpu::queue();
    if (!q.capture) { return cudaErrorInvalidValue; }
    *g = new CUgraph_st{ std::move(*q.capture) };
    delete std::exchange(q.capture, nullptr);
    return cudaSuccess;
}
template<typename A, typename B>
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t g, A, B, std::size_t) { *e = new CUgraphExec_st{ g->ops }; return cudaSuccess; }
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t g, unsigned) { *e = new CUgraphExec_st{ g->ops }; return cudaSuccess; }
inline cudaError_t cudaGraphDestroy(cudaGraph_t g) { delete g; return cudaSuccess; }
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t e) { cuda_on_cpu::flush(); delete e; return cudaSuccess; }
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t e, cudaStream_t s)
{
    cuda_on_cpu::submit(s, [e] { cuda_on_cpu::execute(e->ops); });
    return cudaSuccess;
}
#endif
