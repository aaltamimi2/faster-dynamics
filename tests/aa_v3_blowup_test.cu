// Does a simulation that blows up stop with a clear message, quickly, and without touching memory outside of its buffers? (ORION)
//   blowup_test FILE.tpr KIND [STEPS]     KIND: one of the names below, or `list`
// 12 normal steps, then one atom or one water is spoiled on the card and the run goes on as in the program: graphs, records, flags. PASS: the engine stops by
// itself within STEPS (default 120) steps. One kind per process, because a wrong access on a card ends the whole CUDA context.
// On the CPU: tests/cuda_on_cpu/build.sh tests/aa_v3_blowup_test.cu OUT -fsanitize=address --param asan-stack=0      finds every access outside of a buffer.
#include "aa_v3_parts.cuh"
#include "aa_v3_topology_loader.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>

using namespace gmx5x::aa;
using namespace gmx5x::aa::v3;

static void readBack(float4* host, const float4* device, size_t n) { AA_V3_CHECK(cudaMemcpy(host, device, n * sizeof(float4), cudaMemcpyDeviceToHost)); }
static void write(float4* device, const float4* host, size_t n) { AA_V3_CHECK(cudaMemcpy(device, host, n * sizeof(float4), cudaMemcpyHostToDevice)); }
static void change(float4* device, size_t i, const std::function<void(float4&)>& f)
{
    float4 v;
    readBack(&v, device + i, 1), f(v), write(device + i, &v, 1);
}

int main(int argc, char** argv)
{
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    struct Kind { const char* name; std::function<void(const AaWaterArrays&, const AaSoluteArrays&)> spoil; };
    const auto wx = [](const AaWaterArrays& W, size_t w, const std::function<void(float4&)>& f) { change(W.wO, w, f), change(W.wH1, w, f), change(W.wH2, w, f); };
    const auto wv = [](const AaWaterArrays& W, size_t w, const std::function<void(float4&)>& f) { change(W.vO, w, f), change(W.vH1, w, f), change(W.vH2, w, f); };
    const std::vector<Kind> kinds = {
        { "atom-x-nan", [&](const AaWaterArrays&, const AaSoluteArrays& S) { change(S.xq, 5, [&](float4& p) { p.x = nan; }); } },
        { "atom-v-nan", [&](const AaWaterArrays&, const AaSoluteArrays& S) { change(S.vm, 5, [&](float4& p) { p.y = nan; }); } },
        { "atom-v-inf", [&](const AaWaterArrays&, const AaSoluteArrays& S) { change(S.vm, 5, [&](float4& p) { p.z = inf; }); } },
        { "atom-fast", [&](const AaWaterArrays&, const AaSoluteArrays& S) { change(S.vm, 5, [&](float4& p) { p.z = 1e5f; }); } },
        { "atom-far", [&](const AaWaterArrays&, const AaSoluteArrays& S) { change(S.xq, 5, [&](float4& p) { p.y = -3e9f; }); } },
        { "atom-on-atom", [&](const AaWaterArrays&, const AaSoluteArrays& S) { // the last one is far away in the chain or an ion
             float4 p;
             readBack(&p, S.xq, 1);
             change(S.xq, size_t(S.nSolute) - 1, [&](float4& q) { q.x = p.x, q.y = p.y, q.z = p.z; });
         } },
        { "water-x-nan", [&](const AaWaterArrays& W, const AaSoluteArrays&) { wx(W, 7, [&](float4& p) { p.y = nan; }); } },
        { "water-v-inf", [&](const AaWaterArrays& W, const AaSoluteArrays&) { wv(W, 7, [&](float4& p) { p.x = -inf; }); } },
        { "water-fast", [&](const AaWaterArrays& W, const AaSoluteArrays&) { wv(W, 7, [&](float4& p) { p.x = -1e5f; }); } },
        { "water-far", [&](const AaWaterArrays& W, const AaSoluteArrays&) { wx(W, 7, [&](float4& p) { p.z += 3e9f; }); } },
        { "water-on-water", [&](const AaWaterArrays& W, const AaSoluteArrays&) {
             float4 a[3];
             readBack(a, W.wO, 1), readBack(a + 1, W.wH1, 1), readBack(a + 2, W.wH2, 1);
             write(W.wO + W.nWaters - 1, a, 1), write(W.wH1 + W.nWaters - 1, a + 1, 1), write(W.wH2 + W.nWaters - 1, a + 2, 1);
         } },
        { "water-on-atom", [&](const AaWaterArrays& W, const AaSoluteArrays& S) {
             float4 p, o;
             readBack(&p, S.xq + 5, 1), readBack(&o, W.wO + 7, 1);
             wx(W, 7, [&](float4& q) { q.x += p.x - o.x + 0.01f, q.y += p.y - o.y, q.z += p.z - o.z; });
         } },
        { "all-in-one-place", [&](const AaWaterArrays& W, const AaSoluteArrays&) { // all waters within 0.1 nm
             const size_t        n = size_t(W.nWaters);
             std::vector<float4> x[3];
             float4* const       d[3] = { W.wO, W.wH1, W.wH2 };
             for (int k = 0; k < 3; ++k) x[k].resize(n), readBack(x[k].data(), d[k], n);
             for (size_t w = 0; w < n; ++w)
             {
                 const float4 o = x[0][w];
                 for (auto& a : x) a[w].x += 0.1f * float(w) / float(n) - o.x, a[w].y += 0.5f - o.y, a[w].z += 0.5f - o.z;
             }
             for (int k = 0; k < 3; ++k) write(d[k], x[k].data(), n);
         } },
        { "all-hot", [&](const AaWaterArrays& W, const AaSoluteArrays&) { // 100 times too fast, a run at 3 million K
             const size_t        n = size_t(W.nWaters);
             std::vector<float4> v(n);
             for (float4* d : { W.vO, W.vH1, W.vH2 })
             {
                 readBack(v.data(), d, n);
                 for (float4& u : v) u.x *= 100.0f, u.y *= 100.0f, u.z *= 100.0f;
                 write(d, v.data(), n);
             }
         } },
        { "nothing", [](const AaWaterArrays&, const AaSoluteArrays&) {} }, // has to go on to the end
    };
    if (argc < 3 || std::string(argv[2]) == "list")
    {
        for (const Kind& k : kinds) std::printf("%s\n", k.name);
        return argc < 3 ? 2 : 0;
    }
    const std::string what = argv[2];
    const int         most = argc > 3 ? std::atoi(argv[3]) : 120, before = 12;
    for (const Kind& k : kinds)
    {
        if (what != k.name) continue;
        AaSystem s = aaLoadTpr(argv[1]);
        aaPrepareStart(s);
        s.run.nsteps = before + most, s.run.nstenergy = 10, s.run.nstlog = 0;
        AaMd e;
        e.allocate(s, aaThisCard(), {});
        e.start();
        e.run(0, before);
        e.checkFlags();
        k.spoil(e.waters(), e.solute());
        const auto  t = std::chrono::steady_clock::now();
        std::string message;
        int         done = before;
        try
        {
            while (done < before + most)
            {
                const int to = std::min(done + 10, before + most);
                e.run(done, to);
                done = to;
                e.checkFlags();
            }
        }
        catch (const std::exception& x) { message = x.what(); }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        const bool   ok      = (what == "nothing") == message.empty();
        std::printf("%-17s %s after %d steps, %.2f s: %s\n%s\n", k.name, message.empty() ? "went on" : "stopped", done - before, seconds, message.c_str(), ok ? "PASS" : "FAIL");
        return !ok;
    }
    std::printf("there is no kind %s\nFAIL\n", what.c_str());
    return 1;
}
