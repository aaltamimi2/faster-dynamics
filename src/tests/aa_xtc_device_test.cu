// VERA (0.3) K7 device check, VM only (never run locally): AaXtcStager copies x,y,z of xq[0, nSolute) and the
// AaBoxState bitwise into its pinned slots (strided cudaMemcpy2DAsync on a stream), slot by slot, and the frame
// written from a slot equals the frame written from the host copy. One JSON line; exit 0 iff it passes.
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../aa_xtc_io.hpp"

using namespace gmx5x::aa;

int main()
{
    const int          ns = 35, slots = 3;
    std::mt19937       rng(7);
    std::uniform_real_distribution<float> u(-1.0F, 7.0F);
    cudaStream_t       s;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess)
    {
        std::printf("{\"error\": \"stream\"}\n");
        return 3;
    }
    float4*     d_xq  = nullptr;
    AaBoxState* d_box = nullptr;
    cudaMalloc(&d_xq, sizeof(float4) * ns);
    cudaMalloc(&d_box, sizeof(AaBoxState));
    AaXtcStager stg;
    stg.init(ns, slots);
    bool                            ok = true;
    std::vector<std::vector<float4>> hx(slots, std::vector<float4>(ns));
    std::vector<AaBoxState>          hb(slots);
    for (int k = 0; k < slots; k++)  // three frames in flight before any wait
    {
        for (auto& a : hx[size_t(k)])
        {
            a = make_float4(u(rng), u(rng), u(rng), 0.25F * float(k) - 0.4F);
        }
        hb[size_t(k)] = makeAaBoxState(5.99334F + 0.001F * float(k), 5.99334F, 5.99334F - 0.001F * float(k));
        cudaMemcpyAsync(d_xq, hx[size_t(k)].data(), sizeof(float4) * ns, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(d_box, &hb[size_t(k)], sizeof(AaBoxState), cudaMemcpyHostToDevice, s);
        stg.enqueue(k, d_xq, d_box, s);
    }
    std::vector<unsigned char> fa, fb;
    std::vector<int>           wa, wb;
    xtc_detail::BitBuf         ba, bb;
    for (int k = 0; k < slots; k++)
    {
        stg.wait(k);
        std::vector<float> ref(3 * size_t(ns));
        for (int i = 0; i < ns; i++)
        {
            ref[size_t(3 * i)]     = hx[size_t(k)][size_t(i)].x;
            ref[size_t(3 * i + 1)] = hx[size_t(k)][size_t(i)].y;
            ref[size_t(3 * i + 2)] = hx[size_t(k)][size_t(i)].z;
        }
        ok = ok && std::memcmp(stg.x(k), ref.data(), sizeof(float) * ref.size()) == 0;
        ok = ok && std::memcmp(&stg.box(k), &hb[size_t(k)], sizeof(AaBoxState)) == 0;
        const AaBoxState& b      = stg.box(k);
        const float       box[9] = { b.box.x, 0, 0, 0, b.box.y, 0, 0, 0, b.box.z };
        fa.clear();
        fb.clear();
        aaXtcEncodeFrame(1000 * k, aaXtcTime(0.0, 1000 * k, 0.002), box, stg.x(k), ns, 1000.0F, fa, wa, ba);
        aaXtcEncodeFrame(1000 * k, aaXtcTime(0.0, 1000 * k, 0.002), box, ref.data(), ns, 1000.0F, fb, wb, bb);
        ok = ok && fa == fb && !fa.empty();
    }
    const cudaError_t e = cudaGetLastError();
    std::printf("{\"slots\": %d, \"natoms\": %d, \"cuda\": \"%s\", \"pass\": %s}\n", slots, ns, cudaGetErrorString(e),
                (ok && e == cudaSuccess) ? "true" : "false");
    stg.destroy();
    cudaFree(d_xq);
    cudaFree(d_box);
    cudaStreamDestroy(s);
    return (ok && e == cudaSuccess) ? 0 : 1;
}
