// VERA (0.3) M2 C-rescale device check, VM only (never run locally): aaPcoupleKernel + aaPcoupleScaleKernel against
// the host aaPcoupleStep (src/tests/test_aa_integrator.py checks it against the lab's stock-exact updateCRescale).
// mu and baros_integral may differ by float ULPs (device vs host libm inside NormalDist<float>); the scaling of every
// coordinate and velocity is compared bitwise against x*mu_dev, v*(1/mu_dev). One JSON line per case; exit 0 iff pass.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../aa_integrator.cuh"

using namespace gmx5x::aa;

#define CK(call)                                                                               \
    do                                                                                         \
    {                                                                                          \
        const cudaError_t e_ = (call);                                                         \
        if (e_ != cudaSuccess)                                                                 \
        {                                                                                      \
            std::printf("{\"error\": \"%s at line %d\"}\n", cudaGetErrorString(e_), __LINE__); \
            std::exit(3);                                                                      \
        }                                                                                      \
    } while (0)

template<typename T>
T* dcopy(const std::vector<T>& h)
{
    T* d = nullptr;
    CK(cudaMalloc(&d, h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template<typename T>
std::vector<T> hcopy(const T* d, size_t n)
{
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

static bool sameScaled(const std::vector<float4>& before, const std::vector<float4>& after, float3 s)
{
    for (size_t i = 0; i < before.size(); ++i)
    {
        const float4 b = before[i], a = after[i];
        if (a.x != b.x * s.x || a.y != b.y * s.y || a.z != b.z * s.z || std::memcmp(&a.w, &b.w, sizeof(float)) != 0)
        {
            return false;
        }
    }
    return true;
}

static bool runCase(int doPC, double targetBar, uint64_t seed)
{
    const int   nw = 1000, ns = 35;
    const float L  = 6.0F;
    gmx5x::CouplingParams p{};
    p.ngtc = 1; p.nsttcouple = 100; p.dt = 0.002; p.nrdf[0] = 42188; p.refT[0] = 300; p.tauT[0] = 1;
    p.ldSeed = 810456; p.pcoupleType = gmx5x::PCoupleType::Isotropic; p.nstpcouple = 100; p.tauP = 5;
    p.ensembleRefT = 300;
    for (int d = 0; d < 3; ++d)
    {
        p.refP[d]     = 1.0;
        p.compress[d] = 4.5e-5;
    }
    gmx5x::CouplingState cs;
    std::memset(&cs, 0, sizeof(cs));
    gmx5x::initCouplingState(cs, L, L, L, 1, 0);
    for (int k = 0; k < 3; ++k)
    {
        cs.ekinh[0][k]    = 26000.0;
        cs.ekinhOld[0][k] = 26100.0;
    }
    cs.currentStep = 100;
    const double V = double(L) * L * L, ek = 26050.0, xi = ek - targetBar * V / (2.0 * gmx5x::c_presfac);
    AaAccumulators acc;
    std::memset(&acc, 0, sizeof(acc));
    for (int k = 0; k < 3; ++k)
    {
        acc.virialForce[k]      = 0.75 * xi;
        acc.virialPme[k]        = 0.20 * xi;
        acc.virialConstraint[k] = 0.05 * xi;
    }
    AaStepFlags fl{};
    fl.doPC = int8_t(doPC);
    fl.calcVir = 1;
    fl.needKE  = 1;
    std::mt19937_64                  rng(seed);
    std::uniform_real_distribution<float> u(0.0F, L), uv(-2.0F, 2.0F);
    auto rnd4 = [&](float w, bool vel) {
        return vel ? make_float4(uv(rng), uv(rng), uv(rng), w) : make_float4(u(rng), u(rng), u(rng), w);
    };
    std::vector<float4> wO(nw), wH1(nw), wH2(nw), vO(nw), vH1(nw), vH2(nw), xq(ns), vm(ns);
    for (int i = 0; i < nw; ++i)
    {
        wO[size_t(i)] = rnd4(-0.834F, false); wH1[size_t(i)] = rnd4(0.417F, false); wH2[size_t(i)] = rnd4(0.417F, false);
        vO[size_t(i)] = rnd4(0.F, true); vH1[size_t(i)] = rnd4(0.F, true); vH2[size_t(i)] = rnd4(0.F, true);
    }
    for (int i = 0; i < ns; ++i)
    {
        xq[size_t(i)] = rnd4(0.1F * float(i % 7) - 0.3F, false);
        vm[size_t(i)] = rnd4(1.0F / (1.0F + float(i % 12)), true);
    }
    AaWaterArrays W{};
    W.nWaters = nw;
    W.wO = dcopy(wO); W.wH1 = dcopy(wH1); W.wH2 = dcopy(wH2); W.vO = dcopy(vO); W.vH1 = dcopy(vH1); W.vH2 = dcopy(vH2);
    AaSoluteArrays S{};
    S.nSolute = ns;
    S.xq = dcopy(xq);
    S.vm = dcopy(vm);
    AaBoxState hb = makeAaBoxState(L, L, L);
    auto* dP   = dcopy(std::vector<gmx5x::CouplingParams>{ p });
    auto* dCs  = dcopy(std::vector<gmx5x::CouplingState>{ cs });
    auto* dAcc = dcopy(std::vector<AaAccumulators>{ acc });
    AaFlagsTable flagsTable;  // every slot = fl
    flagsTable.slots.assign(4, fl);
    auto* dFl  = dcopy(flagsTable.deviceImage());
    auto* dBox = dcopy(std::vector<AaBoxState>{ hb });
    aaPcoupleKernel<<<1, 32>>>(dP, dCs, dFl, 100, dAcc, dBox);
    aaPcoupleScaleKernel<128><<<(nw + ns + 127) / 128, 128>>>(W, S, dCs, dFl, 100);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    const gmx5x::CouplingState dcs = hcopy(dCs, 1)[0];
    const AaBoxState           db  = hcopy(dBox, 1)[0];
    // host reference
    gmx5x::CouplingState hcs = cs;
    double fv[6], sv[6];
    for (int k = 0; k < 6; ++k)
    {
        fv[k] = acc.virialForce[k] + acc.virialPme[k];
        sv[k] = acc.virialConstraint[k];
    }
    AaBoxState hbox = hb;
    const bool changed = aaPcoupleStep(p, hcs, doPC != 0, fv, sv, hbox);
    const float3 mu = doPC ? make_float3(dcs.mu[0], dcs.mu[1], dcs.mu[2]) : make_float3(1.F, 1.F, 1.F);
    const float3 im = make_float3(1.0F / mu.x, 1.0F / mu.y, 1.0F / mu.z);
    bool scaled = sameScaled(wO, hcopy(W.wO, nw), mu) && sameScaled(wH1, hcopy(W.wH1, nw), mu) &&
                  sameScaled(wH2, hcopy(W.wH2, nw), mu) && sameScaled(vO, hcopy(W.vO, nw), im) &&
                  sameScaled(vH1, hcopy(W.vH1, nw), im) && sameScaled(vH2, hcopy(W.vH2, nw), im) &&
                  sameScaled(xq, hcopy(S.xq, ns), mu) && sameScaled(vm, hcopy(S.vm, ns), im);
    const double dmu   = std::fabs(double(dcs.mu[0]) - double(hcs.mu[0]));
    const double dbar  = std::fabs(dcs.barosIntegral - hcs.barosIntegral);
    const bool   boxOk = db.box.x == mu.x * L && db.invBox.x == 1.0F / db.box.x && dcs.box[0] == double(db.box.x) &&
                       dcs.lastBox[0] == double(L);
    const bool ok = scaled && boxOk && changed == (doPC != 0) && dmu <= 2.5e-7 * double(hcs.mu[0]) &&
                    dbar <= 1e-6 * (std::fabs(hcs.barosIntegral) + 1.0) && (!doPC || (mu.x > 1.0F) == (targetBar > 1.0));
    std::printf("{\"doPC\": %d, \"target_bar\": %.1f, \"mu_device\": %.9g, \"mu_host\": %.9g, \"baros_device\": %.17g, "
                "\"baros_host\": %.17g, \"box_device\": %.9g, \"scaled_bitwise\": %s, \"box_ok\": %s, \"pass\": %s}\n",
                doPC, targetBar, double(dcs.mu[0]), double(hcs.mu[0]), dcs.barosIntegral, hcs.barosIntegral,
                double(db.box.x), scaled ? "true" : "false", boxOk ? "true" : "false", ok ? "true" : "false");
    cudaFree(W.wO); cudaFree(W.wH1); cudaFree(W.wH2); cudaFree(W.vO); cudaFree(W.vH1); cudaFree(W.vH2);
    cudaFree(S.xq); cudaFree(S.vm); cudaFree(dP); cudaFree(dCs); cudaFree(dAcc); cudaFree(dFl); cudaFree(dBox);
    return ok;
}

int main()
{
    bool ok = true;
    ok      = runCase(0, 5000.0, 1) && ok;   // not a barostat step: nothing scaled, lastbox saved
    ok      = runCase(1, 5000.0, 2) && ok;   // compressed: expands
    ok      = runCase(1, -5000.0, 3) && ok;  // stretched: contracts
    return ok ? 0 : 1;
}
