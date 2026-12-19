// [OPUS] V72D-slim host-only unit test and kernel instantiation unit (S3-3-OPUS-01, 2026-12-18).
//
// Build (CUDA 11.4+, sm_86; src/tests/opus_v72d_slim_check.sh runs the full offline check), as one command:
//   nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler -Wall,-Wextra,-Werror -Xptxas=-v -Isrc
//        src/tests/test_opus_v72d_slim.cu -o test_opus_v72d_slim
// Run:
//   ./test_opus_v72d_slim --host-only     makes no CUDA API call at all (safe anywhere)
//   ./test_opus_v72d_slim --device-check  g4 only: checkInvDtBitwise through a one-thread probe, a 1-ULP rejection
//                                         and the capture refusal
// The unit also instantiates all 16 slim kernels plus the V72D tri-early and frozen V72 references, so ptxas -v and
// cuobjdump --dump-sass on this binary give the register/spill table and the load-placement evidence.
#include "opus_bonded_v72.cuh" // frozen V72 (9e731969...), installed as "opus_bonded.cuh" in the GROMACS tree
#include "neon_bonded_v72d.cuh" // frozen V72D (70813224...): layout and SASS reference only
#include "opus_bonded_v72d_slim.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <type_traits>

using namespace gmx5x::opus_bonded;

// Kernel ABI: the slim parameter block is laid out exactly like V72D's.
static_assert(std::is_standard_layout<v72d_slim::V72dSlimArgs>::value, "V72dSlimArgs must be standard layout");
static_assert(std::is_trivially_copyable<v72d_slim::V72dSlimArgs>::value, "V72dSlimArgs must be trivially copyable");
static_assert(sizeof(v72d_slim::V72dSlimArgs) == sizeof(v72d::V72dArgs), "size differs from V72dArgs");
static_assert(alignof(v72d_slim::V72dSlimArgs) == alignof(v72d::V72dArgs), "alignment differs from V72dArgs");
static_assert(offsetof(v72d_slim::V72dSlimArgs, base) == offsetof(v72d::V72dArgs, base), "base offset differs");
static_assert(offsetof(v72d_slim::V72dSlimArgs, invDt) == offsetof(v72d::V72dArgs, invDt), "invDt offset differs");
static_assert(!v72d_slim::c_hoistRefreshVDefault, "tri-early must stay the default arm");

// Every slim kernel, then the references the SASS comparison needs.
void* g_slimKernels[] = {
    reinterpret_cast<void*>(&v72d_slim::constrainedUpdateTriV72dSlimKernel<false, false, false, false>),
    reinterpret_cast<void*>(&v72d_slim::constrainedUpdateTriV72dSlimKernel<true, false, false, false>),
    reinterpret_cast<void*>(&v72d_slim::constrainedUpdateTriV72dSlimKernel<false, true, false, false>),
    reinterpret_cast<void*>(&v72d_slim::constrainedUpdateTriV72dSlimKernel<true, true, false, false>),
    reinterpret_cast<void*>(&v72d_slim::constrainedUpdateTriV72dSlimKernel<false, false, true, false>),
    reinterpret_cast<void*>(&v72d_slim::constrainedUpdateTriV72dSlimKernel<true, false, true, false>),
    reinterpret_cast<void*>(&v72d_slim::constrainedUpdateTriV72dSlimKernel<false, true, true, false>),
    reinterpret_cast<void*>(&v72d_slim::constrainedUpdateTriV72dSlimKernel<true, true, true, false>),
    reinterpret_cast<void*>(&v72d_slim::constrainedUpdateTriV72dSlimKernel<false, false, false, true>),
    reinterpret_cast<void*>(&v72d_slim::constrainedUpdateTriV72dSlimKernel<true, false, false, true>),
    reinterpret_cast<void*>(&v72d_slim::constrainedUpdateTriV72dSlimKernel<false, true, false, true>),
    reinterpret_cast<void*>(&v72d_slim::constrainedUpdateTriV72dSlimKernel<true, true, false, true>),
    reinterpret_cast<void*>(&v72d_slim::constrainedUpdateTriV72dSlimKernel<false, false, true, true>),
    reinterpret_cast<void*>(&v72d_slim::constrainedUpdateTriV72dSlimKernel<true, false, true, true>),
    reinterpret_cast<void*>(&v72d_slim::constrainedUpdateTriV72dSlimKernel<false, true, true, true>),
    reinterpret_cast<void*>(&v72d_slim::constrainedUpdateTriV72dSlimKernel<true, true, true, true>),
};
void* g_referenceKernels[] = {
    reinterpret_cast<void*>(&v72d::constrainedUpdateTriV72dKernel<false, false, false, false, true>),
    reinterpret_cast<void*>(&v72d::constrainedUpdateTriV72dKernel<true, false, false, false, true>),
    reinterpret_cast<void*>(&v72d::constrainedUpdateTriV72dKernel<false, true, false, false, true>),
    reinterpret_cast<void*>(&v72d::constrainedUpdateTriV72dKernel<true, true, false, false, true>),
    reinterpret_cast<void*>(&v72d::constrainedUpdateTriV72dKernel<false, false, true, false, true>),
    reinterpret_cast<void*>(&v72d::constrainedUpdateTriV72dKernel<true, false, true, false, true>),
    reinterpret_cast<void*>(&v72d::constrainedUpdateTriV72dKernel<false, true, true, false, true>),
    reinterpret_cast<void*>(&v72d::constrainedUpdateTriV72dKernel<true, true, true, false, true>),
    reinterpret_cast<void*>(&v72::constrainedUpdateTriV72Kernel<false, false, false>),
    reinterpret_cast<void*>(&v72::constrainedUpdateTriV72Kernel<false, true, false>),
};
// The launcher instantiates the same 16 kernels; keep its address so the unit also checks it compiles.
bool (*g_tryLaunch)(const gmx5x::CgStep&, const gmx5x::StepFlags&, const gmx5x::CgBondedTopology*, cudaStream_t, bool,
                    v72d_slim::SlimCounters*) = &v72d_slim::tryLaunch;

namespace
{
int g_failures = 0;

void check(bool ok, const char* what)
{
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
    g_failures += ok ? 0 : 1;
}

float nextUp(float x)
{
    return std::nextafter(x, std::numeric_limits<float>::infinity());
}

float nextDown(float x)
{
    return std::nextafter(x, -std::numeric_limits<float>::infinity());
}

// q = 53 >= 2p + 2 = 50, so rounding 1/dt to double and then to float is the correctly rounded float reciprocal
// (double rounding is innocuous for division at these precisions): the value IEEE 1.0F / dt and the device's
// __fdiv_rn(1.0F, dt) must both produce.
float correctlyRoundedInverse(float dt)
{
    return static_cast<float>(1.0 / static_cast<double>(dt));
}

// Host replica of frozen V72's __device__ vsiteVelocityStep, counting dereferences.
bool hostVsiteVelocityStep(const std::int64_t* epochStartStep, int offset, int& derefs)
{
    if (epochStartStep == nullptr)
    {
        return true;
    }
    ++derefs;
    return ((*epochStartStep + offset) % gmx5x::c_vsiteVelocityInterval) == 0;
}

void testHostReciprocal()
{
    const float named[] = { 0.02F, 0.002F, 0.005F, 0.01F, 0.015F, 0.025F, 0.03F, 0.04F, 0.001F, 0.5F, 1.0F, 3.0F };
    int         bad     = 0;
    for (float dt : named)
    {
        bad += v72d_slim::floatBits(v72d_slim::makeInvDt(dt)) != v72d_slim::floatBits(correctlyRoundedInverse(dt));
    }
    // 2,001 neighbours of A's dt = 0.02F, then 1,000,000 seeded random dt in [1e-4, 1).
    float dt = 0.02F;
    for (int i = 0; i < 1000; i++)
    {
        dt = nextDown(dt);
    }
    for (int i = 0; i <= 2000; i++, dt = nextUp(dt))
    {
        bad += v72d_slim::floatBits(v72d_slim::makeInvDt(dt)) != v72d_slim::floatBits(correctlyRoundedInverse(dt));
    }
    std::mt19937                          rng(810456U);
    std::uniform_real_distribution<float> pick(1e-4F, 1.0F);
    for (int i = 0; i < 1000000; i++)
    {
        const float r = pick(rng);
        bad += v72d_slim::floatBits(v72d_slim::makeInvDt(r)) != v72d_slim::floatBits(correctlyRoundedInverse(r));
    }
    std::printf("      makeInvDt(0.02F) = %a (bits 0x%08x); mismatches vs correctly rounded: %d of 1,002,013\n",
                static_cast<double>(v72d_slim::makeInvDt(0.02F)),
                static_cast<unsigned>(v72d_slim::floatBits(v72d_slim::makeInvDt(0.02F))), bad);
    check(bad == 0, "T1 host makeInvDt is the correctly rounded IEEE reciprocal (12 named dt, 2,001 around 0.02F, 1e6 random)");
}

void testCompareAndValidate()
{
    const float dt  = 0.02F;
    const float inv = v72d_slim::makeInvDt(dt);
    std::string err;
    check(v72d_slim::compareInvDtBits(dt, inv, correctlyRoundedInverse(dt), &err) && err.empty(),
          "T2a compareInvDtBits accepts equal bits");
    err.clear();
    const bool up = v72d_slim::compareInvDtBits(dt, nextUp(inv), inv, &err);
    std::printf("      1-ULP-up message: %s\n", err.c_str());
    check(!up && err.find("host invDt bits") != std::string::npos, "T2b rejects host invDt 1 ULP above the device value");
    err.clear();
    check(!v72d_slim::compareInvDtBits(dt, nextDown(inv), inv, &err) && !err.empty(),
          "T2c rejects host invDt 1 ULP below the device value");
    err.clear();
    check(!v72d_slim::compareInvDtBits(dt, inv, std::numeric_limits<float>::quiet_NaN(), &err) && !err.empty(),
          "T2d rejects a NaN device value");

    const float badDt[] = { 0.0F, -0.0F, -0.02F, std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity() };
    int         okDt    = 0;
    for (float d : badDt)
    {
        err.clear();
        okDt += !v72d_slim::validateDtInvDt(d, 1.0F, &err) && err.find("dt") != std::string::npos;
    }
    check(okDt == 6, "T2e validateDtInvDt rejects dt = +0, -0, -0.02, NaN, +inf, -inf");
    const float badInv[] = { std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                             -std::numeric_limits<float>::infinity() };
    int         okInv    = 0;
    for (float i : badInv)
    {
        err.clear();
        okInv += !v72d_slim::validateDtInvDt(dt, i, &err) && err.find("invDt") != std::string::npos;
    }
    check(okInv == 3, "T2f validateDtInvDt rejects invDt = NaN, +inf, -inf");
    // checkInvDtBitwise validates before its first CUDA call, so invalid input returns here without touching CUDA:
    // the message must be the validation message, never the device-probe one.
    int early = 0;
    for (float d : badDt)
    {
        err.clear();
        early += !v72d_slim::checkInvDtBitwise(d, 1.0F, nullptr, &err)
                 && err.find("must be finite") != std::string::npos && err.find("probe") == std::string::npos;
    }
    err.clear();
    early += !v72d_slim::checkInvDtBitwise(dt, std::numeric_limits<float>::infinity(), nullptr, &err)
             && err.find("must be finite") != std::string::npos && err.find("probe") == std::string::npos;
    check(early == 7, "T2g checkInvDtBitwise rejects invalid dt/invDt with the validation message, before any CUDA call");
}

void testRefreshGate()
{
    const std::int64_t starts[] = { 0, 1, 24, 25, 975, 999, 1000, 1001, 24975, 1000000, 1999999, 4000000000000LL };
    int                cases    = 0;
    int                mismatch = 0;
    int                derefsWhenOff = 0;
    for (int doConstruct = 0; doConstruct < 2; doConstruct++)
    {
        for (int s = -1; s < int(sizeof(starts) / sizeof(starts[0])); s++)
        {
            const std::int64_t* p = s < 0 ? nullptr : &starts[s];
            for (int offset = 1; offset <= 2001; offset++)
            {
                // V72D tri-early: the predicate is read inside `if (u.doConstruct)`.
                int  derefsDeferred = 0;
                bool deferred       = false;
                if (doConstruct != 0)
                {
                    deferred = hostVsiteVelocityStep(p, offset, derefsDeferred);
                }
                // HOIST_REFRESH_V: refreshV = doConstruct && vsiteVelocityStep(...) in stage 1, used in the same branch.
                int        derefsHoisted = 0;
                const bool hoisted       = doConstruct != 0 && hostVsiteVelocityStep(p, offset, derefsHoisted);
                const bool usedHoisted   = doConstruct != 0 ? hoisted : false;
                mismatch += deferred != usedHoisted;
                derefsWhenOff += doConstruct == 0 ? derefsHoisted : 0;
                cases++;
            }
        }
    }
    std::printf("      %d gate cases, %d mismatches, %d dereferences with doConstruct == 0\n", cases, mismatch,
                derefsWhenOff);
    check(mismatch == 0 && derefsWhenOff == 0,
          "T3 refreshV gate parity: hoisted vs V72D in-branch predicate, no read when doConstruct == 0");
}

void testKeyAndLabels()
{
    int bad = 0;
    for (int bits = 0; bits < 8; bits++)
    {
        gmx5x::StepFlags f{};
        f.doTC      = (bits & 1) != 0;
        f.bCalcVir  = (bits & 2) != 0;
        f.bCalcEner = (bits & 4) != 0;
        // V72D tryLaunch's key formula.
        const int expected = int(f.doTC) | (int(f.bCalcVir) << 1) | (int(f.bCalcEner) << 2);
        bad += v72d_slim::updateKey(f) != expected || expected != bits;
    }
    check(bad == 0, "T4 updateKey matches V72D's kernel key for all 8 doTC/bCalcVir/bCalcEner combinations");

    const v72d_slim::SlimCounters zero{};
    check(std::strcmp(v72d_slim::modeName(false), "tri-early") == 0
                  && std::strcmp(v72d_slim::modeName(true), "tri-early-hoist") == 0 && zero.triEarly == 0
                  && zero.triHoist == 0,
          "T5a modeName labels and zero-initialised SlimCounters");
    check(!v72d_slim::active(nullptr) && !v72d_slim::c_hoistRefreshVDefault,
          "T5b active(nullptr) is false and the hoistRefreshV default is false");
    std::printf("      sizeof(V72dSlimArgs) = %zu, offsetof(invDt) = %zu (V72dArgs: %zu, %zu); kernels %zu + %zu\n",
                sizeof(v72d_slim::V72dSlimArgs), offsetof(v72d_slim::V72dSlimArgs, invDt), sizeof(v72d::V72dArgs),
                offsetof(v72d::V72dArgs, invDt), sizeof(g_slimKernels) / sizeof(g_slimKernels[0]),
                sizeof(g_referenceKernels) / sizeof(g_referenceKernels[0]));
    check(g_tryLaunch != nullptr, "T5c tryLaunch instantiates (16 slim kernels)");
}

void deviceCheck()
{
    const float dt  = 0.02F;
    const float inv = v72d_slim::makeInvDt(dt);
    std::string err;
    const bool  ok = v72d_slim::checkInvDtBitwise(dt, inv, nullptr, &err);
    std::printf("      dt bits 0x%08x, invDt bits 0x%08x: %s\n", static_cast<unsigned>(v72d_slim::floatBits(dt)),
                static_cast<unsigned>(v72d_slim::floatBits(inv)), ok ? "match" : err.c_str());
    check(ok, "D1 checkInvDtBitwise(0.02F, makeInvDt(0.02F)) matches the device __fdiv_rn");
    err.clear();
    check(!v72d_slim::checkInvDtBitwise(dt, nextUp(inv), nullptr, &err) && err.find("device") != std::string::npos,
          "D2 checkInvDtBitwise rejects a 1-ULP host error against the device value");

    cudaStream_t s = nullptr;
    cudaGraph_t  graph = nullptr;
    bool         refused = false;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess
        && cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess)
    {
        err.clear();
        refused = !v72d_slim::checkInvDtBitwise(dt, inv, s, &err) && err.find("capture") != std::string::npos;
        refused = (cudaStreamEndCapture(s, &graph) == cudaSuccess) && refused;
    }
    if (graph != nullptr)
    {
        cudaGraphDestroy(graph);
    }
    if (s != nullptr)
    {
        cudaStreamDestroy(s);
    }
    check(refused, "D3 checkInvDtBitwise refuses to run while its stream is capturing");
}
} // namespace

int main(int argc, char** argv)
{
    const bool hostOnly    = argc == 2 && std::strcmp(argv[1], "--host-only") == 0;
    const bool deviceTests = argc == 2 && std::strcmp(argv[1], "--device-check") == 0;
    if (!hostOnly && !deviceTests)
    {
        std::fprintf(stderr, "usage: %s --host-only | --device-check\n", argv[0]);
        return 2;
    }
    if (hostOnly)
    {
        testHostReciprocal();
        testCompareAndValidate();
        testRefreshGate();
        testKeyAndLabels();
    }
    else
    {
        deviceCheck();
    }
    std::printf("%s: %d failure(s)\n", g_failures == 0 ? "ALL PASS" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
