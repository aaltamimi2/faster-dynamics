// Integrated sparse-charge Ewald plan lifecycle and launch wrapper (System C+).
//
// Separate top-level header including both src/neon_sparse_ewald.cuh (gather, real-space,
// CSR exclusions, energy split finalize) and src/opus_ewald_recip.cuh (3-kernel factored
// reciprocal-space sum) to avoid circular includes.
//
// Implements the exact agreed ASTRA CgEwaldInput / CgStep ABI in namespace gmx5x:
//   void* createSparseEwaldPlan(const CgEwaldInput& e, const double* initBox, cudaStream_t stream);
//   void  destroySparseEwaldPlan(void* plan) noexcept;
//   void  launchSparseEwald(const CgStep& s, const StepFlags& f, const CgEwaldInput& e, cudaStream_t stream);
//
// Compile WITHOUT -use_fast_math. Gated strictly behind __CUDACC__ && GMX5X_EWALD.
// Owner lock in BOARD.md: src/neon_* ([NEON], 2026-12-17).

#ifndef GMX5X_NEON_EWALD_PLAN_CUH
#define GMX5X_NEON_EWALD_PLAN_CUH

#if defined(__CUDACC__) && defined(GMX5X_EWALD)

#    include "astra_ewald.cuh"
#    include "astra_step.cuh"
#    include "neon_sparse_ewald.cuh"
#    include "opus_ewald_recip.cuh"

#    include <algorithm>
#    include <cmath>
#    include <cstdio>
#    include <cstdlib>
#    include <cuda_runtime.h>
#    include <new>

namespace gmx5x
{

struct SparseEwaldPlanInfo
{
    int    numCharged       = 0;
    int    numExclDirected  = 0;
    double alpha            = 0.0;
    double rcElec           = 0.0;
    double mMax             = 0.0;
    double margin           = 0.0;
    int    numKValid        = 0;
    int    numK             = 0;
    int    numCols          = 0;
    int    nzMax            = 0;
    int    splitJ           = 4;
    int    recipSplitBlocks = 4;
};

namespace ewald
{

constexpr double c_defaultEwaldTol    = 1e-6;
constexpr double c_defaultEwaldRcFrac = 0.45;
constexpr double c_defaultEwaldMargin = 0.03;
constexpr int    c_defaultSplitJ      = 4;
constexpr int    c_defaultRecipSplit  = 4;
constexpr int    c_defaultGatherBlock = 64;

struct SparseEwaldPlan
{
    SparseEwaldParams params{};
    RecipPlan         recip{};
    int               splitJ              = c_defaultSplitJ;
    int               gatherBlock         = c_defaultGatherBlock;
    bool              forceRemapEveryStep = false;
    bool              slotsPopulated      = false;
    int               numExclDirected     = 0;
    int*              dSlotOfCharged      = nullptr; // [M]
    uint4*            dU32Q               = nullptr; // [M]
    double*           dScratchEner        = nullptr; // [c_numScratchEner]
};

inline int readEnvSplit(const char* name, int defVal, int minVal, int maxVal)
{
    const char* s = std::getenv(name);
    if (s == nullptr || *s == '\0')
    {
        return defVal;
    }
    char*      end = nullptr;
    const long v   = std::strtol(s, &end, 10);
    if (end == s || *end != '\0')
    {
        return defVal;
    }
    return static_cast<int>(std::max<long>(minVal, std::min<long>(maxVal, v)));
}

template<bool CalcEner, bool CalcVir, bool TraceOnly>
inline void dispatchSparseEwald(const SparseEwaldPlan& p,
                                const CgStep&          s,
                                const CgEwaldInput&    e,
                                cudaStream_t           stream)
{
    const int  m = p.params.numCharged;
    const dim3 realBlock(32, 4);
    const dim3 realGrid((m + 31) / 32, p.splitJ);
    ewaldRealSpaceKernel<CalcVir, TraceOnly, CalcEner, CalcEner, false><<<realGrid, realBlock, 0, stream>>>(
            p.params, p.dU32Q, p.dSlotOfCharged, s.box, s.slots.f, s.forceVir6, p.dScratchEner, s.failure);

    if (e.nExcl > 0 && e.exclStart != nullptr && e.exclAtoms != nullptr)
    {
        const int exclBlocks = (m + 255) / 256;
        ewaldExclusionsCsrKernel<CalcVir, TraceOnly, CalcEner, CalcEner, false><<<exclBlocks, 256, 0, stream>>>(
                p.params, e.exclStart, e.exclAtoms, p.dU32Q, p.dSlotOfCharged, s.box, s.slots.f, s.forceVir6,
                p.dScratchEner, s.failure);
    }

    launchRecip<CalcEner, CalcVir, TraceOnly, false>(p.recip,
                                                     p.dU32Q,
                                                     s.box,
                                                     p.dSlotOfCharged,
                                                     s.slots.f,
                                                     p.dScratchEner,
                                                     s.forceVir6,
                                                     s.failure,
                                                     stream);

    if constexpr (CalcEner)
    {
        finalizeSparseEwaldEnergyKernel<true><<<1, 1, 0, stream>>>(p.params, p.dScratchEner, s.potTerms6, s.failure);
    }
}

} // namespace ewald

inline void destroySparseEwaldPlan(void* plan) noexcept
{
    if (plan == nullptr)
    {
        return;
    }
    auto* p = static_cast<ewald::SparseEwaldPlan*>(plan);
    ewald::destroyRecipPlan(&p->recip);
    if (p->dSlotOfCharged != nullptr) (void)cudaFree(p->dSlotOfCharged);
    if (p->dU32Q != nullptr) (void)cudaFree(p->dU32Q);
    if (p->dScratchEner != nullptr) (void)cudaFree(p->dScratchEner);
    delete p;
}

// Allocate persistent device scratch and frozen integer k-set once before graph capture.
// initBox[3] is the host orthorhombic box diagonal in nm. Synchronizes `stream` once on
// setup so caller-owned initBox may be stack-allocated and initial zeroing is complete
// before graph capture begins. Returns nullptr (with zero leaked allocations) on error.
inline void* createSparseEwaldPlan(const CgEwaldInput& e, const double* initBox, cudaStream_t stream)
{
    if (e.nCharged <= 0 || initBox == nullptr || e.chargedOrig == nullptr || e.chargedQ == nullptr
        || e.exclStart == nullptr || (e.nExcl < 0) || (e.nExcl > 0 && e.exclAtoms == nullptr)
        || !(e.epsfac > 0.0 && std::isfinite(e.epsfac)) || !(e.sumQ2 >= 0.0 && std::isfinite(e.sumQ2))
        || !(e.betaStock >= 0.0 && std::isfinite(e.betaStock)) || !(e.rcStock >= 0.0 && std::isfinite(e.rcStock))
        || !std::isfinite(e.shiftStock))
    {
        return nullptr;
    }
    for (int d = 0; d < 3; ++d)
    {
        if (!(initBox[d] > 0.0 && std::isfinite(initBox[d])))
        {
            return nullptr;
        }
    }
    const double lMin = std::min(initBox[0], std::min(initBox[1], initBox[2]));
    const ewald::RecipParams rp = ewald::chooseRecipParams(
            lMin, ewald::c_defaultEwaldTol, ewald::c_defaultEwaldRcFrac, ewald::c_defaultEwaldMargin);
    if (!(rp.alpha > 0.0 && rp.rcElec > 0.0 && rp.rcElec < 0.5 * lMin && rp.mMax > 0.0))
    {
        return nullptr;
    }

    auto* p = new (std::nothrow) ewald::SparseEwaldPlan{};
    if (p == nullptr)
    {
        return nullptr;
    }
    p->splitJ              = ewald::readEnvSplit("GMX5X_EWALD_SPLITJ", ewald::c_defaultSplitJ, 1, 16);
    const int rSplit       = ewald::readEnvSplit("GMX5X_EWALD_RECIP_SPLIT", ewald::c_defaultRecipSplit, 1, 16);
    const int rawGatherBlk = ewald::readEnvSplit("GMX5X_EWALD_GATHER_BLOCK", ewald::c_defaultGatherBlock, 32, 256);
    p->gatherBlock         = std::max(32, (rawGatherBlk / 32) * 32);
    p->forceRemapEveryStep = (ewald::readEnvSplit("GMX5X_EWALD_GATHER_REMAP_ALL", 0, 0, 1) != 0);
    p->slotsPopulated      = false;
    p->numExclDirected     = e.nExcl;

    p->params.numCharged = e.nCharged;
    p->params.numExcl    = e.nExcl / 2;
    p->params.ke         = e.epsfac;
    p->params.alpha      = rp.alpha;
    p->params.rcElec     = rp.rcElec;
    p->params.betaStock  = e.betaStock;
    p->params.rcStock    = e.rcStock;
    p->params.shiftStock = e.shiftStock;
    p->params.sumQ2      = e.sumQ2;

    cudaError_t err = ewald::createRecipPlan(&p->recip, e.nCharged, e.epsfac, rp, initBox, rSplit);
    if (err != cudaSuccess || (p->recip.forceSmemBytes + 16U) > 48U * 1024U)
    {
        destroySparseEwaldPlan(p);
        return nullptr;
    }

    const size_t m = static_cast<size_t>(e.nCharged);
    if (err == cudaSuccess) err = cudaMalloc(&p->dSlotOfCharged, m * sizeof(int));
    if (err == cudaSuccess) err = cudaMemsetAsync(p->dSlotOfCharged, 0xFF, m * sizeof(int), stream);
    if (err == cudaSuccess) err = cudaMalloc(&p->dU32Q, m * sizeof(uint4));
    if (err == cudaSuccess) err = cudaMalloc(&p->dScratchEner, ewald::c_numScratchEner * sizeof(double));
    if (err == cudaSuccess) err = cudaMemsetAsync(p->dScratchEner, 0, ewald::c_numScratchEner * sizeof(double), stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess)
    {
        destroySparseEwaldPlan(p);
        return nullptr;
    }
    std::fprintf(stderr,
                 "GMX5X_PLAN m=%d nexcl=%d alpha=%.12g rc=%.12g mmax=%.12g kvalid=%d k=%d cols=%d nzmax=%d margin=%.6g "
                 "splitj=%d rsplit=%d\n",
                 p->params.numCharged,
                 p->numExclDirected,
                 p->params.alpha,
                 p->params.rcElec,
                 p->recip.mMax,
                 p->recip.numKValid,
                 p->recip.numK,
                 p->recip.numCols,
                 p->recip.nzMax,
                 p->recip.margin,
                 p->splitJ,
                 p->recip.forceSplitBlocks);
    std::fflush(stderr);
    return p;
}

inline SparseEwaldPlanInfo getSparseEwaldPlanInfo(const void* plan) noexcept
{
    SparseEwaldPlanInfo info{};
    if (plan == nullptr)
    {
        return info;
    }
    const auto* p         = static_cast<const ewald::SparseEwaldPlan*>(plan);
    info.numCharged       = p->params.numCharged;
    info.numExclDirected  = p->numExclDirected;
    info.alpha            = p->params.alpha;
    info.rcElec           = p->params.rcElec;
    info.mMax             = p->recip.mMax;
    info.margin           = p->recip.margin;
    info.numKValid        = p->recip.numKValid;
    info.numK             = p->recip.numK;
    info.numCols          = p->recip.numCols;
    info.nzMax            = p->recip.nzMax;
    info.splitJ           = p->splitJ;
    info.recipSplitBlocks = p->recip.forceSplitBlocks;
    return info;
}

// CUDA-graph-safe sparse electrostatics launch (zero allocations, zero host reads).
// Adds forces into s.slots.f[slot] via atomicAdd; adds virial into s.forceVir6[0..5]
// (or trace into [0] on isotropic non-energy non-output steps) on f.bCalcVir; adds
// stock-beta Coulomb (SR) into s.potTerms6[1] and total-minus-SR into s.potTerms6[6]
// on f.bCalcEner. Never clears s.potTerms6 or s.forceVir6. Sets s.failure bit 2 on
// nonfinite values or 0x10000 on Ewald box-bounds violation (shrink or growth).
inline void launchSparseEwald(const CgStep& s, const StepFlags& f, const CgEwaldInput& e, cudaStream_t stream)
{
    if (e.nCharged <= 0 || e.plan == nullptr)
    {
        return;
    }
    auto*     p            = static_cast<ewald::SparseEwaldPlan*>(e.plan);
    const int m            = p->params.numCharged;
    const int gatherBlock  = p->gatherBlock;
    const int gatherBlocks = (m + gatherBlock - 1) / gatherBlock;

    // Remap on every list rebuild (f.bNS), first step (incl. -cpi restarts, aligned or not),
    // when GMX5X_EWALD_GATHER_REMAP_ALL=1, or before the first uncaptured remap completes.
    // Fail-closed during CUDA graph capture: never latch slotsPopulated while capturing.
    cudaStreamCaptureStatus capStatus = cudaStreamCaptureStatusNone;
    const cudaError_t       capErr    = cudaStreamIsCapturing(stream, &capStatus);
    const bool              remap     = p->forceRemapEveryStep || f.bNS || f.isFirstStep || !p->slotsPopulated;
    if (remap && capErr == cudaSuccess && capStatus == cudaStreamCaptureStatusNone)
    {
        p->slotsPopulated = true;
    }

    if (remap)
    {
        ewald::gatherChargedFromOrigSlotsKernel<false, true><<<gatherBlocks, gatherBlock, 0, stream>>>(
                m, e.chargedOrig, s.slots.slotOfOrig, e.chargedQ, s.slots.x, s.box, p->params.rcElec,
                p->dSlotOfCharged, p->dU32Q, nullptr, s.failure);
    }
    else
    {
        ewald::gatherChargedFromOrigSlotsKernel<false, false><<<gatherBlocks, gatherBlock, 0, stream>>>(
                m, e.chargedOrig, s.slots.slotOfOrig, e.chargedQ, s.slots.x, s.box, p->params.rcElec,
                p->dSlotOfCharged, p->dU32Q, nullptr, s.failure);
    }

    const bool traceOnly = s.isotropic && !f.bCalcEner && !f.needFullEkinTensor && !f.doPreUpdateOutput;
    if (f.bCalcEner)
    {
        if (f.bCalcVir)
        {
            ewald::dispatchSparseEwald<true, true, false>(*p, s, e, stream);
        }
        else
        {
            ewald::dispatchSparseEwald<true, false, false>(*p, s, e, stream);
        }
    }
    else if (f.bCalcVir)
    {
        if (traceOnly)
        {
            ewald::dispatchSparseEwald<false, true, true>(*p, s, e, stream);
        }
        else
        {
            ewald::dispatchSparseEwald<false, true, false>(*p, s, e, stream);
        }
    }
    else
    {
        ewald::dispatchSparseEwald<false, false, false>(*p, s, e, stream);
    }
}

} // namespace gmx5x

#endif // defined(__CUDACC__) && defined(GMX5X_EWALD)
#endif // GMX5X_NEON_EWALD_PLAN_CUH
