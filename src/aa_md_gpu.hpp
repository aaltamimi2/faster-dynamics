// AA MD step orchestration (VERA 0.3, K5/K6 host side): stock 2026 leap-frog step order around NOVA's force
// facade (src/aa_force_engine.cuh), with the lab's stock-exact coupling state (src/neon_coupling_kernels.cuh) and
// step flags (src/neon_epoch_scheduler.hpp). Every per-step decision is read on the device from a host-built flags
// table indexed by CouplingState::currentStep, so a captured multi-step graph replays with no parameter updates.
//
// Per step (stream order), after computeForces(..., zeroWaterNbBuffers = false):
//   1. updateVRescaleFromStateKernel  lambda for doTC steps (from ekinh of the previous global step), else 1
//   2. aaWaterUpdateSettleKernel      leap-frog + SETTLE + v correction, fNb zeroing, KE/momentum/virial on flags
//   3. aaSoluteUpdateLincsKernel      solute leap-frog + LINCS + v correction (one warp; initSolute() first)
//   4. aaCommitKineticKernel          ekinhOld <- ekinh <- accumulated KE; COM velocity on stopCM steps
//   5. aaStopCmKernel                 v -= vcm on stopCM steps (stock: after compute_globals)
//   5b. aaPcoupleKernel + aaPcoupleScaleKernel  (cfg.crescale) lastBox; doPC: pressure, C-rescale, box, x*mu, v/mu
//   6. aaRecordEnergyKernel           doEne steps: one AaEnergyRecord into a device ring
//   7. advanceStepKernel              currentStep += 1
// Before step 0: aaReduceKineticKernel + aaCommitInitialKineticKernel (stock's pre-loop compute_globals).
// M3 plain steps (NOVA 0452): enqueueStepPlain launches only 2, 3 and 7, on steps where plainStepOk(rel) proves
// every other kernel a no-op (see there); enqueueStepAuto picks per step. Captured graphs: key them by plainMask().
// AA-V2 Mode 2 (SOLIS, notes/AA_V2_PME_RESPA_CONTRACT.md): cfg.nPme = 2 kicks with the PME mesh force on every second
// absolute step, with weight 2. The caller runs PME where pmeNeeded(rel), hands pmeWeight(rel) to the update and adds
// pmeMask() to the graph key. nPme = 1 is bit for bit the unsplit step.
#ifndef GMX5X_AA_MD_GPU_HPP
#define GMX5X_AA_MD_GPU_HPP

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "aa_integrator.cuh"
#include "aa_v2_finish.cuh"
#include "aa_lincs.cuh"

namespace gmx5x
{
namespace aa
{

struct AaMdConfig
{
    double                dt       = 0.002;
    int64_t               initStep = 0;
    int64_t               nsteps   = 0;  // mdrun -nsteps N: step_rel 0..N
    int                   nPme     = 1;  // PME force every nPme steps (1 or 2), as stock's mts-level2-factor
    gmx5x::ScheduleConfig sched;         // nstlist/prune, nsttcouple, nstcomm, nstcalcenergy, nstenergy, nstlog, ...
    // V-rescale (tc-grps = System)
    bool    vrescale = true;
    double  refT     = 300.0;
    double  tauT     = 1.0;
    double  nrdf     = 0.0;  // N_dof: 42,188 (DDAO) / 42,105 (W7018)
    int64_t ldSeed   = 0;    // the TPR's resolved ld-seed
    // C-rescale (pcoupl = C-rescale, pcoupltype = isotropic; sched.nstpcouple): the DDAO NPT TPR has tau-p 5,
    // compressibility 4.5e-5 1/bar, ref-p 1 bar, nstpcouple 100, refcoord-scaling no
    bool   crescale = false;
    double tauP     = 5.0;
    double compress = 4.5e-5;
    double refP     = 1.0;
};

// One energy-step record (host writes the CSV/JSONL energy series of spec section 10 from these).
struct AaEnergyRecord
{
    int64_t step;
    double  energy[kEnerCount];   // NOVA's 12 slots at x(step)
    double  virialForce[6];       // ABI order (xx, yy, zz, xy, xz, yz)
    double  virialPme[6];
    double  virialConstraint[6];
    double  ekinh[6];             // half-step KE tensor after this step's update, v(step + 1/2)
    double  ekinhOld[6];          // v(step - 1/2)
    double  thermIntegral;
    double  barosIntegral;        // C-rescale work after this step's barostat update (stock NPT_energy), 0 for NVT
    double  box[3];               // the box this step ran with (stock lastbox)
    int     overflowFlags;
    int     pad;
};

#ifdef __CUDACC__
__global__ void aaRecordEnergyKernel(const gmx5x::CouplingState* __restrict__ cs,
                                     const AaStepFlags* __restrict__          d_flags,
                                     const int64_t                            initStep,
                                     const AaAccumulators* __restrict__       acc,
                                     const AaBoxState* __restrict__           d_box,
                                     AaEnergyRecord* __restrict__             ring,
                                     const int                                ringSize,
                                     int* __restrict__                        ringCount,
                                     const int                                usePc = 0)
{
    if (threadIdx.x != 0 || blockIdx.x != 0)
    {
        return;
    }
    const AaStepFlags fl = aaFlagsNow(d_flags, cs, initStep);
    if (!fl.doEne)
    {
        return;
    }
    const int       n = *ringCount;
    AaEnergyRecord& r = ring[n % ringSize];
    r.step            = cs->currentStep;
    for (int k = 0; k < kEnerCount; ++k)
    {
        r.energy[k] = acc->energy[k];
    }
    for (int k = 0; k < 6; ++k)
    {
        r.virialForce[k]      = acc->virialForce[k];
        r.virialPme[k]        = acc->virialPme[k];
        r.virialConstraint[k] = acc->virialConstraint[k];
        r.ekinh[k]            = cs->ekinh[0][k];
        r.ekinhOld[k]         = cs->ekinhOld[0][k];
    }
    r.thermIntegral = cs->thermIntegral[0];
    r.barosIntegral = cs->barosIntegral;
    r.box[0]        = usePc ? cs->lastBox[0] : double(d_box->box.x);  // aaPcoupleKernel already scaled d_box
    r.box[1]        = usePc ? cs->lastBox[1] : double(d_box->box.y);
    r.box[2]        = usePc ? cs->lastBox[2] : double(d_box->box.z);
    r.overflowFlags = acc->overflowFlags;
    *ringCount      = n + 1;
}

#    define AA_MD_CHECK(call)                                                                              \
        do                                                                                                 \
        {                                                                                                  \
            const cudaError_t aaErr_ = (call);                                                             \
            if (aaErr_ != cudaSuccess)                                                                     \
            {                                                                                              \
                throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(aaErr_));          \
            }                                                                                              \
        } while (0)

class AaMdIntegrator
{
public:
    static constexpr int c_block = 128;

    void init(const AaMdConfig& cfg, const AaPhysicsParams& phys, const AaWaterArrays& W, const AaSoluteArrays& S,
              const double box[3], int ringSize, cudaStream_t stream)
    {
        cfg_  = cfg;
        W_    = W;
        S_    = S;
        sp_   = aaSettleParams(phys.mO, phys.mH, phys.dOH, phys.dHH);
        dt_   = float(cfg.dt);
        invdt_ = 1.0f / dt_;
        // stock: invmass = (real)(1.0 / (double)m_float) (NOVA 0054 adopted the same in the loader)
        invMO_ = float(1.0 / double(phys.mO));
        invMH_ = float(1.0 / double(phys.mH));
        if (cfg.nsteps < 0)
        {
            throw std::runtime_error("AaMdIntegrator: nsteps must be >= 0");
        }
        if (cfg.nPme != 1 && cfg.nPme != 2)
        {
            throw std::runtime_error("AaMdIntegrator: nPme must be 1 or 2");
        }
        gmx5x::ScheduleConfig sc = cfg.sched;
        sc.initStep              = cfg.initStep;
        sc.nsteps                = cfg.nsteps;
        sc.useTCouple            = cfg.vrescale;
        sc.usePCouple            = cfg.crescale;
        flags_                               = aaBuildFlags(sc, cfg.nPme);
        const std::vector<AaStepFlags> table = flags_.deviceImage();

        gmx5x::CouplingParams p{};
        p.ngtc        = 1;
        p.nsttcouple  = sc.nsttcouple;
        p.dt          = cfg.dt;
        p.nrdf[0]     = cfg.nrdf;
        p.refT[0]     = cfg.refT;
        p.tauT[0]     = cfg.vrescale ? cfg.tauT : -1.0;
        p.ldSeed      = cfg.ldSeed;
        p.pcoupleType = cfg.crescale ? gmx5x::PCoupleType::Isotropic : gmx5x::PCoupleType::None;
        p.nstpcouple  = sc.nstpcouple;
        p.tauP        = cfg.tauP;
        p.ensembleRefT = cfg.refT;
        for (int d = 0; d < 3; ++d)
        {
            p.refP[d]     = cfg.refP;
            p.compress[d] = cfg.compress;
        }
        if (cfg.crescale && (sc.nstpcouple <= 0 || cfg.tauP <= 0.0))
        {
            throw std::runtime_error("AaMdIntegrator: C-rescale needs nstpcouple > 0 and tau-p > 0");
        }
        p.nstcomm     = sc.nstcomm;
        p.nstcalcenergy = sc.nstcalcenergy;
        p.nstenergy   = sc.nstenergy;
        p.stopCmLinear = sc.useStopCM;
        std::vector<char> stateBytes(sizeof(gmx5x::CouplingState), 0);
        auto*             st = reinterpret_cast<gmx5x::CouplingState*>(stateBytes.data());
        gmx5x::initCouplingState(*st, box[0], box[1], box[2], 1, cfg.initStep);
        st->currentStep = cfg.initStep;

        ringSize_ = ringSize;
        AA_MD_CHECK(cudaMalloc(&d_params_, sizeof(p)));
        AA_MD_CHECK(cudaMalloc(&d_state_, sizeof(gmx5x::CouplingState)));
        AA_MD_CHECK(cudaMalloc(&d_flags_, table.size() * sizeof(AaStepFlags)));
        AA_MD_CHECK(cudaMalloc(&d_ring_, size_t(ringSize) * sizeof(AaEnergyRecord)));
        AA_MD_CHECK(cudaMalloc(&d_ringCount_, sizeof(int)));
        hp_ = p;  // host copy: plainStepOk() evaluates updateVRescale's own TC test from it
        AA_MD_CHECK(cudaMemcpyAsync(d_params_, &p, sizeof(p), cudaMemcpyHostToDevice, stream));
        AA_MD_CHECK(cudaMemcpyAsync(d_state_, st, sizeof(gmx5x::CouplingState), cudaMemcpyHostToDevice, stream));
        AA_MD_CHECK(cudaMemcpyAsync(d_flags_, table.data(), table.size() * sizeof(AaStepFlags),
                                    cudaMemcpyHostToDevice, stream));
        AA_MD_CHECK(cudaMemsetAsync(d_ringCount_, 0, sizeof(int), stream));
        // deterministic ring bytes (pad fields included), so records compare bitwise
        AA_MD_CHECK(cudaMemsetAsync(d_ring_, 0, size_t(ringSize) * sizeof(AaEnergyRecord), stream));
        // lab lesson (lab stream upload race): uploads finish before any kernel or graph uses them
        AA_MD_CHECK(cudaStreamSynchronize(stream));
    }

    // M2 (K6): the solute's h-bond constraints in TPR order, solute-local indices (NOVA's
    // AaLoadedSystem::constraints, fields i, j, r0) and float topology masses (solMass). Call after init() whenever
    // nSolute > 0; LINCS order/iter/warnangle from the TPR (lincs-order 4, lincs-iter 1, lincs-warnangle 30).
    template<typename Constraint>
    void initSolute(const std::vector<Constraint>& cons, const std::vector<float>& mass, int order, int iter,
                    float warnAngleDeg, cudaStream_t stream)
    {
        if (int(mass.size()) != S_.nSolute || S_.nSolute <= 0)
        {
            throw std::runtime_error("AaMdIntegrator::initSolute: one mass per solute atom");
        }
        std::vector<int>   ci, cj;
        std::vector<float> len, im(mass.size());
        for (const Constraint& c : cons)
        {
            ci.push_back(c.i);
            cj.push_back(c.j);
            len.push_back(c.r0);
        }
        for (size_t a = 0; a < mass.size(); ++a)
        {
            im[a] = float(1.0 / double(mass[a]));  // stock invmass, as the loader's vm.w
        }
        lincsTopo_ = aaBuildLincsTopology(S_.nSolute, ci, cj, len, im);  // refuses out-of-range or > 1 warp
        lincs_.upload(lincsTopo_, mass, order, iter, warnAngleDeg, stream);
        soluteReady_ = true;
    }

    // Stock's pre-loop compute_globals: KE of the start velocities v(-1/2) becomes ekinh (and ekinhOld).
    void initialKinetic(cudaStream_t stream) const
    {
        const int n = W_.nWaters + S_.nSolute;
        if (S_.nSolute > 0 && !soluteReady_)
        {
            throw std::runtime_error("AaMdIntegrator: call initSolute() before initialKinetic() (solute masses)");
        }
        aaReduceKineticKernel<c_block><<<(n + c_block - 1) / c_block, c_block, 0, stream>>>(
                W_, S_, sp_.mO, sp_.mH, d_state_, soluteReady_ ? lincs_.view.mass : nullptr);
        aaCommitInitialKineticKernel<<<1, 32, 0, stream>>>(d_state_);
        AA_MD_CHECK(cudaGetLastError());
    }

    // Split time step. The phase follows the absolute step (initStep + rel), as in stock, so a resumed run keeps it.
    bool pmeStep(int64_t rel) const { return aaPmeStep(cfg_.initStep + rel, cfg_.nPme); }
    // Weight of fPme in the kick of step rel: 1, or nPme on PME steps and 0 between.
    float pmeWeight(int64_t rel) const { return aaPmeWeight(cfg_.initStep + rel, cfg_.nPme); }
    // Must PME run on step rel? Also between two PME steps where the energy or the virial is due.
    bool pmeNeeded(int64_t rel) const
    {
        return pmeStep(rel) || (rel >= 0 && size_t(rel) < flags_.size() && flags_[size_t(rel)].calcVir);
    }
    // Bit k = pmeStep(relBase + k), k < len <= 64: part of the captured epoch graph's key, next to plainMask().
    uint64_t pmeMask(int64_t relBase, int len) const
    {
        if (len < 0 || len > 64)
        {
            throw std::runtime_error("AaMdIntegrator::pmeMask: 0 <= len <= 64");
        }
        uint64_t m = 0;
        for (int k = 0; k < len; ++k)
        {
            if (pmeStep(relBase + k))
            {
                m |= uint64_t(1) << k;
            }
        }
        return m;
    }

    // Everything after the forces of the current device step (graph-capturable).
    // d_box: C-rescale writes the scaled box on doPC steps (the force kernels read it every step).
    // wPme: pmeWeight(rel) of this step.
    void enqueueStep(cudaStream_t stream, AaBoxState* d_box, AaAccumulators* d_acc, float wPme = 1.0f) const
    {
        const int n = W_.nWaters + S_.nSolute;
        gmx5x::updateVRescaleFromStateKernel<<<1, 32, 0, stream>>>(d_params_, d_state_);
        enqueueUpdate(stream, d_box, d_acc, wPme);
        aaCommitKineticKernel<<<1, 32, 0, stream>>>(d_state_, d_flags_, cfg_.initStep);
        aaStopCmKernel<c_block><<<(n + c_block - 1) / c_block, c_block, 0, stream>>>(W_, S_, d_state_, d_flags_,
                                                                                    cfg_.initStep);
        if (cfg_.crescale)
        {
            aaPcoupleKernel<<<1, 32, 0, stream>>>(d_params_, d_state_, d_flags_, cfg_.initStep, d_acc, d_box);
            aaPcoupleScaleKernel<c_block><<<(n + c_block - 1) / c_block, c_block, 0, stream>>>(W_, S_, d_state_,
                                                                                            d_flags_, cfg_.initStep);
        }
        aaRecordEnergyKernel<<<1, 32, 0, stream>>>(d_state_, d_flags_, cfg_.initStep, d_acc, d_box, d_ring_,
                                                  ringSize_, d_ringCount_, cfg_.crescale ? 1 : 0);
        gmx5x::advanceStepKernel<<<1, 32, 0, stream>>>(d_state_);
    }

    // Plain step: the update (water SETTLE + solute LINCS) and the step counter only. Use it only where
    // plainStepOk(rel) holds: there it leaves the device bitwise as enqueueStep does (x, v, fNb, CouplingState,
    // accumulators, box, energy ring; with zeroWaterNb false, all but the water fNb rows).
    //  plainBlock 0: the M3/M4 path (enqueueUpdate, then advanceStepKernel), kept for A/B timing.
    //  plainBlock 32 / 64 / 128 (M5 Pillar 1, VERA 0910 / NOVA 0911): aaWaterUpdateSettlePlainKernel<plainBlock> and
    //    aaSoluteUpdateLincsPlainKernel: no flags-table or currentStep reads, no reductions; the last kernel of the step
    //    advances the step counter (advanceStepKernel fused).
    //  zeroWaterNb false: only in waterMode Full, where K2_WW stores every water's fNb row each step (NOVA 0911); half-
    //    list modes accumulate into fNb and need true. The solute fNb is always zeroed (K2_SW/SS/K4 accumulate).
    //  streamAux (with caller-owned evFork and evJoin, cudaEventDisableTiming; capture-safe): with a solute, the solute
    //    plain kernel runs on streamAux beside the water kernel on `stream` (disjoint atoms and fNb rows, no
    //    accumulators on plain steps) and the step ends joined on `stream`. The caller makes `stream` follow every
    //    force kernel the update reads (K2_SW reads water x: it must be complete).
    void enqueueStepPlain(cudaStream_t    stream,
                          AaBoxState*     d_box,
                          AaAccumulators* d_acc,
                          bool            zeroWaterNb = true,
                          int             plainBlock  = 64,
                          cudaStream_t    streamAux   = nullptr,
                          cudaEvent_t     evFork      = nullptr,
                          cudaEvent_t     evJoin      = nullptr,
                          float           wPme        = 1.0f) const
    {
        const bool solute = S_.nSolute > 0;
        const bool conc   = solute && streamAux != nullptr && streamAux != stream;
        if (plainBlock == 0)
        {
            if (!zeroWaterNb || conc)
            {
                throw std::runtime_error("AaMdIntegrator::enqueueStepPlain: plainBlock 0 (the M3/M4 path) zeroes the "
                                         "water fNb and runs serially");
            }
            enqueueUpdate(stream, d_box, d_acc, wPme);
            gmx5x::advanceStepKernel<<<1, 32, 0, stream>>>(d_state_);
            return;
        }
        if (solute && !soluteReady_)
        {
            throw std::runtime_error("AaMdIntegrator: call initSolute() before stepping a system with a solute");
        }
        if (conc && (evFork == nullptr || evJoin == nullptr))
        {
            throw std::runtime_error("AaMdIntegrator::enqueueStepPlain: a concurrent plain step needs evFork and evJoin");
        }
        if (conc)
        {
            AA_MD_CHECK(cudaEventRecord(evFork, stream));
            AA_MD_CHECK(cudaStreamWaitEvent(streamAux, evFork, 0));
        }
        switch (plainBlock)
        {
            case 32: launchWaterPlain<32>(stream, d_box, d_acc, zeroWaterNb, !solute, wPme); break;
            case 64: launchWaterPlain<64>(stream, d_box, d_acc, zeroWaterNb, !solute, wPme); break;
            case 128: launchWaterPlain<128>(stream, d_box, d_acc, zeroWaterNb, !solute, wPme); break;
            default:
                throw std::runtime_error("AaMdIntegrator::enqueueStepPlain: plainBlock must be 0, 32, 64 or 128");
        }
        if (solute)
        {
            launchSoluteUpdatePlain<true>(S_, lincs_, dt_, invdt_, d_box, d_state_, d_acc, conc ? streamAux : stream, wPme);
        }
        if (conc)
        {
            AA_MD_CHECK(cudaEventRecord(evJoin, streamAux));
            AA_MD_CHECK(cudaStreamWaitEvent(stream, evJoin, 0));
        }
    }

    // The plain step in one launch (aa_v2_finish.cuh): waters and solute side by side, the mesh forces gathered by the
    // threads that use them, so PME runs only up to the transform back. With weight 0 the mesh is not read. fPme keeps
    // whatever it held.
    void enqueueStepPlainTogether(cudaStream_t      stream,
                                  AaBoxState*       d_box,
                                  AaAccumulators*   d_acc,
                                  const AaMeshView& mesh,
                                  bool              zeroWaterNb = true,
                                  float             wPme        = 1.0f) const
    {
        if (S_.nSolute > 0 && !soluteReady_)
        {
            throw std::runtime_error("AaMdIntegrator: call initSolute() before stepping a system with a solute");
        }
        const bool pme = wPme != 0.0f;
        if (pme && mesh.d_pot == nullptr)
        {
            throw std::runtime_error("AaMdIntegrator::enqueueStepPlainTogether: a kick with mesh forces needs the mesh");
        }
        const int  perStar = pme ? c_finishStars : 128, perWater = pme ? c_finishWaters : 128;
        const int  nSol    = S_.nSolute > 0 ? (lincs_.view.nStars + perStar - 1) / perStar : 0;
        const int  blocks  = std::max(1, nSol + (W_.nWaters + perWater - 1) / perWater);
        const auto launch  = [&](auto zero) {
            constexpr bool ZeroNb = decltype(zero)::value;
            if (pme)
            {
                aaMeshForceUpdateKernel<ZeroNb><<<blocks, 128, 0, stream>>>(
                        nSol, W_, S_, lincs_.view, mesh, sp_, dt_, invdt_, invMO_, invMH_, d_box, d_state_, d_acc, wPme);
            }
            else
            {
                aaUpdateTogetherKernel<ZeroNb><<<blocks, 128, 0, stream>>>(
                        nSol, W_, S_, lincs_.view, sp_, dt_, invdt_, invMO_, invMH_, d_box, d_state_, d_acc);
            }
        };
        zeroWaterNb ? launch(std::true_type{}) : launch(std::false_type{});
    }
    // May step rel use enqueueStepPlainTogether? With mesh forces a star takes a whole warp there, which costs more than the
    // launches saved from about 2,000 stars on (RTX 4080, 5,000 atoms); larger solutes keep the separate kernels.
    bool plainStepTogetherOk(int64_t rel) const
    {
        return plainStepOk(rel) && (pmeWeight(rel) == 0.0f || S_.nSolute == 0 || lincs_.view.nStars <= c_finishMaxStars);
    }

    // May step rel (= step - initStep, 0..nsteps) use enqueueStepPlain? True iff every kernel the plain step skips
    // would change nothing on the device:
    //  - flags[rel]: no TC, half-step KE, COM removal, virial, energy record or C-rescale, so the commit, stop-CM,
    //    scale and record kernels are no-ops except that the commit re-zeroes ekinAccum/vcmAccum, which nothing
    //    accumulated into (the update accumulates on needKE/calcVir only);
    //  - updateVRescale's own TC test (p.nsttcouple and the absolute step, not the flags table) is false at rel and
    //    rel - 1, and flags[rel - 1].doTC == 0: lambda is already 1, the value the skipped kernel would write;
    //  - with C-rescale, flags[rel - 1].doPC == 0: lastBox already equals box, the value aaPcoupleStep would write;
    //  - rel > 0.
    // Per absolute step: a captured graph replayed for several epochs must be keyed by plainMask() of each epoch it
    // runs (TC/KE/COM-removal are decided per absolute step, and their period need not divide nstlist).
    bool plainStepOk(int64_t rel) const
    {
        if (rel <= 0 || rel > cfg_.nsteps || size_t(rel) >= flags_.size())
        {
            return false;
        }
        const AaStepFlags& f = flags_[size_t(rel)];
        const AaStepFlags& g = flags_[size_t(rel - 1)];
        if (f.doTC || f.needKE || f.stopCM || f.calcVir || f.doEne || f.doPC || g.doTC || (cfg_.crescale && g.doPC))
        {
            return false;
        }
        return !deviceTcStep(cfg_.initStep + rel) && !deviceTcStep(cfg_.initStep + rel - 1);
    }

    // Bit k = plainStepOk(relBase + k), k < len <= 64: the key of the captured epoch graph that starts at relBase.
    uint64_t plainMask(int64_t relBase, int len) const
    {
        if (len < 0 || len > 64)
        {
            throw std::runtime_error("AaMdIntegrator::plainMask: 0 <= len <= 64");
        }
        uint64_t m = 0;
        for (int k = 0; k < len; ++k)
        {
            if (plainStepOk(relBase + k))
            {
                m |= uint64_t(1) << k;
            }
        }
        return m;
    }

    // Uncaptured steps: plain where allowed, else the full step.
    void enqueueStepAuto(cudaStream_t    stream,
                         AaBoxState*     d_box,
                         AaAccumulators* d_acc,
                         int64_t         rel,
                         bool            zeroWaterNb = true,
                         int             plainBlock  = 64,
                         cudaStream_t    streamAux   = nullptr,
                         cudaEvent_t     evFork      = nullptr,
                         cudaEvent_t     evJoin      = nullptr) const
    {
        if (plainStepOk(rel))
        {
            enqueueStepPlain(stream, d_box, d_acc, zeroWaterNb, plainBlock, streamAux, evFork, evJoin, pmeWeight(rel));
        }
        else
        {
            enqueueStep(stream, d_box, d_acc, pmeWeight(rel));
        }
    }

    // Host copy of the records written since the last drain (call between graph launches, stream synchronized).
    std::vector<AaEnergyRecord> drainEnergy(cudaStream_t stream)
    {
        int count = 0;
        AA_MD_CHECK(cudaMemcpyAsync(&count, d_ringCount_, sizeof(int), cudaMemcpyDeviceToHost, stream));
        AA_MD_CHECK(cudaStreamSynchronize(stream));
        std::vector<AaEnergyRecord> out;
        if (count - drained_ > ringSize_)
        {
            throw std::runtime_error("AaMdIntegrator: energy ring overflow (drain more often)");
        }
        std::vector<AaEnergyRecord> ring(static_cast<size_t>(ringSize_));
        AA_MD_CHECK(cudaMemcpyAsync(ring.data(), d_ring_, ring.size() * sizeof(AaEnergyRecord),
                                    cudaMemcpyDeviceToHost, stream));
        AA_MD_CHECK(cudaStreamSynchronize(stream));
        for (int k = drained_; k < count; ++k)
        {
            out.push_back(ring[size_t(k % ringSize_)]);
        }
        drained_ = count;
        return out;
    }

    void destroy()
    {
        cudaFree(d_params_);
        cudaFree(d_state_);
        cudaFree(d_flags_);
        cudaFree(d_ring_);
        cudaFree(d_ringCount_);
        d_params_ = nullptr;
        d_state_  = nullptr;
        d_flags_  = nullptr;
        d_ring_   = nullptr;
        d_ringCount_ = nullptr;
        lincs_.destroy();
        soluteReady_ = false;
    }

    gmx5x::CouplingState* state() const { return d_state_; }
    // The device's step flags, indexed by step - initStep (0..nsteps). Graph variants must set
    // CalcEV = flags()[rel].calcVir (stock bCalcVir = bCalcEner || doPC, a superset of doEne/doLog/last step):
    // the update accumulates the constraint virial on exactly these steps, into the d_acc zeroed before them.
    const AaFlagsTable& flags() const { return flags_; }
    const AaSettleParams& settleParams() const { return sp_; }

private:
    // Steps 2 + 3 of the header list, shared by enqueueStep and enqueueStepPlain (identical launches).
    void enqueueUpdate(cudaStream_t stream, AaBoxState* d_box, AaAccumulators* d_acc, float wPme) const
    {
        const int nw = W_.nWaters;
        aaWaterUpdateSettleKernel<c_block><<<(nw + c_block - 1) / c_block, c_block, 0, stream>>>(
                W_, sp_, dt_, invdt_, invMO_, invMH_, d_box, d_flags_, cfg_.initStep, d_state_, d_acc, 1, wPme);
        if (S_.nSolute > 0)
        {
            if (!soluteReady_)
            {
                throw std::runtime_error("AaMdIntegrator: call initSolute() before stepping a system with a solute");
            }
            // disjoint atoms from the water kernel; zeroes the solute fNb after reading it (as the water kernel)
            if (wPme != 1.0f)  // split time step: the constraint virial from the plain force first, then the update
            {
                launchSoluteUpdate(S_, lincs_, dt_, invdt_, d_box, d_flags_, cfg_.initStep, d_state_, d_acc, stream, 1,
                                   1.0f, c_solutePassVirial);
            }
            launchSoluteUpdate(S_, lincs_, dt_, invdt_, d_box, d_flags_, cfg_.initStep, d_state_, d_acc, stream, 1, wPme,
                               wPme != 1.0f ? c_solutePassUpdate : c_solutePassFull);
        }
    }

    // M5 plain water kernel launch; at least one block, so the fused step increment also runs with no waters.
    template<int B>
    void launchWaterPlain(cudaStream_t stream, AaBoxState* d_box, AaAccumulators* d_acc, bool zeroNb, bool incStep,
                          float wPme) const
    {
        const int grid = std::max(1, (W_.nWaters + B - 1) / B);
        if (zeroNb && incStep)
        {
            aaWaterUpdateSettlePlainKernel<B, true, true>
                    <<<grid, B, 0, stream>>>(W_, sp_, dt_, invdt_, invMO_, invMH_, d_box, d_state_, d_acc, wPme);
        }
        else if (zeroNb)
        {
            aaWaterUpdateSettlePlainKernel<B, true, false>
                    <<<grid, B, 0, stream>>>(W_, sp_, dt_, invdt_, invMO_, invMH_, d_box, d_state_, d_acc, wPme);
        }
        else if (incStep)
        {
            aaWaterUpdateSettlePlainKernel<B, false, true>
                    <<<grid, B, 0, stream>>>(W_, sp_, dt_, invdt_, invMO_, invMH_, d_box, d_state_, d_acc, wPme);
        }
        else
        {
            aaWaterUpdateSettlePlainKernel<B, false, false>
                    <<<grid, B, 0, stream>>>(W_, sp_, dt_, invdt_, invMO_, invMH_, d_box, d_state_, d_acc, wPme);
        }
    }

    // updateVRescale's own test (neon_coupling_kernels.cuh), evaluated as the device does.
    bool deviceTcStep(int64_t step) const
    {
        return hp_.nsttcouple > 0 && ((step + hp_.nsttcouple - 1) % hp_.nsttcouple) == 0;
    }

    AaMdConfig             cfg_{};
    AaFlagsTable           flags_;
    AaWaterArrays          W_{};
    AaSoluteArrays         S_{};
    AaLincsTopology        lincsTopo_{};
    AaLincsDevice          lincs_{};
    bool                   soluteReady_ = false;
    AaSettleParams         sp_{};
    float                  dt_ = 0, invdt_ = 0, invMO_ = 0, invMH_ = 0;
    gmx5x::CouplingParams  hp_{};
    gmx5x::CouplingParams* d_params_ = nullptr;
    gmx5x::CouplingState*  d_state_  = nullptr;
    AaStepFlags*           d_flags_  = nullptr;
    AaEnergyRecord*        d_ring_   = nullptr;
    int*                   d_ringCount_ = nullptr;
    int                    ringSize_ = 0;
    int                    drained_  = 0;
};
#endif // __CUDACC__

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_MD_GPU_HPP
