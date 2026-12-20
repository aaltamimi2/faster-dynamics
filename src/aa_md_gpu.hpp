// AA MD step orchestration (VERA 0.3, K5/K6 host side): stock 2026 leap-frog step order around NOVA's force
// facade (src/aa_force_engine.cuh), with the lab's stock-exact coupling state (src/neon_coupling_kernels.cuh) and
// step flags (src/neon_epoch_scheduler.hpp). Every per-step decision is read on the device from a host-built flags
// table indexed by CouplingState::currentStep, so a captured multi-step graph replays with no parameter updates.
//
// Per step (stream order), after computeForces(..., zeroWaterNbBuffers = false):
//   1. updateVRescaleFromStateKernel  lambda for doTC steps (from ekinh of the previous global step), else 1
//   2. aaWaterUpdateSettleKernel      leap-frog + SETTLE + v correction, fNb zeroing, KE/momentum/virial on flags
//   3. (M2: solute leap-frog + LINCS)
//   4. aaCommitKineticKernel          ekinhOld <- ekinh <- accumulated KE; COM velocity on stopCM steps
//   5. aaStopCmKernel                 v -= vcm on stopCM steps (stock: after compute_globals)
//   6. aaRecordEnergyKernel           doEne steps: one AaEnergyRecord into a device ring
//   7. advanceStepKernel              currentStep += 1
// Before step 0: aaReduceKineticKernel + aaCommitInitialKineticKernel (stock's pre-loop compute_globals).
#ifndef GMX5X_AA_MD_GPU_HPP
#define GMX5X_AA_MD_GPU_HPP

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "aa_integrator.cuh"

namespace gmx5x
{
namespace aa
{

struct AaMdConfig
{
    double                dt       = 0.002;
    int64_t               initStep = 0;
    int64_t               nsteps   = 0;  // mdrun -nsteps N: step_rel 0..N
    gmx5x::ScheduleConfig sched;         // nstlist/prune, nsttcouple, nstcomm, nstcalcenergy, nstenergy, nstlog, ...
    // V-rescale (tc-grps = System)
    bool    vrescale = true;
    double  refT     = 300.0;
    double  tauT     = 1.0;
    double  nrdf     = 0.0;  // N_dof: 42,188 (DDAO) / 42,105 (W7018)
    int64_t ldSeed   = 0;    // the TPR's resolved ld-seed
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
    double  box[3];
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
                                     int* __restrict__                        ringCount)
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
    r.box[0]        = d_box->box.x;
    r.box[1]        = d_box->box.y;
    r.box[2]        = d_box->box.z;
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
            throw std::runtime_error("AaMdIntegrator: nsteps must be >= 0 (the flags table is finite)");
        }
        gmx5x::ScheduleConfig sc = cfg.sched;
        sc.initStep              = cfg.initStep;
        sc.nsteps                = cfg.nsteps;
        sc.useTCouple            = cfg.vrescale;
        sc.usePCouple            = false;  // C-rescale: M2
        flags_                               = aaBuildFlagsTable(sc);
        const std::vector<AaStepFlags>& table = flags_;

        gmx5x::CouplingParams p{};
        p.ngtc        = 1;
        p.nsttcouple  = sc.nsttcouple;
        p.dt          = cfg.dt;
        p.nrdf[0]     = cfg.nrdf;
        p.refT[0]     = cfg.refT;
        p.tauT[0]     = cfg.vrescale ? cfg.tauT : -1.0;
        p.ldSeed      = cfg.ldSeed;
        p.pcoupleType = gmx5x::PCoupleType::None;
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
        AA_MD_CHECK(cudaMemcpyAsync(d_params_, &p, sizeof(p), cudaMemcpyHostToDevice, stream));
        AA_MD_CHECK(cudaMemcpyAsync(d_state_, st, sizeof(gmx5x::CouplingState), cudaMemcpyHostToDevice, stream));
        AA_MD_CHECK(cudaMemcpyAsync(d_flags_, table.data(), table.size() * sizeof(AaStepFlags),
                                    cudaMemcpyHostToDevice, stream));
        AA_MD_CHECK(cudaMemsetAsync(d_ringCount_, 0, sizeof(int), stream));
        // lab lesson (lab stream upload race): uploads finish before any kernel or graph uses them
        AA_MD_CHECK(cudaStreamSynchronize(stream));
    }

    // Stock's pre-loop compute_globals: KE of the start velocities v(-1/2) becomes ekinh (and ekinhOld).
    void initialKinetic(cudaStream_t stream) const
    {
        const int n = W_.nWaters + S_.nSolute;
        aaReduceKineticKernel<c_block><<<(n + c_block - 1) / c_block, c_block, 0, stream>>>(W_, S_, sp_.mO, sp_.mH,
                                                                                            d_state_);
        aaCommitInitialKineticKernel<<<1, 32, 0, stream>>>(d_state_);
        AA_MD_CHECK(cudaGetLastError());
    }

    // Everything after the forces of the current device step (graph-capturable).
    void enqueueStep(cudaStream_t stream, const AaBoxState* d_box, AaAccumulators* d_acc) const
    {
        const int nw = W_.nWaters, n = W_.nWaters + S_.nSolute;
        gmx5x::updateVRescaleFromStateKernel<<<1, 32, 0, stream>>>(d_params_, d_state_);
        aaWaterUpdateSettleKernel<c_block><<<(nw + c_block - 1) / c_block, c_block, 0, stream>>>(
                W_, sp_, dt_, invdt_, invMO_, invMH_, d_box, d_flags_, cfg_.initStep, d_state_, d_acc, 1);
        if (S_.nSolute > 0)
        {
            throw std::runtime_error("AaMdIntegrator: solute update + LINCS lands with M2 (water-only for M1)");
        }
        aaCommitKineticKernel<<<1, 32, 0, stream>>>(d_state_, d_flags_, cfg_.initStep);
        aaStopCmKernel<c_block><<<(n + c_block - 1) / c_block, c_block, 0, stream>>>(W_, S_, d_state_, d_flags_,
                                                                                    cfg_.initStep);
        aaRecordEnergyKernel<<<1, 32, 0, stream>>>(d_state_, d_flags_, cfg_.initStep, d_acc, d_box, d_ring_,
                                                  ringSize_, d_ringCount_);
        gmx5x::advanceStepKernel<<<1, 32, 0, stream>>>(d_state_);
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
    }

    gmx5x::CouplingState* state() const { return d_state_; }
    // Host copy of the device flags table, indexed by step - initStep (0..nsteps). Graph variants must set
    // CalcEV = flags()[rel].calcVir (stock bCalcVir = bCalcEner || doPC, a superset of doEne/doLog/last step):
    // the update accumulates the constraint virial on exactly these steps, into the d_acc zeroed before them.
    const std::vector<AaStepFlags>& flags() const { return flags_; }
    const AaSettleParams& settleParams() const { return sp_; }

private:
    AaMdConfig             cfg_{};
    std::vector<AaStepFlags> flags_;
    AaWaterArrays          W_{};
    AaSoluteArrays         S_{};
    AaSettleParams         sp_{};
    float                  dt_ = 0, invdt_ = 0, invMO_ = 0, invMH_ = 0;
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
