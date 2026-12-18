// Narrow CPU / CUDA boundary for the single-rank mdrun engine.
// No CUDA types escape into the GROMACS CPU translation unit.
#ifndef GMX5X_ASTRA_MD_GPU_HPP
#define GMX5X_ASTRA_MD_GPU_HPP

#include "astra_system.hpp"
#include "astra_pairlist.cuh"
#include "neon_coupling_kernels.cuh"
#include "neon_epoch_scheduler.hpp"

#include <memory>
#include <vector>

namespace gmx5x
{
struct EngineOptions
{
    CgListConfig list;
    int          capacity;     // maximum entries per i-group
    float        cutoff2;
    float        dispShift;
    float        repShift;
    bool         enableGraph;
    bool         constrained;
};

struct OutputVector
{
    float x,y,z;
};
static_assert(sizeof(OutputVector)==12);

struct EpochResult
{
    // Pre-update state at the (at most one) requested output step. The
    // samples array may contain earlier buffered energies, and/or that step.
    int64_t snapshotStep = -1;
    const OutputVector *x = nullptr, *v = nullptr, *f = nullptr;
    CouplingState preUpdate{};
    const RawEnergySample* samples = nullptr;
    int numSamples = 0;
    int64_t completedThrough = -1;
};

class MdGpu
{
public:
    MdGpu(const HostSystem& host, const CouplingParams& params,
          const CouplingState& initial, const EngineOptions& opts);
    ~MdGpu();
    MdGpu(const MdGpu&) = delete;
    MdGpu& operator=(const MdGpu&) = delete;
    // Buffer consecutive epochs on one stream. Force flush at outputs,
    // checkpoints, counter resets, and the last step. Pointers remain valid
    // until the next call. checkpointOffset==-1 unless a checkpoint is due.
    EpochResult advance(const EpochPlan& plan, int checkpointOffset, bool flush);
    int graphCount() const;
    int64_t replayCount() const;
    int64_t nsCount() const;
    int64_t pruneCount() const;
    int64_t energyCount() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace gmx5x
#endif
