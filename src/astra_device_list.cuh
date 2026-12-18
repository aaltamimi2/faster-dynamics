// GPU-resident Verlet pair search for the gmx5x single-rank mdrun path.
#ifndef GMX5X_ASTRA_DEVICE_LIST_CUH
#define GMX5X_ASTRA_DEVICE_LIST_CUH

#include "astra_pairlist.cuh"

#ifdef __CUDACC__
namespace gmx5x
{

// Valid through graph replay. The caller supplies original-order exclusions,
// box and initial slot permutation, and owns all input/output particle arrays.
// Use an instance on one stream at a time, even across graph replays.
// Rebuild is only legal BEFORE force accumulation. Forces must be zeroed
// before additive kernels or overwritten by an exclusive full-row producer.
// A nonzero error is sticky and invalidates all results from the batch.
enum ListFailure : int
{
    BadBox = 1,
    BadCoordinate = 2,
    RowOverflow = 4,
    DeltaOverflow = 8,
};

class DeviceList
{
public:
    DeviceList(CgListConfig config, int rowCapacity);
    ~DeviceList();
    DeviceList(const DeviceList&) = delete;
    DeviceList& operator=(const DeviceList&) = delete;

    void rebuild(CgSlots slots, const double* box, CgExclusions exclusions, cudaStream_t stream);
    void prune(const float4* x, const double* box, cudaStream_t stream);
    const CgPairList* outer() const;
    const CgPairList* inner() const;
    CgListTarget innerTarget() const;
#ifdef GMX5X_DIRECT_ROWS
    CgListTarget splitTarget() const;
    int splitCapacity() const;
#endif
#ifdef GMX5X_ROLLING
    CgListTarget bank(int index) const;
    int bankCapacity() const;
    void roll(const float4* x,const double* box,int dest,int part,int parts,cudaStream_t stream);
#endif
    int innerWidth() const;
    int* errorBuffer();
    const int* error() const;
    int getError(cudaStream_t stream) const; // host synchronization outside a graph
    std::size_t bytes() const;

private:
    friend struct SearchTrials;
    struct Impl;
    Impl* impl_;
};
} // namespace gmx5x
#endif
#endif
