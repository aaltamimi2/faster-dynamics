// Host launch arguments for L5/6. Included in a single CUDA translation unit
// with the graph recorder. Device pointers have fixed addresses across replays.
#ifndef GMX5X_ASTRA_STEP_CUH
#define GMX5X_ASTRA_STEP_CUH

#include "astra_pairlist.cuh"
#include "astra_system.hpp"
#include "neon_epoch_scheduler.hpp"

#ifdef __CUDACC__
namespace gmx5x
{
struct CgStep
{
    int               nAtoms, nTypes, waterType;
    CgSlots           slots;        // x.w = __int_as_float(type), v.w = inverse mass
    const CgPairList* list;         // current inner list on device
    const double*     box;          // orthorhombic diagonal on device, updated every PC
    const float2*     lj;           // [i*nTypes+j] = {6*C6, 12*C12} GROMACS nbfp
    const float*      lambda;       // one per TC group, read only on doTC
    const unsigned short* tcGroup;  // ORIGINAL order
    double*           forceVir6;    // xx, yy, zz, xy, xz, yz, native -0.5*r_ij (x) f_ij
    double*           shakeVir6;    // same layout, constraints only
    double*           potTerms6;    // LJ_SR, Coul_SR, Bond, Angle, ProperDih, ImproperDih
    float*            constrRmsd;
    int*              failure;      // atomicOr bit 0: LINCS warning, 1: nonfinite, 2+: specify
    float             cutoff2;
    float             dispShift;    // additive -rc^-6
    float             repShift;     // additive -rc^-12
    float             dt;
    int               ci;           // template dispatch, identical to list->Ci
    bool              fullList;
    // Resolve the actual absolute step on device for graph reuse. Native
    // VSITE3OUT velocities are evaluated analytically every 1000 steps.
    const std::int64_t* epochStartStep = nullptr;
    int                 epochOffset = 0;
#ifdef GMX5X_LIST_V10
    const float2*       typedLj = nullptr; // same LJ table with row stride 16
#endif
#ifdef GMX5X_LIST_V12
    unsigned            bondedTypes = 0; // types touched by the concurrent bonded pass
#endif
#ifdef GMX5X_DIRECT_ROWS
    const unsigned*     codes = nullptr;
    const int*          ends = nullptr;
    int                 rowCapacity = 0;
#endif
#ifdef GMX5X_LIST_V20
    float4*             nextX = nullptr; // write-only alternate for fused B force/integration steps
#endif
#ifdef GMX5X_ROLLING
    // Address arrays directly. The concurrent pruner can republish a
    // descriptor while the force kernel reads disjoint groups in that bank.
    const unsigned*    rollCodes[2]={};
    const int*         rollEnds[2]={};
    unsigned           bankBits=0;
    int                rollParts=0,rollCap=0;
#endif
    // Trace-only pressure reduction is valid only for isotropic coupling.
    // Leave it off in standalone clients that do not import a barostat.
    bool               isotropic=false;
};
// Contract for OPUS wrappers, called asynchronously on a single stream.
// Nonbonded runs first on zeroed forces. Bonded kernels add to forces.
// All force kernels add to virial and potential terms iff bCalcVir and
// bCalcEner respectively. A's constrained update zeroes f after use, B's
// fused update in the engine does so. No override of geometric cutoffs.
} // namespace gmx5x
#endif
#endif
