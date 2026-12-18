// GROMACS NBNXM uses c_pbcShiftBackward, i.e. a non-central shift index
// lower than the central one. For an orthorhombic box, z then y then x
// determines the sign. Shift the appropriate *position* before subtraction.
// Reassociating (xi - box) - xj to (xi - xj) - box changes contacts close to
// rvdw in float32. This policy also makes both halves of a full list agree.
#ifndef GMX5X_ASTRA_PBC_CUH
#define GMX5X_ASTRA_PBC_CUH
#include <cuda_runtime.h>
namespace gmx5x
{
__device__ __forceinline__ float3 nbnxmDisplacement(float4 a,float4 b,float3 box,float3 inv)
{
    float3 q=make_float3(rintf((a.x-b.x)*inv.x),rintf((a.y-b.y)*inv.y),rintf((a.z-b.z)*inv.z));
    const float orient=(q.z!=0.0f)?q.z:((q.y!=0.0f)?q.y:q.x);
    const float3 t=make_float3(q.x*box.x,q.y*box.y,q.z*box.z);
    return orient>=0.0f ? make_float3((a.x-t.x)-b.x,(a.y-t.y)-b.y,(a.z-t.z)-b.z)
                         : make_float3(a.x-(b.x+t.x),a.y-(b.y+t.y),a.z-(b.z+t.z));
}
} // namespace gmx5x
#endif
