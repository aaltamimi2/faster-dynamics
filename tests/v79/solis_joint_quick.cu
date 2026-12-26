// Only the mesh with both guests, to see registers quickly: a small stand-in for the forces of the pairs. For the real ones see solis_joint_kernels.cu.
#include "solis_v79_mesh.cuh"
using namespace gmx5x::v79;
namespace lab
{
template<class Guest>
__global__ void __launch_bounds__(1024, 1) alone(const Guest guest, float* out)
{
    const int b = guest.place();
    if (b >= 0) out[b] = 1.0f;
}
extern void (*const flat[])(const ewald::MeshPhases<false>, float*);
extern void (*const tilted[])(const ewald::MeshPhases<true>, float*);
void (*const flat[])(const ewald::MeshPhases<false>, float*)  = { alone<ewald::MeshPhases<false>> };
void (*const tilted[])(const ewald::MeshPhases<true>, float*) = { alone<ewald::MeshPhases<true>> };
}
