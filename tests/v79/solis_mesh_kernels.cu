// All kernels of solis_v79_mesh.cuh and solis_v79_waves.cuh, for solis_spills.sh.
#include "solis_v79_mesh.cuh"

using namespace gmx5x::v79;

void launchMesh(cudaStream_t stream, const Mesh& mesh, const State& st, const Step& now)
{
    mesh.remap(stream, st);
    mesh.forces(stream, st, now);
}
Mesh* makeMesh(const System& s, const Frame& now, const Card& card) { return new Mesh(s, planCharges(s, now, [](double) { return true; }, card), card); }
