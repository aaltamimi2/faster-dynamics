// CG-V79: all variants of togetherKernel alone, to see registers and spills without compiling the whole engine (ORION). Object only: nvcc -c -Xptxas -v,-warn-spills
#include "atlas_v79_pairs.cuh"
#include "solis_v79_mesh.cuh"

using namespace gmx5x::v79;

template<int K, class Beads, int KQ, class Guest>
void both(void** out)
{
    out[0] = reinterpret_cast<void*>(&nb::togetherKernel<K, KQ, Beads, nb::DirectArgs, Guest>);
    out[1] = reinterpret_cast<void*>(&nb::togetherKernel<K, KQ, Beads, nb::DividedArgs, Guest>);
}
template<int KQ, class Guest>
void all(void** out)
{
    both<nb::Lj, nb::Args, KQ, Guest>(out);
    both<nb::Lj, nb::DirectArgs, KQ, Guest>(out + 2);
}
void* kernels[12];
void  use()
{
    all<nb::Ewald, ewald::MeshPhases<false>>(kernels);
    all<nb::Ewald, ewald::WavesAnd<nb::ExcludedWork>>(kernels + 4);
    all<nb::Field, nb::FieldGuest>(kernels + 8);
}
