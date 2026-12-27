// CG-V79: the kernels for the beads' pair forces behind the sums for PLUMED alone, to see registers and spills without compiling the whole engine (ORION). Object only: nvcc -c -Xptxas -v,-warn-spills
#include "atlas_v79_pairs.cuh"
#include "orion_v79_cards.cuh"

using namespace gmx5x::v79;

static_assert(sizeof(nb::Args) + sizeof(SumsInFront) <= 4096 && sizeof(nb::DirectArgs) + sizeof(SumsInFront) <= 4096, "too much for the arguments of a launch");
void* kernels[2];
void  use()
{
    kernels[0] = reinterpret_cast<void*>(&nb::pairBehindKernel<nb::Lj, SumsInFront>);
    kernels[1] = reinterpret_cast<void*>(&nb::directBehindKernel<nb::Lj, SumsInFront>);
}
