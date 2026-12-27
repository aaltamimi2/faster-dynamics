// CG-V79.2: the kernels with a direct Ewald sum in small pieces, alone, to see registers and spills without compiling the whole engine (ORION). Object only: nvcc -c -Xptxas -v
#include "atlas_v79_pairs.cuh"
#include "kira_v79_terms.cuh"
#include "kira_v79_update.cuh"
#include "solis_v79_mesh.cuh"
#include "orion_v79_loop.cuh"

using namespace gmx5x::v79;

template<class More>
void all(void** out)
{
    out[0] = reinterpret_cast<void*>(&moreKernel<More>);
    out[1] = reinterpret_cast<void*>(&kira::termsAndKernel<false, false, More>);
    out[2] = reinterpret_cast<void*>(&kira::termsAndKernel<false, true, More>);
    out[3] = reinterpret_cast<void*>(&kira::termsAndKernel<true, false, More>);
    out[4] = reinterpret_cast<void*>(&kira::termsAndKernel<true, true, More>);
}
void* kernels[40];
void  use()
{
    all<nb::HalfWork<>>(kernels);
    all<nb::ChargeWork>(kernels + 5);
    all<ewald::WaveWork<>>(kernels + 10);
    all<Both<ewald::WaveWork<>, nb::HalfWork<>>>(kernels + 15);
    // on steps with the virial they have a launch of their own
    kernels[20] = reinterpret_cast<void*>(&moreKernel<Both<ewald::WaveWork<true>, nb::HalfWork<nb::Planar>>>);
    kernels[21] = reinterpret_cast<void*>(&moreKernel<Both<ewald::WaveWork<true>, nb::HalfWork<nb::Virial>>>);
    kernels[22] = reinterpret_cast<void*>(&moreKernel<nb::HalfWork<nb::Planar>>);
    kernels[23] = reinterpret_cast<void*>(&moreKernel<nb::HalfWork<nb::Virial>>);
    kernels[24] = reinterpret_cast<void*>(&moreKernel<ewald::WaveWork<true>>);
}
