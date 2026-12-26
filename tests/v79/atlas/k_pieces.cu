// All kernels that step_pieces changes, for the compiler: registers and spills (nvcc.sh -f k_pieces.cu). ChargeWork in blocks of one piece, as in the launch of the terms, and of eight.
#include "orion_v79_system.hpp"
#include "orion_v79_state.cuh"
#include "atlas_v79_pairs.cuh"
using namespace gmx5x::v79::nb;
template<class Work>
__global__ void __launch_bounds__(128) onePieceKernel(const Work w)
{
    w.run(blockIdx.x);
}
template<class Work>
__global__ void __launch_bounds__(1024, 1) eightPiecesKernel(const Work w)
{
    const int piece = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 7);
    if (piece < w.blocks()) w.run(piece, threadIdx.x & 127);
}
template __global__ void onePieceKernel<ChargeWork>(const ChargeWork);
template __global__ void eightPiecesKernel<ChargeWork>(const ChargeWork);
template __global__ void onePieceKernel<ExcludedWork>(const ExcludedWork);
template __global__ void gmx5x::v79::nb::directGuestKernel<Field, ExcludedGuest<Field>>(const DirectArgs, const ExcludedGuest<Field>);
template __global__ void gmx5x::v79::nb::pairGuestKernel<Field, ExcludedGuest<Field>>(const Args, const ExcludedGuest<Field>);
#define ALL(K) directKernel<Force, K>, directKernel<Planar, K>, directKernel<Virial, K>, directKernel<Energy, K>
namespace gmx5x_lab
{
DirectPtr   direct[]   = { ALL(Lj), ALL(LjSwitch), ALL(Field), ALL(Ewald) };
ExcludedPtr excluded[] = { excludedKernel<Force, Field>, excludedKernel<Energy, Field>, excludedKernel<Force, Ewald>, excludedKernel<Energy, Ewald> };
}
