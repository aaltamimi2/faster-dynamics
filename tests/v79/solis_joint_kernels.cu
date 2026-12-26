// The launches of the forces between the charges with the phases of the mesh as guests, for spills.sh.
#include "solis_v79_mesh.cuh"
#include "atlas_v79_nb.cuh"
using namespace gmx5x::v79;
namespace lab
{
#ifndef ONLY_DIRECT
extern void (*const listed[])(const nb::Args, const ewald::MeshPhases<false>);
extern void (*const listedTilted[])(const nb::Args, const ewald::MeshPhases<true>);
void (*const listed[])(const nb::Args, const ewald::MeshPhases<false>)      = { nb::pairGuestKernel<nb::Ewald, ewald::MeshPhases<false>> };
void (*const listedTilted[])(const nb::Args, const ewald::MeshPhases<true>) = { nb::pairGuestKernel<nb::Ewald, ewald::MeshPhases<true>> };
#endif
#ifndef ONLY_LISTED
extern void (*const all[])(const nb::DirectArgs, const ewald::MeshPhases<false>);
extern void (*const allTilted[])(const nb::DirectArgs, const ewald::MeshPhases<true>);
void (*const all[])(const nb::DirectArgs, const ewald::MeshPhases<false>)      = { nb::directGuestKernel<nb::Ewald, ewald::MeshPhases<false>> };
void (*const allTilted[])(const nb::DirectArgs, const ewald::MeshPhases<true>) = { nb::directGuestKernel<nb::Ewald, ewald::MeshPhases<true>> };
#endif
}
