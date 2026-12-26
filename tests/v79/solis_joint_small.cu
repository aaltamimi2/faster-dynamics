// The launch of the bonded terms with the small work of the mesh and of the excluded pairs, for spills.sh and lab.sh.
#include "solis_v79_mesh.cuh"
#include "atlas_v79_nb.cuh"
#include "kira_v79_terms.cuh"
#include "orion_v79_loop.cuh"
using namespace gmx5x::v79;
namespace lab
{
using More = Both<ewald::LocateWork, nb::ExcludedWork>;
extern void (*const terms[])(const State, const Step, const kira::TermDev, const kira::PullDev, const int, const More);
void (*const terms[])(const State, const Step, const kira::TermDev, const kira::PullDev, const int, const More) = { kira::termsAndKernel<false, More>, kira::termsAndKernel<true, More> };
extern void (*const alone[])(const More);
void (*const alone[])(const More) = { moreKernel<More> };
}
