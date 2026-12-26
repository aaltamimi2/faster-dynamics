// The launch of the bonded terms with few charges and their excluded pairs behind them (reaction field), and that work by itself: for registers and spills (KIRA). -DSIX: with version 6 of my files
#include "atlas_v79_pairs.cuh"
#include "kira_v79_terms.cuh"
#include "kira_v79_update.cuh"
#include "orion_v79_loop.cuh"
using namespace gmx5x::v79;
namespace lab
{
using More   = nb::ChargeWork;
using Shared = void (*)(const State, const Step, const kira::TermDev, const kira::PullDev, const int, const int, const More);
extern const Shared terms[];
#ifdef SIX
const Shared terms[] = { kira::termsAndKernel<false, false, More>, kira::termsAndKernel<true, false, More>, kira::termsAndKernel<false, true, More>, kira::termsAndKernel<true, true, More> }; // the second one: pull forces
#else
const Shared terms[] = { kira::termsAndKernel<false, More>, kira::termsAndKernel<true, More> };
#endif
using Alone = void (*)(const More);
extern const Alone alone[];
const Alone alone[] = { moreKernel<More> };
}
