// All kernels of the pair forces, for tools/nvcc.sh: registers, spills and messages of the compiler.
#include "atlas_v79_pairs.cuh"

using namespace gmx5x::v79;
void use(const System& s, const Frame& f, const ChargePlan& c, const Card& card, const Room& room, cudaStream_t stream, const uint4* p, const State& st, const Step& k)
{
    Pairs pairs(s, planPairs(s, f, c, card, room));
    pairs.order(stream, p, st), pairs.rows(stream, st, k), pairs.forces(stream, st, k);
}
