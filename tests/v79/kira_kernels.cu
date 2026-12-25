// All kernels of KIRA's parts, for the table of registers and spills with nvcc (six architectures). Nothing to run.
#include "kira_v79_input.hpp"
#include "kira_v79_terms.cuh"
#include "kira_v79_update.cuh"

int main(int argc, char**)
{
    if (argc < 1000) return 0; // never: the calls below only make the compiler build every variant
    using namespace gmx5x::v79;
    System        s;
    const Card    card{};
    Terms         terms(s, card);
    Update        update(s, card);
    State         st{};
    Step          k{};
    terms.remap(nullptr, st), terms.forces(nullptr, st, k), terms.pull(nullptr, st, k), terms.spread(nullptr, st, k);
    update.remap(nullptr, st), update.step(nullptr, st, k, nullptr, nullptr), update.sites(nullptr, st, k);
}
