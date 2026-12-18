// Query stock GROMACS 2026.4 on the prepared production TPR, without running
// any dynamics. No .mdp edits. Diagnostic buffer values include pressure error.
// Build with the same include paths, defines and ABI as calc_verletbuf.cpp.
#include "gmxpre.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

#include "gromacs/fileio/tpxio.h"
#include "gromacs/mdlib/calc_verletbuf.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/topology/topology.h"
#include "gromacs/utility/gmxmpi.h"

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        std::fprintf(stderr, "usage: astra_verlet prod.tpr\n");
        return 2;
    }
    t_state state;
    t_inputrec ir;
    gmx_mtop_t mtop;
    read_tpx_state(argv[1], &ir, &state, &mtop);
    const real rho = computeEffectiveAtomDensity(
            state.x, state.box, std::max(ir.rcoulomb, ir.rvdw), MPI_COMM_NULL);
    const auto inputRadius = ir.rlist;
    const int n = ir.nstlist;
    const auto p = ir.verletBufferPressureTolerance;
    if (p <= 0 || ir.verletbuf_tol <= 0 || n <= 1)
    {
        throw std::runtime_error("Expected positive energy and pressure tolerances and nstlist>1");
    }
    std::printf("# natoms=%d density=%.9g input_rlist=%.9g nstlist=%d tol=%.9g p_tol=%.9g\n",
                mtop.natoms, rho, inputRadius, n, ir.verletbuf_tol, p);
    std::printf("ci\tcj\touter_nm\touter_err_bar\tprune_every\trolling_nm\tsynchronous_nm\n");
    for (auto list : {VerletbufListSetup{8,8}, {4,4}, {8,1}, {4,1}, {1,1}})
    {
        // runner.cpp updates rlist before calling pairlist_tuning.cpp.
        // The latter subtracts the outer pressure contribution and uses
        // lifetime=stride for rolling pruning, stride-1 if synchronous.
        ir.rlist = inputRadius;
        const real outer = calcVerletBufferSize(mtop, rho, ir, p, n, n-1, -1, list);
        ir.rlist = outer;
        const real error = verletBufferPressureError(mtop, rho, ir, n, false, outer, list);
        // As in stock setDynamicPairlistPruningParameters, p-error<=0
        // disables the pressure part of the inner solve. Report it explicitly.
        for (const int stride : {1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25})
        {
            if (stride >= n) continue;
            const real rolling = calcVerletBufferSize(mtop, rho, ir, p-error, stride, stride, -1, list);
            const real sync = stride == 1 ? std::max(ir.rvdw, ir.rcoulomb)
                   : calcVerletBufferSize(mtop, rho, ir, p-error, stride, stride-1, -1, list);
            std::printf("%d\t%d\t%.3f\t%.7g\t%d\t%.3f\t%.3f\n", list.cluster_size_i,
                        list.cluster_size_j, outer, error, stride, rolling, sync);
        }
    }
    return 0;
}
