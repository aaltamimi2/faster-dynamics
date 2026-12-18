// Query stock GROMACS main on the prepared production TPR, without running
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
        std::fprintf(stderr, "usage: astra_budget prod.tpr\n");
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

    const VerletbufListSetup list{1,1};
    std::puts("fraction_outer\touter_nm\touter_bar\tp_inner\tstride\trolling_nm\tsync_nm\tinner_bar\tcombined_bar");
    for (float fraction : {1.f,0.999f,0.998f,0.995f,0.99f,0.98f,0.96f,0.94f,0.90f,0.85f,0.8f,0.75f,0.6f,0.5f,0.4f,0.3f,0.2f,0.1f,0.05f,0.02f})
    {
        const real outer=calcVerletBufferSize(mtop,rho,ir,p*fraction,n,n-1,-1,list);
        const real error=verletBufferPressureError(mtop,rho,ir,n,false,outer,list);
        if(!(p>error && error>=0)) throw std::logic_error("Invalid outer pressure estimate");
        for (int stride : {4,5,6,7,8,9,10,12,13,16,17,20,25})
        {
            if(stride>=n) continue;
            const real rolling=calcVerletBufferSize(mtop,rho,ir,p-error,stride,stride,-1,list);
            const real sync=calcVerletBufferSize(mtop,rho,ir,p-error,stride,stride-1,-1,list);
            const real inner=verletBufferPressureError(mtop,rho,ir,stride,false,sync,list);
            std::printf("%.3f\t%.3f\t%.9g\t%.9g\t%d\t%.3f\t%.3f\t%.9g\t%.9g\n",
                        fraction,outer,error,p-error,stride,rolling,sync,inner,error+inner);
        }
    }
    return 0;
}
