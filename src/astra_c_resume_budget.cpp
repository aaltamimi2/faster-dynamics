// Recompute both Verlet radii from the full-precision restart frame.
// This diagnostic links only to unmodified GROMACS, using the original TPR.
#include "gmxpre.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "gromacs/fileio/checkpoint.h"
#include "gromacs/fileio/tpxio.h"
#include "gromacs/mdlib/calc_verletbuf.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/topology/topology.h"
#include "gromacs/trajectory/trajectoryframe.h"
#include "gromacs/utility/gmxmpi.h"
#include "gromacs/utility/smalloc.h"

int main(int argc, char** argv)
{
    if (argc != 5)
    {
        std::fprintf(stderr, "usage: resume_budget prod.tpr md.cpt stride share\n");
        return 2;
    }
    t_state state;
    t_inputrec ir;
    gmx_mtop_t top;
    read_tpx_state(argv[1], &ir, &state, &top);
    t_trxframe fr{};
    gmx::read_checkpoint_trxframe(argv[2], &fr);
    const int stride = std::atoi(argv[3]);
    const real share = std::atof(argv[4]);
    if (!fr.bStep || !fr.bX || !fr.bV || !fr.bBox || fr.natoms!=top.natoms || fr.step<=0
        || stride<2 || stride>ir.nstlist || !(share>0 && share<=1))
    {
        throw std::runtime_error("Incomplete frame or invalid list setting");
    }
    for (int i=0; i<fr.natoms; ++i)
    {
        for (int d=0;d<3;++d) state.x[i][d]=fr.x[i][d];
    }
    sfree(fr.x);
    sfree(fr.v);
    const real rho=computeEffectiveAtomDensity(state.x,fr.box,std::max(ir.rcoulomb,ir.rvdw),MPI_COMM_NULL);
    const auto p=ir.verletBufferPressureTolerance;
    const auto ns=ir.nstlist;
    const VerletbufListSetup atom{1,1};
    const real outer=calcVerletBufferSize(top,rho,ir,p*share,ns,ns-1,-1,atom);
    const real loss=verletBufferPressureError(top,rho,ir,ns,false,outer,atom);
    const real inner=calcVerletBufferSize(top,rho,ir,p-loss,stride,stride-1,-1,atom);
    const real residual=verletBufferPressureError(top,rho,ir,stride,false,inner,atom);
    if (!(loss>0 && loss<=p*share && residual>=0 && residual<=p-loss && outer>=inner))
    {
        throw std::runtime_error("Exceeded combined pressure budget");
    }
    std::printf("{\"n\":%d,\"step\":%lld,\"box\":[%.17g,%.17g,%.17g],\"rho\":%.17g,"
                "\"stride\":%d,\"fraction\":%.9g,\"outer\":%.17g,\"p_loss\":%.17g,"
                "\"inner\":%.17g,\"inner_loss\":%.17g,\"tolerance\":%.17g}\n",
                fr.natoms,static_cast<long long>(fr.step),fr.box[0][0],fr.box[1][1],fr.box[2][2],rho,
                stride,share,outer,loss,inner,residual,p);
}
