// Read both unrounded coupling integrals from the stock GROMACS checkpoint
// reader. read_checkpoint_trxframe() discards these fields, so include the
// unmodified reader in this diagnostic TU to access read_checkpoint_data().
// Do not link the diagnostic into either mdrun library.
#include "gmxpre.h"
#include "gromacs/fileio/checkpoint.cpp"
#include "gromacs/fileio/tpxio.h"
#include "gromacs/mdlib/coupling.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/topology/topology.h"

#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <stdexcept>

namespace gmx
{
static void auditWork(int argc, char** argv)
{
    t_inputrec ir;
    gmx_mtop_t top;
    t_state initial;
    read_tpx_state(argv[1], &ir, &initial, &top);
    XdrSerializer serializer(argv[2], "r");
    t_state state;
    std::vector<gmx_file_position_t> files;
    ReadCheckpointDataHolder modularData;
    const auto hdr=read_checkpoint_data(&serializer, &state, &files, &modularData);
    const auto& pc=ir.pressureCouplingOptions;
    if (hdr.isModularSimulatorCheckpoint || hdr.natoms!=top.natoms || hdr.ngtc!=1 ||
        state.therm_integral.size()!=1 || pc.epc!=PressureCoupling::CRescale ||
        pc.epct!=PressureCouplingType::Isotropic || ir.etc!=TemperatureCoupling::VRescale ||
        ir.eI!=IntegrationAlgorithm::MD || pc.nstpcouple!=5 || ir.nsttcouple!=10 ||
        ir.ld_seed!=810456 || ir.delta_t!=0.02 || ir.opts.ref_t[0]!=300 ||
        hdr.step<=0 || state.ekinstate.ekinh.size()!=1)
    {
        throw std::runtime_error("Expected a complete pre-update System C checkpoint");
    }
    if (argc==3)
    {
        if (hdr.step!=1 && hdr.step!=5)
        {
            throw std::runtime_error("The isolated thermostat window needs steps 1 and 5");
        }
        const auto& k=state.ekinstate.ekinh[0];
        std::printf("{\"step\":%lld,\"n\":%d,\"thermostat\":%.17g,\"barostat\":%.17g,"
                    "\"kinetic_diag\":[%.17g,%.17g,%.17g]}\n",
                    static_cast<long long>(hdr.step),hdr.natoms,state.therm_integral[0],
                    state.baros_integral,k(0,0),k(1,1),k(2,2));
        return;
    }
    if (hdr.step%ir.nsttcouple || hdr.step%pc.nstpcouple)
    {
        throw std::runtime_error("Unexpected final coupling phase");
    }
    tensor pres{}, forceVir{}, constraintVir{};
    for (int d=0; d<3; ++d)
    {
        pres[d][d]=static_cast<real>(std::stod(argv[d+3]));
        forceVir[d][d]=static_cast<real>(std::stod(argv[d+6]));
        if (!(std::isfinite(pres[d][d]) && std::isfinite(forceVir[d][d]) && state.box[d][d]>0))
        {
            throw std::runtime_error("Nonfinite final pressure, virial or box");
        }
    }
    const double baro=state.baros_integral;
    double work=0.;
    Matrix3x3 mu{};
    // System C uses isotropic C-rescale and no constraints. Only the three
    // diagonal elements enter the update. doTC is false on this last step.
    pressureCouplingCalculateScalingMatrix<PressureCoupling::CRescale>(
        nullptr,hdr.step,pc,ir.ld_seed,ir.opts.ref_t[0],static_cast<real>(pc.nstpcouple*ir.delta_t),
        pres,state.box,forceVir,constraintVir,&mu,&work);
    std::printf("{\"step\":%lld,\"n\":%d,\"box\":[%.17g,%.17g,%.17g],\"thermostat\":%.17g,"
                "\"barostat\":%.17g,\"last_work\":%.17g,\"mu\":%.17g}\n",
                static_cast<long long>(hdr.step),hdr.natoms,state.box[0][0],state.box[1][1],
                state.box[2][2],state.therm_integral[0],baro,work,static_cast<double>(mu(0,0)));
}
} // namespace gmx

int main(int argc, char** argv)
{
    if (argc!=9 && argc!=3)
    {
        std::fprintf(stderr, "usage: work prod.tpr md.cpt [Pxx Pyy Pzz Vxx Vyy Vzz]\n");
        return 2;
    }
    gmx::auditWork(argc,argv);
}
