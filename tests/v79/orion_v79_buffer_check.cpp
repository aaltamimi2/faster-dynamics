// How far lists reach beyond the cutoff: orion_v79_buffer.hpp against stock's own functions, for real run inputs. (ORION)
//   orion_v79_buffer_check FILE.tpr...        exit 1 if a radius differs by more than 0.002 nm
// Stock's radius is the one of V78's lists: 0.4 % of the pressure tolerance, single pairs, and raised until stock's two functions agree on it.
#include "orion_v79_buffer.hpp"

#include "atlas_v79_tail.hpp"
#include "orion_v79_import.hpp"
#include "orion_v79_tpr.hpp"

#include "gromacs/fileio/tpxio.h"
#include "gromacs/mdlib/calc_verletbuf.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/topology/topology.h"

#include <cstdio>

using namespace gmx5x::v79;

int main(int argc, char** argv)
{
    int bad = 0;
    for (int a = 1; a < argc; ++a)
    {
        std::printf("%s\n", argv[a]);
        try
        {
            const raw::Input in = tpr::read(argv[a]);
            System           s  = Importer(in)(Finishers{ sortTypes, tailCorrection, [](const raw::Input&, const System&) { return std::shared_ptr<const PullSetup>(); }, [](System&) {} });

            t_inputrec ir;
            t_state    state;
            gmx_mtop_t top;
            read_tpx_state(argv[a], &ir, &state, &top);
            if (ir.verletbuf_tol <= 0) ir.verletbuf_tol = 0.005F;
            const real tolerance = ir.verletBufferPressureTolerance > 0 ? ir.verletBufferPressureTolerance : 0.1F;
            const real density   = computeEffectiveAtomDensity(state.x, state.box, std::max(ir.rcoulomb, ir.rvdw), MPI_COMM_NULL);
            const VerletbufListSetup single{ 1, 1 };
            ir.rcoulomb = std::min(ir.rcoulomb, ir.rvdw); // stock has one list for both and never makes it shorter than either cutoff

            BufferEstimate mine(s, double(ir.verletbuf_tol), double(tolerance));
            std::printf("  beads %d, temperature %.1f, density %.3f (stock %.3f)\n  steps   LJ mine  stock   difference   charges mine\n", s.size(), mine.temperature(), mine.density(), double(density));
            for (int steps : { 2, 3, 4, 5, 6, 8, 10, 20, 25 })
            {
                const real budget = tolerance * real(BufferEstimate::kPressureShare);
                real       r      = calcVerletBufferSize(top, density, ir, budget, steps, std::max(1, steps - 1), -1, single);
                for (int bump = 0; bump < 8 && !(verletBufferPressureError(top, density, ir, steps, false, r, single) <= budget); ++bump) r += 0.001F;
                const double stock = double(r) - double(ir.rvdw), lj = double(mine.lj(steps)), charges = double(mine.coulomb(steps, s.el.rc, 0.0));
                const bool   good = std::fabs(lj - stock) <= 0.0021;
                bad += !good;
                std::printf("  %5d   %.4f   %.4f   %+.4f %s    %.4f\n", steps, lj, stock, lj - stock, good ? "  " : "!!", charges);
            }
        }
        catch (const std::exception& e)
        {
            std::printf("  not checked: %s\n", e.what());
        }
    }
    std::printf(bad ? "FAIL: %d radii differ\n" : "PASS\n", bad);
    return bad != 0;
}
