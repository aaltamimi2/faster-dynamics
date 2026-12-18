// Independent Verlet-buffer energy-drift & pressure-error audit using stock GROMACS main's
// unmodified calcVerletBufferSize() and verletBufferPressureError() on the prepared prod.tpr.
//
// Because calc_verletbuf.h does not export the raw energy-drift rate directly, for any radius r_nm
// we invert calcVerletBufferSize(mtop, rho, ir, /*pTol=*/pDisable, nstlist, lifetime, -1, list)
// (pressure constraint disabled; verified against calc_verletbuf.cpp) via 48-step log-space
// bisection on ir.verletbuf_tol in [1e-30, 1e2] (32/2^48 = 1.1e-13 decades, exact to FP32 real):
//   - e_upper(r_nm): smallest tol with calcVerletBufferSize(tol, pDisable) <= r_nm
//     (guaranteed conservative UPPER bound on the GROMACS energy-drift rate at r_nm,
//      accounting for any upward rounding in calcVerletBufferSize).
//   - e_lower(r_nm): smallest tol with calcVerletBufferSize(tol, pDisable) <= r_nm + 0.001 nm
//     (brackets the 0.001 nm discretization step).
// Thus e_outer_up + e_inner_up <= ir.verletbuf_tol is a strict, conservative certificate directly
// from stock GROMACS main's own kinetic model (zero reimplementation drift).
//
// Optional trailing CLI args: [outer_nm inner_nm stride] to also audit a specific deployed triple
// (and an optional env var GMX5X_PTOL_DISABLE, default -1, verified against calc_verletbuf.cpp).
//
// Build on VM with the exact compile_commands.json flags of calc_verletbuf.cpp (see astra_budget.sh).
// Owner lock in BOARD.md: src/neon_* ([NEON], 2026-12-17).
#include "gmxpre.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "gromacs/fileio/tpxio.h"
#include "gromacs/mdlib/calc_verletbuf.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/topology/topology.h"
#include "gromacs/utility/gmxmpi.h"

namespace
{

real getPDisable()
{
    if (const char* s = std::getenv("GMX5X_PTOL_DISABLE"))
    {
        return static_cast<real>(std::atof(s));
    }
    return static_cast<real>(-1.0);
}

// Smallest tol in [1e-30, 1e2] such that calcVerletBufferSize(tol, pDisable) <= targetR.
double invertEnergyTol(const gmx_mtop_t&         mtop,
                       real                      rho,
                       t_inputrec&               ir,
                       real                      pDisable,
                       int                       nstlist,
                       int                       lifetime,
                       const VerletbufListSetup& list,
                       real                      targetR)
{
    const real savedRlist = ir.rlist;
    const real savedTol   = ir.verletbuf_tol;
    ir.rlist              = std::max(ir.rcoulomb, ir.rvdw);
    auto restore          = [&]() {
        ir.rlist         = savedRlist;
        ir.verletbuf_tol = savedTol;
    };
    auto evalR = [&](double tol) -> real {
        ir.verletbuf_tol = static_cast<real>(tol);
        return calcVerletBufferSize(mtop, rho, ir, pDisable, nstlist, lifetime, -1, list);
    };
    double lo = -30.0; // tightest tol -> largest r
    double hi = 2.0;   // loosest tol  -> smallest r
    if (evalR(std::pow(10.0, lo)) <= targetR)
    {
        restore();
        return std::pow(10.0, lo);
    }
    if (evalR(std::pow(10.0, hi)) > targetR)
    {
        restore();
        return std::pow(10.0, hi);
    }
    for (int it = 0; it < 48; ++it)
    {
        const double mid = 0.5 * (lo + hi);
        if (evalR(std::pow(10.0, mid)) <= targetR)
        {
            hi = mid;
        }
        else
        {
            lo = mid;
        }
    }
    restore();
    return std::pow(10.0, hi);
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 2 && argc != 5)
    {
        std::fprintf(stderr, "usage: neon_verlet_energy_audit prod.tpr [outer_nm inner_nm stride]\n");
        return 2;
    }
    const real pDisable = getPDisable();
    t_state    state;
    t_inputrec ir;
    gmx_mtop_t mtop;
    read_tpx_state(argv[1], &ir, &state, &mtop);
    const real rc  = std::max(ir.rcoulomb, ir.rvdw);
    const real rho = computeEffectiveAtomDensity(state.x, state.box, rc, MPI_COMM_NULL);
    const int  n   = ir.nstlist;
    const real p   = ir.verletBufferPressureTolerance;
    const real e   = ir.verletbuf_tol;
    if (e <= 0 || n <= 1)
    {
        throw std::runtime_error("Expected positive verletbuf_tol and nstlist > 1");
    }
    const VerletbufListSetup list{ 1, 1 };
    const VerletbufListSetup list41{ 4, 1 };
    const VerletbufListSetup listStock{ 8, 8 };

    const real inputRlist = ir.rlist;
    ir.rlist              = rc;
    const real rEnerOuter11 = calcVerletBufferSize(mtop, rho, ir, pDisable, n, n - 1, -1, list);
    const real rEnerOuter41 = calcVerletBufferSize(mtop, rho, ir, pDisable, n, n - 1, -1, list41);
    const real rEnerOuter88 = calcVerletBufferSize(mtop, rho, ir, pDisable, n, n - 1, -1, listStock);
    const real rFullOuter88 = calcVerletBufferSize(mtop, rho, ir, (p > 0) ? p : pDisable, n, n - 1, -1, listStock);
    const real rFullOuter11 = calcVerletBufferSize(mtop, rho, ir, (p > 0) ? p : pDisable, n, n - 1, -1, list);
    ir.rlist                = inputRlist;
    const double eStock88Up = invertEnergyTol(mtop, rho, ir, pDisable, n, n - 1, listStock, rFullOuter88);
    const double eCheckEner = invertEnergyTol(mtop, rho, ir, pDisable, n, n - 1, list, rEnerOuter11);

    std::printf("# natoms=%d density=%.9g input_rlist=%.6f rc=%.6f nstlist=%d dt=%.6f e_tol=%.9g p_tol=%.9g p_disable=%.3g\n",
                mtop.natoms, rho, ir.rlist, rc, n, ir.delta_t, e, p, pDisable);
    std::printf("# ener_only_outer_1x1=%.4f (inv_check=%.4e) ener_only_outer_4x1=%.4f ener_only_outer_8x8=%.4f full_outer_1x1=%.4f full_outer_8x8=%.4f e_upper_8x8=%.4e\n",
                rEnerOuter11, eCheckEner, rEnerOuter41, rEnerOuter88, rFullOuter11, rFullOuter88, eStock88Up);

    if (argc == 5)
    {
        const real   oNm   = static_cast<real>(std::atof(argv[2]));
        const real   iNm   = static_cast<real>(std::atof(argv[3]));
        const int    st    = std::atoi(argv[4]);
        const real   pOut  = verletBufferPressureError(mtop, rho, ir, n, false, oNm, list);
        const real   pIn   = verletBufferPressureError(mtop, rho, ir, st, false, iNm, list);
        const double eOutU = invertEnergyTol(mtop, rho, ir, pDisable, n, n - 1, list, oNm);
        const double eOutL = invertEnergyTol(mtop, rho, ir, pDisable, n, n - 1, list, oNm + static_cast<real>(0.001));
        const double eInU  = invertEnergyTol(mtop, rho, ir, pDisable, st, st - 1, list, iNm);
        const double eInL  = invertEnergyTol(mtop, rho, ir, pDisable, st, st - 1, list, iNm + static_cast<real>(0.001));
        const double eInUr = invertEnergyTol(mtop, rho, ir, pDisable, st, st, list, iNm);
        std::printf("# DEPLOYED outer=%.4f inner=%.4f stride=%d p_outer=%.6g p_inner=%.6g p_sum=%.6g e_outer=[%.4e,%.4e] e_inner=[%.4e,%.4e] e_sum_up=%.4e e_ratio_up=%.4e e_inner_rolling_up=%.4e\n",
                    oNm, iNm, st, pOut, pIn, double(pOut) + double(pIn),
                    eOutL, eOutU, eInL, eInU, eOutU + eInU, (eOutU + eInU) / double(e), eInUr);
    }

    std::puts("fraction_outer\touter_nm\tp_outer\te_outer_lo\te_outer_up\tstride\tinner_nm\t"
              "e_only_inner_nm\tp_inner\te_inner_lo\te_inner_up\tp_sum\te_sum_up\te_ratio\tp_ok\te_ok");

    const std::vector<float> fracs = (p > 0)
                                             ? std::vector<float>{ 1.0f, 0.999f, 0.998f, 0.995f, 0.99f,
                                                                   0.98f, 0.96f, 0.94f, 0.90f, 0.85f,
                                                                   0.80f, 0.50f }
                                             : std::vector<float>{ 1.0f };
    for (float frac : fracs)
    {
        const real   pOuterLim = (p > 0) ? (p * frac) : pDisable;
        const real   outer     = calcVerletBufferSize(mtop, rho, ir, pOuterLim, n, n - 1, -1, list);
        const real   pOuter    = verletBufferPressureError(mtop, rho, ir, n, false, outer, list);
        const double eOuterU   = invertEnergyTol(mtop, rho, ir, pDisable, n, n - 1, list, outer);
        const double eOuterL   = invertEnergyTol(mtop, rho, ir, pDisable, n, n - 1, list, outer + static_cast<real>(0.001));
        const real   pInnerLim = (p > 0 && p > pOuter) ? (p - pOuter) : pDisable;
        for (int stride : { 4, 5, 6, 8, 10, 12, 13, 16, 20 })
        {
            if (stride >= n) continue;
            const real   inner     = calcVerletBufferSize(mtop, rho, ir, pInnerLim, stride, stride - 1, -1, list);
            ir.rlist               = rc;
            const real   eOnlyIn   = calcVerletBufferSize(mtop, rho, ir, pDisable, stride, stride - 1, -1, list);
            ir.rlist               = inputRlist;
            const real   pInner    = verletBufferPressureError(mtop, rho, ir, stride, false, inner, list);
            const double eInnerU   = invertEnergyTol(mtop, rho, ir, pDisable, stride, stride - 1, list, inner);
            const double eInnerL   = invertEnergyTol(mtop, rho, ir, pDisable, stride, stride - 1, list, inner + static_cast<real>(0.001));
            const double pSum      = double(pOuter) + double(pInner);
            const double eSum      = eOuterU + eInnerU;
            const int    pOk       = (p <= 0 || pSum <= double(p)) ? 1 : 0;
            const int    eOk       = (eSum <= double(e)) ? 1 : 0;
            std::printf("%.3f\t%.4f\t%.9g\t%.4e\t%.4e\t%d\t%.4f\t%.4f\t%.9g\t%.4e\t%.4e\t%.9g\t%.4e\t%.4e\t%d\t%d\n",
                        frac, outer, pOuter, eOuterL, eOuterU, stride, inner, eOnlyIn, pInner,
                        eInnerL, eInnerU, pSum, eSum, eSum / double(e), pOk, eOk);
        }
    }
    return 0;
}
