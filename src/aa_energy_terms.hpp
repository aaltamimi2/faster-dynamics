// GROMACS thermodynamic terms from AaEnergyRecord rows (VERA 0.3, K5 host side; spec section 10 energy series).
// Stock 2026 leap-frog definitions through the lab's stock-exact helpers (src/neon_coupling_kernels.cuh):
//   ekin = 1/2 (ekinh_old + ekinh)              sum_ekin, leap-frog average of the half-step KE tensors
//   T = 2 tr(ekin) / (N_dof k_B)                 calc_temp
//   P_ab = (ekin_ab - Xi_ab) * presfac * 2 / V   calc_pres, Xi = force (incl. PME) + constraint virial
//   Etot = Epot + tr(ekin); Econs = Etot + sum(therm_integral) + baros_integral   NPT_energy (V-rescale, C-rescale)
//   pV = V P / presfac; Enthalpy = Etot + pV; Density = M amu / (V nm^3)
// No dispersion correction (the AA mdps leave DispCorr = no). Constr. rmsd is 0 here for water-only systems (stock
// reports 0 too: SETTLE is not part of it); the LINCS value for DDAO arrives with the solute update (M2).
// Slot -> GROMACS term map per NOVA's src/aa_types.cuh.
#ifndef GMX5X_AA_ENERGY_TERMS_HPP
#define GMX5X_AA_ENERGY_TERMS_HPP

#include <cstdint>
#include <cstdio>
#include <string>

#include "aa_md_gpu.hpp"

namespace gmx5x
{
namespace aa
{

struct AaThermoParams
{
    double nrdf          = 0.0;  // 42,188 (DDAO) / 42,105 (W7018)
    double totalMassAmu  = 0.0;  // sum of topology masses
    double dt            = 0.002;
    double initTime      = 0.0;  // tinit: t = tinit + dt * step
    double barosIntegral = 0.0;  // C-rescale bookkeeping (M2); 0 for NVT/NVE
};

struct AaThermoRow
{
    int64_t step = 0;
    double  time = 0.0;
    double  slots[kEnerCount] = {};
    double  ljSr = 0, coulSr = 0, coulRecip = 0, lj14 = 0, coul14 = 0, bond = 0, angle = 0, dihProp = 0, dihImp = 0;
    double  potential = 0, kinetic = 0, total = 0, conserved = 0, temperature = 0, pressure = 0;
    double  pres[6] = {}, vir[6] = {}, ekin[6] = {};  // ABI order xx, yy, zz, xy, xz, yz
    double  box[3] = {}, volume = 0, density = 0, pv = 0, enthalpy = 0;
    double  constrRmsd = 0, thermIntegral = 0, barosIntegral = 0, nrdf = 0;
    int     overflowFlags = 0;
};

inline AaThermoRow aaThermoRow(const AaEnergyRecord& r, const AaThermoParams& tp)
{
    AaThermoRow row;
    row.step = r.step;
    row.time = tp.initTime + tp.dt * double(r.step);
    for (int k = 0; k < kEnerCount; ++k)
    {
        row.slots[k] = r.energy[k];
        row.potential += r.energy[k];
    }
    row.ljSr      = r.energy[kEnerLjSr];
    row.coulSr    = r.energy[kEnerCoulSr] + r.energy[kEnerCoulExcl] + r.energy[kEnerCoulSelf];
    row.coulRecip = r.energy[kEnerPmeRecip] + r.energy[kEnerCoulBackground];
    row.lj14      = r.energy[kEnerLj14];
    row.coul14    = r.energy[kEnerCoul14];
    row.bond      = r.energy[kEnerBond];
    row.angle     = r.energy[kEnerAngle];
    row.dihProp   = r.energy[kEnerDihProp];
    row.dihImp    = r.energy[kEnerDihImp];

    gmx5x::CouplingParams p{};
    p.ngtc    = 1;
    p.nrdf[0] = tp.nrdf;
    gmx5x::CouplingState s{};
    for (int k = 0; k < 6; ++k)
    {
        s.ekinh[0][k]    = r.ekinh[k];
        s.ekinhOld[0][k] = r.ekinhOld[k];
    }
    for (int d = 0; d < 3; ++d)
    {
        s.lastBox[d] = r.box[d];
        row.box[d]   = r.box[d];
    }
    double forceVir[6];
    for (int k = 0; k < 6; ++k)
    {
        forceVir[k] = r.virialForce[k] + r.virialPme[k];
        row.vir[k]  = forceVir[k] + r.virialConstraint[k];
    }
    gmx5x::computeFullEkinAndPressure(p, s, forceVir, r.virialConstraint);
    for (int k = 0; k < 6; ++k)
    {
        row.pres[k] = s.pres[k];
        row.ekin[k] = s.ekinTotal[k];
    }
    row.kinetic       = s.ekinFullScalar;
    row.temperature   = s.tempFull;
    row.pressure      = s.scalarPres;
    row.total         = row.potential + row.kinetic;
    row.thermIntegral = r.thermIntegral;
    row.barosIntegral = tp.barosIntegral + r.barosIntegral;  // stock NPT_energy: + baros_integral (C-rescale)
    row.conserved     = row.total + row.thermIntegral + row.barosIntegral;
    row.volume        = r.box[0] * r.box[1] * r.box[2];
    row.density       = tp.totalMassAmu * gmx5x::c_amu / (row.volume * gmx5x::c_nano * gmx5x::c_nano * gmx5x::c_nano);
    row.pv            = row.volume * row.pressure / gmx5x::c_presfac;
    row.enthalpy      = row.total + row.pv;
    row.nrdf          = tp.nrdf;
    row.overflowFlags = r.overflowFlags;
    return row;
}

inline const char* aaThermoCsvHeader()
{
    return "step,time,slot_lj_sr,slot_coul_sr,slot_coul_excl,slot_pme_recip,slot_lj14,slot_coul14,slot_bond,"
           "slot_angle,slot_dih_prop,slot_dih_imp,slot_coul_self,slot_coul_background,"
           "LJ (SR),Coulomb (SR),Coul. recip.,LJ-14,Coulomb-14,Bond,Angle,Proper Dih.,Per. Imp. Dih.,"
           "Potential,Kinetic En.,Total Energy,Conserved En.,Temperature,Pressure,"
           "Pres-XX,Pres-YY,Pres-ZZ,Pres-XY,Pres-XZ,Pres-YZ,Vir-XX,Vir-YY,Vir-ZZ,Vir-XY,Vir-XZ,Vir-YZ,"
           "Box-X,Box-Y,Box-Z,Volume,Density,pV,Enthalpy,Constr. rmsd,therm_integral,baros_integral,ndof,"
           "overflow_flags";
}

// One CSV line, every double at 17 significant digits (spec section 10).
inline std::string aaThermoCsvLine(const AaThermoRow& w)
{
    std::string out = std::to_string(w.step);
    char        buf[40];
    auto        put = [&](double v) {
        std::snprintf(buf, sizeof(buf), ",%.17g", v);
        out += buf;
    };
    put(w.time);
    for (double v : w.slots)
    {
        put(v);
    }
    for (double v : { w.ljSr, w.coulSr, w.coulRecip, w.lj14, w.coul14, w.bond, w.angle, w.dihProp, w.dihImp,
                      w.potential, w.kinetic, w.total, w.conserved, w.temperature, w.pressure })
    {
        put(v);
    }
    for (double v : w.pres)
    {
        put(v);
    }
    for (double v : w.vir)
    {
        put(v);
    }
    for (double v : { w.box[0], w.box[1], w.box[2], w.volume, w.density, w.pv, w.enthalpy, w.constrRmsd,
                      w.thermIntegral, w.barosIntegral, w.nrdf })
    {
        put(v);
    }
    out += "," + std::to_string(w.overflowFlags);
    return out;
}

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_ENERGY_TERMS_HPP
