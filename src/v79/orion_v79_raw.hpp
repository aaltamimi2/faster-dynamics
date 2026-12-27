// CG-V79: a run as GROMACS describes it, before the importer makes a System of it (ORION). Host only, plain data, nothing refused here.
// Two sources fill it: orion_v79_tpr.hpp from a .tpr file without GROMACS, orion_v79_from_gmx.hpp inside mdrun from stock's own objects.
// Numbers are kept in double, whatever the precision of the source. Options are the numbers of stock's enums (md_enums.h of 2026).
#ifndef GMX5X_ORION_V79_RAW_HPP
#define GMX5X_ORION_V79_RAW_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace gmx5x
{
namespace v79
{
namespace raw
{

// Stock's InteractionFunction, in the order of file version 140
enum Func : int
{
    fBonds = 0, fG96Bonds, fMorse, fCubicBonds, fConnBonds, fHarmonic, fFene, fTabBonds, fTabBondsNc, fRestraintPot,
    fAngles = 10, fG96Angles, fRestrAngles, fLinearAngles, fCrossBondBonds, fCrossBondAngles, fUreyBradley, fQuarticAngles, fTabAngles,
    fPropers = 19, fRyckaert, fRestrDihedrals, fCbt, fFourier, fImpropers, fPerImpropers, fTabDihedrals, fCmap,
    fLj14 = 33, fCoul14, fLjC14Q, fLjCNb, fLjSr, fBuckingham,
    fPolarization = 48, fWaterPol, fThole, fAnharmPol, fPosRes, fFlatBottom, fDisRes, fDisResViol, fOriRes, fOriResDev, fAngRes, fAngResZ, fDihRes, fDihResViol,
    fConstr = 62, fConstrNc, fSettle, fVSite1, fVSite2, fVSite2Fd, fVSite3, fVSite3Fd, fVSite3Fad, fVSite3Out, fVSite4Fd, fVSite4Fdn, fVSiteN,
    fNNPot = 78,
    fCount = 95
};
struct FuncInfo
{
    const char* name;
    int         beads; // in one entry of a list, 0: not an interaction of listed beads
};
inline FuncInfo info(int f)
{
    static const std::map<int, FuncInfo> all = {
        { fBonds, { "bonds", 2 } }, { fG96Bonds, { "GROMOS bonds (2)", 2 } }, { fMorse, { "Morse bonds (3)", 2 } }, { fCubicBonds, { "cubic bonds (4)", 2 } },
        { fConnBonds, { "connections (5)", 2 } }, { fHarmonic, { "harmonic potentials (6)", 2 } }, { fFene, { "FENE bonds (7)", 2 } }, { fTabBonds, { "tabulated bonds (8)", 2 } },
        { fTabBondsNc, { "tabulated bonds (9)", 2 } }, { fRestraintPot, { "restraint potentials (10)", 2 } }, { fAngles, { "angles", 3 } }, { fG96Angles, { "GROMOS angles (2)", 3 } },
        { fRestrAngles, { "restricted angles (10)", 3 } }, { fLinearAngles, { "linear angles (9)", 3 } }, { fCrossBondBonds, { "cross bond-bond (3)", 3 } },
        { fCrossBondAngles, { "cross bond-angle (4)", 3 } }, { fUreyBradley, { "Urey-Bradley angles (5)", 3 } }, { fQuarticAngles, { "quartic angles (6)", 3 } },
        { fTabAngles, { "tabulated angles (8)", 3 } }, { fPropers, { "proper dihedrals", 4 } }, { fRyckaert, { "Ryckaert-Bellemans dihedrals (3)", 4 } },
        { fRestrDihedrals, { "restricted dihedrals (10)", 4 } }, { fCbt, { "combined bending-torsion (11)", 4 } }, { fFourier, { "Fourier dihedrals (5)", 4 } },
        { fImpropers, { "improper dihedrals (2)", 4 } }, { fPerImpropers, { "periodic impropers (4)", 4 } }, { fTabDihedrals, { "tabulated dihedrals (8)", 4 } }, { fCmap, { "CMAP", 5 } },
        { fLj14, { "pairs", 2 } }, { fLjC14Q, { "pairs with charges (2)", 2 } }, { fLjCNb, { "pairs_nb", 2 } }, { fPolarization, { "polarization", 2 } },
        { fWaterPol, { "water polarization", 5 } }, { fThole, { "Thole polarization", 4 } }, { fAnharmPol, { "anharmonic polarization", 2 } }, { fPosRes, { "position restraints", 1 } },
        { fFlatBottom, { "flat-bottomed position restraints", 1 } }, { fDisRes, { "distance restraints", 2 } }, { fOriRes, { "orientation restraints", 2 } },
        { fAngRes, { "angle restraints", 4 } }, { fAngResZ, { "angle restraints z", 2 } }, { fDihRes, { "dihedral restraints", 4 } }, { fConstr, { "constraints", 2 } },
        { fConstrNc, { "constraints (2)", 2 } }, { fSettle, { "SETTLE", 3 } }, { fVSite1, { "virtual sites 1", 2 } }, { fVSite2, { "virtual sites 2", 3 } },
        { fVSite2Fd, { "virtual sites 2fd", 3 } }, { fVSite3, { "virtual sites 3", 4 } }, { fVSite3Fd, { "virtual sites 3fd", 4 } }, { fVSite3Fad, { "virtual sites 3fad", 4 } },
        { fVSite3Out, { "virtual sites 3out", 4 } }, { fVSite4Fd, { "virtual sites 4fd", 5 } }, { fVSite4Fdn, { "virtual sites 4fdn", 5 } }, { fVSiteN, { "virtual sites n", 2 } },
    };
    const auto it = all.find(f);
    return it == all.end() ? FuncInfo{ "an unknown interaction", 0 } : it->second;
}

struct Param // one entry of the table of interaction types: parameters of state A in stock's order (t_iparams), whole numbers as well
{
    int                    func = -1;
    std::array<double, 12> p{};
    bool                   perturbed = false; // state B differs
};
struct Atom
{
    double mass = 0.0, charge = 0.0;
    int    type      = 0;
    bool   site      = false, other = false; // virtual site; neither atom, nucleus nor site
    bool   perturbed = false;
};
struct Molecule // type
{
    std::string                                       name;
    std::vector<Atom>                                 atoms;
    std::array<std::vector<int>, std::size_t(fCount)> list;     // as stock: number of the Param, then the atoms, and so on
    std::vector<std::vector<int>>                     excluded; // rising, in both directions, without the atom itself
};
struct Block
{
    int                                molecule = 0, count = 0;
    std::vector<std::array<double, 3>> posresX;            // for all copies, atom by atom, or empty
    bool                               perturbed = false;
};

struct PullGroup
{
    std::vector<int>    atoms;
    std::vector<double> weights; // empty: 1
    int                 pbcAtom = -1;
};
struct PullCoord
{
    int                   type = 0, geometry = 0; // PullingAlgorithm, PullGroupGeometry
    std::string           provider, expression;
    std::vector<int>      group;
    std::array<int, 3>    dim{};
    std::array<double, 3> origin{}, vec{};
    double                init = 0.0, rate = 0.0, k = 0.0; // init: with `start` already done by grompp
    bool                  start = false;
};
struct Pull
{
    double                 cylinderR = 0.0, constraintTol = 0.0;
    bool                   printCom = false, printReference = false, printComponents = false, pbcFromLastStep = false, xAverage = false, fAverage = false;
    int                    nstxout = 0, nstfout = 0;
    std::vector<PullGroup> groups;  // the first one is "absolute reference"
    std::vector<PullCoord> coords;
};

struct Options
{
    int     pbc = 0, integrator = 0, cutoffScheme = 0, comMode = 0, coulombType = 0, coulombModifier = 0, vdwType = 0, vdwModifier = 0, dispCorr = 0, ewaldGeometry = 0;
    int     ljPmeRule = 0, thermostat = 0, barostat = 0, boxCoupling = 0, refCoordScaling = 0, freeEnergy = 0, constraintAlgorithm = 0, ensembleTSetting = -1;
    bool    periodicMolecules = false, continuation = false, simulatedTempering = false, expandedEnsemble = false, awh = false, rotation = false, imd = false;
    bool    accelerates = false, freezes = false, anneals = false, energyGroupTables = false, swaps = false, qmmm = false;
    int64_t nsteps = 0, initStep = 0, ldSeed = 0;
    int     mtsLevels = 1;
    double  initTime = 0.0, dt = 0.0;
    int     nstlist = 0, nstcomm = 0, nsttcouple = 0, nstpcouple = 0;
    int     nstcalcenergy = 0, nstlog = 0, nstxout = 0, nstvout = 0, nstfout = 0, nstenergy = 0, nstxtc = 0;
    double  xtcPrecision = 1000.0;
    double  verletBufferTol = 0.005, verletBufferPressureTol = -1.0, rlist = 0.0;
    double  rcoulombSwitch = 0.0, rcoulomb = 0.0, rvdwSwitch = 0.0, rvdw = 0.0, epsilonR = 1.0, epsilonRf = 1.0;
    int     mesh[3] = {}, pmeOrder = 4;
    double  ewaldRtol = 1e-5, epsilonSurface = 0.0;
    double  ensembleT = -1.0, tauP = 0.0, refP[3][3] = {}, compress[3][3] = {};
    std::vector<std::array<double, 3>> posresCom; // centres of the references as fractions of the box: one per COM group and one for the rest, or a single one
    int     lincsOrder = 4, lincsIter = 1;
    double  lincsWarnAngle = 30.0;
    double  deform[3][3] = {}, cosAcceleration = 0.0;
    int     walls = 0;

    std::vector<double>             nrdf, refT, tauT;   // of each temperature group
    std::vector<std::array<int, 3>> frozen;             // of each freeze group
    std::vector<int>                energyGroupFlags;   // [groups * groups]
    bool                            hasPull = false;
    Pull                            pull{};
    std::map<std::string, std::string> module;          // options of modules, "path" = value
};
// Kinds of groups, as stock numbers them
enum Group : int
{
    gTemperature = 0, gEnergyOutput, gAcceleration, gFreeze, gUser1, gUser2, gCom, gCompressed, gOrientation, gQuantum, gKinds
};

struct Input
{
    std::string           title, writtenBy;
    std::vector<Molecule> molecules;
    std::vector<Block>    blocks;
    int                   nTypes = 0;
    std::vector<std::array<double, 2>> pairs; // [nTypes * nTypes] C6 and C12: the first entries of stock's table of interaction types
    bool                  onlyLennardJones = true;
    std::vector<Param>    params;             // the other entries
    const Param&          param(int number) const { return params[std::size_t(number) - pairs.size()]; }
    double                repulsionPower = 12.0, fudgeQQ = 1.0;
    std::array<std::vector<int>, std::size_t(fCount)> between; // [ intermolecular_interactions ]: like the lists of a molecule, with the numbers that the atoms have in the whole system

    std::array<std::vector<std::string>, std::size_t(gKinds)> groupNames;
    std::array<std::vector<uint8_t>, std::size_t(gKinds)>     groupOf; // [atoms] or empty: all in group 0

    Options run{};
    double  box[3][3] = {}, boxRel[3][3] = {};
    std::vector<std::array<double, 3>> x, v; // v may be empty

    int64_t atoms() const
    {
        int64_t n = 0;
        for (const Block& b : blocks) n += int64_t(b.count) * int64_t(molecules[std::size_t(b.molecule)].atoms.size());
        return n;
    }
};

} // namespace raw
} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_RAW_HPP
