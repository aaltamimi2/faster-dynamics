// AA-v3: types that more than one lane uses. This is the C++ half of docs/AA_V3_INTERFACE_CONTRACT.md (ORION).
// Host C++17 and nvcc. Builds on the sealed AA-V2 headers, which stay unchanged.
//
// Units: nm, ps, kJ/mol, e, g/mol. Virials: Xi_ab = -1/2 sum dr_a F_b, order xx, yy, zz, xy, xz, yz. Boxes: orthorhombic.
// Orders of the atoms:
//   input      as in the .gro, .tpr and trajectory files, with the M sites
//   canonical  all atoms that are not water, in input order (0 .. nSolute - 1), then the waters in input order
//   device     solute: canonical, always. Waters: moved as whole molecules at a rebuild, AaWaterArrays::origIdx is their canonical number
#ifndef GMX5X_AA_V3_TYPES_HPP
#define GMX5X_AA_V3_TYPES_HPP

#include "aa_v3_tilt.hpp"
#include "aa_bonded.cuh"
#include "aa_types.cuh"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace gmx5x
{
namespace aa
{
namespace v3
{

constexpr int kContractVersion = 1;

// ------------------------------------------------------------------------------------------------------------ limits
constexpr int32_t kMaxAtoms      = 1 << 21; // the loader refuses more; 1,000,000 atoms are the design size
constexpr int     kMaxTcGroups   = 8;       // as gmx5x::c_maxTcGroups
constexpr int     kMaxComGroups  = 4;
constexpr int     kMaxAtomTypes  = 256;     // the loader keeps only types in use
constexpr int     kMaxExclusions = 64;      // partners of one atom
constexpr int     kCmapGrid      = 24;      // points per angle of a CMAP table

// ------------------------------------------------------------------------------------------------------------- water
// One model per run. The M site of a 4-site water is never stored: every kernel computes it with aaMSite from O, H1 and H2 and hands the
// force on it back with aaSpreadM before it adds to fNb or fPme. So no M site can be out of date, also not after the barostat has scaled the box.
struct AaWaterModel
{
    int32_t sites = 3;             // 3: O H1 H2 | 4: O H1 H2 M
    int32_t ljOnH = 0;             // 1: Lennard-Jones on the hydrogens too (the TIP3P of CHARMM)
    float   a     = 0.0f;          // M = O + a (H1 - O) + a (H2 - O)
    float   q0    = 0.0f;          // charge of the first charged site: O with 3 sites, M with 4 (then O has none)
    float   qH    = 0.0f;
    float   mO = 0.0f, mH = 0.0f;  // M has no mass
    float   dOH = 0.0f, dHH = 0.0f;
    float   c6OO = 0.0f, c12OO = 0.0f;
    float   c6OH = 0.0f, c12OH = 0.0f, c6HH = 0.0f, c12HH = 0.0f; // 0 unless ljOnH
    int32_t typeO = 0, typeH = 0;
};

// The waters are whole in memory at all times (H1 and H2 beside their O, not in another periodic image), so these need no box.
AA_HD float3 aaMSite(float3 o, float3 h1, float3 h2, float a)
{
    return make_float3(fmaf(a, (h1.x - o.x) + (h2.x - o.x), o.x),
                       fmaf(a, (h1.y - o.y) + (h2.y - o.y), o.y),
                       fmaf(a, (h1.z - o.z) + (h2.z - o.z), o.z));
}

// Force on M to its three atoms. Changes neither the virial nor the net force and torque.
AA_HD void aaSpreadM(float3 fM, float a, float3& fO, float3& fH1, float3& fH2)
{
    const float3 h = make_float3(a * fM.x, a * fM.y, a * fM.z);
    fH1.x += h.x, fH1.y += h.y, fH1.z += h.z;
    fH2.x += h.x, fH2.y += h.y, fH2.z += h.z;
    fO.x += fM.x - 2.0f * h.x, fO.y += fM.y - 2.0f * h.y, fO.z += fM.z - 2.0f * h.z;
}

// Where the first charge of a water sits.
AA_HD float3 aaFirstCharge(const AaWaterModel& w, float3 o, float3 h1, float3 h2)
{
    return w.sites == 4 ? aaMSite(o, h1, h2, w.a) : o;
}

// ------------------------------------------------------------------------------------------------ bonded terms (KIRA)
// Taken over from aa_bonded.cuh: AaHarmBond, AaHarmAngle, AaPeriodicDih (types 1, 4, 9), AaHarmImproper (type 2), AaPair14.
struct AaUreyBradley // angle type 5; energy of both parts in kExtraUreyBradley
{
    int   i, j, k;
    float th0Rad, kt, r13, kub;
};
struct AaRyckaertBellemans // dihedral type 3, and type 5 converted as grompp does: sum of c[n] cos^n(phi - 180 degrees)
{
    int   i, j, k, l;
    float c[6];
};
// V = sum over d of k[d] / 2 dx[d]^2 with dx = x - (x0 + frac * box), nearest image, and the virial -1/2 (dx + x0) f as in stock. refcoord-scaling
//   no: x0 is the reference, frac = 0
//   all: x0 = 0, frac is the reference as a fraction of the box
//   com: x0 is the reference relative to the centre of its group, frac that centre as a fraction of the box
struct AaPosRes // to be built after the other terms
{
    int   i;
    float x0[3], k[3];
    float frac[3] = { 0.0f, 0.0f, 0.0f };
};
struct AaDihRes // V = kd / 2 (|dphi| - dphiRad)^2 if |dphi| > dphiRad, else 0; dphi = phi - phi0Rad, from -180 to 180 degrees
{
    int   i, j, k, l;
    float phi0Rad, dphiRad, kd;
};
struct AaCmap // phi of a[0..3], psi of a[1..4]
{
    int a[5];
    int table;
};
// A cell of a CMAP table: V = sum of c[4 m + n] t^m u^n with t (phi) and u (psi) from 0 to 1 inside the cell. Cell (p, s) of a table begins at
// phi = -180 + 15 p and psi = -180 + 15 s degrees and has the place (table * kCmapGrid + p) * kCmapGrid + s.
struct AaCmapCell
{
    float c[16];
};

// -------------------------------------------------------------------------------------------------- energies, virials
// The sealed kernels take AaAccumulators*: give them &acc->base. Overflow flags and warnings live there too. One memset clears everything in
// front of the flags (kAccClearBytes).
enum ExtraEnergy : int
{
    kExtraUreyBradley = 0, // "U-B"
    kExtraRyckaert    = 1, // "Ryckaert-Bell."
    kExtraImproper    = 2, // "Improper Dih.", type 2; type 4 stays in kEnerDihImp ("Per. Imp. Dih.")
    kExtraCmap        = 3, // "CMAP Dih."
    kExtraDispCorr    = 4, // "Disper. corr.": no kernel adds to it, the step loop fills it in the records from the volume
    kExtraPosRes      = 5, // "Position Rest."
    kExtraDihRes      = 6, // "Dih. Rest."
    kExtraCount       = 8,
};
struct AaAccumulatorsV3
{
    double         extra[kExtraCount];
    AaAccumulators base;
    double         com[kMaxComGroups][4]; // momentum x y z and mass of the groups: the update adds them on steps with stopCom, aaCoupleStep uses and clears them
};
constexpr size_t kAccClearBytes = offsetof(AaAccumulatorsV3, base) + offsetof(AaAccumulators, overflowFlags);

// New bits of overflowFlags. Taken: 0 to 6 (aa_types.cuh) and 10 (kFlagPmePhase).
enum OverflowFlagV3 : int
{
    kFlagSoluteList  = 1 << 7,  // a buffer of the solute lists is full
    kFlagConstraint  = 1 << 8,  // LINCS left a constraint more than 1 % off; constraintWarnings counts as in AA-V2
    kFlagBoxChange   = 1 << 9,  // the barostat moved the box further than lists or mesh allow
    kFlagFrameJump   = 1 << 11, // an atom moved to another periodic image between two rebuilds
};

// Tail correction of the Lennard-Jones potential (DispCorr = EnerPres), all numbers prepared by the loader in FP64.
struct AaDispCorr
{
    double eConst = 0.0;  // kJ/mol
    double eInvV  = 0.0;  // kJ/mol nm^3: E = eConst + eInvV / V
    double pInvV2 = 0.0;  // bar nm^6:    p = pInvV2 / V^2, added to pxx, pyy and pzz before the barostat reads them
};

// ------------------------------------------------------------------------------------------------- groups of the atoms
struct AaGroups
{
    int32_t nTc = 1, nCom = 1;            // nCom = 0: no removal of centre-of-mass motion
    double  nrdf[kMaxTcGroups]  = {};     // as grompp counts them, fractions included
    double  refT[kMaxTcGroups]  = {};
    double  tauT[kMaxTcGroups]  = {};     // < 0: no coupling
    int32_t waterTc = 0, waterCom = 0;    // all waters of a run belong to the same groups
};

// ---------------------------------------------------------------------------------------------------- constraints (KIRA)
struct AaConstraint
{
    int   i, j; // canonical
    float r0;
};

// ------------------------------------------------------------------------------------- what the .tpr says about the run
enum ConstraintKind : int32_t
{
    kNoConstraints = 0,
    kHBonds        = 1, // every group of coupled constraints is a star: one atom with its hydrogens
    kAllBonds      = 2,
};
struct AaRun
{
    int64_t nsteps = 0, initStep = 0, ldSeed = 0;
    double  dt = 0.002, initTime = 0.0;
    int32_t nstlist = 20, nstcalcenergy = 100, nstenergy = 1000, nstlog = 1000, nsttcouple = 10, nstpcouple = 10, nstcomm = 100;
    int32_t nstxout = 0, nstvout = 0, nstfout = 0, nstxoutCompressed = 0;
    float   xtcPrecision = 1000.0f;
    int32_t nPme = 1;                       // PME every nPme steps, 1 or 2
    int32_t constraintKind = kHBonds, lincsOrder = 4, lincsIter = 1;
    float   lincsWarnAngle = 30.0f;
    bool    pressureCoupling = false, semiIsotropic = false; // C-rescale; the box edges x and y scale together, z on its own
    double  tauP = 5.0, refP[3] = { 1.0, 1.0, 1.0 }, compress[3] = { 4.5e-5, 4.5e-5, 4.5e-5 };
    double  rlist = 0.0, verletBufferTol = 0.005; // for the record; the lists follow from the skin check
    bool    continuation = false;
};

// -------------------------------------------------------------------------------------------------- a run on the host
// Filled by the loader (KIRA). Everybody else reads it. All indices are canonical.
struct AaSystem
{
    AaRun           run{};
    AaPhysicsParams params{}; // sealed block; with 4 sites qO is 0 and everybody reads the water from `water`
    AaWaterModel    water{};
    AaBoxState      box{};
    AaTilt          tilt; // of the box, see aa_v3_tilt.hpp
    AaGroups        groups{};
    AaDispCorr      dispCorr{};

    int32_t nSolute = 0, nWaters = 0;

    std::vector<std::string> notes; // what the loader changed or chose, one line each; the program prints them

    // all atoms that are not water, salt included
    std::vector<float4>  solXQ, solVM;     // [nSolute] x y z charge | vx vy vz 1/mass
    std::vector<float>   solMass;          // [nSolute]
    std::vector<int32_t> solType;          // [nSolute]
    std::vector<uint8_t> solTc, solCom;    // [nSolute] groups
    std::vector<uint8_t> solHydrogen;      // [nSolute] 1: hydrogen
    std::vector<int32_t> moleculeStart;    // [molecules + 1]

    // Lennard-Jones, C6 = 4 eps sigma^6 and C12 = 4 eps sigma^12
    int32_t             nTypes = 0;
    std::vector<float>  c6, c12;           // [nTypes * nTypes]
    std::vector<float2> ljHalf;            // [nTypes] sigma / 2 and 2 sqrt(eps): the pair has sigma = sum, 4 eps = product
    bool                ljCombines = false; // ljHalf gives every pair (no NBFIX, no other rule); else the tables count

    // excluded partners of solute atom i, 1-4 pairs included: exclAtom[exclStart[i] .. exclStart[i + 1]), rising, in both directions, without i
    std::vector<int32_t> exclStart, exclAtom; // [nSolute + 1], [exclStart[nSolute]]

    std::vector<AaHarmBond>          bonds;     // chemical bonds only (type 1), so with `constraints` they are the graph of the molecules
    std::vector<AaHarmAngle>         angles;
    std::vector<AaUreyBradley>       ureyBradleys;
    std::vector<AaPeriodicDih>       dihedrals;
    std::vector<AaRyckaertBellemans> ryckaerts;
    int32_t                          nFourier = 0; // so many of them are of type 5: stock has a term of its own for these in the energy file
    std::vector<AaHarmImproper>      impropers;
    std::vector<AaCmap>              cmaps;
    std::vector<AaCmapCell>          cmapCells; // [tables * kCmapGrid * kCmapGrid]
    std::vector<AaPair14>            pairs14;   // every 1-4 pair of the topology, with its own C6, C12 and charge product
    std::vector<AaConstraint>        constraints;
    std::vector<AaPosRes>            posres;
    std::vector<AaDihRes>            dihres;

    std::vector<float4>  wO, wH1, wH2, vO, vH1, vH2; // [nWaters], whole molecules

    // canonical -> input. Water w has the canonical atoms nSolute + water.sites * w + (0: O, 1: H1, 2: H2, 3: M).
    std::vector<int32_t>     inputAtom;        // [nSolute + water.sites * nWaters]
    std::vector<std::string> typeNames;
    double                   totalCharge = 0.0, sumQ2 = 0.0; // all charges, waters included
    bool                     hasVelocities = false;
};

// -------------------------------------------------------------------------------------------------------- on the device
// Positions, velocities and forces: the sealed AaWaterArrays and AaSoluteArrays, for 4 sites too. Nobody but the update clears fNb,
// everybody else adds to it, so force kernels may run in any order or share a launch.
struct AaGroupsDev
{
    const uint8_t* d_tc  = nullptr;    // [nSolute]; null: the whole solute is in group 0
    const uint8_t* d_com = nullptr;
    int32_t        waterTc = 0, waterCom = 0;
};
// Mesh force for the update, called by single threads: SOLIS's type has these two members. They give the plain force; the update multiplies it
// by AaStepV3::meshWeight in the kick and takes it as it is for the constraint virial. The forces are those on O, H1 and H2; the part of an
// M site is in them. AaNoMesh is for steps without PME.
struct AaNoMesh
{
    AA_HD void   water(int, float3 (&f)[3]) const { f[0] = f[1] = f[2] = make_float3(0.0f, 0.0f, 0.0f); }
    AA_HD float3 solute(int) const { return make_float3(0.0f, 0.0f, 0.0f); }
};

// The card, for sizes chosen in allocate().
struct AaCard
{
    int    sms         = 0;
    size_t sharedBytes = 0; // shared memory a block may take
    int    arch        = 0; // 70, 75, 80, 86, 89, 90
};

// ------------------------------------------------------------------------------------------------- what a step has to do
// The host knows this when it enqueues a step, and a captured graph is replayed only for steps with the same values. So launches take it as an
// argument and read no table of flags on the device. Names and order of the calls: .work/aa_v3/shared/engine_hooks.md.
struct AaStepV3
{
    bool  check      = false; // skin check in front of the forces
    bool  rebuild    = false; // and the kernels that rebuild the list if the check asked for it
    bool  energies   = false; // energies and virials are needed, constraint virial included
    bool  virial     = false; // of these only the virials, nobody reads the energies. Pair forces with a kernel for that get it with `energies` = false,
                              // all others with `energies` = true: they may leave energies out, but don't have to
    bool  mesh       = true;  // the PME launches run
    float meshWeight = 1.0f;  // weight of the mesh force in this kick: 1, or nPme and 0 in turn
    bool  scaleV     = false; // V-rescale: the update multiplies old velocities by CouplingState::lambda[group]
    bool  kinetic    = false; // the update adds the kinetic energy of its new velocities to CouplingState::ekinAccum[group]
    bool  stopCom    = false; // the update adds momenta and masses to AaAccumulatorsV3::com[group]
    bool  pressure   = false; // barostat after the update
    bool  record     = false; // energy record for the host
    // A launch of one thread follows the update: coupling, record, step counter. Without it the update adds 1 to CouplingState::currentStep.
    AA_HD bool tail() const { return energies || kinetic || stopCom || pressure || record; }
};
// What coupling has decided for all atoms: v = (v - vcm[group]) invMu, x = x mu.
struct AaMove
{
    float3 mu, invMu;
    float3 vcm[kMaxComGroups];
};

// ------------------------------------------------------------------------------------------ launches of a step, one chain
// Every lane keeps one constexpr table of its launches outside #ifdef __CUDACC__. tests/aa_v3_scale_audit.cpp puts them in order and checks
// that no launch reads what a neighbour in the same launch writes, and that everything read was written before.
enum AaBuffer : uint32_t
{
    kBufSolX   = 1u << 0,  // S.xq
    kBufWatX   = 1u << 1,  // W.wO, wH1, wH2, origIdx
    kBufSolV   = 1u << 2,
    kBufWatV   = 1u << 3,
    kBufSolFNb = 1u << 4,
    kBufWatFNb = 1u << 5,
    kBufSolFPme = 1u << 6,
    kBufWatFPme = 1u << 7,
    kBufLists  = 1u << 8,  // what ATLAS keeps from one rebuild or prune to the next
    kBufSkin   = 1u << 9,  // flags of the skin check
    kBufCharge = 1u << 10, // PME: charges, or the lists of the charges
    kBufSpec   = 1u << 11, // PME: spectrum
    kBufPot    = 1u << 12, // PME: potential or its partial sums per atom
    kBufBox    = 1u << 13,
    kBufCouple = 1u << 14, // gmx5x::CouplingState
    kBufAcc    = 1u << 15, // energies and virials; the flags in it are always allowed
    kBufRecord = 1u << 16, // energy records for the host
};
enum AaWhen : uint32_t
{
    kEveryStep   = 1u << 0,
    kPmeSteps    = 1u << 1, // every nPme-th step, and wherever energies or virials are due
    kEnergySteps = 1u << 2,
    kCheckSteps  = 1u << 3, // skin check, and what depends on it on the device
    kRebuild     = 1u << 4,
    kCouplingSteps = 1u << 5,
};
struct AaLaunchInfo
{
    const char* name;
    uint32_t    reads;
    uint32_t    adds;   // only atomicAdd or integer sums, any order gives the same up to rounding
    uint32_t    writes;
    uint32_t    when;   // AaWhen bits
};

} // namespace v3
} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V3_TYPES_HPP
