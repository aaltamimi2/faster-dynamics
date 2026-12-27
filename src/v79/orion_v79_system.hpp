// CG-V79: what the lanes share on the host (ORION). The text half is docs/CG_V79_INTERFACE_CONTRACT.md; if the two differ, this file counts.
// Plain C++17 without CUDA, because mdrun's own files include it. The device half is orion_v79_state.cuh.
//
// Units: nm, ps, kJ/mol, e, u, bar, K; angles as in the run input (degrees). Virials: -1/2 sum dr_a F_b, order xx, yy, zz, xy, xz, yz.
// "Input order" is the order of the .gro and .tpr files. Everything in this file is in input order.
#ifndef GMX5X_ORION_V79_SYSTEM_HPP
#define GMX5X_ORION_V79_SYSTEM_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __CUDACC__
#    define V79_BOTH __host__ __device__
#else
#    define V79_BOTH
#endif

namespace gmx5x
{
namespace v79
{

constexpr int kContractVersion = 1;

// ------------------------------------------------------------------------------------------------------------ limits
// The importer refuses more, so nobody else has to check them.
constexpr int kMaxBeads      = 1 << 21; // 2,097,152
constexpr int kMaxTypes      = 2048;    // Lennard-Jones types in use, a structure-based chain has one per residue; the bead word below has room for 4,096
constexpr int kMaxTcGroups   = 8;
constexpr int kMaxComGroups  = 4;
constexpr int kNoComGroup    = kMaxComGroups; // beads outside of all groups: measured by nobody, moved by nobody
constexpr int kMaxExclusions = 1023;    // excluded partners of one bead
constexpr int kMaxParams     = 12;      // of one bonded term
constexpr int kMaxTermBeads  = 5;

// ---------------------------------------------------------------------------------------------------------- refusals
// This input can't run here, whatever the card. The program stops before it has written anything. code: one word for scripts, never changed later.
struct Refusal : std::runtime_error
{
    Refusal(std::string c, const std::string& why, bool stock = false) : std::runtime_error(c + ": " + why), code(std::move(c)), stockToo(stock) {}
    std::string code;
    bool        stockToo; // GROMACS itself can't run it either
};
// The run can't go on: the physics has failed (flags: see Flag in orion_v79_state.cuh), or a buffer stays full with any plan. The files are good up to there.
struct Stop : std::runtime_error
{
    Stop(uint32_t f, int64_t s, const std::string& what) : std::runtime_error(what), flags(f), step(s) {}
    uint32_t flags;
    int64_t  step; // the last good state is the one in front of this step
};
// No plan with this box, card and Room. The loop tries another plan or refuses.
struct NoRoom : std::runtime_error
{
    using std::runtime_error::runtime_error;
};
struct NoRoomForCharges : NoRoom // for their lists with this cutoff: a shorter one may do
{
    using NoRoom::NoRoom;
};
inline void demand(bool ok, const char* code, const std::string& why)
{
    if (!ok) throw Refusal(code, why);
}
// An index on the card is an int. If no array has more elements than an int can count, a valid index can't overflow, and no product on the way to it either.
// So every allocation passes its number of elements through here.
inline std::size_t indexable(std::size_t elements)
{
    if (elements > 0x7fffffffu) throw NoRoom("an array would need " + std::to_string(elements) + " elements, more than an index can count");
    return elements;
}

// ---------------------------------------------------------------------------------------------------- a captured graph
// Do these edges make one chain of all the nodes? Counting isn't enough: a fork whose second branch is only waited for at the end has as many. In one chain no node
// comes before two others or after two others. (The graph has no cycles, as every captured one.)
template<class Node>
bool oneChain(std::size_t nodes, std::vector<Node> from, std::vector<Node> to)
{
    const auto once = [](std::vector<Node>& v) {
        std::sort(v.begin(), v.end(), std::less<Node>());
        return std::adjacent_find(v.begin(), v.end()) == v.end();
    };
    return nodes > 0 && from.size() + 1 == nodes && to.size() == from.size() && once(from) && once(to);
}

// ----------------------------------------------------------------------------------------------------------- the box
// a = (ax, 0, 0), b = (bx, by, 0), c = (cx, cy, cz). The three ratios stay as they are during a run: every barostat that we take scales x, y and z of all
// box vectors alike (stock does the same by means of box_rel). Only an anisotropic Parrinello-Rahman barostat doesn't, so that needs a rectangular box.
struct Tilt
{
    float xy = 0.0f, xz = 0.0f, yz = 0.0f; // bx / ax, cx / ax, cy / by; within +-0.5, from a .gro file up to 0.500001
};
struct Box
{
    std::array<double, 3> edge{}; // ax, by, cz
    Tilt                  tilt{};

    bool   tilted() const { return tilt.xy != 0.0f || tilt.xz != 0.0f || tilt.yz != 0.0f; }
    double volume() const { return edge[0] * edge[1] * edge[2]; }
    // Distances between opposite faces: a sphere of radius r covers r / height(d) of the fraction d. In a rectangular box these are the edges.
    std::array<double, 3> heights() const
    {
        // the rows of the inverse box have the lengths 1 / height
        const double xy = tilt.xy, xz = tilt.xz, yz = tilt.yz, a = edge[0], b = edge[1], c = edge[2];
        const double sxY = -xy * a / (a * b), sxZ = (xy * yz - xz) * a / (a * c), syZ = -yz * b / (b * c);
        return { 1.0 / std::sqrt(1.0 / (a * a) + sxY * sxY + sxZ * sxZ), 1.0 / std::sqrt(1.0 / (b * b) + syZ * syZ), c };
    }
    // Rows a, b, c as stock keeps them
    std::array<std::array<double, 3>, 3> matrix() const
    {
        return { { { edge[0], 0.0, 0.0 }, { double(tilt.xy) * edge[0], edge[1], 0.0 }, { double(tilt.xz) * edge[0], double(tilt.yz) * edge[1], edge[2] } } };
    }
};

// ---------------------------------------------------------------------------------------- one word of 32 bits per bead
// In x.w and p.w on the device, so whoever reads a position knows it. The upper five bits stay 0: read as a float, the word is never infinite or NaN.
namespace bead
{
constexpr uint32_t kTypeMask    = 0xfffu;                          //  0 to 11: Lennard-Jones type
constexpr int      kTcShift     = 12;                              // 12 to 14: temperature group
constexpr int      kComShift    = 15;                              // 15 to 17: group for the removal of centre-of-mass motion, kNoComGroup: none
constexpr uint32_t kFrozenX     = 1u << 18;                        // 18 to 20: frozen along x, y, z
constexpr uint32_t kSite        = 1u << 21;                        // built from other beads, no mass
constexpr uint32_t kCharged     = 1u << 22;
constexpr uint32_t kBonded      = 1u << 23;                        // has a bonded term, a restraint, a pull group or a site built from it
constexpr uint32_t kConstrained = 1u << 24;
constexpr int      kOwnerShift  = 25;                              // 25 and 26: which part of KIRA's last launch moves the bead
constexpr uint32_t kZeroBits    = 0xf8000000u;

V79_BOTH constexpr int type(uint32_t w) { return int(w & kTypeMask); }
V79_BOTH constexpr int tcGroup(uint32_t w) { return int((w >> kTcShift) & 7u); }
V79_BOTH constexpr int comGroup(uint32_t w) { return int((w >> kComShift) & 7u); }
V79_BOTH constexpr int owner(uint32_t w) { return int((w >> kOwnerShift) & 3u); }
} // namespace bead

// -------------------------------------------------------------------------------------------------------- bonded terms
// Forms, signs and order of the parameters are those of stock's t_iparams (A state).
enum class Kind : uint8_t
{
    Bond,                  // bonds 1
    G96Bond,               // bonds 2
    HarmonicPotential,     // bonds 6, makes no exclusions: elastic networks
    FeneBond,              // bonds 7
    RestraintPotential,    // bonds 10
    Angle,                 // angles 1
    G96Angle,              // angles 2
    UreyBradley,           // angles 5
    RestrictedAngle,       // angles 10
    ProperDihedral,        // dihedrals 1 and 9
    RyckaertBellemans,     // dihedrals 3
    FourierDihedral,       // dihedrals 5: grompp turns them into parameters of RyckaertBellemans, only the energy has a place of its own
    CombinedBendingTorsion,// dihedrals 11
    ImproperDihedral,      // dihedrals 2
    PeriodicImproper,      // dihedrals 4
    Pair14,                // pairs 1: C6, C12; plain Coulomb with fudgeQQ
    Pair14Charges,         // pairs 2: fqq, qi, qj, C6, C12
    PositionRestraint,     // p: x0[3], k[3], frac[3]; the reference is x0 + frac[0] a + frac[1] b + frac[2] c
    FlatBottomRestraint,   // p: x0[3], geometry, r, k, frac[3]
    DihedralRestraint,
    Constraint,            // p: length
    Site2,                 // a[0] is the site in all of these
    Site2FD,
    Site3,
    Site3FD,
    Site3FAD,
    Site3Out,
    Site4FDN,
    SiteN,                 // one Term per bead that it is built from, those of a site one after another; p: number of them, weight
    Count
};
constexpr int kKinds = int(Kind::Count);

struct TermType // the parameter sets of the run input, each one once
{
    Kind                          kind = Kind::Bond;
    std::array<float, kMaxParams> p{};
};
struct Term
{
    int                            type = 0; // number of its TermType
    std::array<int, kMaxTermBeads> a{ { -1, -1, -1, -1, -1 } };
};

// ------------------------------------------------------------------------------------------------------------ energies
// One place per term of stock's .edr file. The importer knows which InteractionFunction each belongs to.
enum Energy : int
{
    kEnLjSr,         // "LJ (SR)"
    kEnCoulSr,       // "Coulomb (SR)", with everything else of the electrostatics that isn't kEnCoulRecip: reaction field and self energy as stock books them
    kEnCoulRecip,    // "Coul. recip."
    kEnDispCorr,     // "Disper. corr.": no kernel adds to it, the loop computes it from the volume
    kEnLj14,         // "LJ-14"
    kEnCoul14,       // "Coulomb-14"
    kEnBond,         // "Bond"
    kEnG96Bond,      // "G96Bond"
    kEnHarmonic,     // "Harmonic Pot."
    kEnFene,         // "FENE Bonds"
    kEnRestraintPot, // "Restraint Pot."
    kEnAngle,        // "Angle"
    kEnG96Angle,     // "G96Angle"
    kEnUreyBradley,  // "U-B"
    kEnRestrAngle,   // "Restr. Angles"
    kEnProper,       // "Proper Dih."
    kEnRyckaert,     // "Ryckaert-Bell."
    kEnCbt,          // "CBT Dih."
    kEnFourier,      // "Fourier Dih."
    kEnImproper,     // "Improper Dih."
    kEnPerImproper,  // "Per. Imp. Dih."
    kEnPosRes,       // "Position Rest."
    kEnFlatBottom,   // "Flat-b. P-R."
    kEnDihRes,       // "Dih. Rest."
    kEnPull,         // "COM Pull En."
    kEnergies
};

// ------------------------------------------------------------------------------------------------- what the .tpr says
enum class Vdw : uint8_t
{
    PotentialShift,
    Cutoff,      // vdw-modifier = none
    ForceSwitch
};
struct LennardJones
{
    int   nTypes   = 0;
    Vdw   form     = Vdw::PotentialShift;
    float rc       = 1.1f, rSwitch = 0.0f;
    float shift6   = 0.0f, shift12 = 0.0f;          // additive, stock's dispersionShift.cpot and repulsionShift.cpot
    std::array<float, 3> switch6{}, switch12{};     // force-switch: c2, c3, cpot of both parts, as in stock's shift_consts_t
    std::vector<std::array<float, 2>> table;        // [nTypes * nTypes]: 6 C6, 12 C12
    bool   tail = false, tailPressure = false;      // DispCorr = Ener, EnerPres
    double tailE = 0.0, tailEperV = 0.0; // E = tailE + tailEperV / V in kJ/mol (ATLAS); the pressure is CouplingSettings::tailPressure
};
enum class Coulomb : uint8_t
{
    None,
    ReactionField,
    Ewald
};
struct Electrostatics // of the run input; what SOLIS's planner makes of it is in ChargePlan
{
    Coulomb form   = Coulomb::None;
    double  epsfac = 0.0;            // f / epsilon_r
    double  fudgeQQ = 1.0;           // for `[ pairs ]` of type 1
    double  rc     = 1.1;
    double  kRf = 0.0, cRf = 0.0;    // any epsilon_rf
    double  beta = 0.0, shift = 0.0; // Ewald, as stock has it at rc
    double  net = 0.0, sumQ2 = 0.0;
};
// Temperature, pressure and centre-of-mass motion. SOLIS checks it with checkCoupling() and knows what every combination does.
enum class Barostat : int32_t
{
    None,
    Berendsen,
    CRescale,
    ParrinelloRahman
};
enum class BoxCoupling : int32_t
{
    Isotropic,
    SemiIsotropic,
    Anisotropic,
    SurfaceTension
};
struct CouplingSettings // pressures in bar, compressibilities in 1/bar
{
    double      dt   = 0.0;
    int64_t     seed = 0; // ld-seed
    int32_t     nTc = 1, nCom = 1;                           // nCom = 0: comm-mode = none
    int32_t     nsttcouple = 0, nstpcouple = 0, nstcomm = 0; // 0: never
    double      nrdf[kMaxTcGroups] = {}, refT[kMaxTcGroups] = {}, tauT[kMaxTcGroups] = {}; // tauT < 0: group without coupling
    Barostat    barostat    = Barostat::None;
    BoxCoupling boxCoupling = BoxCoupling::Isotropic;
    double      tauP = 0.0, ensembleT = -1.0;     // ensemble temperature of the TPR, negative if there is none
    double      refP[3] = {}, compress[3] = {};   // surface tension: refP[0] = refP[1] = tension times number of surfaces, bar nm
    double      tilt[3] = {};                     // bx/ax, cx/ax, cy/by
    double      shape[2] = { 1.0, 1.0 };          // by/ax, cz/ax of the start, kept by isotropic coupling; semi-isotropic coupling keeps the first
    double      tailPressure = 0.0;               // DispCorr: p = tailPressure / V^2, bar nm^6
};
struct Lincs
{
    int   order = 4, iterations = 1;
    float warnAngle = 30.0f;
};
struct Periods
{
    double  dt       = 0.02;
    int64_t initStep = 0, nsteps = 0; // nsteps < 0: no end
    int     search = 20;              // nstlist
    int     energyCalc = 0, energyOut = 0, log = 0;
    int     xOut = 0, vOut = 0, fOut = 0, xtc = 0; // 0: never
};

// How far beyond its cutoff an inner list has to reach if it lives for `steps` steps, in nm, so that the energy and pressure tolerances of the run input
// hold; infinite if the run input doesn't allow so many steps. The importer answers with the estimate in orion_v79_buffer.hpp, ATLAS picks the number of steps
// that costs least. nstlist itself has no meaning here: lists are made from the positions of the moment at every renewal.
struct Buffers
{
    std::function<float(int steps)>                         lj;
    std::function<float(int steps, double rc, double beta)> coulomb; // beta 0: reaction field
};

struct PullSetup; // KIRA, kira_v79_pull.hpp

// plumed_cmd of a PLUMED that has been set up already: precision 4, units of GROMACS, number of beads, time step, input read. mdrun's own module does that.
// The type of the pointers is unknown here, so it has to go through plumed_cmd_safe with flags 0. Plumed::cmd refuses such pointers.
using PlumedCommand = std::function<void(const char* key, const void* value)>;

struct System
{
    Periods        periods{};
    Box            box{};
    LennardJones   lj{};
    Electrostatics el{};
    CouplingSettings coupling{};
    Lincs          lincs{};
    Buffers        buffers{};

    std::vector<std::array<float, 3>> x, v;
    std::vector<float>    mass, charge;        // charge: empty if no bead has one
    std::vector<uint32_t> word;                // see bead::
    std::vector<int>      moleculeStart;       // [molecules + 1]
    std::vector<int>      stockType;           // [lj.nTypes] number of the type in the .tpr: ATLAS sorts them, the most frequent one first
    std::vector<int>      exclStart, exclBead; // [n + 1]; partners rising, in both directions, without the bead itself

    std::vector<TermType>                    types;
    std::array<std::vector<Term>, std::size_t(kKinds)> terms; // terms[int(Kind::Angle)] and so on

    std::shared_ptr<const PullSetup> pull;
    std::vector<std::string>         notes;    // one line each for the log: what was chosen or changed, and why

    int  size() const { return int(x.size()); }
    const std::vector<Term>& of(Kind k) const { return terms[std::size_t(k)]; }
    std::vector<Term>&       of(Kind k) { return terms[std::size_t(k)]; }
};

// -------------------------------------------------------------------------------------------------------------- plans
// Every plan is a pure function of its arguments and plain data: the same input gives the same plan in every run. The loop makes new plans at the start, after
// every checkpoint, when the box has left the range of the old ones, and when a buffer was full. So a run that goes on after a checkpoint and a run that
// restarts from it have the same plans.
struct Frame // of the moment that a plan is made for
{
    Box                                      box{};
    const std::vector<std::array<float, 3>>* x = nullptr; // input order, in the box
};
struct Card
{
    int         arch = 0, sms = 0;   // 70 to 90, multiprocessors
    int         sharedBytes = 0;     // for one block, static and dynamic together, as the driver reports it: 65,536 on sm_75, 98,304 on sm_70, more elsewhere
    std::size_t memory = 0;          // free bytes at the start
};
// Is a direct sum faster in pieces, with the bonded terms beside them, than in one launch with all pair forces and the terms in the update? It is in every box that was measured (1,396 to 23,356 beads on an RTX 4080,
// A100, A4500 and V100, us per step), but on an H100 a launch costs more than the work of a small box: 1,396 beads +1.5, 9,839 beads -4.9 (2026-12-27). Between these two nothing is measured, 3,000 is an estimate.
// Where one launch isn't possible, see Loop::canGather(), the pieces run in any case, and then the terms belong beside them (KIRA): tilted boxes, a force switch, and more types than the table in shared memory has room for.
constexpr std::size_t kFewForPieces = 3000;
inline bool piecesPay(const System& s, const Card& card)
{
    return card.arch != 90 || std::size_t(s.size()) >= kFewForPieces || s.box.tilted() || s.lj.form == Vdw::ForceSwitch || s.lj.nTypes > 32;
}
// Factors by which a plan multiplies what it has counted or estimated. All are 1 at the start and after every checkpoint. The loop raises one when the
// buffer that it stands for was full.
struct Room
{
    float lists   = 1.0f; // bricks, halos and rows of the Lennard-Jones lists
    float charges = 1.0f; // the same for the charges
    float box     = 1.0f; // what a plan leaves between the box and its own limits
    bool  operator==(const Room& o) const { return lists == o.lists && charges == o.charges && box == o.box; }
};
// SOLIS plans this first, ATLAS builds the lists for it. Doesn't depend on the card: rc, beta and mesh are physics.
struct ChargePlan
{
    Coulomb form = Coulomb::None;
    bool    direct = false;          // Ewald: sum over wave vectors instead of a mesh
    double  rc = 0.0, beta = 0.0;    // of the pair forces
    std::array<int, 3> mesh{};       // 0: none
    int     order = 0;

    bool operator==(const ChargePlan& o) const
    {
        return form == o.form && direct == o.direct && rc == o.rc && beta == o.beta && mesh == o.mesh && order == o.order;
    }
};

// What the couplings need from a checkpoint besides x, v and the box. The importer fills it from stock's t_state and ekinstate, so that stock's checkpoints
// can be continued, and the writer puts it back there.
struct CouplingCheckpoint
{
    bool   fromCheckpoint = false;           // false: start of a run, all below is 0
    double half[kMaxTcGroups][6] = {};       // kinetic energies of the last half step
    double thermostatWork[kMaxTcGroups] = {}; // therm_integral
    double barostatWork   = 0.0;             // baros_integral
    double boxVelocity[3] = {};              // Parrinello-Rahman
    double pressure[9]    = {};              // pres_prev
};

// ------------------------------------------------------------------------------------------- what the loop gives to mdrun
// Energies of one step. SOLIS's launch calls the loop's code that writes it, the host reads it later.
struct Record
{
    int64_t step;
    double  energy[kEnergies];           // kEnDispCorr included
    double  kinetic[kMaxTcGroups][6];    // of the full step: mean of the two half steps, as stock
    double  virial[9], virialConstraints[6];
    double  pressure[9];                 // bar, with the tail correction
    double  thermostatWork[kMaxTcGroups], barostatWork; // for "Conserved En."
    double  box[3], nextBox[3], boxVelocity[3]; // of the forces of this step; of the next step, and the velocity that belongs to it
    double  lambda[kMaxTcGroups];
    double  constraintSum[2];            // sum of the squared relative deviations and number of constraints: "Constr. rmsd"
};
struct HostFrame
{
    int64_t                           step = 0;
    Box                               box{};
    std::vector<std::array<float, 3>> x, v, f; // of this step, before its update; f and v only if asked for
};
struct PullRows // of pulling: one row per step, what pullx and pullf need
{
    int64_t             first  = 0; // step of the first row
    int                 values = 0; // in one row
    std::vector<double> data;
};

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_SYSTEM_HPP
