// AA-v3: a run as GROMACS describes it, molecule types with copies, before it becomes an AaSystem (KIRA). Host only.
// Two readers fill it: aa_v3_tpr_reader.hpp from a .tpr, aa_v3_top_reader.hpp from .top/.itp, .gro and .mdp.
// Numbers are kept in double, whatever the precision of the file.
#ifndef GMX5X_AA_V3_RAW_TOPOLOGY_HPP
#define GMX5X_AA_V3_RAW_TOPOLOGY_HPP

#include "aa_v3_cmap_tables.hpp"
#include "aa_v3_types.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace gmx5x
{
namespace aa
{
namespace v3
{

[[noreturn]] inline void aaRefuse(const std::string& why) { throw std::runtime_error("AA-v3 can't run this system: " + why); }
inline void              aaNeed(bool ok, const std::string& why) { if (!ok) aaRefuse(why); }

// Interaction types that may occur. The numbers are ours, not those of a file.
enum class Term : int
{
    Bond,          // r0, k
    Angle,         // theta0 / deg, k
    UreyBradley,   // theta0 / deg, k, r13, kub
    Proper,        // phi0 / deg, k, multiplicity
    PerImproper,   // the same
    Ryckaert,      // c[0 .. 5]
    Fourier,       // the same: a series of type 5 in this form; stock has a term of its own for it in the energy file
    HarmImproper,  // xi0 / deg, k
    Cmap,          // number of the table
    Pair14,        // C6, C12
    Pair14Q,       // fudge, qi, qj, C6, C12
    PosRes,        // k[3], reference from the molecule block
    DihRes,        // phi0 / deg, half width of the flat part / deg, k
    Constraint,    // d
    ConstraintNc,  // d, without exclusions
    Settle,        // dOH, dHH
    VSite3,        // a, b: the M site of a water
    Count
};
constexpr int kTermAtoms[int(Term::Count)] = { 2, 3, 3, 4, 4, 4, 4, 4, 5, 2, 2, 1, 4, 2, 2, 3, 4 };

struct RawTerm
{
    std::array<int, 5>    atom{};  // inside the molecule
    std::array<double, 6> p{};
};
struct RawAtom
{
    double      mass = 0.0, charge = 0.0;
    int         type = 0;
    int         element = 0;       // atomic number, 0 if unknown
    bool        site = false;      // virtual site
    std::string name, residue;
    int         residueNumber = 0;
};
struct RawMolecule
{
    std::string                                       name;
    std::vector<RawAtom>                              atoms;
    std::array<std::vector<RawTerm>, size_t(Term::Count)> terms;
    std::vector<std::vector<int>>                     excluded; // partners of an atom, rising, in both directions, without the atom itself

    std::vector<RawTerm>&       operator[](Term t) { return terms[size_t(t)]; }
    const std::vector<RawTerm>& operator[](Term t) const { return terms[size_t(t)]; }
};
struct RawBlock
{
    int                                molecule = 0, count = 0;
    std::vector<std::array<double, 3>> posresX; // references of the restrained molecules, atom by atom, or empty; see RawRun::posresReference
};

enum class LjCutoff { None, Shift, ForceSwitch };
enum class DispCorr { No, EnerPres, Ener };

struct RawRun
{
    AaRun    run{};
    double   rc = 0.0, rvdwSwitch = 0.0, ewaldRtol = 1e-5, epsilonR = 1.0;
    LjCutoff lj           = LjCutoff::Shift;
    bool     coulombShift = true;
    int      mesh[3]      = {};
    DispCorr dispCorr     = DispCorr::No;
    bool     vRescale     = false;
    AaGroups groups{};                     // waterTc and waterCom are found later
    std::vector<uint8_t> tc, com;          // [atoms of the input], empty: all in group 0; com 255: in no group
    std::vector<std::string> tcNames;      // [groups.nTc]
    std::vector<int32_t> xtcAtoms;         // atoms of the input that compressed-x-grps names, rising; empty: all
    bool     removeCom = true;
    int      posresReference = 0;          // refcoord-scaling: 0 no; 1 all: posresX are fractions of the box; 2 com: posresX are relative to a centre
    std::vector<std::array<double, 3>> posresCom; // the centres as fractions of the box: one for each COM group, then one for the atoms in none; a single one serves all

    // Centre of an atom with the number c in `com` (255: in no group)
    const std::array<double, 3>& posresCentre(int c) const { return posresCom[posresCom.size() == 1 ? 0 : size_t(c) < posresCom.size() ? size_t(c) : posresCom.size() - 1]; }
};

struct RawSystem
{
    std::string              title;
    std::vector<RawMolecule> molecules;
    std::vector<RawBlock>    blocks;
    int                      nTypes = 0;
    std::vector<std::string> typeNames;    // [nTypes], may be empty strings
    std::vector<double>      c6, c12;      // [nTypes * nTypes], 4 eps sigma^6 and 4 eps sigma^12
    double                   fudgeQQ = 1.0;
    std::vector<std::vector<AaCmapPoint>> cmapTables;
    RawRun                   run{};
    double                   box[3] = {}, tilt[3] = {}; // ax, by, cz; the ratios bx / ax, cx / ax, cy / by of a tilted box
    std::vector<std::array<double, 3>> x, v; // [atoms of the input], M sites included; v may be empty

    int64_t atoms() const
    {
        int64_t n = 0;
        for (const RawBlock& b : blocks) n += int64_t(b.count) * int64_t(molecules[b.molecule].atoms.size());
        return n;
    }
};

} // namespace v3
} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V3_RAW_TOPOLOGY_HPP
