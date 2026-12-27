// AA-v3: reads GROMACS run input files without GROMACS (KIRA). Host only.
//
// Formats: tpx version 119 (GROMACS 2020) to 140 (2026), generation 27 to 29, single or double precision. Written after
// src/gromacs/fileio/tpxio.cpp. The header is XDR; the body is one block of big-endian numbers without padding: bool and char have 1 byte,
// unsigned short 2, int 4, int64 8, real 4 or 8, a string has its length as uint64 in front.
// Every field is read in its place, so a file that isn't understood ends in an error and never in wrong numbers: the last byte read has to be
// the last byte of the file. What the engine can't run is refused with the reason.
#ifndef GMX5X_AA_V3_TPR_READER_HPP
#define GMX5X_AA_V3_TPR_READER_HPP

#include "aa_v3_raw_topology.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <utility>

namespace gmx5x
{
namespace aa
{
namespace v3
{
namespace tpr
{

constexpr int kOldest = 119, kNewest = 140; // tpx versions
constexpr int kNewestGeneration = 29;

// GROMACS's interaction functions in the order of version 140 (topology/ifunc.h).
enum Func : int
{
    fBonds = 0, fConnBonds = 4, fHarmonic = 5, fAngles = 10, fUreyBradley = 16, fPropers = 19, fRyckaert = 20, fFourier = 23, fImpropers = 24,
    fPerImpropers = 25, fCmap = 27, fLj14 = 33, fLjC14Q = 35, fLjSr = 37, fPosRes = 52, fDihRes = 60, fConstr = 62, fConstrNc = 63, fSettle = 64, fVSite1 = 65,
    fVSite2 = 66, fVSite2Fd = 67, fVSite3 = 68, fNNPot = 78, fCount = 95
};
inline const char* funcName(int f)
{
    static const char* name[fCount] = {
        "bonds", "GROMOS bonds (2)", "Morse bonds (3)", "cubic bonds (4)", "connections (5)", "harmonic potential (6)", "FENE bonds (7)", "tabulated bonds (8)",
        "tabulated bonds (9)", "restraint bonds (10)", "angles", "GROMOS angles (2)", "restricted angles (10)", "linear angles (9)", "cross bond-bond (3)",
        "cross bond-angle (4)", "Urey-Bradley", "quartic angles (6)", "tabulated angles (8)", "proper dihedrals", "Ryckaert-Bellemans", "restricted dihedrals (10)",
        "combined bending-torsion (11)", "Fourier dihedrals", "improper dihedrals", "periodic impropers", "tabulated dihedrals (8)", "CMAP", "", "", "", "", "",
        "1-4 pairs", "", "1-4 pairs with charges (2)", "pairs_nb", "LJ", "Buckingham", "", "", "", "", "", "", "", "", "", "polarization", "water polarization",
        "Thole polarization", "anharmonic polarization", "position restraints", "flat-bottomed restraints", "distance restraints", "", "orientation restraints", "",
        "angle restraints", "angle restraints z", "dihedral restraints", "", "constraints", "constraints (2)", "SETTLE", "virtual site 1", "virtual site 2",
        "virtual site 2fd", "virtual site 3", "virtual site 3fd", "virtual site 3fad", "virtual site 3out", "virtual site 4fd", "virtual site 4fdn", "virtual site n"
    };
    return f >= 0 && f < fCount && name[f] && name[f][0] ? name[f] : "an unknown interaction";
}

class Bytes
{
public:
    Bytes(const char* p, size_t n) : p_(p), n_(n) {}
    bool   wide = false; // reals have 8 bytes
    size_t left() const { return n_ - at_; }

    template<class T>
    T get()
    {
        need(sizeof(T));
        unsigned char b[sizeof(T)];
        for (size_t k = 0; k < sizeof(T); ++k) b[sizeof(T) - 1 - k] = static_cast<unsigned char>(p_[at_ + k]);
        at_ += sizeof(T);
        T v;
        std::memcpy(&v, b, sizeof(T));
        return v;
    }
    int     integer() { return get<int32_t>(); }
    int64_t integer64() { return get<int64_t>(); }
    bool    flag()
    {
        const int v = get<uint8_t>();
        if (v > 1) broken("a flag is neither 0 nor 1");
        return v == 1;
    }
    double real() { return wide ? get<double>() : double(get<float>()); }
    double real64() { return get<double>(); }
    std::array<double, 3> vec()
    {
        std::array<double, 3> v;
        for (double& c : v) c = real();
        return v;
    }
    std::string text()
    {
        const uint64_t n = get<uint64_t>();
        need(n);
        std::string s(p_ + at_, size_t(n));
        at_ += size_t(n);
        return s;
    }
    // A number of things that follow, each at least `bytes` long. So a wrong number can't ask for more memory than the file has bytes.
    int count(size_t bytes)
    {
        const int n = integer();
        if (n < 0 || size_t(n) > left() / std::max<size_t>(bytes, 1)) broken("a count of " + std::to_string(n) + " doesn't fit");
        return n;
    }
    std::vector<int> integers(int n)
    {
        std::vector<int> v(n);
        for (int& i : v) i = integer();
        return v;
    }
    void skip(size_t n) { need(n), at_ += n; }
    [[noreturn]] void broken(const std::string& why) const
    {
        throw std::runtime_error(".tpr not understood at byte " + std::to_string(at_) + " of the body: " + why);
    }

private:
    void need(uint64_t n) const
    {
        if (n > n_ - at_) broken("it ends too early");
    }
    const char* p_;
    size_t      n_, at_ = 0;
};

struct Header
{
    std::string writtenBy;
    int         version = 0, generation = 0, atoms = 0, tcGroups = 0;
    bool        wide = false, hasRun = false, hasTopology = false, hasX = false, hasV = false, hasF = false, hasBox = false;
    int64_t     bodySize = 0;
    size_t      size = 0; // bytes of the header itself
};

inline Header readHeader(const std::vector<char>& file)
{
    Bytes      b(file.data(), file.size());
    const auto text = [&]() { // XDR: length with the final 0, length, characters, padding to 4 bytes
        const int with = b.integer(), n = b.integer();
        if (with != n + 1 || n < 0 || n > 4096) throw std::runtime_error("this isn't a GROMACS .tpr file");
        std::string s;
        for (int k = 0; k < n; ++k) s.push_back(char(b.get<uint8_t>()));
        b.skip((4 - n % 4) % 4);
        return s;
    };
    const auto flag = [&]() { return b.integer() != 0; };
    Header     h;
    h.writtenBy = text();
    if (h.writtenBy.rfind("VERSION", 0) != 0) throw std::runtime_error("this isn't a GROMACS .tpr file");
    const int bytes = b.integer();
    if (bytes != 4 && bytes != 8) throw std::runtime_error("this isn't a GROMACS .tpr file");
    h.wide = b.wide = bytes == 8;
    h.version       = b.integer();
    aaNeed(h.version >= kOldest && h.version <= kNewest,
           "its .tpr has format " + std::to_string(h.version) + " (" + h.writtenBy + "); formats 119 (GROMACS 2020) to 140 (2026) are known. Make it with one of these");
    h.generation          = b.integer();
    const std::string tag = text();
    aaNeed(h.generation >= 27 && h.generation <= kNewestGeneration && tag == "release", "its .tpr comes from a modified GROMACS (" + tag + ")");
    h.atoms    = b.integer();
    h.tcGroups = b.integer();
    b.integer(); // state of the free energy calculation
    b.real();    // lambda
    h.hasRun = flag(), h.hasTopology = flag(), h.hasX = flag(), h.hasV = flag(), h.hasF = flag(), h.hasBox = flag();
    h.bodySize = b.integer64();
    h.size     = file.size() - b.left();
    if (h.atoms <= 0 || h.tcGroups < 0 || h.bodySize <= 0 || uint64_t(h.bodySize) > b.left()) throw std::runtime_error("the .tpr file is cut short");
    aaNeed(h.hasRun && h.hasTopology && h.hasX && h.hasBox, "its .tpr has no run parameters, topology, positions or box");
    return h;
}

// Parameters of one entry in the list of interaction types. State B is read too, any difference to A is refused.
struct Param
{
    int                   func = -1;
    std::array<double, 6> p{};
};

inline int currentFunc(int func, int version) // numbers of older files -> version 140
{
    if (version < 121 && func >= fVSite1) ++func;
    if (version < 137 && func >= fNNPot) ++func;
    return func;
}

inline Param readParam(Bytes& b, int func, int version)
{
    Param q;
    q.func           = func;
    const auto same  = [&](double a, double other) { aaNeed(a == other, std::string("perturbed parameters (state B) of ") + funcName(func)); };
    const auto pairs = [&](int n) { // A values, then B values
        for (int k = 0; k < n; ++k) q.p[k] = b.real();
        for (int k = 0; k < n; ++k) same(q.p[k], b.real());
    };
    switch (func)
    {
        case fBonds:
        case fAngles:
        case fImpropers:
        case fHarmonic: pairs(2); break;
        case fUreyBradley: pairs(4); break;
        case fDihRes: pairs(3); break;
        case fPropers:
        case fPerImpropers:
            pairs(2);
            q.p[2] = b.integer();
            break;
        case fRyckaert:
        case fFourier: pairs(6); break;
        case fCmap:
            q.p[0] = b.integer();
            if (const double other = b.integer(); version >= 140) same(q.p[0], other); // table of state B, only written since version 140
            break;
        case fLj14: pairs(2); break;
        case fLjC14Q:
            for (int k = 0; k < 5; ++k) q.p[k] = b.real();
            break;
        case fLjSr:
            q.p[0] = b.real(), q.p[1] = b.real();
            break;
        case fPosRes:
        {
            const auto xA = b.vec(), kA = b.vec(), xB = b.vec(), kB = b.vec();
            for (int d = 0; d < 3; ++d) same(xA[d], xB[d]), same(kA[d], kB[d]), q.p[d] = kA[d];
            break;
        }
        case fConstr:
        case fConstrNc: pairs(1); break;
        case fSettle: q.p[0] = b.real(), q.p[1] = b.real(); break;
        case fVSite1:
        case fConnBonds: break;
        case fVSite2:
        case fVSite2Fd: q.p[0] = b.real(); break;
        case fVSite3: q.p[0] = b.real(), q.p[1] = b.real(); break;
        default: aaRefuse(std::string("it has ") + funcName(func) + " (function " + std::to_string(func) + ")");
    }
    return q;
}

// A key-value tree as "path = value" lines; only what a run needs to know about modules that are switched on.
inline void readTree(Bytes& b, const std::string& path, std::map<std::string, std::string>& out, int depth = 0)
{
    if (depth > 20) b.broken("key-value tree too deep");
    const auto value = [&](const std::string& name) {
        switch (const char tag = char(b.get<uint8_t>()); tag)
        {
            case 'O': readTree(b, name, out, depth + 1); break;
            case 'A':
                for (int n = b.count(1), k = 0; k < n; ++k)
                {
                    std::map<std::string, std::string> unused;
                    const char                         kind = char(b.get<uint8_t>());
                    if (kind == 'O') readTree(b, name, unused, depth + 1);
                    else if (kind == 's') b.text();
                    else if (kind == 'b' || kind == 'c' || kind == 'u') b.skip(1);
                    else if (kind == 'i' || kind == 'f') b.skip(4);
                    else if (kind == 'l' || kind == 'd') b.skip(8);
                    else b.broken("unknown type in an array of the key-value tree");
                }
                break;
            case 's': out[name] = b.text(); break;
            case 'b': out[name] = b.flag() ? "true" : "false"; break;
            case 'c':
            case 'u': out[name] = std::to_string(int(b.get<uint8_t>())); break;
            case 'i': out[name] = std::to_string(b.integer()); break;
            case 'l': out[name] = std::to_string(b.integer64()); break;
            case 'f': out[name] = std::to_string(b.get<float>()); break;
            case 'd': out[name] = std::to_string(b.real64()); break;
            default: b.broken("unknown type in the key-value tree");
        }
    };
    for (int n = b.count(9), k = 0; k < n; ++k)
    {
        const std::string key = b.text();
        value(path.empty() ? key : path + "/" + key);
    }
}

struct Groups
{
    std::vector<std::vector<int>>     members; // names of the groups of each of the 10 kinds
    std::vector<std::string>          names;
    std::vector<std::vector<uint8_t>> number;  // [10][atoms] or empty: all atoms in group 0
};

inline void readTopology(Bytes& b, int version, RawSystem& s, Groups& g)
{
    std::vector<std::string> symbol(b.count(8));
    for (std::string& t : symbol) t = b.text();
    const auto name = [&]() -> const std::string& {
        const int n = b.integer();
        if (n < 0 || size_t(n) >= symbol.size()) b.broken("a name has no text");
        return symbol[n];
    };
    s.title = name();

    // interaction types
    s.nTypes = b.integer();
    std::vector<int> func = b.integers(b.count(4));
    if (s.nTypes <= 0 || int64_t(s.nTypes) * s.nTypes > int64_t(func.size())) b.broken("number of atom types");
    const double power = b.real64();
    aaNeed(power == 12.0, "the repulsion isn't r^-12 but r^-" + std::to_string(power));
    s.fudgeQQ = b.real();
    std::vector<Param> param;
    param.reserve(func.size());
    for (int f : func) param.push_back(readParam(b, currentFunc(f, version), version));
    s.c6.resize(size_t(s.nTypes) * s.nTypes), s.c12.resize(s.c6.size());
    for (size_t k = 0; k < s.c6.size(); ++k)
    {
        aaNeed(param[k].func == fLjSr, "its non-bonded potential isn't Lennard-Jones");
        s.c6[k] = param[k].p[0], s.c12[k] = param[k].p[1];
    }
    s.typeNames.assign(s.nTypes, "");

    // the lists of all interaction functions of one molecule type
    const auto readLists = [&](RawMolecule& m) {
        const int nAtoms = int(m.atoms.size());
        for (int f = 0; f < fCount; ++f)
        {
            if ((f == fVSite1 && version < 121) || (f == fNNPot && version < 137)) continue; // not in the file
            const std::vector<int> list = b.integers(b.count(4));
            if (list.empty()) continue;
            Term term;
            switch (f)
            {
                case fBonds: term = Term::Bond; break;
                case fAngles: term = Term::Angle; break;
                case fUreyBradley: term = Term::UreyBradley; break;
                case fPropers: term = Term::Proper; break;
                case fPerImpropers: term = Term::PerImproper; break;
                case fRyckaert: term = Term::Ryckaert; break;
                case fFourier: term = Term::Fourier; break;
                case fImpropers: term = Term::HarmImproper; break;
                case fCmap: term = Term::Cmap; break;
                case fLj14: term = Term::Pair14; break;
                case fLjC14Q: term = Term::Pair14Q; break;
                case fPosRes: term = Term::PosRes; break;
                case fDihRes: term = Term::DihRes; break;
                case fConstr: term = Term::Constraint; break;
                case fConstrNc: term = Term::ConstraintNc; break;
                case fSettle: term = Term::Settle; break;
                case fVSite3: term = Term::VSite3; break;
                case fConnBonds: continue; // no potential; its exclusions are in the list of exclusions
                default: aaRefuse("molecule " + m.name + " has " + funcName(f));
            }
            const int width = 1 + kTermAtoms[int(term)];
            if (list.size() % width) b.broken(std::string("length of the list of ") + funcName(f));
            for (size_t k = 0; k < list.size(); k += width)
            {
                const int type = list[k];
                if (type < 0 || size_t(type) >= param.size() || param[type].func != f) b.broken(std::string("type of one of the ") + funcName(f));
                RawTerm t;
                t.p = param[type].p;
                for (int a = 0; a + 1 < width; ++a)
                {
                    t.atom[a] = list[k + 1 + a];
                    if (t.atom[a] < 0 || t.atom[a] >= nAtoms) b.broken(std::string("atom of one of the ") + funcName(f));
                }
                m[term].push_back(t);
            }
        }
    };

    s.molecules.resize(b.count(16));
    for (RawMolecule& m : s.molecules)
    {
        m.name          = name();
        const int n     = b.integer();
        const int nRes  = b.integer();
        if (n < 0 || nRes < 0 || size_t(n) > b.left() / 32) b.broken("number of atoms of " + m.name);
        m.atoms.resize(n);
        for (RawAtom& a : m.atoms)
        {
            a.mass = b.real(), a.charge = b.real();
            const double massB = b.real(), chargeB = b.real();
            a.type           = b.get<uint16_t>();
            const int typeB  = b.get<uint16_t>();
            const int kind   = b.integer(); // 0 atom, 1 nucleus, 2 shell, 3 bond, 4 virtual site
            a.residueNumber  = b.integer(); // index of the residue, its number follows below
            a.element        = std::max(0, b.integer());
            aaNeed(kind == 0 || kind == 4, "molecule " + m.name + " has shells or bond particles");
            aaNeed(massB == a.mass && chargeB == a.charge && typeB == a.type, "molecule " + m.name + " has perturbed atoms (state B)");
            a.site = kind == 4;
            if (a.type >= s.nTypes) b.broken("atom type in " + m.name);
        }
        for (RawAtom& a : m.atoms) a.name = name();
        for (RawAtom& a : m.atoms) s.typeNames[a.type] = name();
        for (int k = 0; k < n; ++k) name(); // names of the types in state B
        std::vector<std::pair<std::string, int>> residue(nRes);
        for (auto& r : residue) r.first = name(), r.second = b.integer(), b.skip(1);
        for (RawAtom& a : m.atoms)
        {
            if (a.residueNumber < 0 || a.residueNumber >= nRes) b.broken("residue of an atom in " + m.name);
            a.residue       = residue[a.residueNumber].first;
            a.residueNumber = residue[a.residueNumber].second;
        }
        readLists(m);
        b.integers(b.count(4) + 1); // charge groups, no longer used
        // excluded partners, each atom with itself
        const int              lists = b.integer(), entries = b.integer();
        if (lists != n || entries < 0 || size_t(entries) > b.left() / 4) b.broken("exclusions of " + m.name);
        const std::vector<int> start = b.integers(lists + 1), partner = b.integers(entries);
        m.excluded.resize(n);
        for (int i = 0; i < n; ++i)
        {
            if (start[i] < 0 || start[i + 1] < start[i] || start[i + 1] > entries) b.broken("exclusions of " + m.name);
            for (int k = start[i]; k < start[i + 1]; ++k)
            {
                if (partner[k] < 0 || partner[k] >= n) b.broken("exclusions of " + m.name);
                if (partner[k] != i) m.excluded[i].push_back(partner[k]);
            }
            std::sort(m.excluded[i].begin(), m.excluded[i].end());
            m.excluded[i].erase(std::unique(m.excluded[i].begin(), m.excluded[i].end()), m.excluded[i].end());
        }
    }

    s.blocks.resize(b.count(20));
    for (RawBlock& k : s.blocks)
    {
        k.molecule = b.integer(), k.count = b.integer();
        const int atoms = b.integer();
        if (k.molecule < 0 || size_t(k.molecule) >= s.molecules.size() || k.count < 0 || size_t(atoms) != s.molecules[k.molecule].atoms.size()) b.broken("block of molecules");
        k.posresX.resize(b.count(12));
        for (auto& x : k.posresX) x = b.vec();
        const int nB = b.count(12);
        for (int n = 0; n < nB; ++n)
        {
            const auto xB = b.vec();
            aaNeed(size_t(n) < k.posresX.size() && xB == k.posresX[n], "position restraints with a state B");
        }
    }
    const int nAtoms = b.integer();
    if (nAtoms != s.atoms()) b.broken("number of atoms of the topology");
    aaNeed(!b.flag(), "[ intermolecular_interactions ]");
    if (version < 128) // atomic numbers of the types, once more
    {
        const int n = b.count(4);
        b.integers(n);
    }

    const int tables = b.integer(), points = b.integer();
    if (tables < 0 || points < 0 || (tables > 0 && size_t(points) * points > b.left() / (4 * 4 * size_t(tables)))) b.broken("CMAP tables");
    aaNeed(tables == 0 || points == kCmapGrid, "CMAP tables with " + std::to_string(points) + " points per angle, only 24 are possible");
    for (int t = 0; t < tables; ++t)
    {
        std::vector<AaCmapPoint> table(size_t(points) * points);
        for (AaCmapPoint& q : table)
            for (float& c : q) c = float(b.real());
        s.cmapTables.push_back(std::move(table));
    }

    g.members.resize(10), g.number.resize(10);
    for (auto& m : g.members) m = b.integers(b.count(4));
    g.names.resize(b.count(4));
    for (std::string& t : g.names) t = name();
    for (auto& of : g.number)
    {
        of.resize(b.count(1));
        for (uint8_t& c : of) c = b.get<uint8_t>();
        if (!of.empty() && int(of.size()) != nAtoms) b.broken("group numbers of the atoms");
    }
    if (version >= 120) aaNeed(b.integer64() == 0, "a group without interactions among its atoms (QM region)");
}

inline void readRun(Bytes& b, int version, const Groups& g, RawRun& r)
{
    const auto need = [](bool ok, const std::string& what) { aaNeed(ok, what); };
    AaRun&     run  = r.run;
    need(b.integer() == 0, "pbc has to be xyz");
    need(!b.flag(), "periodic molecules");

    need(b.integer() == 0, "the integrator has to be md");
    run.nsteps   = b.integer64();
    run.initStep = b.integer64();
    b.integer(); // simulation part
    if (version >= 122)
    {
        if (b.flag()) // multiple time steps: only the long-range force at every second step
        {
            const int levels = b.integer();
            need(levels == 2, "mts with " + std::to_string(levels) + " levels");
            int group[2], factor[2];
            for (int k = 0; k < 2; ++k) group[k] = b.integer(), factor[k] = b.integer();
            need(factor[0] == 1 && factor[1] == 2 && group[1] == 1, "mts with other settings than mts-level2-forces = longrange-nonbonded and mts-level2-factor = 2");
            run.nPme = 2;
        }
    }
    if (version >= 131) b.real(); // mass-repartition-factor; the masses in the file are the final ones
    if (version >= 129) b.integer(), b.real(); // ensemble temperature
    if (version < 139) run.nstcalcenergy = b.integer();
    need(b.integer() == 0, "the cut-off scheme has to be Verlet");
    b.integer();
    run.nstlist = b.integer();
    b.integer();
    b.real(); // rtpi
    run.nstcomm        = b.integer();
    const int comMode  = b.integer(); // 0 linear, 1 angular, 2 no, 3 linear with correction of the acceleration
    need(comMode == 0 || comMode == 2, "comm-mode has to be linear or none");
    r.removeCom = comMode == 0;
    b.integer(), b.integer(); // conjugate gradients, L-BFGS
    if (version < 139)
    {
        run.nstlog            = b.integer();
        run.nstxout           = b.integer();
        run.nstvout           = b.integer();
        run.nstfout           = b.integer();
        run.nstenergy         = b.integer();
        run.nstxoutCompressed = b.integer();
    }
    run.initTime = b.real64();
    run.dt       = b.real64();
    if (version < 139) run.xtcPrecision = float(b.real());
    run.verletBufferTol = b.real();
    if (version >= 133) b.real(); // verlet-buffer-pressure-tolerance
    run.rlist = b.real();
    b.integer();                  // formerly nstcalclr
    need(b.integer() == 3, "coulombtype has to be PME");
    const int coulombModifier = b.integer(); // 1 shift, 2 none
    need(coulombModifier == 1 || coulombModifier == 2, "coulomb-modifier has to be potential-shift or none");
    r.coulombShift = coulombModifier == 1;
    b.real(); // rcoulomb-switch
    const double rcoulomb = b.real();
    need(b.integer() == 0, "vdwtype has to be cut-off");
    const int ljModifier = b.integer(); // 1 shift, 2 none, 3 potential-switch, 5 force-switch
    need(ljModifier == 1 || ljModifier == 2 || ljModifier == 5, "vdw-modifier has to be potential-shift, force-switch or none");
    r.lj                   = ljModifier == 1 ? LjCutoff::Shift : ljModifier == 5 ? LjCutoff::ForceSwitch : LjCutoff::None;
    r.rvdwSwitch           = b.real();
    r.rc                   = b.real();
    need(rcoulomb == r.rc, "rcoulomb and rvdw differ");
    const int correction = b.integer();
    need(correction <= 2, "DispCorr has to be no, Ener or EnerPres");
    r.dispCorr = correction == 1 ? DispCorr::EnerPres : correction == 2 ? DispCorr::Ener : DispCorr::No;
    r.epsilonR = b.real();
    need(r.epsilonR > 0.0, "epsilon-r has to be positive");
    b.real(); // epsilon-rf
    b.real(); // table extension
    b.real(); // fourier spacing
    for (int& n : r.mesh) n = b.integer();
    const int order = b.integer();
    need(order == 4, "pme-order has to be 4, it is " + std::to_string(order));
    r.ewaldRtol = b.real();
    b.real(); // the same for LJ-PME
    need(b.integer() == 0, "ewald-geometry has to be 3d");
    need(b.real() == 0.0, "epsilon-surface has to be 0");
    b.integer(); // combination rule of LJ-PME
    run.continuation = b.flag();
    const int thermostat = b.integer(); // 0 none, 6 V-rescale
    need(thermostat == 0 || thermostat == 6, "tcoupl has to be V-rescale or no");
    r.vRescale = thermostat == 6;
    b.flag(); // printing of Nose-Hoover chains
    run.nsttcouple      = b.integer();
    const int barostat  = b.integer(); // 0 none, 5 C-rescale
    const int shape     = b.integer(); // 0 isotropic, 1 semi-isotropic
    need(barostat == 0 || barostat == 5, "pcoupl has to be C-rescale or no");
    need(barostat == 0 || shape == 0 || shape == 1, "pcoupltype has to be isotropic or semiisotropic");
    run.pressureCoupling = barostat == 5;
    run.semiIsotropic    = run.pressureCoupling && shape == 1;
    run.nstpcouple       = b.integer();
    run.tauP             = b.real();
    for (int part = 0; part < 2; ++part)
        for (int d = 0; d < 3; ++d)
        {
            const auto row = b.vec();
            for (int c = 0; c < 3; ++c) need(c == d || row[c] == 0.0 || !run.pressureCoupling, "ref-p and compressibility may only have diagonal elements");
            if (run.pressureCoupling) (part ? run.compress : run.refP)[d] = row[d];
        }
    const int reference  = b.integer(); // of position restraints: 0 fixed, 1 all scaled, 2 centre of mass scaled
    const int references = version >= 135 ? b.count(12) : 1;
    for (int k = 0; k < references; ++k) r.posresCom.push_back(b.vec());
    for (int k = 0; k < references; ++k) b.vec(); // of state B, whose references are the same
    if (reference != 2) r.posresCom.clear();
    b.real(); // shake-tol
    need(b.integer() == 0, "free energy perturbation");
    // the parameters of the free energy calculation are there all the same
    b.integer(), b.real64(), b.real64();
    need(b.integer() == 0, "free energy perturbation");
    b.real(), b.integer(), b.real(), b.real(), b.flag(), b.integer(), b.integer(), b.integer(), b.integer(), b.real64(), b.integer();
    if (version >= 125) b.integer(), b.real(), b.real(), b.real();
    b.integer(); // neighbours in lambda
    need(!b.flag(), "simulated tempering");
    need(!b.flag(), "expanded ensemble");
    b.integer(), b.integer(), b.flag(), b.real(), b.real(), b.integer(); // distance restraints
    b.real(), b.real(), b.integer();                                     // orientation restraints
    b.real(), b.real(), b.flag(), b.integer(), b.real();                 // energy minimisation, SOR
    need(b.integer() == 0, "constraint-algorithm has to be LINCS");
    run.lincsOrder     = b.integer();
    run.lincsWarnAngle = float(b.real());
    run.lincsIter      = b.integer();
    b.real(); // bd-fric
    run.ldSeed = b.integer64();
    for (int d = 0; d < 3; ++d)
    {
        const auto row = b.vec();
        need(row[0] == 0.0 && row[1] == 0.0 && row[2] == 0.0, "deform");
    }
    need(b.real() == 0.0, "cos-acceleration");
    for (int k = 0; k < 4; ++k) b.integer();
    for (int k = 0; k < 4; ++k) b.real();
    need(!b.flag(), "pull code");
    need(!b.flag(), "AWH");
    need(!b.flag(), "enforced rotation");
    need(!b.flag(), "interactive MD");

    const int nTc = b.integer();
    b.integer(); // length of Nose-Hoover chains
    const int nAcc    = version < 123 || version >= 126 ? b.count(12) : 0;
    const int nFreeze = b.count(12), nEnergy = b.count(1);
    if (nTc < 0 || size_t(nTc) > b.left() / 12) b.broken("number of temperature groups");
    need(nTc <= kMaxTcGroups, std::to_string(nTc) + " temperature groups, at most " + std::to_string(kMaxTcGroups) + " are possible");
    r.groups.nTc = std::max(1, nTc);
    for (int k = 0; k < nTc; ++k) r.groups.nrdf[k] = b.real();
    for (int k = 0; k < nTc; ++k) r.groups.refT[k] = b.real();
    for (int k = 0; k < nTc; ++k) r.groups.tauT[k] = r.vRescale ? b.real() : (b.real(), -1.0);
    for (int k = 0; k < nFreeze; ++k)
        for (int d = 0; d < 3; ++d) need(b.integer() == 0, "freeze groups");
    for (int k = 0; k < nAcc; ++k)
    {
        const auto a = b.vec();
        need(a[0] == 0.0 && a[1] == 0.0 && a[2] == 0.0, "acceleration groups");
    }
    for (int k = 0; k < nEnergy * nEnergy; ++k) need(b.integer() == 0, "energygrp-excl or energygrp-table");
    for (int k = 0; k < nTc; ++k) need(b.integer() == 0, "simulated annealing");
    for (int k = 0; k < nTc; ++k) need(b.integer() == 0, "simulated annealing");
    need(b.integer() == 0, "walls");
    b.integer(), b.real(), b.integer(), b.integer(), b.real(), b.real(), b.real();
    need(b.integer() == 0, "computational electrophysiology");
    need(!b.flag(), "QM/MM");
    b.integer(), b.real();
    need(b.integer() == 0, "QM/MM groups");

    std::map<std::string, std::string> module, internal;
    readTree(b, "", module);
    readTree(b, "", internal);
    const auto number = [&](const std::string& key, double without) {
        const auto it = module.find(key);
        return it == module.end() ? without : std::stod(it->second);
    };
    for (const auto& [key, value] : module)
    {
        const size_t slash = key.rfind('/');
        const bool   isOn  = value == "true" || value == "1" || value == "yes";
        need(!(slash != std::string::npos && key.substr(slash + 1) == "active" && isOn), "module " + key.substr(0, slash) + " is switched on");
    }
    for (const char d : { 'x', 'y', 'z' })
        for (const std::string& root : { std::string("applied-forces/electric-field/"), std::string("electric-field/") })
            need(number(root + d + "/E0", 0.0) == 0.0, "electric field");
    if (version >= 139)
    {
        const std::string o   = "output-control/";
        run.nstcalcenergy     = int(number(o + "nstcalcenergy", run.nstcalcenergy));
        run.nstlog            = int(number(o + "nstlog", 0));
        run.nstxout           = int(number(o + "nstxout", 0));
        run.nstvout           = int(number(o + "nstvout", 0));
        run.nstfout           = int(number(o + "nstfout", 0));
        run.nstenergy         = int(number(o + "nstenergy", 0));
        run.nstxoutCompressed = int(number(o + "nstxout-compressed", 0));
        run.xtcPrecision      = float(number(o + "x-compression-precision", 1000.0));
    }

    r.posresReference = reference;

    // groups of the atoms: kind 0 temperature coupling, kind 6 removal of centre-of-mass motion
    r.tc  = g.number[0];
    r.com = g.number[6];
    for (uint8_t c : r.tc) need(c < r.groups.nTc, "atoms outside of all temperature groups");
    const int nCom = int(g.members[6].size());
    r.groups.nCom  = r.removeCom ? std::max(1, nCom) : 0;
    need(r.groups.nCom <= kMaxComGroups, std::to_string(nCom) + " groups in comm-grps, at most " + std::to_string(kMaxComGroups) + " are possible");
    for (uint8_t& c : r.com)
        if (c >= std::max(1, nCom)) c = 255; // the rest group, whose motion isn't removed

    // names for the output, and kind 7: atoms with number 0 go to the .xtc
    for (int k = 0; k < r.groups.nTc; ++k)
    {
        const int n = size_t(k) < g.members[0].size() ? g.members[0][size_t(k)] : -1;
        need(n < int(g.names.size()), "a temperature group without a name");
        r.tcNames.push_back(n < 0 ? "System" : g.names[size_t(n)]);
    }
    const auto& out = g.number[7];
    if (std::any_of(out.begin(), out.end(), [](uint8_t c) { return c != 0; }))
        for (size_t a = 0; a < out.size(); ++a)
            if (out[a] == 0) r.xtcAtoms.push_back(int32_t(a));
}

inline RawSystem read(const std::string& path)
{
    std::vector<char> file;
    {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) throw std::runtime_error("can't open " + path);
        const std::streamoff size = in.tellg();
        file.resize(size_t(size));
        in.seekg(0);
        if (!in.read(file.data(), size)) throw std::runtime_error("can't read " + path);
    }
    const Header h = readHeader(file);
    Bytes        b(file.data() + h.size, size_t(h.bodySize));
    b.wide = h.wide;

    RawSystem s;
    for (int part = 0; part < 3; ++part) // box, relative box, velocity of the box
        for (int d = 0; d < 3; ++d)
        {
            const auto row = b.vec();
            if (part) continue;
            for (int c = d + 1; c < 3; ++c) aaNeed(row[c] == 0.0, "its box vectors aren't written as GROMACS does it");
            s.box[d] = row[d];
            if (d == 1) s.tilt[0] = row[0] / s.box[0];
            if (d == 2) s.tilt[1] = row[0] / s.box[0], s.tilt[2] = row[1] / s.box[1];
        }
    for (int k = 0; k < h.tcGroups; ++k) b.real();
    Groups g;
    readTopology(b, h.version, s, g);
    if (s.atoms() != h.atoms) b.broken("number of atoms");
    const auto vectors = [&](std::vector<std::array<double, 3>>& out) {
        if (size_t(h.atoms) > b.left() / 12) b.broken("positions or velocities");
        out.resize(h.atoms);
        for (auto& q : out) q = b.vec();
    };
    vectors(s.x);
    if (h.hasV) vectors(s.v);
    if (h.hasF)
    {
        std::vector<std::array<double, 3>> unused;
        vectors(unused);
    }
    readRun(b, h.version, g, s.run);
    if (b.left() != 0) b.broken(std::to_string(b.left()) + " bytes are left over");
    return s;
}

} // namespace tpr
} // namespace v3
} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V3_TPR_READER_HPP
