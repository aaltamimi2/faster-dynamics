// CG-V79: reads GROMACS run input files without GROMACS (ORION, after KIRA's reader of AA-v3). Host only.
//
// Formats: tpx version 119 (GROMACS 2020) to 140 (2026), generation 27 to 29, single or double precision, after src/gromacs/fileio/tpxio.cpp. The header
// is XDR; the body is one block of big-endian numbers without padding: bool and char have 1 byte, unsigned short 2, int 4, int64 8, real 4 or 8, a string
// has its length as uint64 in front. Every field is read in its place, so a file that isn't understood ends in an error and never in wrong numbers: the
// last byte read has to be the last byte of the file. A few features have blocks of their own that aren't read here; the reader names them and stops.
#ifndef GMX5X_ORION_V79_TPR_HPP
#define GMX5X_ORION_V79_TPR_HPP

#include "orion_v79_raw.hpp"
#include "orion_v79_system.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>

namespace gmx5x
{
namespace v79
{
namespace tpr
{
using namespace raw;

constexpr int kOldest = 119, kNewest = 140, kNewestGeneration = 29;

class Bytes
{
public:
    Bytes(const char* p, std::size_t n) : p_(p), n_(n) {}
    bool        wide = false; // reals have 8 bytes
    std::size_t left() const { return n_ - at_; }

    template<class T>
    T get()
    {
        need(sizeof(T));
        unsigned char b[sizeof(T)];
        for (std::size_t k = 0; k < sizeof(T); ++k) b[sizeof(T) - 1 - k] = static_cast<unsigned char>(p_[at_ + k]);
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
    double                real() { return wide ? get<double>() : double(get<float>()); }
    double                real64() { return get<double>(); }
    std::array<double, 3> vec()
    {
        std::array<double, 3> v;
        for (double& c : v) c = real();
        return v;
    }
    void matrix(double (&m)[3][3])
    {
        for (auto& row : m)
            for (double& c : row) c = real();
    }
    std::string text()
    {
        const uint64_t n = get<uint64_t>();
        need(n);
        std::string s(p_ + at_, std::size_t(n));
        at_ += std::size_t(n);
        return s;
    }
    // A number of things that follow, each at least `bytes` long. So a wrong number can't ask for more memory than the file has bytes.
    int count(std::size_t bytes)
    {
        const int n = integer();
        if (n < 0 || std::size_t(n) > left() / std::max<std::size_t>(bytes, 1)) broken("a count of " + std::to_string(n) + " doesn't fit");
        return n;
    }
    std::vector<int> integers(int n)
    {
        std::vector<int> v(static_cast<std::size_t>(n));
        for (int& i : v) i = integer();
        return v;
    }
    void              skip(std::size_t n) { need(n), at_ += n; }
    [[noreturn]] void broken(const std::string& why) const { throw std::runtime_error(".tpr not understood at byte " + std::to_string(at_) + " of the body: " + why); }

private:
    void need(uint64_t n) const
    {
        if (n > n_ - at_) broken("it ends too early");
    }
    const char* p_;
    std::size_t n_, at_ = 0;
};

struct Header
{
    std::string writtenBy;
    int         version = 0, atoms = 0, tcGroups = 0;
    bool        wide = false, hasRun = false, hasTopology = false, hasX = false, hasV = false, hasF = false, hasBox = false;
    int64_t     bodySize = 0;
    std::size_t size     = 0; // bytes of the header itself
};
inline Header readHeader(const std::vector<char>& file)
{
    Bytes      b(file.data(), file.size());
    const auto notOurs = [](bool bad) {
        if (bad) throw std::runtime_error("this isn't a GROMACS .tpr file");
    };
    const auto text = [&]() { // XDR: length with the final 0, length, characters, padding to 4 bytes
        const int with = b.integer(), n = b.integer();
        notOurs(with != n + 1 || n < 0 || n > 4096);
        std::string s;
        for (int k = 0; k < n; ++k) s.push_back(char(b.get<uint8_t>()));
        b.skip(std::size_t((4 - n % 4) % 4));
        return s;
    };
    const auto flag = [&]() { return b.integer() != 0; };
    Header     h;
    h.writtenBy = text();
    notOurs(h.writtenBy.rfind("VERSION", 0) != 0);
    const int bytes = b.integer();
    notOurs(bytes != 4 && bytes != 8);
    h.wide = b.wide = bytes == 8;
    h.version       = b.integer();
    demand(h.version >= kOldest && h.version <= kNewest, "tpr-version",
           "the .tpr has format " + std::to_string(h.version) + " (" + h.writtenBy + "); formats 119 (GROMACS 2020) to 140 (2026) are known. Make it with one of these");
    const int         generation = b.integer();
    const std::string tag        = text();
    demand(generation >= 27 && generation <= kNewestGeneration && tag == "release", "tpr-version", "the .tpr comes from a modified GROMACS (" + tag + ")");
    h.atoms    = b.integer();
    h.tcGroups = b.integer();
    b.integer(); // state of the free energy calculation
    b.real();    // lambda
    h.hasRun = flag(), h.hasTopology = flag(), h.hasX = flag(), h.hasV = flag(), h.hasF = flag(), h.hasBox = flag();
    h.bodySize = b.integer64();
    h.size     = file.size() - b.left();
    if (h.atoms <= 0 || h.tcGroups < 0 || h.bodySize <= 0 || uint64_t(h.bodySize) > b.left()) throw std::runtime_error("the .tpr file is cut short");
    demand(h.hasRun && h.hasTopology && h.hasX && h.hasBox, "tpr-parts", "the .tpr has no run parameters, topology, positions or box");
    return h;
}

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
    const auto one   = [&](int k) { q.p[std::size_t(k)] = b.real(); };
    const auto whole = [&](int k) { q.p[std::size_t(k)] = b.integer(); };
    const auto same  = [&](double a, double other) { q.perturbed = q.perturbed || a != other; };
    const auto pairs = [&](int n, bool withB = true) { // A values, then B values
        for (int k = 0; k < n; ++k) one(k);
        for (int k = 0; k < n && withB; ++k) same(q.p[std::size_t(k)], b.real());
    };
    switch (func)
    {
        case fBonds:
        case fG96Bonds:
        case fHarmonic:
        case fAngles:
        case fG96Angles:
        case fImpropers:
        case fLinearAngles:
        case fLj14:
        case fRestraintPot:
        case fUreyBradley:
        case fMorse:
        case fDihRes: pairs(func == fRestraintPot || func == fUreyBradley ? 4 : func == fMorse || func == fDihRes ? 3 : 2); break;
        case fRestrAngles:
        case fRestrDihedrals: pairs(2, version >= 134); break;
        case fCbt: pairs(6, version >= 134); break;
        case fRyckaert:
        case fFourier: pairs(6); break;
        case fConstr:
        case fConstrNc: pairs(1); break;
        case fFene:
        case fSettle:
        case fLjSr:
        case fVSite3:
        case fVSite3Fd:
        case fVSite3Fad: one(0), one(1); break;
        case fBuckingham:
        case fCubicBonds:
        case fCrossBondBonds:
        case fAnharmPol:
        case fVSite3Out:
        case fVSite4Fd:
        case fVSite4Fdn: one(0), one(1), one(2); break;
        case fCrossBondAngles:
        case fLjCNb: one(0), one(1), one(2), one(3); break;
        case fTabBonds:
        case fTabBondsNc:
        case fTabAngles:
        case fTabDihedrals: one(0), whole(1), same(q.p[0], b.real()); break;
        case fPropers:
        case fPerImpropers:
        case fAngRes:
        case fAngResZ: pairs(2), whole(2); break;
        case fQuarticAngles:
        case fWaterPol:
            for (int k = 0; k < 6; ++k) one(k);
            break;
        case fLjC14Q:
            for (int k = 0; k < 5; ++k) one(k);
            break;
        case fThole:
            for (int k = 0; k < (version < 127 ? 4 : 3); ++k) one(k);
            break;
        case fPolarization:
        case fVSite2:
        case fVSite2Fd: one(0); break;
        case fDisRes: whole(0), whole(1), one(2), one(3), one(4), one(5); break;
        case fOriRes: whole(0), whole(1), whole(2), one(3), one(4), one(5); break;
        case fPosRes: pairs(6); break;                                  // reference, force constants
        case fFlatBottom: whole(3), one(0), one(1), one(2), one(4), one(5); break; // reference, geometry, r, k
        case fCmap:
            whole(0);
            if (const int other = b.integer(); version >= 140) same(q.p[0], other); // the file always has a second number, but older ones don't mean anything with it
            break;
        case fVSiteN: whole(0), one(1); break;
        case fVSite1:
        case fConnBonds: break;
        default: b.broken("interaction function " + std::to_string(func));
    }
    return q;
}

// A key-value tree as "path = value" lines
inline void readTree(Bytes& b, const std::string& path, std::map<std::string, std::string>& out, int depth = 0)
{
    if (depth > 20) b.broken("key-value tree too deep");
    const auto value = [&](const std::string& name) {
        switch (char(b.get<uint8_t>()))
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

inline void readTopology(Bytes& b, int version, Input& s)
{
    std::vector<std::string> symbol(std::size_t(b.count(8)));
    for (std::string& t : symbol) t = b.text();
    const auto name = [&]() -> const std::string& {
        const int n = b.integer();
        if (n < 0 || std::size_t(n) >= symbol.size()) b.broken("a name has no text");
        return symbol[std::size_t(n)];
    };
    s.title = name();

    s.nTypes                    = b.integer();
    const std::vector<int> func = b.integers(b.count(4));
    if (s.nTypes <= 0 || int64_t(s.nTypes) * s.nTypes > int64_t(func.size())) b.broken("number of atom types");
    s.repulsionPower = b.real64();
    s.fudgeQQ        = b.real();
    s.pairs.resize(std::size_t(s.nTypes) * std::size_t(s.nTypes));
    s.params.reserve(func.size() - s.pairs.size());
    for (std::size_t k = 0; k < func.size(); ++k)
    {
        const Param q = readParam(b, currentFunc(func[k], version), version);
        if (k >= s.pairs.size()) s.params.push_back(q);
        else if (q.func == fLjSr) s.pairs[k] = { q.p[0], q.p[1] };
        else s.onlyLennardJones = false;
    }

    const auto lists = [&](std::array<std::vector<int>, std::size_t(fCount)>& to, int64_t n) { // of a molecule with n atoms, or between the molecules
        for (int f = 0; f < fCount; ++f)
        {
            if ((f == fVSite1 && version < 121) || (f == fNNPot && version < 137)) continue; // not in the file
            std::vector<int>& list = to[std::size_t(f)];
            list                   = b.integers(b.count(4));
            if (list.empty()) continue;
            const FuncInfo    of    = info(f);
            const std::size_t width = std::size_t(of.beads) + 1;
            if (of.beads == 0 || list.size() % width) b.broken(std::string("list of ") + of.name);
            for (std::size_t k = 0; k < list.size(); k += width)
            {
                if (list[k] < int(s.pairs.size()) || std::size_t(list[k]) >= func.size() || s.param(list[k]).func != f) b.broken(std::string("type of one of the ") + of.name);
                for (std::size_t a = 1; a < width; ++a)
                    if (list[k + a] < 0 || list[k + a] >= n) b.broken(std::string("atom of one of the ") + of.name);
            }
        }
    };
    s.molecules.resize(std::size_t(b.count(16)));
    for (Molecule& m : s.molecules)
    {
        m.name      = name();
        const int n = b.integer(), nRes = b.integer();
        if (n < 0 || nRes < 0 || std::size_t(n) > b.left() / 32) b.broken("number of atoms of " + m.name);
        m.atoms.resize(std::size_t(n));
        for (Atom& a : m.atoms)
        {
            a.mass = b.real(), a.charge = b.real();
            const double massB = b.real(), chargeB = b.real();
            a.type          = b.get<uint16_t>();
            const int typeB = b.get<uint16_t>(), kind = b.integer(); // 0 atom, 1 nucleus, 2 shell, 3 bond, 4 virtual site
            b.integer(), b.integer();                                // index of the residue, atomic number
            a.site = kind == 4, a.other = kind != 0 && kind != 1 && kind != 4;
            a.perturbed = massB != a.mass || chargeB != a.charge || typeB != a.type;
            if (a.type >= s.nTypes) b.broken("atom type in " + m.name);
        }
        for (int k = 0; k < 3 * n; ++k) name(); // atoms, types, types of state B
        for (int k = 0; k < nRes; ++k) name(), b.integer(), b.skip(1);
        lists(m.list, n);
        b.integers(b.count(4) + 1); // charge groups, no longer used
        const int lists = b.integer(), entries = b.integer();
        if (lists != n || entries < 0 || std::size_t(entries) > b.left() / 4) b.broken("exclusions of " + m.name);
        const std::vector<int> start = b.integers(lists + 1), partner = b.integers(entries);
        m.excluded.resize(std::size_t(n));
        for (int i = 0; i < n; ++i)
        {
            const int from = start[std::size_t(i)], to = start[std::size_t(i) + 1];
            if (from < 0 || to < from || to > entries) b.broken("exclusions of " + m.name);
            std::vector<int>& mine = m.excluded[std::size_t(i)];
            for (int k = from; k < to; ++k)
            {
                const int j = partner[std::size_t(k)];
                if (j < 0 || j >= n) b.broken("exclusions of " + m.name);
                if (j != i) mine.push_back(j);
            }
            std::sort(mine.begin(), mine.end());
            mine.erase(std::unique(mine.begin(), mine.end()), mine.end());
        }
    }

    s.blocks.resize(std::size_t(b.count(20)));
    for (Block& k : s.blocks)
    {
        k.molecule = b.integer(), k.count = b.integer();
        const int atoms = b.integer();
        if (k.molecule < 0 || std::size_t(k.molecule) >= s.molecules.size() || k.count < 0 || std::size_t(atoms) != s.molecules[std::size_t(k.molecule)].atoms.size()) b.broken("block of molecules");
        k.posresX.resize(std::size_t(b.count(12)));
        for (auto& x : k.posresX) x = b.vec();
        const int nB = b.count(12);
        for (int n = 0; n < nB; ++n)
        {
            const auto xB = b.vec();
            k.perturbed   = k.perturbed || std::size_t(n) >= k.posresX.size() || xB != k.posresX[std::size_t(n)];
        }
    }
    const int nAtoms = b.integer();
    if (nAtoms != s.atoms()) b.broken("number of atoms of the topology");
    if (b.flag()) lists(s.between, nAtoms);
    if (version < 128) b.integers(b.count(4)); // atomic numbers of the types, once more

    const int tables = b.integer(), points = b.integer();
    if (tables < 0 || points < 0 || (tables > 0 && std::size_t(points) * std::size_t(points) > b.left() / (16 * std::size_t(tables)))) b.broken("CMAP tables");
    for (int64_t k = 0; k < int64_t(tables) * points * points * 4; ++k) b.real();

    std::array<std::vector<int>, std::size_t(gKinds)> members;
    for (auto& m : members) m = b.integers(b.count(4));
    std::vector<std::string> names(std::size_t(b.count(4)));
    for (std::string& t : names) t = name();
    for (std::size_t k = 0; k < members.size(); ++k)
        for (int m : members[k])
        {
            if (m < 0 || std::size_t(m) >= names.size()) b.broken("a group without a name");
            s.groupNames[k].push_back(names[std::size_t(m)]);
        }
    for (auto& of : s.groupOf)
    {
        of.resize(std::size_t(b.count(1)));
        for (uint8_t& c : of) c = b.get<uint8_t>();
        if (!of.empty() && int64_t(of.size()) != nAtoms) b.broken("group numbers of the atoms");
    }
    if (version >= 120) demand(b.integer64() == 0, "qmmm", "a group without interactions among its atoms (QM region)");
}

inline void readPull(Bytes& b, int version, Pull& p)
{
    const int groups = b.count(8), coords = b.count(8);
    p.cylinderR = b.real(), p.constraintTol = b.real();
    p.printCom = b.flag(), p.printReference = b.flag(), p.printComponents = b.flag();
    p.nstxout = b.integer(), p.nstfout = b.integer();
    p.pbcFromLastStep = b.flag();
    p.groups.resize(std::size_t(groups)), p.coords.resize(std::size_t(coords));
    for (raw::PullGroup& g : p.groups)
    {
        g.atoms = b.integers(b.count(4));
        g.weights.resize(std::size_t(b.count(4)));
        for (double& w : g.weights) w = b.real();
        g.pbcAtom = b.integer();
    }
    for (raw::PullCoord& c : p.coords)
    {
        c.type = b.integer();
        if (c.type == 5) c.provider = b.text();
        c.geometry = b.integer();
        c.group    = b.integers(b.count(4));
        for (int& d : c.dim) d = b.integer();
        if (version >= 124) c.expression = b.text();
        c.origin = b.vec(), c.vec = b.vec();
        c.start = b.flag();
        c.init = b.real(), c.rate = b.real(), c.k = b.real();
        b.real(); // k of state B
    }
    p.xAverage = b.flag(), p.fAverage = b.flag();
}

inline void readRun(Bytes& b, int version, Options& r)
{
    const auto refuse = [](bool there, const char* code, const char* what) { demand(!there, code, what); }; // features whose blocks aren't read here
    r.pbc = b.integer(), r.periodicMolecules = b.flag();
    r.integrator = b.integer();
    r.nsteps = b.integer64(), r.initStep = b.integer64();
    b.integer(); // simulation part
    if (version >= 122 && b.flag())
    {
        r.mtsLevels = b.count(8);
        for (int k = 0; k < r.mtsLevels; ++k) b.integer(), b.integer();
    }
    if (version >= 131) b.real(); // mass-repartition-factor; the masses in the file are the final ones
    if (version >= 129) r.ensembleTSetting = b.integer(), r.ensembleT = b.real();
    if (version < 139) r.nstcalcenergy = b.integer();
    r.cutoffScheme = b.integer();
    b.integer();
    r.nstlist = b.integer();
    b.integer();
    b.real(); // rtpi
    r.nstcomm = b.integer(), r.comMode = b.integer();
    b.integer(), b.integer(); // conjugate gradients, L-BFGS
    if (version < 139)
        for (int* n : { &r.nstlog, &r.nstxout, &r.nstvout, &r.nstfout, &r.nstenergy, &r.nstxtc }) *n = b.integer();
    r.initTime = b.real64(), r.dt = b.real64();
    if (version < 139) r.xtcPrecision = b.real();
    r.verletBufferTol = b.real();
    if (version >= 133) r.verletBufferPressureTol = b.real();
    r.rlist = b.real();
    b.integer(); // formerly nstcalclr
    r.coulombType = b.integer(), r.coulombModifier = b.integer(), r.rcoulombSwitch = b.real(), r.rcoulomb = b.real();
    r.vdwType = b.integer(), r.vdwModifier = b.integer(), r.rvdwSwitch = b.real(), r.rvdw = b.real();
    r.dispCorr = b.integer();
    r.epsilonR = b.real(), r.epsilonRf = b.real();
    b.real(), b.real(); // table extension, fourier spacing
    for (int& n : r.mesh) n = b.integer();
    r.pmeOrder = b.integer(), r.ewaldRtol = b.real();
    b.real(); // the same for LJ-PME
    r.ewaldGeometry = b.integer(), r.epsilonSurface = b.real(), r.ljPmeRule = b.integer();
    r.continuation = b.flag();
    r.thermostat   = b.integer();
    b.flag(); // printing of Nose-Hoover chains
    r.nsttcouple = b.integer();
    r.barostat = b.integer(), r.boxCoupling = b.integer(), r.nstpcouple = b.integer(), r.tauP = b.real();
    b.matrix(r.refP), b.matrix(r.compress);
    r.refCoordScaling    = b.integer();
    const int references = version >= 135 ? b.count(12) : 1;
    for (int k = 0; k < references; ++k) r.posresCom.push_back(b.vec());
    for (int k = 0; k < references; ++k) b.vec(); // of state B
    b.real();                                     // shake-tol
    r.freeEnergy = b.integer();
    // the parameters of the free energy calculation are there all the same
    b.integer(), b.real64(), b.real64();
    refuse(b.integer() != 0 || r.freeEnergy != 0, "free-energy", "free energy perturbation");
    b.real(), b.integer(), b.real(), b.real(), b.flag(), b.integer(), b.integer(), b.integer(), b.integer(), b.real64(), b.integer();
    if (version >= 125) b.integer(), b.real(), b.real(), b.real();
    b.integer(); // neighbours in lambda
    refuse(b.flag(), "simulated-tempering", "simulated tempering");
    refuse(b.flag(), "expanded-ensemble", "expanded ensemble");
    b.integer(), b.integer(), b.flag(), b.real(), b.real(), b.integer(); // distance restraints
    b.real(), b.real(), b.integer();                                     // orientation restraints
    b.real(), b.real(), b.flag(), b.integer(), b.real();                 // energy minimisation, SOR
    r.constraintAlgorithm = b.integer(), r.lincsOrder = b.integer(), r.lincsWarnAngle = b.real(), r.lincsIter = b.integer();
    b.real(); // bd-fric
    r.ldSeed = b.integer64();
    b.matrix(r.deform);
    r.cosAcceleration = b.real();
    for (int k = 0; k < 4; ++k) b.integer();
    for (int k = 0; k < 4; ++k) b.real();
    r.hasPull = b.flag();
    if (r.hasPull) readPull(b, version, r.pull);
    refuse(b.flag(), "awh", "AWH");
    refuse(b.flag(), "rotation", "enforced rotation");
    refuse(b.flag(), "imd", "interactive MD");

    const std::size_t nTc = std::size_t(b.count(12));
    b.integer(); // length of Nose-Hoover chains
    const int nAcc    = version < 123 || version >= 126 ? b.count(12) : 0;
    const int nFreeze = b.count(12), nEnergy = b.count(1);
    r.nrdf.resize(nTc), r.refT.resize(nTc), r.tauT.resize(nTc);
    for (auto* of : { &r.nrdf, &r.refT, &r.tauT })
        for (double& v : *of) v = b.real();
    r.frozen.resize(std::size_t(nFreeze));
    for (auto& g : r.frozen)
        for (int& d : g) d = b.integer(), r.freezes = r.freezes || d != 0;
    for (int k = 0; k < nAcc; ++k)
        for (double a : b.vec()) r.accelerates = r.accelerates || a != 0.0;
    r.energyGroupFlags = b.integers(nEnergy * nEnergy);
    for (int f : r.energyGroupFlags) r.energyGroupTables = r.energyGroupTables || f != 0;
    for (std::size_t k = 0; k < nTc; ++k) r.anneals = b.integer() != 0 || r.anneals;
    const std::vector<int> points = b.integers(int(nTc));
    for (int n : points)
    {
        if (n < 0 || std::size_t(n) > b.left() / 8) b.broken("points of an annealing group");
        for (int k = 0; k < 2 * n; ++k) b.real();
    }
    r.walls = b.integer();
    b.integer(), b.real(), b.integer(), b.integer(), b.real(), b.real(), b.real();
    refuse(b.integer() != 0, "swap", "computational electrophysiology");
    r.qmmm = b.flag();
    b.integer(), b.real();
    refuse(b.integer() != 0 && r.qmmm, "qmmm", "QM/MM");

    std::map<std::string, std::string> internal;
    readTree(b, "", r.module);
    readTree(b, "", internal);
    if (version >= 139)
    {
        const auto number = [&](const std::string& key, double without) {
            const auto it = r.module.find("output-control/" + key);
            return it == r.module.end() ? without : std::stod(it->second);
        };
        r.nstcalcenergy = int(number("nstcalcenergy", 0)), r.nstlog = int(number("nstlog", 0)), r.nstxout = int(number("nstxout", 0));
        r.nstvout = int(number("nstvout", 0)), r.nstfout = int(number("nstfout", 0)), r.nstenergy = int(number("nstenergy", 0));
        r.nstxtc = int(number("nstxout-compressed", 0)), r.xtcPrecision = number("x-compression-precision", 1000.0);
    }
}

inline Input read(const std::string& path)
{
    std::vector<char> file;
    {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) throw std::runtime_error("can't open " + path);
        const std::streamoff size = in.tellg();
        file.resize(std::size_t(size));
        in.seekg(0);
        if (!in.read(file.data(), size)) throw std::runtime_error("can't read " + path);
    }
    const Header h = readHeader(file);
    Bytes        b(file.data() + h.size, std::size_t(h.bodySize));
    b.wide = h.wide;

    Input s;
    s.writtenBy = h.writtenBy;
    double boxVelocity[3][3];
    b.matrix(s.box), b.matrix(s.boxRel), b.matrix(boxVelocity);
    for (int k = 0; k < h.tcGroups; ++k) b.real();
    readTopology(b, h.version, s);
    if (s.atoms() != h.atoms) b.broken("number of atoms");
    const auto vectors = [&](std::vector<std::array<double, 3>>& out) {
        if (std::size_t(h.atoms) > b.left() / 12) b.broken("positions or velocities");
        out.resize(std::size_t(h.atoms));
        for (auto& q : out) q = b.vec();
    };
    vectors(s.x);
    if (h.hasV) vectors(s.v);
    if (h.hasF)
    {
        std::vector<std::array<double, 3>> unused;
        vectors(unused);
    }
    readRun(b, h.version, s.run);
    if (b.left() != 0) b.broken(std::to_string(b.left()) + " bytes are left over");
    return s;
}

} // namespace tpr
} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_TPR_HPP
