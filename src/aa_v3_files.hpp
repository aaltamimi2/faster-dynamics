// AA-v3: the files a run writes and continues from (ORION). Host only. The trajectories come from the sealed AaXtcWriter and TrrWriter.
//
//   AaEnergyFile   energies, temperature, pressure under GROMACS's names: an .edr in double precision, for gmx energy
//   aaWriteGro     the last configuration
//   AaCheckpoint   the state in front of a step, and how long the other files were at that time
#ifndef GMX5X_AA_V3_FILES_HPP
#define GMX5X_AA_V3_FILES_HPP

#include "aa_v2_checkpoint.hpp"
#include "aa_v3_engine.cuh"
#include "aa_v3_raw_topology.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>

namespace gmx5x
{
namespace aa
{
namespace v3
{

// ------------------------------------------------------------------------------------------------------------ energies
struct AaEnergyTerm
{
    std::string                            name, unit;
    std::function<double(const AaThermo&)> value;
};

// What mdrun would write for this system, in its order. `groups`: names of the temperature groups
inline std::vector<AaEnergyTerm> aaEnergyTerms(const AaSystem& s, const std::vector<std::string>& groups)
{
    std::vector<AaEnergyTerm> t;
    const auto one = [&](bool there, const char* name, const char* unit, double AaThermo::*m) {
        if (there) t.push_back({ name, unit, [m](const AaThermo& r) { return r.*m; } });
    };
    // xx, xy, xz, yx, ... as nine numbers; ours are xx, yy, zz, xy, xz, yz
    const auto tensor = [&](const std::string& name, const char* unit, double (AaThermo::*m)[6]) {
        static const int   from[9] = { 0, 3, 4, 3, 1, 5, 4, 5, 2 };
        static const char* axes[9] = { "XX", "XY", "XZ", "YX", "YY", "YZ", "ZX", "ZY", "ZZ" };
        for (int k = 0; k < 9; ++k) t.push_back({ name + "-" + axes[k], unit, [m, c = from[k]](const AaThermo& r) { return (r.*m)[c]; } });
    };
    const char* kj = "kJ/mol";
    const bool  proper = std::any_of(s.dihedrals.begin(), s.dihedrals.end(), [](const AaPeriodicDih& d) { return !d.isImproper; });
    const bool  periodic = std::any_of(s.dihedrals.begin(), s.dihedrals.end(), [](const AaPeriodicDih& d) { return d.isImproper != 0; });
    const bool  pairs = !s.pairs14.empty(), tail = s.dispCorr.eConst != 0.0 || s.dispCorr.eInvV != 0.0;
    one(!s.bonds.empty(), "Bond", kj, &AaThermo::bond);
    one(!s.angles.empty(), "Angle", kj, &AaThermo::angle);
    one(!s.ureyBradleys.empty(), "U-B", kj, &AaThermo::ureyBradley);
    one(proper, "Proper Dih.", kj, &AaThermo::properDih);
    one(!s.ryckaerts.empty(), size_t(s.nFourier) == s.ryckaerts.size() ? "Fourier Dih." : "Ryckaert-Bell.", kj, &AaThermo::ryckaert); // with both types their sum
    one(!s.impropers.empty(), "Improper Dih.", kj, &AaThermo::improper);
    one(periodic, "Per. Imp. Dih.", kj, &AaThermo::periodicImproper);
    one(!s.cmaps.empty(), "CMAP Dih.", kj, &AaThermo::cmap);
    one(pairs, "LJ-14", kj, &AaThermo::lj14);
    one(pairs, "Coulomb-14", kj, &AaThermo::coulomb14);
    one(true, "LJ (SR)", kj, &AaThermo::ljSr);
    one(tail, "Disper. corr.", kj, &AaThermo::dispCorr);
    one(true, "Coulomb (SR)", kj, &AaThermo::coulombSr);
    one(true, "Coul. recip.", kj, &AaThermo::coulRecip);
    one(!s.posres.empty(), "Position Rest.", kj, &AaThermo::posRes);
    one(!s.dihres.empty(), "Dih. Rest.", kj, &AaThermo::dihRes);
    one(true, "Potential", kj, &AaThermo::potential);
    one(true, "Kinetic En.", kj, &AaThermo::kinetic);
    one(true, "Total Energy", kj, &AaThermo::total);
    one(true, "Conserved En.", kj, &AaThermo::conserved);
    one(true, "Temperature", "K", &AaThermo::temperature);
    one(tail, "Pres. DC", "bar", &AaThermo::presDC);
    one(true, "Pressure", "bar", &AaThermo::pressure);
    if (s.run.pressureCoupling)
    {
        for (int d = 0; d < 3; ++d) t.push_back({ std::string("Box-") + "XYZ"[d], "nm", [d](const AaThermo& r) { return r.box[d]; } });
        one(true, "Volume", "nm^3", &AaThermo::volume);
        one(true, "Density", "kg/m^3", &AaThermo::density);
        const double ref = (s.run.refP[0] + s.run.refP[1] + s.run.refP[2]) / 3.0;
        t.push_back({ "pV", kj, [ref](const AaThermo& r) { return r.volume * ref / gmx5x::c_presfac; } });
        t.push_back({ "Enthalpy", kj, [ref](const AaThermo& r) { return r.volume * ref / gmx5x::c_presfac + r.total; } });
    }
    tensor("Vir", kj, &AaThermo::vir);
    tensor("Pres", "bar", &AaThermo::pres);
    t.push_back({ "#Surf*SurfTen", "bar nm", [](const AaThermo& r) { return (r.pres[2] - 0.5 * (r.pres[0] + r.pres[1])) * r.box[2]; } });
    for (int g = 0; g < s.groups.nTc; ++g)
        t.push_back({ "T-" + (size_t(g) < groups.size() ? groups[size_t(g)] : std::to_string(g)), "K", [g](const AaThermo& r) { return r.groupT[g]; } });
    return t;
}

// Format of fileio/enxio.cpp, version 5, without sums over the steps between two frames (nsum = 0): averages of gmx energy are those of the frames.
class AaEnergyFile
{
public:
    AaEnergyFile(const std::string& path, std::vector<AaEnergyTerm> terms, double dt, bool append) : path_(path), terms_(std::move(terms)), dt_(dt)
    {
        file_ = std::fopen(path.c_str(), append ? "ab" : "wb");
        if (!file_) throw std::runtime_error("can't open " + path);
        if (append) return;
        i32(-55555), i32(5), i32(int32_t(terms_.size()));
        for (const AaEnergyTerm& t : terms_) text(t.name), text(t.unit);
        put();
    }
    AaEnergyFile(const AaEnergyFile&) = delete;
    AaEnergyFile& operator=(const AaEnergyFile&) = delete;
    ~AaEnergyFile()
    {
        if (file_) std::fclose(file_);
    }
    void write(const AaThermo& r)
    {
        const int32_t n = int32_t(terms_.size());
        f64(-2e10), i32(-7777777), i32(5), f64(r.time), i64(r.step), i32(0), i64(last_ < 0 ? 1 : r.step - last_), f64(dt_);
        i32(n), i32(0), i32(0), i32(n * int32_t(4 * sizeof(double))), i32(0), i32(0);
        for (const AaEnergyTerm& t : terms_) f64(t.value(r));
        put();
        last_ = r.step;
    }
    void flush()
    {
        if (std::fflush(file_) != 0) throw std::runtime_error("can't write " + path_);
    }

private:
    void i32(int32_t v)
    {
        for (int shift = 24; shift >= 0; shift -= 8) out_.push_back(char(uint32_t(v) >> shift));
    }
    void i64(int64_t v) { i32(int32_t(uint64_t(v) >> 32)), i32(int32_t(uint64_t(v) & 0xffffffffu)); }
    void f64(double v)
    {
        int64_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        i64(bits);
    }
    void text(const std::string& s)
    {
        i32(int32_t(s.size()));
        out_.insert(out_.end(), s.begin(), s.end());
        out_.resize((out_.size() + 3) / 4 * 4, 0);
    }
    void put()
    {
        if (std::fwrite(out_.data(), 1, out_.size(), file_) != out_.size()) throw std::runtime_error("can't write " + path_);
        out_.clear();
    }

    std::string               path_;
    std::vector<AaEnergyTerm> terms_;
    double                    dt_;
    std::FILE*                file_ = nullptr;
    int64_t                   last_ = -1;
    std::vector<char>         out_;
};

// The box vectors of a frame, row by row
struct AaBoxRows
{
    float v[9];
    explicit AaBoxRows(const AaFrame& f) :
        v{ f.box[0], 0.0f, 0.0f, f.tilt.xy * f.box[0], f.box[1], 0.0f, f.tilt.xz * f.box[0], f.tilt.yz * f.box[1], f.box[2] }
    {
    }
};

// ------------------------------------------------------------------------------------------------- the last configuration
// Molecules in one piece: every atom moves to the image that lies nearest to the atom it is bonded to.
inline void aaMakeWhole(const AaSystem& s, const float box[3], std::vector<float>& x)
{
    const float3 edge = make_float3(box[0], box[1], box[2]), inv = make_float3(1.0f / box[0], 1.0f / box[1], 1.0f / box[2]);
    std::vector<std::vector<int>> bonded(size_t(s.nSolute));
    for (const AaHarmBond& b : s.bonds) bonded[size_t(b.i)].push_back(b.j), bonded[size_t(b.j)].push_back(b.i);
    for (const AaConstraint& c : s.constraints) bonded[size_t(c.i)].push_back(c.j), bonded[size_t(c.j)].push_back(c.i);
    std::vector<char> done(size_t(s.nSolute), 0);
    std::vector<int>  open;
    for (int first = 0; first < s.nSolute; ++first)
    {
        if (done[size_t(first)]) continue;
        done[size_t(first)] = 1, open.push_back(first);
        while (!open.empty())
        {
            const int a = open.back();
            open.pop_back();
            for (int b : bonded[size_t(a)])
            {
                if (done[size_t(b)]) continue;
                done[size_t(b)] = 1, open.push_back(b);
                const float* there = &x[3 * size_t(s.inputAtom[size_t(a)])];
                float*       here  = &x[3 * size_t(s.inputAtom[size_t(b)])];
                float3       k;
                aaTiltImage(make_float3(here[0] - there[0], here[1] - there[1], here[2] - there[2]), edge, inv, s.tilt, k);
                const float3 shift = aaTiltShift(k, edge, s.tilt);
                here[0] -= shift.x, here[1] -= shift.y, here[2] -= shift.z;
            }
        }
    }
}

// As mdrun's confout.gro: molecules of one residue are numbered through, larger ones keep their numbers.
inline void aaWriteGro(const std::string& path, const RawSystem& raw, const AaFrame& f)
{
    const auto residues = [](const RawMolecule& m) { // number of the residue of each atom, from 0
        std::vector<int> r(m.atoms.size(), 0);
        for (size_t i = 1; i < r.size(); ++i)
            r[i] = r[i - 1] + (m.atoms[i].residueNumber != m.atoms[i - 1].residueNumber || m.atoms[i].residue != m.atoms[i - 1].residue);
        return r;
    };
    int highest = 0;
    for (const RawBlock& b : raw.blocks)
    {
        const RawMolecule& m = raw.molecules[size_t(b.molecule)];
        if (!m.atoms.empty() && residues(m).back() > 0)
            for (const RawAtom& a : m.atoms) highest = std::max(highest, a.residueNumber);
    }
    std::FILE* out = std::fopen(path.c_str(), "w");
    if (!out) throw std::runtime_error("can't open " + path);
    std::fprintf(out, "%s\n%5zu\n", raw.title.empty() ? "AA-v3" : raw.title.c_str(), f.x.size() / 3);
    size_t n = 0;
    for (const RawBlock& b : raw.blocks)
    {
        const RawMolecule&     m = raw.molecules[size_t(b.molecule)];
        const std::vector<int> r = residues(m);
        const bool             through = r.empty() || r.back() == 0;
        for (int c = 0; c < b.count; ++c)
        {
            for (size_t i = 0; i < m.atoms.size(); ++i, ++n)
            {
                const int number = through ? highest + 1 : m.atoms[i].residueNumber;
                std::fprintf(out, "%5d%-5.5s%5.5s%5d%8.3f%8.3f%8.3f%8.4f%8.4f%8.4f\n", number % 100000, m.atoms[i].residue.c_str(), m.atoms[i].name.c_str(), int((n + 1) % 100000),
                             double(f.x[3 * n]), double(f.x[3 * n + 1]), double(f.x[3 * n + 2]), double(f.v[3 * n]), double(f.v[3 * n + 1]), double(f.v[3 * n + 2]));
            }
            if (through) ++highest;
        }
    }
    std::fprintf(out, "%10.5f%10.5f%10.5f", double(f.box[0]), double(f.box[1]), double(f.box[2]));
    if (f.tilt.any()) // ay az bx bz cx cy
        std::fprintf(out, "%10.5f%10.5f%10.5f%10.5f%10.5f%10.5f", 0.0, 0.0, double(f.tilt.xy * f.box[0]), 0.0, double(f.tilt.xz * f.box[0]), double(f.tilt.yz * f.box[1]));
    std::fputc('\n', out);
    const bool bad = std::ferror(out) != 0;
    if (std::fclose(out) != 0 || bad) throw std::runtime_error("can't write " + path);
}

// --------------------------------------------------------------------------------------------------------- checkpoints
struct AaCheckpoint
{
    static constexpr int kFiles = 3;

    int64_t              step = 0;      // the state in front of this step
    float                box[3] = {};
    int64_t              length[kFiles] = {}; // of .xtc, .trr and .edr; -1: there was none
    uint32_t             ldSeed = 0;    // AaRun::ldSeed: a run from .top, .gro and .mdp with ld-seed = -1 needs it to go on
    gmx5x::CouplingState coupling{};
    std::vector<float>   x, v;          // [3 * atoms] in input order
};

// Everything that decides how the atoms move. Number of steps and output may change between two parts of a run.
inline checkpoint::Digest aaSignature(const AaSystem& s)
{
    checkpoint::Sha256 h;
    h.value(kContractVersion), h.value(s.nSolute), h.value(s.nWaters), h.value(s.water), h.value(s.groups), h.value(s.dispCorr);
    h.array(s.solMass), h.array(s.solType), h.array(s.solTc), h.array(s.solCom), h.array(s.inputAtom), h.array(s.c6), h.array(s.c12);
    for (const float4& a : s.solXQ) h.value(a.w);
    h.array(s.exclStart), h.array(s.exclAtom), h.array(s.bonds), h.array(s.angles), h.array(s.ureyBradleys), h.array(s.dihedrals), h.array(s.ryckaerts);
    h.array(s.impropers), h.array(s.cmaps), h.array(s.cmapCells), h.array(s.pairs14), h.array(s.constraints), h.array(s.posres);
    if (!s.dihres.empty()) h.array(s.dihres); // older checkpoints of systems without them stay valid
    if (s.tilt.any()) // rounded, because a new .gro of the same box has five digits; checkpoints of rectangular boxes stay valid
        for (float t : { s.tilt.xy, s.tilt.xz, s.tilt.yz }) h.value(int32_t(std::lround(1e4 * double(t))));
    const AaPhysicsParams& p = s.params;
    for (float v : { p.rc, p.rvdwSwitch, p.ewaldBeta, p.ewaldShift, p.fc }) h.value(v);
    for (int v : { p.pmeNx, p.pmeNy, p.pmeNz, int(p.useForceSwitch) }) h.value(v);
    const AaRun& r = s.run;
    h.value(r.dt), h.value(r.initTime), h.value(r.initStep), h.value(r.ldSeed), h.value(r.tauP), h.value(r.lincsWarnAngle);
    for (int v : { r.nsttcouple, r.nstpcouple, r.nstcomm, r.nPme, r.lincsOrder, r.lincsIter, int(r.pressureCoupling), int(r.semiIsotropic) }) h.value(v);
    for (int d = 0; d < 3; ++d) h.value(r.refP[d]), h.value(r.compress[d]);
    return h.digest();
}

namespace detail
{
struct CheckpointHead
{
    char               magic[8] = { 'A', 'A', 'V', '3', 'C', 'P', 'T', 0 };
    uint32_t           version = 1, stateBytes = sizeof(gmx5x::CouplingState);
    int64_t            step = 0, atoms = 0, length[AaCheckpoint::kFiles] = {};
    float              box[3] = {};
    uint32_t           ldSeed = 0;
    checkpoint::Digest signature{};
};
// Replaces the old file in one go, so there is always a complete one. Returns a warning if the drive can't sync a folder, as network drives often can't: the new
// file is complete then, too.
template<class Emit>
inline std::string replaceFile(const std::string& path, Emit&& emit)
{
    std::string    tmp = path + ".tmp.XXXXXX";
    checkpoint::Fd f(::mkstemp(tmp.data()));
    try
    {
        emit([&](const void* data, size_t n) {
            for (const char* p = static_cast<const char*>(data); n > 0;)
            {
                const ssize_t done = ::write(f.fd, p, n);
                if (done < 0 && errno == EINTR) continue;
                if (done <= 0) throw std::runtime_error("can't write " + path + ": " + std::strerror(errno));
                p += done, n -= size_t(done);
            }
        });
        f.sync(), f.close();
        if (::rename(tmp.c_str(), path.c_str()) != 0) throw std::runtime_error("can't write " + path + ": " + std::strerror(errno));
    }
    catch (...)
    {
        ::unlink(tmp.c_str());
        throw;
    }
    try
    {
        checkpoint::syncParent(path);
    }
    catch (const std::exception&)
    {
        return "the drive of " + path + " can't sync a folder. After a power failure an older checkpoint may be back";
    }
    return {};
}
} // namespace detail

// Returns a warning, or nothing.
inline std::string aaWriteCheckpoint(const std::string& path, const AaCheckpoint& c, const checkpoint::Digest& signature)
{
    for (const auto* a : { &c.x, &c.v })
        for (float n : *a)
            if (!std::isfinite(n)) throw std::runtime_error("a coordinate or velocity is not finite; the last checkpoint stays as it is");
    detail::CheckpointHead h;
    h.step = c.step, h.atoms = int64_t(c.x.size() / 3), h.ldSeed = c.ldSeed, h.signature = signature;
    std::copy(std::begin(c.box), std::end(c.box), h.box), std::copy(std::begin(c.length), std::end(c.length), h.length);
    return detail::replaceFile(path, [&](auto put) {
        checkpoint::Sha256 sum;
        const auto         all = [&](const void* p, size_t n) { sum.update(p, n), put(p, n); };
        all(&h, sizeof(h)), all(&c.coupling, sizeof(c.coupling)), all(c.x.data(), c.x.size() * sizeof(float)), all(c.v.data(), c.v.size() * sizeof(float));
        const checkpoint::Digest d = sum.digest();
        put(d.data(), d.size());
    });
}
// The seed alone, in front of everything else: the signature of the run depends on it. aaReadCheckpoint checks the file.
inline int64_t aaCheckpointSeed(const std::string& path)
{
    detail::CheckpointHead h;
    std::ifstream          in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(&h), sizeof(h))) throw std::runtime_error(path + ": the checkpoint is incomplete");
    return int64_t(h.ldSeed);
}
inline AaCheckpoint aaReadCheckpoint(const std::string& path, const checkpoint::Digest& signature, size_t atoms)
{
    std::ifstream in(path, std::ios::binary);
    const auto    need = [&](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(path + ": " + what);
    };
    checkpoint::Sha256 sum;
    const auto         get = [&](void* p, size_t n) {
        need(bool(in.read(static_cast<char*>(p), std::streamsize(n))), "the checkpoint is incomplete");
        sum.update(p, n);
    };
    detail::CheckpointHead       h;
    const detail::CheckpointHead expected{};
    get(&h, sizeof(h));
    need(std::equal(h.magic, h.magic + 8, expected.magic) && h.version == expected.version && h.stateBytes == expected.stateBytes, "this is no checkpoint of this program version");
    need(h.atoms == int64_t(atoms) && h.signature == signature, "the checkpoint belongs to another system or other run settings");
    AaCheckpoint c;
    c.step = h.step, c.ldSeed = h.ldSeed, c.x.resize(3 * atoms), c.v.resize(3 * atoms);
    std::copy(std::begin(h.box), std::end(h.box), c.box), std::copy(std::begin(h.length), std::end(h.length), c.length);
    get(&c.coupling, sizeof(c.coupling)), get(c.x.data(), c.x.size() * sizeof(float)), get(c.v.data(), c.v.size() * sizeof(float));
    const checkpoint::Digest d = sum.digest();
    checkpoint::Digest       stored{};
    get(stored.data(), stored.size());
    need(d == stored, "the checkpoint is damaged");
    need(c.coupling.currentStep == c.step, "step and coupling state disagree");
    return c;
}

// ------------------------------------------------------------------------------------------------- files that are there already
// A new run moves an old file away under GROMACS's name for backups. GMX_MAXBACKUP means what it means there: at most so many, 0 refuses to run, and with -1 the
// old file goes. It goes at once, so that no later -cpi can take up a checkpoint of an older run.
inline void aaBackUp(const std::string& path)
{
    namespace fs = std::filesystem;
    if (!fs::exists(path)) return;
    const char* set  = std::getenv("GMX_MAXBACKUP");
    const int   most = set && *set ? std::atoi(set) : 999;
    if (most < 0)
    {
        fs::remove(path);
        return;
    }
    const fs::path p(path);
    for (int n = 1; n <= most; ++n)
    {
        const fs::path to = p.parent_path() / ("#" + p.filename().string() + "." + std::to_string(n) + "#");
        if (fs::exists(to)) continue;
        fs::rename(p, to);
        std::fprintf(stderr, "Backed up %s to %s\n", p.c_str(), to.c_str());
        return;
    }
    throw std::runtime_error(path + " is there already, and no more than " + std::to_string(most) + " backups of a file are made (GMX_MAXBACKUP)");
}
inline int64_t aaLength(const std::string& path)
{
    std::error_code e;
    const auto      n = std::filesystem::file_size(path, e);
    return e ? -1 : int64_t(n);
}
// A run that goes on cuts off what the last part wrote after its checkpoint.
inline void aaCutBack(const std::string& path, int64_t length)
{
    const int64_t now = aaLength(path);
    if (length < 0) return aaBackUp(path);
    if (now < length) throw std::runtime_error(path + (now < 0 ? " is missing" : " is shorter than the checkpoint says") + "; put it back, or start again without -cpi");
    if (now > length) std::filesystem::resize_file(path, uintmax_t(length));
}

} // namespace v3
} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V3_FILES_HPP
