// CG-V79: files of the standalone program (ORION): .trr and .edr as stock writes them, for the tests against stock. mdrun writes its own.
#ifndef GMX5X_ORION_V79_FILES_HPP
#define GMX5X_ORION_V79_FILES_HPP

#include "orion_v79_loop.cuh"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>

namespace gmx5x
{
namespace v79
{

class BigEndianFile
{
public:
    explicit BigEndianFile(const std::string& path) : path_(path), file_(std::fopen(path.c_str(), "wb"))
    {
        if (!file_) throw std::runtime_error("can't open " + path);
    }
    BigEndianFile(const BigEndianFile&) = delete;
    BigEndianFile& operator=(const BigEndianFile&) = delete;
    ~BigEndianFile() { std::fclose(file_); }

    void i32(int32_t v)
    {
        for (int shift = 24; shift >= 0; shift -= 8) out_.push_back(char(uint32_t(v) >> shift));
    }
    void i64(int64_t v) { i32(int32_t(uint64_t(v) >> 32)), i32(int32_t(uint64_t(v) & 0xffffffffu)); }
    void f32(float v)
    {
        int32_t bits;
        std::memcpy(&bits, &v, 4);
        i32(bits);
    }
    void f64(double v)
    {
        int64_t bits;
        std::memcpy(&bits, &v, 8);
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
        if (std::fwrite(out_.data(), 1, out_.size(), file_) != out_.size() || std::fflush(file_) != 0) throw std::runtime_error("can't write " + path_);
        out_.clear();
    }

private:
    std::string       path_;
    std::FILE*        file_;
    std::vector<char> out_;
};

class TrrFile : BigEndianFile
{
public:
    using BigEndianFile::BigEndianFile;
    void write(const HostFrame& f, double time)
    {
        const int32_t n = int32_t(std::max({ f.x.size(), f.v.size(), f.f.size() })); // a frame can have any of the three
        i32(1993), i32(13), text("GMX_trn_file");
        for (int32_t size : { 0, 0, 36, 0, 0, 0, 0, f.x.empty() ? 0 : 12 * n, f.v.empty() ? 0 : 12 * n, f.f.empty() ? 0 : 12 * n, n, int32_t(f.step), 0 }) i32(size);
        f32(float(time)), f32(0.0f);
        for (const auto& row : f.box.matrix())
            for (double c : row) f32(float(c));
        for (const auto* part : { &f.x, &f.v, &f.f })
            for (const auto& a : *part) f32(a[0]), f32(a[1]), f32(a[2]);
        put();
    }
};

// The last frame with positions and velocities of a .trr in single precision, for example NAME_stop.trr
inline HostFrame lastState(const std::string& path)
{
    std::ifstream     file(path, std::ios::binary);
    const std::string b((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    std::size_t       at  = 0;
    const auto        i32 = [&]() {
        if (at + 4 > b.size()) throw std::runtime_error(path + " ends in the middle of a frame");
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) v = v << 8 | uint8_t(b[at++]);
        return int32_t(v);
    };
    const auto f32 = [&]() {
        const int32_t bits = i32();
        float         v;
        std::memcpy(&v, &bits, 4);
        return v;
    };
    HostFrame last;
    while (at < b.size())
    {
        if (i32() != 1993) throw std::runtime_error(path + " isn't a .trr file");
        i32();
        const int32_t title = i32();
        at += std::size_t((title + 3) / 4 * 4);
        int32_t size[13];
        for (int32_t& s : size) s = i32();
        if (size[2] != 36) throw std::runtime_error(path + " has a frame without a box in single precision");
        at += 8; // time and lambda
        HostFrame f;
        f.step = size[11];
        for (int k = 0; k < 9; ++k)
            if (const float c = f32(); k % 4 == 0) f.box.edge[std::size_t(k / 4)] = double(c);
        at += std::size_t(size[3] + size[4]);
        for (auto* to : { &f.x, &f.v })
        {
            to->resize(std::size_t(size[to == &f.x ? 7 : 8] / 12));
            for (auto& row : *to)
                for (float& c : row) c = f32();
        }
        at += std::size_t(size[9]);
        if (!f.x.empty() && f.v.size() == f.x.size()) last = std::move(f);
    }
    if (last.x.empty()) throw std::runtime_error(path + " has no frame with positions and velocities");
    return last;
}

struct EnergyTerm
{
    std::string                          name, unit;
    std::function<double(const Record&)> value;
};
// What mdrun writes for this system, in its order
inline std::vector<EnergyTerm> energyTerms(const System& s, const std::vector<std::string>& tcNames)
{
    using R = Record;
    std::vector<EnergyTerm> t;
    const char*             kj = "kJ/mol";
    const auto              has = [&](std::initializer_list<Kind> kinds) { return std::any_of(kinds.begin(), kinds.end(), [&](Kind k) { return !s.of(k).empty(); }); };
    const auto              one = [&](bool there, const char* name, Energy e) {
        if (there) t.push_back({ name, kj, [e](const R& r) { return r.energy[e]; } });
    };
    one(has({ Kind::Bond }), "Bond", kEnBond);
    one(has({ Kind::G96Bond }), "G96Bond", kEnG96Bond);
    one(has({ Kind::HarmonicPotential }), "Harmonic Pot.", kEnHarmonic);
    one(has({ Kind::FeneBond }), "FENE Bonds", kEnFene);
    one(has({ Kind::RestraintPotential }), "Restraint Pot.", kEnRestraintPot);
    one(has({ Kind::Angle }), "Angle", kEnAngle);
    one(has({ Kind::G96Angle }), "G96Angle", kEnG96Angle);
    one(has({ Kind::RestrictedAngle }), "Restr. Angles", kEnRestrAngle);
    one(has({ Kind::UreyBradley }), "U-B", kEnUreyBradley);
    one(has({ Kind::ProperDihedral }), "Proper Dih.", kEnProper);
    one(has({ Kind::RyckaertBellemans }), "Ryckaert-Bell.", kEnRyckaert);
    one(has({ Kind::CombinedBendingTorsion }), "CBT Dih.", kEnCbt);
    one(has({ Kind::FourierDihedral }), "Fourier Dih.", kEnFourier);
    one(has({ Kind::ImproperDihedral }), "Improper Dih.", kEnImproper);
    one(has({ Kind::PeriodicImproper }), "Per. Imp. Dih.", kEnPerImproper);
    one(has({ Kind::Pair14, Kind::Pair14Charges }), "LJ-14", kEnLj14);
    one(has({ Kind::Pair14, Kind::Pair14Charges }), "Coulomb-14", kEnCoul14);
    one(true, "LJ (SR)", kEnLjSr);
    one(s.lj.tail, "Disper. corr.", kEnDispCorr);
    one(true, "Coulomb (SR)", kEnCoulSr);
    one(s.el.form == Coulomb::Ewald, "Coul. recip.", kEnCoulRecip);
    one(has({ Kind::PositionRestraint }), "Position Rest.", kEnPosRes);
    one(has({ Kind::FlatBottomRestraint }), "Flat-b. P-R.", kEnFlatBottom);
    one(has({ Kind::DihedralRestraint }), "Dih. Rest.", kEnDihRes);
    one(s.pull != nullptr, "COM Pull En.", kEnPull);

    const auto potential = [](const R& r) { return std::accumulate(r.energy, r.energy + kEnergies, 0.0); };
    const auto kinetic   = [&s](const R& r, int g) {
        const double degrees = s.coupling.nrdf[g];
        return degrees > 0.0 ? r.kinetic[g][0] + r.kinetic[g][1] + r.kinetic[g][2] : 0.0;
    };
    const auto allKinetic = [&s, kinetic](const R& r) {
        double sum = 0.0;
        for (int g = 0; g < s.coupling.nTc; ++g) sum += kinetic(r, g);
        return sum;
    };
    const CouplingSettings c = s.coupling;
    double degrees = 0.0;
    for (int g = 0; g < c.nTc; ++g) degrees += c.nrdf[g];
    const auto volume = [](const R& r) { return r.box[0] * r.box[1] * r.box[2]; };
    t.push_back({ "Potential", kj, potential });
    t.push_back({ "Kinetic En.", kj, allKinetic });
    t.push_back({ "Total Energy", kj, [=](const R& r) { return potential(r) + allKinetic(r); } });
    t.push_back({ "Conserved En.", kj, [=](const R& r) { return potential(r) + allKinetic(r) + couplingEnergy(c, r.thermostatWork, r.barostatWork, r.nextBox, r.boxVelocity); } });
    t.push_back({ "Temperature", "K", [=](const R& r) { return degrees > 0.0 ? 2.0 * allKinetic(r) / (degrees * coupling::kBoltz) : 0.0; } });
    if (s.lj.tail) t.push_back({ "Pres. DC", "bar", [=](const R& r) { return c.tailPressure / (volume(r) * volume(r)); } });
    t.push_back({ "Pressure", "bar", [](const R& r) { return (r.pressure[0] + r.pressure[4] + r.pressure[8]) / 3.0; } });
    if (c.barostat != Barostat::None)
    {
        double mass = 0.0;
        for (float m : s.mass) mass += double(m);
        const double ref = (c.refP[0] + c.refP[1] + c.refP[2]) / 3.0;
        for (int d = 0; d < 3; ++d) t.push_back({ std::string("Box-") + "XYZ"[d], "nm", [d](const R& r) { return r.box[d]; } });
        if (s.box.tilted())
        {
            const Tilt q = s.box.tilt;
            t.push_back({ "Box-YX", "nm", [q](const R& r) { return double(q.xy) * r.box[0]; } });
            t.push_back({ "Box-ZX", "nm", [q](const R& r) { return double(q.xz) * r.box[0]; } });
            t.push_back({ "Box-ZY", "nm", [q](const R& r) { return double(q.yz) * r.box[1]; } });
        }
        t.push_back({ "Volume", "nm^3", volume });
        t.push_back({ "Density", "kg/m^3", [=](const R& r) { return mass / volume(r) * 1.66053906660; } });
        t.push_back({ "pV", kj, [=](const R& r) { return volume(r) * ref / coupling::kPresfac; } });
        t.push_back({ "Enthalpy", kj, [=](const R& r) { return volume(r) * ref / coupling::kPresfac + potential(r) + allKinetic(r); } });
    }
    static const char* axes[9] = { "XX", "XY", "XZ", "YX", "YY", "YZ", "ZX", "ZY", "ZZ" };
    for (int k = 0; k < 9; ++k) t.push_back({ std::string("Vir-") + axes[k], kj, [k](const R& r) { return r.virial[k]; } });
    for (int k = 0; k < 9; ++k) t.push_back({ std::string("Pres-") + axes[k], "bar", [k](const R& r) { return r.pressure[k]; } });
    t.push_back({ "#Surf*SurfTen", "bar nm", [](const R& r) { return (r.pressure[8] - 0.5 * (r.pressure[0] + r.pressure[4])) * r.box[2]; } });
    const auto nameOf = [&](int g) { return std::size_t(g) < tcNames.size() ? tcNames[std::size_t(g)] : std::to_string(g); };
    if (c.barostat == Barostat::ParrinelloRahman)
        for (int d = 0; d < 3; ++d) t.push_back({ std::string("Box-Vel-") + "XYZ"[d] + "XYZ"[d], "nm/ps", [d](const R& r) { return r.boxVelocity[d]; } });
    for (int g = 0; g < c.nTc; ++g)
        t.push_back({ "T-" + nameOf(g), "K", [=](const R& r) { return c.nrdf[g] > 0.0 ? 2.0 * kinetic(r, g) / (c.nrdf[g] * coupling::kBoltz) : 0.0; } });
    for (int g = 0; g < c.nTc && c.nsttcouple > 0; ++g) t.push_back({ "Lamb-" + nameOf(g), "", [g](const R& r) { return r.lambda[g]; } });
    return t;
}

// Format of fileio/enxio.cpp, version 5, without sums over the steps between two frames (nsum = 0)
class EnergyFile : BigEndianFile
{
public:
    EnergyFile(const std::string& path, std::vector<EnergyTerm> terms, double dt, double startTime) : BigEndianFile(path), terms_(std::move(terms)), dt_(dt), start_(startTime)
    {
        i32(-55555), i32(5), i32(int32_t(terms_.size()));
        for (const EnergyTerm& t : terms_) text(t.name), text(t.unit);
        put();
    }
    void write(const Record& r)
    {
        const int32_t n = int32_t(terms_.size());
        f64(-2e10), i32(-7777777), i32(5), f64(start_ + double(r.step) * dt_), i64(r.step), i32(0), i64(last_ < 0 ? 1 : r.step - last_), f64(dt_);
        i32(n), i32(0), i32(0), i32(n * int32_t(4 * sizeof(double))), i32(0), i32(0);
        for (const EnergyTerm& t : terms_) f64(t.value(r));
        put();
        last_ = r.step;
    }

private:
    std::vector<EnergyTerm> terms_;
    double                  dt_, start_;
    int64_t                 last_ = -1;
};

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_FILES_HPP
