// Test systems of AA-v3 as AaSystem, read from the folders that `aa_v3_fp64_oracle.py export` writes (ORION). Independent of the loader.
#ifndef GMX5X_AA_V3_TEST_REFERENCE_HPP
#define GMX5X_AA_V3_TEST_REFERENCE_HPP

#include "aa_v3_fp64_ref.hpp"

#include <fstream>
#include <map>
#include <string>

namespace gmx5x
{
namespace aa
{
namespace v3
{
namespace ref
{

using Rows = std::vector<std::vector<double>>;

struct Folder
{
    std::string                 path;
    std::map<std::string, Rows> t;
    AaSystem                    s;
    std::vector<int32_t>        canonical; // input atom -> canonical atom with M sites
    std::vector<int32_t>        three;     // input atom -> atom of ref::Reference (three per water), -1 for M

    const Rows& rows(const std::string& k) const { return t.at(k); }
    // Sections of a text file: name, rows, columns, numbers
    void read(const std::string& file)
    {
        std::ifstream f(path + "/" + file);
        if (!f) throw std::runtime_error("no " + path + "/" + file);
        std::string name;
        size_t      n, m;
        while (f >> name >> n >> m)
        {
            Rows& r = t[name];
            r.assign(n, std::vector<double>(m));
            for (auto& row : r)
            {
                for (double& v : row) f >> v;
            }
        }
    }
    // [atoms][3] doubles in input order -> order of ref::Reference. M sites are left out; their force is 0 in the files.
    std::vector<V3> vectors(const std::string& name) const
    {
        std::vector<V3> out(size_t(s.nSolute) + 3 * size_t(s.nWaters));
        std::ifstream   f(path + "/" + name + ".f64", std::ios::binary);
        if (!f) return out; // a term this system doesn't have
        for (int32_t to : three)
        {
            double v[3];
            f.read(reinterpret_cast<char*>(v), sizeof(v));
            if (to >= 0) out[size_t(to)] = { v[0], v[1], v[2] };
        }
        if (!f) throw std::runtime_error("short file " + name);
        return out;
    }
};

inline AaPhysicsParams physics(double rc, double sw, double beta, const double grid[3])
{
    AaPhysicsParams p{};
    p.rc = float(rc), p.rc2 = float(rc * rc), p.useForceSwitch = sw > 0.0, p.rvdwSwitch = float(sw > 0.0 ? sw : rc);
    p.ewaldBeta = float(beta), p.ewaldBeta2 = float(beta * beta), p.ewaldBeta3 = float(beta * beta * beta);
    p.twoBetaOverSqrtPi = float(2.0 * beta / std::sqrt(kPi)), p.ewaldShift = float(std::erfc(beta * rc) / rc);
    p.fc = float(kOne4PiEps0);
    if (sw > 0.0)
    {
        double a, b, c;
        computeForceSwitchConstants(sw, rc, 6, a, b, c);
        p.fsA6 = float(a), p.fsB6 = float(b), p.fsC6 = float(c);
        computeForceSwitchConstants(sw, rc, 12, a, b, c);
        p.fsA12 = float(a), p.fsB12 = float(b), p.fsC12 = float(c);
    }
    else p.fsC6 = float(std::pow(rc, -6)), p.fsC12 = float(std::pow(rc, -12));
    p.pmeNx = int(grid[0]), p.pmeNy = int(grid[1]), p.pmeNz = int(grid[2]), p.pmeOrder = 4;
    return p;
}

inline Folder readFolder(const std::string& path)
{
    Folder d;
    d.path = path;
    d.read("system.txt");
    AaSystem&   s = d.s;
    const Rows &atom = d.rows("atom"), &water = d.rows("settle"), &site = d.rows("vsite"), &c6 = d.rows("c6"), &c12 = d.rows("c12");
    const auto& P = d.rows("params")[0];
    const auto& L = d.rows("box")[0];
    s.params = physics(P[0], P[1], P[2], &P[3]);
    s.box    = makeAaBoxState(float(L[0]), float(L[1]), float(L[2]));
    s.run.dt = P[6];

    // who is water
    const size_t      sites = site.empty() ? 3 : 4;
    std::vector<char> wet(atom.size(), 0);
    for (const auto& w : water)
    {
        for (size_t k = 0; k < sites; ++k) wet[size_t(w[0]) + k] = 1;
    }
    d.canonical.assign(atom.size(), -1), d.three.assign(atom.size(), -1);
    s.nWaters = int32_t(water.size());
    for (size_t a = 0; a < atom.size(); ++a)
    {
        if (wet[a]) continue;
        d.canonical[a] = d.three[a] = s.nSolute++;
        s.solMass.push_back(float(atom[a][1])), s.solType.push_back(int32_t(atom[a][2]));
        s.solXQ.push_back(make_float4(0.0f, 0.0f, 0.0f, float(atom[a][0])));
        s.solVM.push_back(make_float4(0.0f, 0.0f, 0.0f, float(1.0 / atom[a][1])));
        s.solTc.push_back(0), s.solCom.push_back(0), s.solHydrogen.push_back(atom[a][1] < 3.5);
        s.inputAtom.push_back(int32_t(a));
    }
    for (size_t w = 0; w < water.size(); ++w)
    {
        for (size_t k = 0; k < sites; ++k)
        {
            const size_t a = size_t(water[w][0]) + k;
            d.canonical[a] = s.nSolute + int32_t(sites * w + k);
            if (k < 3) d.three[a] = s.nSolute + int32_t(3 * w + k);
            s.inputAtom.push_back(int32_t(a));
        }
    }
    // the water model from its first molecule
    AaWaterModel& W = s.water;
    if (!water.empty())
    {
        const size_t o = size_t(water[0][0]), tO = size_t(atom[o][2]), tH = size_t(atom[o + 1][2]);
        W.sites = int(sites), W.typeO = int(tO), W.typeH = int(tH);
        W.q0 = float(atom[sites == 4 ? o + 3 : o][0]), W.qH = float(atom[o + 1][0]);
        W.a  = sites == 4 ? float(site[0][4]) : 0.0f;
        W.mO = float(atom[o][1]), W.mH = float(atom[o + 1][1]), W.dOH = float(water[0][1]), W.dHH = float(water[0][2]);
        W.c6OO = float(c6[tO][tO]), W.c12OO = float(c12[tO][tO]);
        W.ljOnH = c6[tH][tH] != 0.0 || c12[tH][tH] != 0.0;
        if (W.ljOnH) W.c6OH = float(c6[tO][tH]), W.c12OH = float(c12[tO][tH]), W.c6HH = float(c6[tH][tH]), W.c12HH = float(c12[tH][tH]);
        AaPhysicsParams& p = s.params;
        p.qO = sites == 4 ? 0.0f : W.q0, p.qH = W.qH, p.mO = W.mO, p.mH = W.mH, p.dOH = W.dOH, p.dHH = W.dHH, p.c6OO = W.c6OO, p.c12OO = W.c12OO;
        p.fcQOO = p.fc * p.qO * p.qO, p.fcQOH = p.fc * p.qO * p.qH, p.fcQHH = p.fc * p.qH * p.qH;
        p.invMO = float(1.0 / double(W.mO)), p.invMH = float(1.0 / double(W.mH));
        p.owTypeIdx = W.typeO, p.rOO_cut = p.rc + 2.0f * p.dOH + 1e-4f, p.rOO_cut2 = p.rOO_cut * p.rOO_cut;
    }
    s.nTypes = int(c6.size()), s.params.nAtomTypes = s.nTypes;
    for (size_t a = 0; a < c6.size(); ++a)
    {
        for (size_t b = 0; b < c6.size(); ++b) s.c6.push_back(float(c6[a][b])), s.c12.push_back(float(c12[a][b]));
    }
    for (const auto& a : atom) s.totalCharge += a[0], s.sumQ2 += a[0] * a[0];
    s.params.totalCharge     = float(std::abs(s.totalCharge) < 1e-6 ? 0.0 : s.totalCharge);
    s.params.ewaldSelfEnergy = -double(s.params.fc) * double(s.params.ewaldBeta) / std::sqrt(kPi) * s.sumQ2;

    const auto at = [&](const std::vector<double>& r, size_t k) { return int(d.canonical[size_t(r[k])]); };
    const auto F  = [](double v) { return float(v); };
    for (const auto& r : d.rows("bond")) s.bonds.push_back({ at(r, 0), at(r, 1), F(r[2]), F(r[3]) });
    for (const auto& r : d.rows("angle")) s.angles.push_back({ at(r, 0), at(r, 1), at(r, 2), F(r[3]), F(r[4]) });
    for (const auto& r : d.rows("ub")) s.ureyBradleys.push_back({ at(r, 0), at(r, 1), at(r, 2), F(r[3]), F(r[4]), F(r[5]), F(r[6]) });
    for (const auto& r : d.rows("dih")) s.dihedrals.push_back({ at(r, 0), at(r, 1), at(r, 2), at(r, 3), F(r[4]), F(r[5]), int(r[6]), int(r[7]) });
    for (const auto& r : d.rows("imp")) s.impropers.push_back({ at(r, 0), at(r, 1), at(r, 2), at(r, 3), F(r[4]), F(r[5]) });
    for (const auto& r : d.rows("rb")) s.ryckaerts.push_back({ at(r, 0), at(r, 1), at(r, 2), at(r, 3), { F(r[4]), F(r[5]), F(r[6]), F(r[7]), F(r[8]), F(r[9]) } });
    for (const auto& r : d.rows("cmap")) s.cmaps.push_back({ { at(r, 0), at(r, 1), at(r, 2), at(r, 3), at(r, 4) }, int(r[5]) });
    for (const auto& r : d.rows("cmap_cells"))
    {
        AaCmapCell c;
        for (size_t k = 0; k < 16; ++k) c.c[k] = F(r[k]);
        s.cmapCells.push_back(c);
    }
    for (const auto& r : d.rows("p14")) s.pairs14.push_back({ at(r, 0), at(r, 1), F(r[2]), F(r[3]), F(r[4]) });
    for (const auto& r : d.rows("cons")) s.constraints.push_back({ at(r, 0), at(r, 1), F(r[2]) });
    std::vector<std::vector<int32_t>> ex(size_t(s.nSolute));
    for (const auto& r : d.rows("excl"))
    {
        const int a = at(r, 0), b = at(r, 1);
        if (a < s.nSolute && b < s.nSolute) ex[size_t(a)].push_back(b), ex[size_t(b)].push_back(a);
    }
    s.exclStart.assign(1, 0);
    for (auto& e : ex)
    {
        std::sort(e.begin(), e.end());
        s.exclAtom.insert(s.exclAtom.end(), e.begin(), e.end());
        s.exclStart.push_back(int32_t(s.exclAtom.size()));
    }
    s.moleculeStart = { 0, s.nSolute };

    const std::vector<V3> x = d.vectors("x"), v = d.vectors("v");
    for (size_t i = 0; i < size_t(s.nSolute); ++i)
    {
        s.solXQ[i].x = F(x[i].x), s.solXQ[i].y = F(x[i].y), s.solXQ[i].z = F(x[i].z);
        s.solVM[i].x = F(v[i].x), s.solVM[i].y = F(v[i].y), s.solVM[i].z = F(v[i].z);
    }
    // H beside their O, as the contract wants it
    const auto beside = [&](V3 a, const V3& o) {
        const double Ld[3] = { L[0], L[1], L[2] };
        a.x -= Ld[0] * std::rint((a.x - o.x) / Ld[0]), a.y -= Ld[1] * std::rint((a.y - o.y) / Ld[1]), a.z -= Ld[2] * std::rint((a.z - o.z) / Ld[2]);
        return a;
    };
    const auto pack = [&](const V3& a) { return make_float4(F(a.x), F(a.y), F(a.z), 0.0f); };
    for (size_t w = 0; w < size_t(s.nWaters); ++w)
    {
        const size_t o = size_t(s.nSolute) + 3 * w;
        s.wO.push_back(pack(x[o])), s.wH1.push_back(pack(beside(x[o + 1], x[o]))), s.wH2.push_back(pack(beside(x[o + 2], x[o])));
        s.vO.push_back(pack(v[o])), s.vH1.push_back(pack(v[o + 1])), s.vH2.push_back(pack(v[o + 2]));
    }
    s.hasVelocities   = true;
    s.groups.nrdf[0]  = 3.0 * double(s.nSolute) + 6.0 * double(s.nWaters) - double(s.constraints.size()) - 3.0;
    s.groups.refT[0]  = 300.0, s.groups.tauT[0] = 1.0;
    if (P[7] > 0.0)
    {
        const auto&  t = d.rows("tail")[0];
        const double V = L[0] * L[1] * L[2];
        s.dispCorr     = { 0.0, t[2] * V, t[0] * V * V }; // right at the volume of the file; the loader knows the two parts of the energy
    }
    return d;
}

// Settings of the two coupled steps that .work/aa_v3/orion/ref/export_npt.py has put beside the system: thermostat with two groups, C-rescale and
// removal of COM motion at every step. Afterwards d.rows("npt_energies") and "npt_box" are GROMACS's numbers.
inline void readCoupling(Folder& d, const std::string& kind)
{
    d.read("npt_" + kind + ".txt");
    AaSystem&   s = d.s;
    const auto& g = d.rows("npt_groups");
    const auto& r = d.rows("npt_run")[0];
    s.groups.nTc = int(g.size()), s.groups.nCom = int(r[0]);
    for (size_t k = 0; k < g.size(); ++k) s.groups.nrdf[k] = g[k][0], s.groups.refT[k] = g[k][1], s.groups.tauT[k] = g[k][2];
    for (size_t i = 0; i < size_t(s.nSolute); ++i)
    {
        s.solTc[i]  = uint8_t(d.rows("npt_tc")[size_t(s.inputAtom[i])][0]);
        s.solCom[i] = uint8_t(d.rows("npt_com")[size_t(s.inputAtom[i])][0]);
    }
    s.groups.waterTc  = int(d.rows("npt_tc")[size_t(s.inputAtom[size_t(s.nSolute)])][0]);
    s.groups.waterCom = int(d.rows("npt_com")[size_t(s.inputAtom[size_t(s.nSolute)])][0]);
    AaRun& run = s.run;
    run.nsteps = 2, run.nstcalcenergy = run.nstenergy = run.nstlog = run.nsttcouple = run.nstpcouple = run.nstcomm = 1;
    run.pressureCoupling = true, run.semiIsotropic = r[1] != 0.0, run.tauP = r[2], run.ldSeed = int64_t(r[7]);
    run.refP[0] = run.refP[1] = r[3], run.refP[2] = r[4], run.compress[0] = run.compress[1] = r[5], run.compress[2] = r[6];
}

} // namespace ref
} // namespace v3
} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V3_TEST_REFERENCE_HPP
