// The C++ reference against the Python one (which agrees with double precision GROMACS), then the FP32 functions of the lanes against it (ORION).
//   g++ -std=c++17 -O2 -Isrc -Itests tests/aa_v3_fp64_ref_check.cpp -o check -pthread && ./check FOLDER...
#include "aa_v3_reference.hpp"

#include "aa_v3_bonded_ff.cuh"
#if __has_include("aa_v3_cmap_tables.hpp")
#    include "aa_v3_cmap_tables.hpp"
#endif

#include <cstdio>
#include <iterator>

using namespace gmx5x::aa;
using namespace gmx5x::aa::v3;
using namespace gmx5x::aa::v3::ref;

static int g_bad = 0;
static void line(const char* what, double value, double limit)
{
    const bool ok = value <= limit;
    g_bad += !ok;
    std::printf("  %-52s %10.2e  (limit %.0e)%s\n", what, value, limit, ok ? "" : "  FAIL");
}
static double worst(const std::vector<V3>& a, const std::vector<V3>& b)
{
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, norm(a[i] - b[i]));
    return m;
}
static double rms(const std::vector<V3>& a)
{
    double s = 0.0;
    for (const V3& v : a) s += dot(v, v);
    return std::sqrt(s / double(std::max<size_t>(1, a.size())));
}

// "name": number out of reference.json, enough for our own files
static double number(const std::string& json, const std::string& block, const std::string& name)
{
    const size_t b = json.find("\"" + block + "\": {"), e = json.find("\"" + name + "\": ", b);
    return b == std::string::npos || e == std::string::npos ? 0.0 : std::stod(json.substr(e + name.size() + 4));
}
static std::vector<double> numbers(const std::string& json, const std::string& block, const std::string& name)
{
    size_t              e = json.find("\"" + name + "\": [", block.empty() ? 0 : json.find("\"" + block + "\": {"));
    std::vector<double> v;
    if (e == std::string::npos) return std::vector<double>(6, 0.0);
    e = json.find('[', e) + 1;
    for (int n = 0; n < 6; ++n)
    {
        size_t used;
        v.push_back(std::stod(json.substr(e, 40), &used));
        e = json.find_first_of(",]", e) + 1;
    }
    return v;
}

int main(int argc, char** argv)
{
    for (int arg = 1; arg < argc; ++arg)
    {
        const Folder      d = readFolder(argv[arg]);
        const AaSystem&   s = d.s;
        std::ifstream     f(d.path + "/reference.json");
        const std::string json((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        std::printf("%s: %d solute atoms, %d waters with %d sites\n", argv[arg], s.nSolute, s.nWaters, s.water.sites);

        // the C++ reference at the double positions of the file and in its double box; the kernels below get the FP32 box of AaSystem
        const auto& Ld = d.rows("box")[0];
        Reference   R(s);
        const V3    box32 = R.box();
        R.setBox({ Ld[0], Ld[1], Ld[2] });
        std::printf("    box in FP32: %.1e %.1e %.1e nm off\n", box32.x - Ld[0], box32.y - Ld[1], box32.z - Ld[2]);
        const std::vector<V3> x = d.vectors("x"), v = d.vectors("v");
        Terms                 t;
        R.bonded(x, t);
        const double bondedVirial[6] = { t.virialForce[0], t.virialForce[1], t.virialForce[2], t.virialForce[3], t.virialForce[4], t.virialForce[5] };
        R.pairs(x, t, 2);
        R.mesh(x, t);
        std::vector<V3> want(R.atoms());
        for (const char* k : { "f_bond", "f_angle", "f_ub", "f_dih", "f_imp", "f_rb", "f_cmap", "f_p14" })
        {
            const std::vector<V3> g = d.vectors(k);
            for (size_t i = 0; i < g.size(); ++i) want[i] += g[i];
        }
        const double scale = rms(d.vectors("f_pair"));
        // parameters are FP32 in AaSystem and FP64 in the files, hence limits near 1e-7
        line("reference: bonded forces / rms force", worst(t.bonded, want) / scale, 1e-5);
        // The cutoff is FP32 here and FP64 in the file: a pair between the two may count in one and not in the other.
        const std::vector<V3> fp = d.vectors("f_pair");
        double                dp = 0.0, dpEdge = 0.0;
        for (size_t i = 0; i < fp.size(); ++i)
        {
            const double e = norm(t.pairs[i] - fp[i]);
            dp = std::max(dp, std::max(0.0, e - t.edge[i])), dpEdge = std::max(dpEdge, e);
        }
        line("reference: pair forces / rms force", dp / scale, 1e-6);
        std::printf("    %lld pairs in range, %lld within 1e-6 nm of the cutoff; largest difference with them %.2e\n",
                    (long long)t.inRange, (long long)t.edgePairs, dpEdge / scale);
        line("reference: mesh forces / rms force", worst(t.mesh, d.vectors("f_mesh")) / scale, 1e-6);
        const double E = std::abs(number(json, "energy", "Potential"));
        const auto   energy = [&](const char* what, double mine, double file) { line(what, std::abs(mine - file) / E, 3e-7); };
        energy("reference: bond, angle, U-B energy", t.energy[kEnerBond] + t.energy[kEnerAngle] + t.extra[kExtraUreyBradley],
               number(json, "energy", "Bond") + number(json, "energy", "Angle") + number(json, "energy", "U-B"));
        energy("reference: dihedral energies", t.energy[kEnerDihProp] + t.energy[kEnerDihImp] + t.extra[kExtraRyckaert] + t.extra[kExtraImproper] + t.extra[kExtraCmap],
               number(json, "energy", "Proper Dih.") + number(json, "energy", "Per. Imp. Dih.") + number(json, "energy", "Ryckaert-Bell.")
                   + number(json, "energy", "Improper Dih.") + number(json, "energy", "CMAP Dih."));
        energy("reference: 1-4 energies", t.energy[kEnerLj14] + t.energy[kEnerCoul14], number(json, "energy", "LJ-14") + number(json, "energy", "Coulomb-14"));
        energy("reference: LJ (SR)", t.energy[kEnerLjSr], number(json, "energy", "LJ (SR)"));
        energy("reference: Coulomb, direct part", t.energy[kEnerCoulSr], number(json, "energy_parts", "coul_direct"));
        // these two are about 8 times the potential energy and feel the rounding of the charges in AaSystem; it cancels in their sum with the mesh
        double q2 = 0.0, dq2 = 0.0;
        for (const auto& a : d.rows("atom")) q2 += a[0] * a[0], dq2 += double(float(a[0])) * double(float(a[0])) - a[0] * a[0];
        const double rounding = std::abs(dq2 / q2) * std::abs(t.energy[kEnerCoulSelf]) / E;
        line("reference: Coulomb, excluded pairs", std::abs(t.energy[kEnerCoulExcl] - number(json, "energy_parts", "coul_excluded")) / E, 3e-7 + 1.5 * rounding);
        line("reference: Coulomb, self energy", std::abs(t.energy[kEnerCoulSelf] - number(json, "energy_parts", "coul_self")) / E, 3e-7 + 1.5 * rounding);
        energy("reference: Coulomb, all parts", t.energy[kEnerCoulSr] + t.energy[kEnerCoulExcl] + t.energy[kEnerCoulSelf] + t.energy[kEnerPmeRecip],
               number(json, "energy_parts", "coul_direct") + number(json, "energy_parts", "coul_excluded") + number(json, "energy_parts", "coul_self")
                   + number(json, "energy_parts", "mesh"));
        energy("reference: mesh energy", t.energy[kEnerPmeRecip], number(json, "energy_parts", "mesh"));
        energy("reference: background", t.energy[kEnerCoulBackground], number(json, "energy_parts", "background"));
        const std::vector<double> wp = numbers(json, "virial", "pair"), wm = numbers(json, "virial", "mesh");
        double                    ep = 0.0, em = 0.0;
        for (int c = 0; c < 6; ++c)
        {
            ep = std::max(ep, std::abs(t.virialForce[c] - bondedVirial[c] - wp[size_t(c)]));
            em = std::max(em, std::abs(t.virialPme[c] + (c < 3 ? R.backgroundVirialOfStock() : 0.0) - wm[size_t(c)]));
        }
        line("reference: pair virial / potential energy", ep / E, 1e-6);
        line("reference: mesh virial / potential energy", em / E, 1e-6);
        std::vector<V3> total(R.atoms());
        for (size_t i = 0; i < total.size(); ++i) total[i] = t.bonded[i] + t.pairs[i] + t.mesh[i];
        const Reference::Step      st = R.step(x, v, total, s.run.dt);
        const std::vector<double>  wc = numbers(json, "", "virial_constraints");
        double                     ec = 0.0;
        for (int c = 0; c < 6; ++c) ec = std::max(ec, std::abs(st.virialConstraint[c] - wc[size_t(c)]));
        const auto next = d.vectors("x_next");
        double     dx   = 0.0;
        for (size_t i = 0; i < next.size(); ++i)
        {
            const V3 q = st.x[i] - next[i], L = R.box();
            dx = std::max(dx, norm({ q.x - L.x * std::rint(q.x / L.x), q.y - L.y * std::rint(q.y / L.y), q.z - L.z * std::rint(q.z / L.z) }));
        }
        line("reference: positions after one step, nm", dx, 1e-8);
        line("reference: constraint virial / potential energy", ec / E, 2e-6);
        line("reference: constraint lengths", st.worstLength, 1e-13);

        // KIRA's bonded terms, at the FP32 positions and in the FP32 box
        R.setBox(box32);
        const std::vector<V3> x32 = R.startPositions();
        Terms                 r;
        R.bonded(x32, r);
        const AaBondedPlan  plan = aaPlanBonded(s);
        std::vector<float4> g(size_t(s.nSolute), make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        AaAccumulatorsV3    acc{};
        aaBondedOnHost(plan, s.solXQ.data(), s.box, true, g, acc);
        double df = 0.0;
        for (size_t i = 0; i < g.size(); ++i) df = std::max(df, norm(V3{ g[i].x, g[i].y, g[i].z } - r.bonded[i]));
        line("KIRA bonded: largest force error, kJ/mol/nm", df, 0.05);
        const char* names[] = { "bond", "angle", "proper", "improper (4)", "LJ-14", "Coulomb-14" };
        const int   slots[] = { kEnerBond, kEnerAngle, kEnerDihProp, kEnerDihImp, kEnerLj14, kEnerCoul14 };
        double      de = 0.0;
        for (int k = 0; k < 6; ++k)
        {
            const double e = std::abs(acc.base.energy[slots[k]] - r.energy[slots[k]]);
            if (e > 2e-3) std::printf("    %s: %.8f, reference %.8f\n", names[k], acc.base.energy[slots[k]], r.energy[slots[k]]);
            de = std::max(de, e);
        }
        for (int k = 0; k < kExtraCount; ++k)
        {
            const double e = std::abs(acc.extra[k] - r.extra[k]);
            if (e > 2e-3) std::printf("    extra %d: %.8f, reference %.8f\n", k, acc.extra[k], r.extra[k]);
            de = std::max(de, e);
        }
        line("KIRA bonded: largest energy error, kJ/mol", de, 2e-3);
        double dv = 0.0;
        for (int c = 0; c < 6; ++c) dv = std::max(dv, std::abs(acc.base.virialForce[c] - r.virialForce[c]));
        line("KIRA bonded: largest virial error, kJ/mol", dv, 5e-3);

        // KIRA's CMAP cells from the raw tables
        const Rows& grids = d.rows("cmap_grid");
        if (!grids.empty())
        {
            std::vector<AaCmapCell> cells;
            for (const auto& q : grids) aaAppendCmapCells(aaCmapPoints(std::vector<float>(q.begin(), q.end())), cells);
            double dc = 0.0;
            for (size_t c = 0; c < cells.size(); ++c)
            {
                for (int k = 0; k < 16; ++k) dc = std::max(dc, double(std::abs(cells[c].c[k] - s.cmapCells[c].c[k])));
            }
            line("KIRA CMAP cells: largest error of a coefficient", cells.size() == s.cmapCells.size() ? dc : 1e9, 3e-5);
        }
    }
    std::printf(g_bad ? "FAIL\n" : "PASS\n");
    return g_bad != 0;
}
