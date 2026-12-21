// $0 offline verification of aa_gro_top_loader.hpp on the real AA DDAO (SURF74__q0__pH4p8) inputs.
#include "../aa_gro_top_loader.hpp"
#include "../aa_solute_nb.cuh"
#include "../aa_bonded.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace gmx5x::aa;

int main(int argc, char** argv)
{
    if (argc < 4)
    {
        std::fprintf(stderr, "Usage: %s atomtypes.itp solute.itp pre_em.gro\n", argv[0]);
        return 2;
    }
    const AaLoadedSystem sys = loadAaDdaoSystem(argv[1], argv[2], argv[3], false);
    int nProp = 0, nImp = 0;
    for (const auto& d : sys.dihedrals) (d.isImproper ? ++nImp : ++nProp);

    int exclPairs = 0;
    for (int i = 0; i < sys.nSolute; ++i)
        for (int j = i + 1; j < sys.nSolute; ++j)
            if ((sys.solExclMask[i * sys.exclWordsPerRow + (j >> 5)] >> (j & 31)) & 1U)
                ++exclPairs;

    std::printf("DDAO LOADED: nSolute=%d nWaters=%d nAtoms=%d box=(%.3f,%.3f,%.3f)\n",
                sys.nSolute, sys.nWaters, sys.nSolute + 3 * sys.nWaters,
                sys.box.box.x, sys.box.box.y, sys.box.box.z);
    std::printf("  bonds=%zu constraints=%zu angles=%zu dih_prop=%d dih_imp=%d pairs14=%zu exclPairs=%d\n",
                sys.bonds.size(), sys.constraints.size(), sys.angles.size(),
                nProp, nImp, sys.pairs14.size(), exclPairs);
    std::printf("  totalCharge=%.6f sumSoluteQ2=%.6f ewaldSelfEnergy=%.4f\n",
                sys.totalCharge, sys.sumSoluteQ2, sys.params.ewaldSelfEnergy);

    bool ok = true;
    auto req = [&](bool cond, const char* msg) {
        if (!cond) { std::fprintf(stderr, "FAIL: %s\n", msg); ok = false; }
    };
    req(sys.nSolute == 35, "nSolute == 35");
    req(sys.nWaters == 7018, "nWaters == 7018");
    req(sys.bonds.size() == 12, "heavy bonds == 12");
    req(sys.constraints.size() == 22, "H-bond constraints == 22");
    req(sys.angles.size() == 64, "angles == 64");
    req(nProp == 96, "proper dihedrals == 96");
    req(nImp == 1, "improper dihedral == 1");
    req(sys.pairs14.size() == 89, "pairs14 == 89");
    req(std::abs(sys.totalCharge) < 1e-6, "totalCharge == 0");

    // Compute exact host solute bonded + 1-4 + solute-solute NB energies on pre_em.gro
    double eBond = 0, eAngle = 0, eProp = 0, eImp = 0, eLj14 = 0, eCoul14 = 0;
    double eSolLj = 0, eSolCoul = 0, eSolExcl = 0;
    double vir[6] = {0};
    for (const auto& b : sys.bonds)
    {
        float3 fi, fj;
        auto xi = sys.solXQ[b.i], xj = sys.solXQ[b.j];
        aaEvalHarmBond<true>(b, make_float3(xi.x,xi.y,xi.z), make_float3(xj.x,xj.y,xj.z),
                             sys.box.box, sys.box.invBox, fi, fj, eBond, vir);
    }
    for (const auto& a : sys.angles)
    {
        float3 fi, fj, fk;
        auto xi = sys.solXQ[a.i], xj = sys.solXQ[a.j], xk = sys.solXQ[a.k];
        aaEvalHarmAngle<true>(a, make_float3(xi.x,xi.y,xi.z), make_float3(xj.x,xj.y,xj.z),
                              make_float3(xk.x,xk.y,xk.z), sys.box.box, sys.box.invBox,
                              fi, fj, fk, eAngle, vir);
    }
    for (const auto& d : sys.dihedrals)
    {
        float3 fi, fj, fk, fl;
        auto xi = sys.solXQ[d.i], xj = sys.solXQ[d.j], xk = sys.solXQ[d.k], xl = sys.solXQ[d.l];
        aaEvalPeriodicDih<true>(d, make_float3(xi.x,xi.y,xi.z), make_float3(xj.x,xj.y,xj.z),
                                make_float3(xk.x,xk.y,xk.z), make_float3(xl.x,xl.y,xl.z),
                                sys.box.box, sys.box.invBox, fi, fj, fk, fl, eProp, eImp, vir);
    }
    for (const auto& pr : sys.pairs14)
    {
        float3 fi, fj;
        auto xi = sys.solXQ[pr.i], xj = sys.solXQ[pr.j];
        aaEvalPair14<true>(pr, make_float3(xi.x,xi.y,xi.z), make_float3(xj.x,xj.y,xj.z),
                           sys.box.box, sys.box.invBox, fi, fj, eLj14, eCoul14, vir);
    }
    for (int i = 0; i < sys.nSolute; ++i)
    {
        for (int j = i + 1; j < sys.nSolute; ++j)
        {
            float3 fi{0,0,0}, fj{0,0,0};
            const bool isExcl = ((sys.solExclMask[i * sys.exclWordsPerRow + (j >> 5)] >> (j & 31)) & 1U) != 0;
            const int ti = sys.solType[i], tj = sys.solType[j];
            aaEvalSoluteSolutePair<true>(
                make_float3(sys.solXQ[i].x, sys.solXQ[i].y, sys.solXQ[i].z), sys.solXQ[i].w,
                make_float3(sys.solXQ[j].x, sys.solXQ[j].y, sys.solXQ[j].z), sys.solXQ[j].w,
                sys.c6Table[ti * sys.params.nAtomTypes + tj],
                sys.c12Table[ti * sys.params.nAtomTypes + tj],
                isExcl, sys.box.box, sys.box.invBox, sys.params,
                fi, fj, eSolLj, eSolCoul, eSolExcl, vir);
        }
    }
    std::printf("  SOLUTE pre_em.gro energies (kJ/mol):\n"
                "    E_bond=%.6f E_angle=%.6f E_dih_prop=%.6f E_dih_imp=%.6f\n"
                "    E_lj14=%.6f E_coul14=%.6f E_sol_lj=%.6f E_sol_coul=%.6f E_sol_excl=%.6f\n",
                eBond, eAngle, eProp, eImp, eLj14, eCoul14, eSolLj, eSolCoul, eSolExcl);

    if (!ok) return 1;
    std::printf("DDAO_LOADER_TEST_PASS\n");
    return 0;
}
