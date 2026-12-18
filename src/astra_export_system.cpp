#include "gmxpre.h"
#include "astra_gmx_system.hpp"
#include "gromacs/fileio/tpxio.h"
#include "gromacs/mdtypes/inputrec.h"
#include <cstdio>

int main(int argc, char** argv)
{
    if (argc!=3) return 2;
    t_state state;
    t_inputrec ir;
    gmx_mtop_t top;
    read_tpx_state(argv[1], &ir, &state, &top);
    auto ic = init_interaction_const(nullptr, ir, top, false, std::nullopt);
    auto s = gmx5x::importSystem(top, state, ic, ir);
    s.save(argv[2]);
    if(!s.qAllZero)
    {
        const auto charges=s.compactCharges();
        std::printf("nCharged=%zu directed_exclusions=%zu epsfac=%.17g betaStock=%.17g "
                    "rcStock=%.17g shiftStock=%.17g sumQ2=%.17g\n",charges.orig.size(),
                    charges.excluded.size(),s.epsfac,s.betaStock,s.rcStock,s.shiftStock,charges.sumQ2);
        std::ofstream out(std::string(argv[2])+".charges.tsv");
        out.exceptions(std::ios::badbit|std::ios::failbit);
        out.precision(17);
        out<<"id\tq\tx\ty\tz\tmass\ttype\n";
        for(int i:charges.orig)
            out<<i<<'\t'<<s.charge[i]<<'\t'<<s.x[i].x<<'\t'<<s.x[i].y<<'\t'<<s.x[i].z
               <<'\t'<<s.mass[i]<<'\t'<<s.x[i].type<<'\n';
    }
    std::printf("lincsOrder=%d lincsIter=%d warn=%g\n",s.lincsOrder,s.lincsIter,s.lincsWarnAngle);
    std::printf("Exported %d atoms, %d LJ types, water type %d, %zu nonself exclusions\n",
                s.size(), s.nTypes, s.waterType, s.exclAtoms.size());
    std::printf("q_all_zero=%d rvdw=%.9g dispShift=%.9g repShift=%.9g\n",
                int(s.qAllZero), s.rvdw, s.dispShift, s.repShift);
    for (std::size_t i=0;i<s.bonded.size();)
    {
        const auto& entry=s.bonded[i];
        std::size_t j=i+1;
        while (j<s.bonded.size() && s.bonded[j].ftype==entry.ftype) ++j;
        std::printf("ftype=%d %s count=%zu atoms=%d params=%d sample=",entry.ftype,
                    entry.name,j-i,entry.nAtoms,entry.nParams);
        for (int k=0;k<entry.nParams;++k) std::printf(" %.9g",entry.p[k]);
        std::printf("\n");
        i=j;
    }
    return 0;
}
