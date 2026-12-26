// test_table: PLUMED's table of local atoms (Atoms::g2l) after 20,000 random lists, against one made from scratch (ORION). An engine that hands over only the atoms of the step changes
// its list all the time, and with the patch PLUMED clears only the entries of the old list. Needs g++ -fno-access-control, and the library itself.
#include "core/Atoms.h"
#include "core/PlumedMain.h"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

int main()
{
    PLMD::PlumedMain p;
    PLMD::Atoms&     atoms = p.atoms;
    const int        n     = 500;
    atoms.setNatoms(n);
    std::mt19937 rng(7);
    int          bad = 0, lists = 0;
    for (; lists < 20000; ++lists) // empty ones, short ones, all atoms; numbers from 0 or from 1
    {
        const int        here    = lists % 9 == 0 ? 0 : lists % 13 == 0 ? n : 1 + int(rng() % (lists % 2 ? n : 20));
        const bool       fortran = lists % 5 == 3;
        std::vector<int> all(n), want(n, -1);
        std::iota(all.begin(), all.end(), 0);
        std::shuffle(all.begin(), all.end(), rng);
        std::vector<int> given(1 + std::size_t(here)); // one more, so that data() is never null
        for (int i = 0; i < here; ++i) given[std::size_t(i)] = all[std::size_t(i)] + fortran, want[std::size_t(all[std::size_t(i)])] = i;
        atoms.setAtomsNlocal(here);
        atoms.setAtomsGatindex(PLMD::TypesafePtr(given.data()), fortran);
        bad += atoms.g2l != want;
    }
    std::printf("%s the table of local atoms after %d lists: %d wrong\n", bad ? "FAIL" : "ok  ", lists, bad);
    return bad != 0;
}
