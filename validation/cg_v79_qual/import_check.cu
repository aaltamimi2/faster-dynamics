// CG-V79 qualification: takes .tpr files through the engine's importer and its plans for sites, bonded terms, constraints, pulling and coupling. CPU only, no step (VERA).
// Shows within seconds whether an input is taken or refused, and with which code; refusals.py importer compares that with the list of support.json.
// Build: V79_SRC=src/v79 tests/cuda_on_cpu/build.sh validation/cg_v79_qual/import_check.cu OUT -O0
// One line per file:   FILE <tab> ok <tab> what is in it      or      FILE <tab> refused <tab> code: why      or      FILE <tab> error <tab> what happened
#include "orion_v79_import.hpp"
#include "orion_v79_tpr.hpp"
#include "kira_v79_input.hpp"
#include "kira_v79_sites.cuh"
#include "kira_v79_terms.cuh"
#include "kira_v79_update.cuh"
#include "solis_v79_coupling.cuh"

#include <cstdio>
#include <limits>

using namespace gmx5x::v79;

int main(int argc, char** argv)
{
    int bad = 0;
    for (int k = 1; k < argc; ++k)
    {
        std::string name = argv[k];
        try
        {
            const raw::Input in = tpr::read(name);
            Buffers          b;
            b.lj      = [](int) { return std::numeric_limits<float>::infinity(); };
            b.coulomb = [](int, double, double) { return std::numeric_limits<float>::infinity(); };
            const auto   nothing = [](System&) {};
            const System s       = Importer(in, b)(Finishers{ nothing, nothing, pullSetup, markBeads });
            (void)kira::planSites(s), (void)kira::planTerms(s), (void)kira::planConstraints(s);
            checkCoupling(s.coupling);
            std::string notes;
            for (const std::string& n : s.notes) notes += "; " + n;
            std::printf("%s\tok\t%d beads, %d types, %zu parameter sets%s\n", name.c_str(), s.size(), s.lj.nTypes, s.types.size(), notes.c_str());
        }
        catch (const Refusal& e)
        {
            std::printf("%s\trefused\t%s\n", name.c_str(), e.what());
        }
        catch (const std::exception& e)
        {
            std::printf("%s\terror\t%s\n", name.c_str(), e.what()), ++bad;
        }
        std::fflush(stdout);
    }
    return bad ? 1 : 0;
}
