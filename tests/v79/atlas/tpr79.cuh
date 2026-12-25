// A run input as the system of a test (ATLAS): tpr=FILE in the line of a case, read and translated by ORION's files. Bonds, sites and pulling are ignored.
#ifndef ATLAS_V79_TPR_CUH
#define ATLAS_V79_TPR_CUH
#include "forces79.cuh"

#include "orion_v79_import.hpp"
#include "orion_v79_tpr.hpp"

inline System systemOfTpr(const Options& o)
{
    const raw::Input in = tpr::read(o.text("tpr", ""));
    Finishers        f;
    f.sortTypes = [](System& s) { sortTypes(s); }, f.tailCorrection = [](System& s) { tailCorrection(s); }, f.markBeads = [](System&) {};
    f.pull = [](const raw::Input&, const System&) { return std::shared_ptr<const PullSetup>(); };
    return o.num("buffer", 0) > 0 ? Importer(in, buffersOf(o))(f) : Importer(in)(f); // the importer's own estimate, unless a test wants another one
}
#endif
