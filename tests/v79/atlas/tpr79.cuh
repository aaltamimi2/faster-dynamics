// A run input as the system of a test (ATLAS): tpr=FILE in the line of a case, read and translated by ORION's files. Bonds, sites and pulling are ignored.
// gro=FILE: positions of another frame, in the box of the run input.
#ifndef ATLAS_V79_TPR_CUH
#define ATLAS_V79_TPR_CUH
#include "forces79.cuh"

#include <fstream>

#include "orion_v79_import.hpp"
#include "orion_v79_tpr.hpp"

inline System systemOfTpr(const Options& o)
{
    const raw::Input in = tpr::read(o.text("tpr", ""));
    Finishers        f;
    f.sortTypes = [](System& s) { sortTypes(s); }, f.tailCorrection = [](System& s) { tailCorrection(s); }, f.markBeads = [](System&) {};
    f.pull = [](const raw::Input&, const System&) { return std::shared_ptr<const PullSetup>(); };
    System s = o.num("buffer", 0) > 0 ? Importer(in, buffersOf(o))(f) : Importer(in)(f); // the importer's own estimate, unless a test wants another one
    if (o.text("gro", "") != "")
    {
        std::ifstream file(o.text("gro", ""));
        std::string   line;
        std::getline(file, line), std::getline(file, line);
        if (!file || std::stoi(line) != s.size()) throw std::runtime_error("the .gro file has another number of beads");
        for (auto& x : s.x)
        {
            std::getline(file, line);
            for (std::size_t d = 0; d < 3; ++d) x[d] = std::stod(line.substr(20 + 8 * d, 8));
        }
    }
    return s;
}
#endif
