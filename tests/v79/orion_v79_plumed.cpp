// CG-V79 tests: loads the PLUMED library that PLUMED_KERNEL names and sets it up like mdrun's own module (plumedforceprovider.cpp) does. (ORION)
// Needs the wrapper from GROMACS: -I <gromacs>/src/external/plumed -ldl
#define __PLUMED_WRAPPER_LINK_RUNTIME 1
#define __PLUMED_WRAPPER_EXTERN 0
#define __PLUMED_WRAPPER_CXX 1
#define __PLUMED_WRAPPER_LIBCXX11 1
#define __PLUMED_WRAPPER_LIBCXX17 1
#define __PLUMED_WRAPPER_IMPLEMENTATION 1
#define __PLUMED_HAS_DLOPEN
#include "Plumed.h"

#include "orion_v79_hooks.hpp"

#include <memory>

// kT: 0 if the run has no temperature of its own
std::function<void(const char*, const void*)> loadPlumed(const char* input, const char* logFile, int beads, float timeStep, float kT, bool restart)
{
    auto        p         = std::make_shared<PLMD::Plumed>();
    const int   precision = int(sizeof(float)), yes = 1;
    const float one = 1.0f;
    p->cmd("setRealPrecision", &precision);
    p->cmd("setMDEnergyUnits", &one), p->cmd("setMDLengthUnits", &one), p->cmd("setMDTimeUnits", &one);
    p->cmd("setPlumedDat", input);
    if (kT > 0.0f) p->cmd("setKbT", &kT);
    if (restart) p->cmd("setRestart", &yes);
    p->cmd("setNatoms", &beads);
    p->cmd("setMDEngine", "gromacs");
    p->cmd("setLogFile", logFile);
    p->cmd("setTimestep", &timeStep);
    p->cmd("init");
    return [p](const char* key, const void* value) { gmx5x::v79::callPlumed(plumed(*p), key, value); };
}
