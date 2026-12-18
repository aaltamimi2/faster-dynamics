// Common declaration for the unmodified stock step-zero diagnostic.
#ifndef GMX5X_ASTRA_PRINT_FORCES_HPP
#define GMX5X_ASTRA_PRINT_FORCES_HPP
#include <cstdint>
#include <cstdio>
#include "gromacs/utility/arrayref.h"
#include "gromacs/utility/vectypes.h"
struct gmx_domdec_t;
namespace gmx
{
class MDAtoms;
void print_large_forces(FILE*, const MDAtoms&, const gmx_domdec_t*, int64_t, real,
                        ArrayRef<const RVec>, ArrayRef<const RVec>);
}
#endif
