// AA-v3: all parts of the engine as one type (ORION). For the program and for every test that runs whole steps.
#ifndef GMX5X_AA_V3_PARTS_CUH
#define GMX5X_AA_V3_PARTS_CUH

#include "aa_v3_barostat_semiiso.cuh"
#include "aa_v3_bonded_ff.cuh"
#include "aa_v3_engine.cuh"
#include "aa_v3_pme_scalable.cuh"
#include "aa_v3_solute_shd.cuh"
#include "aa_v3_update.cuh"

#ifdef __CUDACC__
namespace gmx5x
{
namespace aa
{
namespace v3
{
using AaMd = AaEngine<AaPairForces, AaBondedForces, AaUpdate, AaMesh, AaCoupling>;
}
} // namespace aa
} // namespace gmx5x
#endif

#endif // GMX5X_AA_V3_PARTS_CUH
