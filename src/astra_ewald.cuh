// Sparse electrostatics interface. All arrays are device-resident except
// the launch record itself. Compact indices are ordered by original atom id.
#ifndef GMX5X_ASTRA_EWALD_CUH
#define GMX5X_ASTRA_EWALD_CUH

namespace gmx5x {
struct CgEwaldInput
{
    int          nCharged = 0;
    const int*   chargedOrig = nullptr; // [nCharged], zero-based original ids
    const float* chargedQ = nullptr;    // [nCharged], in units of e
    const int*   exclStart = nullptr;   // [nCharged+1], symmetric compact-index CSR
    const int*   exclAtoms = nullptr;   // [exclStart[nCharged]], no self pairs
    int          nExcl = 0;             // directed entries in exclAtoms
    double       epsfac = 0;            // GROMACS ONE_4PI_EPS0 / epsilon_r
    double       betaStock = 0;         // GROMACS Ewald coefficient in nm^-1
    double       rcStock = 0;           // nm, unmodified TPR
    double       shiftStock = 0;        // positive erfc(betaStock*rcStock)/rcStock
    double       sumQ2 = 0;             // sum of squares in units of e^2
    void*        plan = nullptr;        // opaque scratch, lifetime spans all graph replays
};
}
#endif
