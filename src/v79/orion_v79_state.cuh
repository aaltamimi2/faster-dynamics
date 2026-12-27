// CG-V79: what the lanes share on the device (ORION). The text half is docs/CG_V79_INTERFACE_CONTRACT.md; if the two differ, this file counts.
// The host half is orion_v79_system.hpp. nvcc 12.2, C++17, or the CPU emulator of tests/cuda_on_cpu.
#ifndef GMX5X_ORION_V79_STATE_CUH
#define GMX5X_ORION_V79_STATE_CUH

#include "orion_v79_system.hpp"

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

#define V79_HD __host__ __device__ __forceinline__

namespace gmx5x
{
namespace v79
{

// --------------------------------------------------------------------------------------------- geometry of tilted boxes
// With all ratios 0 every function gives the bits of the plain rectangular formula.

V79_HD float3 edges(const double* box) { return make_float3(float(box[0]), float(box[1]), float(box[2])); }
V79_HD float3 inverse(float3 len) { return make_float3(1.0f / len.x, 1.0f / len.y, 1.0f / len.z); }

// Puts a position back into 0 <= z < cz, then y, then x, as stock does. False if it is lost (NaN, or 16 boxes away).
// Host and card have to get the same bits: a state that the host has fetched is the one that the card would have had. So the products are written as fmaf, which nvcc
// makes of them anyway; the host's compiler doesn't, and every sixth bead that crosses the edge of a tilted box got another last bit.
V79_HD bool intoBox(float3& x, float3 len, const Tilt& t)
{
    if (!(len.x > 0.0f && len.y > 0.0f && len.z > 0.0f && fabsf(x.x) < 16.0f * len.x && fabsf(x.y) < 16.0f * len.y && fabsf(x.z) < 16.0f * len.z)) return false;
    while (x.z < 0.0f) x.z += len.z, x.y = fmaf(t.yz, len.y, x.y), x.x = fmaf(t.xz, len.x, x.x);
    while (x.z >= len.z) x.z -= len.z, x.y = fmaf(-t.yz, len.y, x.y), x.x = fmaf(-t.xz, len.x, x.x);
    while (x.y < 0.0f) x.y += len.y, x.x = fmaf(t.xy, len.x, x.x);
    while (x.y >= len.y) x.y -= len.y, x.x = fmaf(-t.xy, len.x, x.x);
    while (x.x < 0.0f) x.x += len.x;
    while (x.x >= len.x) x.x -= len.x;
    return true;
}

// Nearest images, differences of two packed positions and x = H s: aroundOf(), unpacked() and fromFraction() in kira_v79_common.cuh and kira_v79_physics.hpp.
// H^-T g: dE/dx from g = dE/ds. The same turns three whole numbers into the wave vector m that belongs to them.
V79_HD float3 fromGradient(float3 g, float3 inv, const Tilt& t)
{
    g.y -= t.xy * g.x;
    g.z -= t.xz * g.x + t.yz * g.y;
    return make_float3(g.x * inv.x, g.y * inv.y, g.z * inv.z);
}

// ------------------------------------------------------------------------------------ positions as fractions of 32 bits
// p = s 2^32, modulo 2^32: differences of two p wrap by themselves, tilted or not, and are the same number seen from both ends.
// Everybody who changes x also writes p, with this function. Without tilt it has the bits of RC4's packU32GhostSlot.
struct Packer
{
    float3 hi, lo; // 2^32 / edge as a sum of two floats
    int3   tilt;   // xy, xz, yz in units of 2^-28, so that the products below hold for beads up to 16 boxes away
};
V79_HD Packer makePacker(const double* box, const Tilt& t)
{
    const auto axis = [](double edge, float& hi, float& lo) {
        const float b = float(edge), r = 1.0f / b;
        hi = r * 4294967296.0f, lo = (fmaf(-r, b, 1.0f) * r) * 4294967296.0f;
    };
    Packer k;
    axis(box[0], k.hi.x, k.lo.x), axis(box[1], k.hi.y, k.lo.y), axis(box[2], k.hi.z, k.lo.z);
    const auto ratio = [](float r) { return int(rintf(r * 268435456.0f)); };
    k.tilt = make_int3(ratio(t.xy), ratio(t.xz), ratio(t.yz));
    return k;
}
// v 2^32 / edge, rounded to a whole number, not wrapped
V79_HD int64_t packAxis(float v, float hi, float lo)
{
    const float upper = rintf(v * (hi * 1.52587890625e-05f)); // in units of 2^16
    const float rest  = fmaf(v, lo, fmaf(v, hi, upper * -65536.0f));
    return int64_t(int(upper)) * 65536 + int64_t(int(rintf(rest)));
}
template<bool Tilted>
V79_HD uint4 pack(float4 x, const Packer& k)
{
    int64_t       sx = packAxis(x.x, k.hi.x, k.lo.x), sy = packAxis(x.y, k.hi.y, k.lo.y);
    const int64_t sz = packAxis(x.z, k.hi.z, k.lo.z);
    if (Tilted)
    {
        sy -= (int64_t(k.tilt.z) * sz) >> 28;
        sx -= ((int64_t(k.tilt.x) * sy) >> 28) + ((int64_t(k.tilt.y) * sz) >> 28);
    }
    uint4 p = make_uint4(uint32_t(sx), uint32_t(sy), uint32_t(sz), 0u);
#ifdef __CUDA_ARCH__
    p.w = __float_as_uint(x.w);
#else
    __builtin_memcpy(&p.w, &x.w, sizeof p.w);
#endif
    return p;
}

// --------------------------------------------------------------------------------------------------------- a stopped run
// Bits of Accumulators::flags. They stay set. As long as one of the first two rows is set, the results of the step are worthless, but no kernel may leave its
// arrays or run forever.
enum Flag : uint32_t
{
    // the physics has failed: the run stops, with the reason
    kNonFinite  = 1u << 0, // a position, force or energy is no number
    kConstraint = 1u << 1, // LINCS can't hold a constraint, as stock's fatal error
    kGeometry   = 1u << 2, // a site or a pull group has no defined position, or a FENE bond is longer than it can be
    kBoxJump    = 1u << 3, // a coupling step would change an edge by more than 10 %
    kFaultyCard = 1u << 4, // set by the loop: the card has made more short faults than it may, see kWarnFault
    kOrder      = 1u << 5, // inputOfSlot and slotOfInput, or the tables of the charges, don't agree any more, two excluded charges that constraints hold are beyond the cutoff, or the random numbers of the coupling belong to another step
    // a buffer or a rule of the plan was not enough: the loop goes back to the last good search step and plans anew, with more Room
    kRoomLists   = 1u << 8,  // sorting, bricks, halos or rows of the Lennard-Jones lists
    kRoomCharges = 1u << 9,  // the same for the charges
    kRoomBox     = 1u << 10, // the box has become too small for bricks, cutoff or mesh of this plan
    kRoomOther   = 1u << 11,
    kLaunchOrder = 1u << 12, // a block has waited in vain for others of the same launch: the loop goes back, too, but gives such work launches of its own instead of more room
    // printed once, the run goes on
    kWarnScaling  = 1u << 16, // a coupling step changed an edge by more than 1 %
    kWarnExcluded = 1u << 17, // an excluded pair of charges further apart than stock's cutoff
    kWarnConstraint = 1u << 18, // a constraint has turned by more than lincs-warnangle; after 999 of them the kernel sets kConstraint, as stock stops
    kWarnFault = 1u << 20, // set by the loop: a flag of the first two rows was gone when the same steps were repeated, so it was a fault of the card
};
constexpr uint32_t kFlagsStop = 0x000000ffu, kFlagsRoom = 0x0000ff00u, kFlagsWarn = 0x00ff0000u;

// How full the buffers were at the fullest place since the plan was made: atomicMax. The part that fills them knows the limits and reports both to the host.
enum Fill : int
{
    kFillColumns, // sorting: beads in a column
    kFillHalo,    // slots of a brick
    kFillRows,    // rows of a group
    kFillGroups,  // groups of a brick
    kFillChargeHalo,
    kFillChargeRows,
    kFillOther,
    kFills = 8
};
struct Limit // what limits() of a part returns, for "used / limit" in the log
{
    const char* name;
    int         fill, limit;
};

// ------------------------------------------------------------------------------------------------------ sums of a step
// Kernels only add, in FP64 with addExactly(), and only on steps that ask for it.
// Virials are -1/2 sum of x f. Forces between beads give symmetric ones, 6 numbers xx yy zz xy xz yz. A bias along one axis or a pull along a fixed direction
// doesn't: 9 numbers, row by row as stock books them. The row is the axis of the position for PLUMED and that of the force for pulling.
struct CouplingSums // SOLIS's launch at the end of the step reads and clears it
{
    double virialForces[6]          = {}; // every force on beads except those below
    double virialMesh[6]            = {};
    double virialConstraints[6]     = {};
    double virialPull[9]            = {}; // COM pulling
    double virialBias[9]            = {}; // PLUMED: half of the tensor that it returns
    double kinetic[kMaxTcGroups][6] = {}; // of the new velocities, by KIRA's update
    double com[kMaxComGroups][4]    = {}; // momentum and mass of the new velocities, by KIRA's update
};
struct Accumulators
{
    CouplingSums sums;
    double       energy[kEnergies];
    double       constraintSum[2];       // sum of the squared relative deviations and number of constraints: "Constr. rmsd"
    uint32_t     flags;                  // see Flag, never cleared
    int          constraintWarnings;     // never cleared
    int          fill[kFills];
};

// ------------------------------------------------------------------------------------- sums that don't depend on the order
// Threads add in any order, and floating-point sums then differ in the last bits from run to run. Whole multiples of one power of two add up without any
// rounding, so a run and its restart have the same bits every time, on a card too. (SOLIS)
//   addExactly   energies, virials, kinetic energies, momenta: multiples of 2^-24, exact up to 2^29
//   onGrid       forces of pairs and bonded terms: multiples of 2^-11 kJ/(mol nm), exact up to 2^13. For a term of three or four beads round all forces but one,
//                and calculate that one from them: then no momentum gets lost. Not for a force that is spread over many beads (pulling, PLUMED): each share
//                is small there, and all of them would be rounded in the same direction.
#ifdef __CUDACC__
__device__ __forceinline__ void addExactly(double* to, double v) { atomicAdd(to, rint(v * 0x1p24) * 0x1p-24); }
#endif
V79_HD float onGrid(float f) { return rintf(f * 2048.0f) * 0.00048828125f; }

// --------------------------------------------------------------------------------------------------- state on the device
// All arrays are in slot order. ATLAS's order() makes a new order at every search step; between two of them no bead changes its slot.
struct State
{
    int            n = 0;
    float4*        x = nullptr;           // nm, w: bead word. Any periodic image, also within a molecule
    float4*        v = nullptr;           // nm/ps, w: 1 / mass, 0 for a site
    float4*        f = nullptr;           // kJ/(mol nm), w unused
    uint4*         p = nullptr;           // x as fractions of 32 bits, w: bead word
    int*           inputOfSlot = nullptr;
    int*           slotOfInput = nullptr;
    const double*  box = nullptr;         // ax, by, cz; only the coupling at the end of a step changes them
    Tilt           tilt{};                // for the whole run
    bool           tilted = false;
    bool           clear = false;         // the update leaves zeros in f, so a step may add to it in any order: see Loop::gathers()
    // Beside a direct sum: forces that a step has left for the update instead of adding them to f, see ewald::ChargeSums and Loop::handsOver(). Null: there are none
    float*         handed = nullptr;       // [3][handedStride], the update leaves zeros
    const int*     chargeOfSlot = nullptr; // number of the charge of a bead, -1 if it has none; the place in `handed`, too
    uint4*         pointOfCharge = nullptr; // [charges] p and the charge as the bits of a float, side by side for a direct sum. Null: nobody needs it. Who writes p calls placeCharge()
    int            handedStride = 0;
    const int64_t* epochStart = nullptr;  // number of the first step of this epoch; the step is *epochStart + Step::offset
    Accumulators*  acc = nullptr;
};

#ifdef __CUDACC__
// Goes with every new p of a bead between two new orders (Mesh::remap() fills the table after an order and after going back). The charge stays.
// Returns the number of the charge, -1 if there is none or no direct sum. (SOLIS)
__device__ __forceinline__ int placeCharge(const State& st, uint32_t slot, uint4 p)
{
    if (!st.pointOfCharge) return -1;
    const int c = st.chargeOfSlot[slot];
    if (c < 0) return -1;
    uint4* const to = st.pointOfCharge + c;
    to->x = p.x, to->y = p.y, to->z = p.z;
    return c;
}
#endif

// ------------------------------------------------------------------------------------------------- what a step has to do
// The loop knows this when it queues a step, and a graph is replayed only for steps with the same values. So launches take it as an argument.
struct CouplingStep // SOLIS's couplingStep() fills it
{
    bool kinetic    = false; // the update adds up kinetic energies per group
    bool pressure   = false; // virials of all forces and constraints; the pressure is calculated
    bool stopCom    = false; // the update adds up momenta and masses per group
    bool scaleBox   = false; // box and positions change at the end of this step
    bool thermostat = false; // V-rescale factors for the next step
    bool boxSpeed   = false; // Parrinello-Rahman: box velocity and friction for the next step
    bool record     = false; // the loop's record of this step
    bool planar     = false; // with pressure: only xx + yy and zz of the sum of all virials matter (isotropic or semi-isotropic Berendsen or C-rescale, no record).
                             // Then a kernel may put xx + yy into virialForces[0], zz into [2] and leave the others alone
    V79_HD bool any() const { return kinetic || pressure || stopCom || scaleBox || thermostat || boxSpeed || record; }
    V79_HD bool moves() const { return stopCom || scaleBox; }
};
struct Step
{
    CouplingStep couple;
    int  offset   = 0;     // place in the epoch
    bool search   = false; // new order of the beads; always with `renew`
    bool renew    = false; // new inner lists
    bool renewCharges = false; // new inner lists of the charges, too; always with `renew`
    bool energies = false; // Accumulators::energy; always with couple.pressure
    bool output   = false; // the loop copies x, v and f before the update
    bool scaleV   = false; // the update multiplies the old velocities by lambda[T group]
    bool friction = false; // the update applies the friction of a Parrinello-Rahman barostat
    bool bias     = false; // PLUMED acts on this step
    bool scaled   = false; // and launch 7 multiplies all forces so far: a bias on the potential energy
};

#ifdef __CUDACC__
// A kernel may take 48 KB of shared memory at its launch, static arrays included, or more if somebody has asked the driver before. Asks only when it is needed, and only once
template<class Kernel>
inline void allowShared(Kernel* kernel, std::size_t bytes)
{
    if (bytes <= 32 * 1024) return;
    cudaFuncAttributes now{};
    cudaError_t        e = cudaFuncGetAttributes(&now, kernel);
    if (e == cudaSuccess && std::size_t(now.maxDynamicSharedSizeBytes) < bytes) e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
    if (e != cudaSuccess) throw std::runtime_error(std::string("shared memory of a kernel: ") + cudaGetErrorString(e));
}
#endif

// What the end of a step has decided for moveKernel. The update of the next step reads two more small arrays of SOLIS's state on the device:
// v' = lambda[T group] v - friction v + dt f / m, with the old v in both terms.
struct Move
{
    float3 mu, invMu;              // invMu is 1 for barostats that leave velocities alone
    float3 vcm[kMaxComGroups + 1]; // the last one is 0
};

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_STATE_CUH
