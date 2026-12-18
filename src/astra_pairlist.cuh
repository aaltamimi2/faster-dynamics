// Shared ABI for on-device Morton-sorted slots and the Martini Verlet lists.
// Compatible with host C++17 and CUDA. No dependency on internal GROMACS types.
#ifndef GMX5X_ASTRA_PAIRLIST_CUH
#define GMX5X_ASTRA_PAIRLIST_CUH
// Unified graph binary. Geometry selects the cell key, topology selects
// the constraint path and the imported barostat selects the virial reduction.
#ifdef GMX5X_LIST_V70
#    define GMX5X_LIST_V66
#endif

// Use the validated short-prune V3 producer. The search and the
// pressure/energy budget match V64. Only the warp layout and the
// implementation of the packing operation differ among these builds.
#if defined(GMX5X_LIST_V66) || defined(GMX5X_LIST_V67) || defined(GMX5X_LIST_V68) || defined(GMX5X_LIST_V69)
#    define GMX5X_LIST_V64
#    ifndef GMX5X_LIST_V67
#        define GMX5X_SHORT_PRUNE_MIN_BLOCKS 12
#    endif
#    if defined(GMX5X_LIST_V68) || defined(GMX5X_LIST_V69)
#        define GMX5X_I16_V 2
#        if defined(GMX5X_LIST_V69)
#            define GMX5X_I16_INPUT_V 2
#            define GMX5X_SHORT_OUTPUT_V2
#        endif
#    endif
#endif

#if defined(GMX5X_LIST_V63) || defined(GMX5X_LIST_V64) || defined(GMX5X_LIST_V65)
#    define GMX5X_FINE_COLUMN
#    ifndef GMX5X_LIST_V63
#        define GMX5X_TIGHT_X
#    endif
#    define GMX5X_LIST_V55
#endif

#if defined(GMX5X_LIST_V61) || defined(GMX5X_LIST_V62)
#    define GMX5X_I16_INPUT_V 2
#    define GMX5X_SHORT_OUTPUT_V2
#    ifdef GMX5X_LIST_V61
#        define GMX5X_LIST_V57
#    else
#        define GMX5X_LIST_V58
#    endif
#endif


#if defined(GMX5X_LIST_V57) || defined(GMX5X_LIST_V58) || defined(GMX5X_LIST_V59) || defined(GMX5X_LIST_V60)
#    ifndef GMX5X_LIST_V60
#        define GMX5X_I16_V 2
#    endif
#    ifndef GMX5X_LIST_V58
#        define GMX5X_I16_CUBIC 1
#    endif
#    ifdef GMX5X_LIST_V59
#        define GMX5X_CHECK_ALL_PAIRS
#        define GMX5X_NATIVE_U32
#        define GMX5X_LIST_V45
#    else
#        define GMX5X_LIST_V55
#    endif
#endif
#if defined(GMX5X_LIST_V55) || defined(GMX5X_LIST_V56)
#    define GMX5X_CHECK_ALL_PAIRS
#    ifdef GMX5X_LIST_V56
#        define GMX5X_LIST_V54
#    else
#        define GMX5X_LIST_V52
#    endif
#endif
#if defined(GMX5X_LIST_V52) || defined(GMX5X_LIST_V53) || defined(GMX5X_LIST_V54)
#    define GMX5X_NATIVE_U32
#    ifdef GMX5X_LIST_V54
#        define GMX5X_LIST_V50
#    elif defined(GMX5X_LIST_V53)
#        define GMX5X_LIST_V48
#    else
#        define GMX5X_LIST_V47
#    endif
#endif
#if defined(GMX5X_LIST_V49) || defined(GMX5X_LIST_V50) || defined(GMX5X_LIST_V51)
#    define GMX5X_PREDICT_PRUNE
#    define GMX5X_LIST_V45
#    ifdef GMX5X_LIST_V51
#        define GMX5X_LIST_V37
#    else
#        define GMX5X_PREDICT_HALF_BUDGET
#    endif
#    if defined(GMX5X_LIST_V50)
#        define GMX5X_PREDICT_FRACTION 0.5F
#    else
#        define GMX5X_PREDICT_FRACTION 0.25F
#    endif
#endif
#if defined(GMX5X_LIST_V47) || defined(GMX5X_LIST_V48)
#    define GMX5X_LIST_V45
#    ifdef GMX5X_LIST_V47
#        define GMX5X_LIST_V36
#    else
#        define GMX5X_LIST_V37
#    endif
#endif
#if defined(GMX5X_LIST_V45) || defined(GMX5X_LIST_V46)
#    define GMX5X_COLUMN_SORT
#    define GMX5X_LIST_V42
#endif
#if defined(GMX5X_LIST_V42) || defined(GMX5X_LIST_V43) || defined(GMX5X_LIST_V44)
#    define GMX5X_SHORT_GHOST
#    define GMX5X_LIST_V39
#    ifdef GMX5X_LIST_V43
#        define GMX5X_LIST_V36
#    elif defined(GMX5X_LIST_V44)
#        define GMX5X_PACK_U32_MAGIC32
#    endif
#endif
// B: use the initial 4x1 search to retain the exact inner masks as well
// as the outer masks. Bits 8..24 encode j, bit 31 is the central tag.
#if defined(GMX5X_LIST_V40) || defined(GMX5X_LIST_V41)
#    define GMX5X_INITIAL_MASK
#    ifdef GMX5X_LIST_V40
#        define GMX5X_LIST_V39
#    else
#        define GMX5X_LIST_V34
#    endif
#endif
#if defined(GMX5X_LIST_V39)
#    define GMX5X_I16_THREADS 256
#    define GMX5X_I16_SWIZZLE_PITCH 660
#    define GMX5X_BALANCE_KE
#    define GMX5X_LIST_V34
#endif
#if defined(GMX5X_LIST_V38)
#    define GMX5X_BALANCE_KE
#    define GMX5X_PACK_AT_POST
#    define GMX5X_LIST_V30
#endif
#if defined(GMX5X_LIST_V35)
#    define GMX5X_PACK_U32_MAGIC32
#    define GMX5X_LIST_V34
#endif
#if defined(GMX5X_LIST_V36) || defined(GMX5X_LIST_V37)
#    define GMX5X_LIST_V34
#endif
#if defined(GMX5X_LIST_V34)
#    define GMX5X_PACK_AT_POST
#    define GMX5X_LIST_V32
#endif
#if defined(GMX5X_LIST_V33)
#    define GMX5X_LIST_V26
#    define GMX5X_SEAM
#    define GMX5X_UNIFORM
#    define GMX5X_BUFFER_99
#endif
#if defined(GMX5X_LIST_V31) || defined(GMX5X_LIST_V32)
#    define GMX5X_BUFFER_SPLIT
#    define GMX5X_BUFFER_99
#    ifdef GMX5X_LIST_V32
#        define GMX5X_LIST_V30
#    else
#        define GMX5X_LIST_V29
#    endif
#endif
#if defined(GMX5X_LIST_V30)
#    define GMX5X_LIST_V29
#    define GMX5X_SHORT_PRUNE
#endif
#if defined(GMX5X_LIST_V29)
#    define GMX5X_LIST_V28
#    define GMX5X_FRACTIONAL_UPDATE
#endif
#if defined(GMX5X_LIST_V28)
#    define GMX5X_LIST_V26
#    define GMX5X_SEAM
#    define GMX5X_UNIFORM
#    define GMX5X_SHORT_ROWS
#endif
#if defined(GMX5X_LIST_V27)
#    define GMX5X_LIST_V26
#    define GMX5X_BUFFER_SPLIT
#    define GMX5X_UNIFORM
#endif
#if defined(GMX5X_LIST_V26)
#    define GMX5X_LIST_V25
#    define GMX5X_SHORT_LJ
#endif
#if defined(GMX5X_LIST_V25)
#    define GMX5X_DIRECT_ROWS
#    define GMX5X_LIST_V24
#endif
#if defined(GMX5X_LIST_V24)
#    define GMX5X_LIST_V23
#    define GMX5X_SELECTIVE_ZERO
#endif
#if defined(GMX5X_LIST_V23)
#    define GMX5X_LIST_V19
#    define GMX5X_LJ_RCP
#endif
#if defined(GMX5X_LIST_V21) || defined(GMX5X_LIST_V22)
#    define GMX5X_ROLLING
#    define GMX5X_LIST_V18
#endif
#if defined(GMX5X_LIST_V20)
#    define GMX5X_LIST_V18
#endif
#if defined(GMX5X_LIST_V19)
#    define GMX5X_LIST_V18
#    define GMX5X_LIST_V11
#endif
#if defined(GMX5X_LIST_V18)
#    define GMX5X_LIST_V16
#endif
#if defined(GMX5X_LIST_V17)
#    define GMX5X_LIST_V16
#    define GMX5X_LIST_V11
#endif
#if defined(GMX5X_LIST_V15) || defined(GMX5X_LIST_V16)
#    define GMX5X_LIST_V12
#endif
#if defined(GMX5X_LIST_V13)
#    define GMX5X_LIST_V12
#    define GMX5X_LIST_V11
#endif
#if (defined(GMX5X_LIST_V11) || defined(GMX5X_LIST_V12)) && !defined(GMX5X_LIST_V10)
#    define GMX5X_LIST_V10
#endif
#if defined(GMX5X_LIST_V10) && !defined(GMX5X_LIST_V9)
#    define GMX5X_LIST_V9
#endif
#if (defined(GMX5X_LIST_V9) || defined(GMX5X_LIST_V14)) && !defined(GMX5X_LIST_V8)
#    define GMX5X_LIST_V8
#endif
#if defined(GMX5X_LIST_V8) && !defined(GMX5X_LIST_V4)
#    define GMX5X_LIST_V4
#endif
#if (defined(GMX5X_LIST_V6) || defined(GMX5X_LIST_V7)) && !defined(GMX5X_LIST_V5)
#    define GMX5X_LIST_V5
#endif
#if defined(GMX5X_LIST_V5) && !defined(GMX5X_LIST_V4)
#    define GMX5X_LIST_V4
#endif
#if defined(GMX5X_LIST_V4) && !defined(GMX5X_LIST_V3)
#    define GMX5X_LIST_V3
#endif
#if defined(GMX5X_LIST_V3) && !defined(GMX5X_LIST_V2)
#    define GMX5X_LIST_V2
#endif
#include <cstdint>
#include <type_traits>

#ifdef __CUDACC__
#    include <cuda_runtime.h>
#    define GMX5X_PL_HD __host__ __device__
#else
#    define GMX5X_PL_HD
#endif

namespace gmx5x
{

// row g represents [g*Ci, min(nAtoms,(g+1)*Ci)); no padding bits are set.
// Each entry packs a j slot in the upper 24 bits and the nonzero valid i
// bitset in the low byte. Half lists keep i < j. Full lists keep i != j.
// The instantaneous 1.1 nm cutoff is still required in the force kernel.
// One stable device pointer per list lets captured graph nodes read changes.
struct CgPairList
{
    const int*           rowStart;  // nGroups+1 elements, sentinel = nEntries
    const std::uint32_t* entries;
    int                  nGroups;
    int                  nEntries;
    int                  Ci;        // 1, 4, or 8
    float                rlist;
#ifdef GMX5X_LIST_V2
    // Rows may retain their upper-bound allocation. The sentinel and
    // nEntries then bound the backing span, which can contain inactive tails.
    const int*           rowEnd = nullptr;
#endif
#ifdef GMX5X_LIST_V9
    // Nonzero for split atom rows with cached 17-bit j, 8-bit type
    // combination and periodic image. V10 only stores a central-image
    // flag and interleaves groups of 8 B rows.
    int capacity = 0;
#endif
#ifdef GMX5X_LIST_V5
    // Optional 16-bit transposed directed atom list. entries == nullptr
    // when compressed != nullptr. Row offsets remain logical, not physical.
    const std::uint16_t* compressed = nullptr;
    int                  lanes = 0;
    int                  capacity = 0;
#endif
};
static_assert(std::is_standard_layout_v<CgPairList> && std::is_trivially_copyable_v<CgPairList>);
static_assert(sizeof(int)==4);
#if defined(GMX5X_LIST_V9)
static_assert(sizeof(CgPairList)==48);
constexpr int kMaxListAtoms=1<<17;
#elif defined(GMX5X_LIST_V5)
static_assert(sizeof(CgPairList)==56);
constexpr int kMaxListAtoms=1<<23;
#elif defined(GMX5X_LIST_V2)
static_assert(sizeof(CgPairList)==40);
constexpr int kMaxListAtoms=1<<23;
#else
static_assert(sizeof(CgPairList)==32);
constexpr int kMaxListAtoms=1<<24;
#endif

GMX5X_PL_HD inline int pairEnd(const CgPairList& list,int group)
{
#ifdef GMX5X_LIST_V2
    if (list.rowEnd) return list.rowEnd[group];
#endif
    return list.rowStart[group+1];
}

// Bit 31 in v2 identifies a zero-shift *atom* row entry. All its active
// pairs share the central image until the next outer rebuild. The tag is
// not set on cluster masks or when any included pair crosses a face.
GMX5X_PL_HD constexpr bool pairCentral(std::uint32_t entry)
{
#ifdef GMX5X_LIST_V2
    return bool(entry & 0x80000000U);
#else
    (void)entry;
    return false;
#endif
}

GMX5X_PL_HD constexpr std::uint32_t packPair(int jSlot, unsigned mask)
{
    return (static_cast<std::uint32_t>(jSlot) << 8U) | (mask & 0xffU);
}

GMX5X_PL_HD constexpr int pairJ(std::uint32_t entry) { return static_cast<int>(entry >> 8U) & (kMaxListAtoms-1); }
GMX5X_PL_HD constexpr unsigned pairMask(std::uint32_t entry) { return entry & 0xffU; }

#ifdef GMX5X_LIST_V5
// Local Morton order is periodic. A pair crossing the last z plane may
// have a small distance along the circular sequence of particle slots.
// Use the high bit as the direct-image tag and 15 bits as signed offset.
// Out-of-range deltas MUST fail the entire batch before results are used.
GMX5X_PL_HD constexpr int circularDelta(int i,int j,int n)
{
    const int d=j-i;
    return d>n/2 ? d-n : (d<-n/2 ? d+n : d);
}
GMX5X_PL_HD constexpr bool deltaFits(int d) { return d>=-16384 && d<16384 && d!=0; }
GMX5X_PL_HD constexpr std::uint16_t compactCode(int d,bool direct)
{
    return static_cast<std::uint16_t>((d&0x7fff) | (direct?0x8000:0));
}
GMX5X_PL_HD constexpr int compactSlot(int i,std::uint16_t code,int n)
{
    const int t=i+int((code&0x7fff)^0x4000)-0x4000;
    return t>=n ? t-n : (t<0 ? t+n : t);
}
GMX5X_PL_HD constexpr int compactIndex(int i,int neighbor,int lanes,int capacity)
{
    const int group=32/lanes;
    return (i/group)*(capacity*group)+(neighbor/lanes)*32+(i%group)*lanes+neighbor%lanes;
}
#endif

#ifdef GMX5X_LIST_V10
GMX5X_PL_HD constexpr int typedIndex(int i,int k,int capacity,int n)
{
    return n<32768 ? i*capacity+k : (i/8)*(8*capacity)+(k/4)*32+(i%8)*4+k%4;
}
#endif

// Writable spans for fused force/prune on v2. The consumer publishes
// *list = {outer->rowStart, entries, outer->nGroups, outer->nEntries,
//          outer->Ci, innerRadius, rowEnd} before the following launch.
struct CgListTarget
{
    CgPairList*   list;
    std::uint32_t* entries;
    int*          rowEnd;
};

enum class CgMaskMode
{
    AtomExact, // each distance clears its own bit, requires the (1,1) buffer
    Cluster    // retain every legal i if any is close, requires (Ci,1) buffer
};

struct CgListConfig
{
    int        nAtoms;
    int        Ci;
    float      outer;
    float      inner;
    int        pruneStride;
    CgMaskMode maskMode;
    bool       fullList;
    int        cellsPerRlist;
#ifdef GMX5X_INITIAL_MASK
    int        waterType = -1;
#endif
    // Size the radix key from the input geometry, reserving 5% in each
    // dimension for NPT box fluctuations. Unplanned clients get all bits.
    // makeKeys still checks every actual grid before emitting any key.
    int cellBits=17;

    void planGrid(const double* box)
    {
        cellBits=17;
        int cells=1;
        for(int d=0;d<3;++d)
        {
            const double extent=box[d]*1.05*cellsPerRlist/outer;
            if(!(extent>=1 && extent<1024)) return;
            cells*=static_cast<int>(extent);
        }
        if(cellsPerRlist==1 && cells<=256) cellBits=8;
        else if(cells<=16384) cellBits=14;
    }
};

// CSR in ORIGINAL atom order. Rows sorted, symmetric, self optional.
// Excluded bonded neighbors are masked even when the LJ types coincide.
struct CgExclusions
{
    const int* start;
    const int* atoms;
};

#ifdef __CUDACC__
// x.w is __int_as_float(ljType). v.w is inverse mass (zero on virtual
// sites). The atom arrays have nAtoms entries. Always guard the final row.
struct CgSlots
{
    float4* x;
    float4* v;
    float4* f;
    int*    origOfSlot;
    int*    slotOfOrig;
};
#endif

} // namespace gmx5x

#undef GMX5X_PL_HD
#endif
