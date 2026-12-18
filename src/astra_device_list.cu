// Particle sorting, outer Verlet search and inner pruning on a single GPU.
// Device-only counts, offsets and descriptors keep graph arguments stable.
// Coarse row-major cells allow contiguous reads over several neighboring x
// cells. A 15-bit Morton key inside each cell keeps short rows compact.
#include "astra_device_list.cuh"
#ifdef GMX5X_LIST_V18
#    include "opus_fast_prune.cuh"
#endif

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace gmx5x
{
namespace list_impl
{
constexpr unsigned kWarp = 0xffffffffU;
constexpr int kBlock = 128;
constexpr int kLow = 15;
constexpr int kCells = 1 << (32 - kLow);
constexpr int kWarps = kBlock / 32;
#ifdef GMX5X_FINE_COLUMN
// B uses 14 coarse cell bits and two intra-cell x bits. The original
// scratch allocation can hold both offset tables, including sentinels.
constexpr int kFineBase=(1<<14)+1;
static_assert(kFineBase+(1<<16)<=kCells);
#endif

// Morton bits are optional for locality, but all cell-index bits must
// survive the stable sort. The per-rebuild guard checks box fluctuations.
struct SortRange
{
    int begin, end;
    __host__ __device__ static constexpr SortRange get(const CgListConfig& cfg)
    {
#ifdef GMX5X_LIST_V11
        if(cfg.cellBits==8 && cfg.cellsPerRlist==1) return {15,23};
#ifdef GMX5X_COLUMN_SORT
        if(cfg.cellBits==14) return {13,29};
#else
        if(cfg.cellBits==14) return {14,30};
#endif
#else
        (void)cfg;
#endif
        return {0,32};
    }
};

inline void check(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("gmx5x GPU pair search: ") + cudaGetErrorString(status));
}

struct Box
{
    float3 length, inv;
    __device__ explicit Box(const double* box)
    {
        length = make_float3(box[0], box[1], box[2]);
        inv = make_float3(1.0f / length.x, 1.0f / length.y, 1.0f / length.z);
    }

    static __device__ __forceinline__ float direct2(const float4& a, const float4& b)
    {
        const float x=a.x-b.x, y=a.y-b.y, z=a.z-b.z;
        return fmaf(x, x, fmaf(y, y, z * z));
    }

    __device__ __forceinline__ float distance2(const float4& a, const float4& b) const
    {
        const float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
        const float x = fmaf(-rintf(dx * inv.x), length.x, dx);
        const float y = fmaf(-rintf(dy * inv.y), length.y, dy);
        const float z = fmaf(-rintf(dz * inv.z), length.z, dz);
        return fmaf(x, x, fmaf(y, y, z * z));
    }
};

struct Grid
{
    int nx, ny, nz;
#ifdef GMX5X_LIST_V8
    int images=0;
    float3 length={};
#endif
};

// Bound integer grid arithmetic even for unphysical inputs.
// Very large images have lost more than the usable Verlet buffer to
// coordinate quantization. Reject them before any float-to-index cast.
__device__ __forceinline__ int cellDimension(float side, float r, int ratio)
{
    return side > 2 * r && side < 512 * r ? __float2int_rd((side * ratio) / r) : 0;
}

__device__ __forceinline__ unsigned splitBits(unsigned x)
{
    x = (x | x << 8) & 0xf00fU;
    x = (x | x << 4) & 0xc30c3U;
    return (x | x << 2) & 0x49249U;
}

__device__ __forceinline__ int subcell(float t, int n)
{
    return min(__float2int_rd((t - floorf(t)) * (32 * n)), 32 * n - 1);
}

struct Scratch
{
    float4*   x;
    float4*   v;
    int*      orig;
    unsigned* keys;
    int*      previous;
    Grid*     grid;
    int*      start;
};

__global__ void makeKeys(CgSlots slots, const double* box, CgListConfig cfg, Scratch tmp, int* error)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= cfg.nAtoms)
        return;
    Box b(box);
    const int ratio = cfg.cellsPerRlist;
    Grid g{cellDimension(b.length.x, cfg.outer, ratio),
           cellDimension(b.length.y, cfg.outer, ratio),
           cellDimension(b.length.z, cfg.outer, ratio)};
    const int maxCells=1<<(SortRange::get(cfg).end-kLow);
    if (g.nx < 2 * ratio || g.ny < 2 * ratio || g.nz < 2 * ratio || g.nx * g.ny * g.nz > maxCells)
    {
        if (i == 0)
            atomicOr(error, BadBox);
        g = { 1, 1, 1 };
    }
#ifdef GMX5X_LIST_V8
    g.length=b.length;
#endif
    if (i == 0)
        *tmp.grid = g;
    const float4 x = slots.x[i];
    tmp.x[i] = x;
    tmp.v[i] = slots.v[i];
    tmp.orig[i] = slots.origOfSlot[i];
    tmp.previous[i] = i;
    const float tx = x.x * b.inv.x, ty = x.y * b.inv.y, tz = x.z * b.inv.z;
    if (!(fabsf(tx) < 4096 && fabsf(ty) < 4096 && fabsf(tz) < 4096))
    {
        atomicOr(error, BadCoordinate);
        tmp.keys[i] = 0;
        return;
    }
    const int a = subcell(tx, g.nx), c = subcell(ty, g.ny), d = subcell(tz, g.nz);
    const unsigned cell = ((d >> 5) * g.ny + (c >> 5)) * g.nx + (a >> 5);
#ifdef GMX5X_COLUMN_SORT
    if(cfg.cellBits==14)
    {
        // Two spatial bits per cell in two radix passes. Ordered x
        // slices keep 4x1 rows compact across adjacent x-cell faces.
#ifdef GMX5X_LIST_V46
        const unsigned slice=((a&16)>>3)|((d&16)>>4);
#else
        const unsigned slice=(a&31)>>3;
#endif
        tmp.keys[i]=(cell<<kLow)|(slice<<(kLow-2));
        return;
    }
#endif
    tmp.keys[i] = (cell << kLow) | splitBits(a & 31) | (splitBits(c & 31) << 1)
                                               | (splitBits(d & 31) << 2);
}

__global__ void gather(CgSlots slots, int n, Scratch tmp, const unsigned* keys, const int* order,
                       [[maybe_unused]] bool fine)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n)
        return;
    const int old = order[i];
    const int orig = tmp.orig[old];
#ifdef GMX5X_LIST_V8
    // The engine wraps all atoms before sorting. Standalone clients can
    // supply additional periodic images, which need the general search.
    const float4 a=tmp.x[old];
    const float3 l=tmp.grid->length;
    if(!(a.x>=0 && a.x<l.x && a.y>=0 && a.y<l.y && a.z>=0 && a.z<l.z))
        atomicExch(&tmp.grid->images,1);
#endif
    slots.x[i] = tmp.x[old];
    slots.v[i] = tmp.v[old];
#ifdef GMX5X_SELECTIVE_ZERO
    // A newly bonded slot may have been solvent before the permutation.
    // There can be no pending force contribution during a rebuild.
    if(slots.f) slots.f[i] = make_float4(0,0,0,0);
#endif
    slots.origOfSlot[i] = orig;
    slots.slotOfOrig[orig] = i;
    // Adjacent transitions own disjoint ranges, including empty cells.
    const int cell = keys[i] >> kLow;
    const int prev = i == 0 ? -1 : static_cast<int>(keys[i-1] >> kLow);
    for (int j = prev + 1; j <= cell; ++j)
        tmp.start[j] = i;
#ifdef GMX5X_FINE_COLUMN
    if(fine)
    {
        const int cur=keys[i]>>(kLow-2);
        const int prevFine=i==0 ? -1 : int(keys[i-1]>>(kLow-2));
        for(int j=prevFine+1;j<=cur;++j)tmp.start[kFineBase+j]=i;
        if(i==n-1)
            for(int j=cur+1;j<=4*tmp.grid->nx*tmp.grid->ny*tmp.grid->nz;++j)
                tmp.start[kFineBase+j]=n;
    }
#endif
    if (i == n - 1)
    {
        const int cells=tmp.grid->nx*tmp.grid->ny*tmp.grid->nz;
        for (int j = cell + 1; j <= cells; ++j)
            tmp.start[j] = n;
    }
}

// Sorted union of the periodic interval [lo-r, hi+r] (one or two spans).
// The combined interval can cover the whole axis for rows crossing a grid
// boundary. Unique, ascending j slots are required for both list types.
struct Span
{
    int a, b, c, d;
    __device__ Span(int lo, int hi, int r, int n)
    {
        lo -= r;
        hi += r + 1;
        if (hi - lo >= n)
        {
            a = 0; b = n; c = n; d = n;
        }
        else if (lo < 0 || hi > n)
        {
            a = 0; b = hi > n ? hi - n : hi;
            c = lo < 0 ? lo + n : lo; d = n;
        }
        else
        {
            a = lo; b = hi; c = n; d = n;
        }
    }
    __device__ int size() const { return b - a + d - c; }
    __device__ int at(int k) const { return k < b - a ? a + k : c + (k - (b - a)); }
};

struct Rows
{
    unsigned* entries;
    int*      count;
    int       capacity;
    int*      error;

    __device__ __forceinline__ void append(int row, int& used, int j, unsigned mask) const
    {
        const unsigned votes = __ballot_sync(kWarp, mask != 0);
        const unsigned lower = (1U << (threadIdx.x & 31)) - 1;
        if (mask)
        {
            int dest = used + __popc(votes & lower);
            if (dest < capacity)
                entries[row * capacity + dest] = packPair(j, mask);
        }
        used += __popc(votes);
    }

    __device__ __forceinline__ void finish(int row, int used) const
    {
        if (!(threadIdx.x & 31))
        {
            if (used > capacity)
                atomicOr(error, RowOverflow);
#ifdef GMX5X_LIST_V4
            count[row] = row * capacity + min(used, capacity);
#else
            count[row] = min(used, capacity);
#endif
        }
    }
};

#ifdef GMX5X_LIST_V16
#    include "astra_search4.cuh"
#    ifdef GMX5X_UNIFORM
#        include "astra_uniform.cuh"
#    endif
#endif
template<int Ci>
__global__ void findNeighbors(CgSlots slots, const double* box, CgListConfig cfg,
                              CgExclusions ex, const unsigned* keys, const Grid* grid,
                              const int* start, Rows out)
{
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int i0 = warp * Ci;
    const int n = cfg.nAtoms;
    if (i0 >= n)
        return;
    const int lane = threadIdx.x & 31;
    const Grid g = *grid;
    const Box b(box);
    float4 ix[Ci];
    int iorig[Ci];
    int xl = g.nx, xh = 0, yl = g.ny, yh = 0, zl = g.nz, zh = 0;
    const int count = min(Ci, n - i0);
    #pragma unroll
    for (int a = 0; a < Ci; ++a)
    {
        const int is = min(i0+a, n-1);
        ix[a] = slots.x[is];
        iorig[a] = slots.origOfSlot[is];
        const int cell = keys[is] >> kLow;
        const int yz = cell / g.nx, z = yz / g.ny;
        const int x = cell - yz * g.nx, y = yz - z * g.ny;
        xl = min(xl, x); xh = max(xh, x);
        yl = min(yl, y); yh = max(yh, y);
        zl = min(zl, z); zh = max(zh, z);
    }
    const int r = cfg.cellsPerRlist;
    const Span xs(xl, xh, r, g.nx), ys(yl, yh, r, g.ny), zs(zl, zh, r, g.nz);
    const float cutoff = cfg.outer * cfg.outer;
    int used = 0;
    const int fullMask = (1 << count) - 1;
#ifdef GMX5X_LIST_V8
    if constexpr(Ci==4)
    {
#ifdef GMX5X_LIST_V14
        if(cfg.maskMode==CgMaskMode::AtomExact)
#else
        if(cfg.fullList && cfg.maskMode==CgMaskMode::AtomExact)
#endif
        {
            // Every particle that is within R of an i in a tight group
            // must have the same closest periodic image relative to i0:
            // |xj - xi0| <= R + max|xi - xi0| < L/2, axis by axis.
            // Use the same fused operation as Box::distance2 at the shell.
            // For interior rows no shift is needed at all.
            bool interior=!g.images, tight=true, exclusions=false;
            const float3 l=b.length;
            const float rSafe=cfg.outer+1.e-5f;
            #pragma unroll
            for(int a=0;a<Ci;++a)
            {
                const float4 x=ix[a];
                interior &= x.x>=rSafe && x.y>=rSafe && x.z>=rSafe
                         && x.x<=l.x-rSafe && x.y<=l.y-rSafe && x.z<=l.z-rSafe;
                tight &= fabsf(x.x-ix[0].x)<.5f*l.x-rSafe && fabsf(x.y-ix[0].y)<.5f*l.y-rSafe
                      && fabsf(x.z-ix[0].z)<.5f*l.z-rSafe;
                if(ex.start) exclusions |= ex.start[iorig[a]]!=ex.start[iorig[a]+1];
            }
            // Read up to 32 disjoint cell ranges together. Broadcast
            // endpoints in spatial order to keep each row sorted by j.
            const int ny=ys.size();
            const int split=(xs.c!=xs.d);
            const int segments=(ny*zs.size())<<split;
            for(int base=0;base<segments;base+=32)
            {
                const int seg=base+lane;
                int lo=0,hi=0;
                if(seg<segments)
                {
                    const int zy=seg>>split, iz=zy/ny, iy=zy-iz*ny;
                    const int cell=(zs.at(iz)*g.ny+ys.at(iy))*g.nx;
                    const int part=seg&split;
                    lo=start[cell+(part?xs.c:xs.a)];
                    hi=start[cell+(part?xs.d:xs.b)];
                }
                for(int t=0;t<min(32,segments-base);++t)
                {
                    const int begin=max(__shfl_sync(kWarp,lo,t),cfg.fullList?0:i0+1);
                    const int end=__shfl_sync(kWarp,hi,t);
                    for(int off=begin;off<end;off+=32)
                    {
                        int j=off+lane;
                        unsigned keep=0;
                        if(j<end)
                        {
                            const float4 xj=slots.x[j];
                            bool central=interior;
                            if(interior)
                            {
                                #pragma unroll
                                for(int a=0;a<Ci;++a) keep|=(Box::direct2(ix[a],xj)<cutoff)<<a;
                            }
                            else if(tight)
                            {
                                const float qx=-rintf((ix[0].x-xj.x)*b.inv.x);
                                const float qy=-rintf((ix[0].y-xj.y)*b.inv.y);
                                const float qz=-rintf((ix[0].z-xj.z)*b.inv.z);
                                central=(qx==0 && qy==0 && qz==0);
                                #pragma unroll
                                for(int a=0;a<Ci;++a)
                                {
                                    const float dx=fmaf(qx,l.x,ix[a].x-xj.x);
                                    const float dy=fmaf(qy,l.y,ix[a].y-xj.y);
                                    const float dz=fmaf(qz,l.z,ix[a].z-xj.z);
                                    keep|=(fmaf(dx,dx,fmaf(dy,dy,dz*dz))<cutoff)<<a;
                                }
                            }
                            else
                            {
                                #pragma unroll
                                for(int a=0;a<Ci;++a) keep|=(b.distance2(ix[a],xj)<cutoff)<<a;
                            }
                            keep&=fullMask;
                            if(static_cast<unsigned>(j-i0)<Ci)
                                keep&=cfg.fullList?~(1U<<(j-i0)):((1U<<(j-i0))-1U);
                            // The exporter validates symmetric exclusions.
                            // Most rows (all water in B) have no exclusions.
                            if(exclusions && keep)
                            {
                                const int jo=slots.origOfSlot[j];
                                const int last=ex.start[jo+1];
                                for(int k=ex.start[jo];k<last;++k)
                                {
                                    const int io=ex.atoms[k];
                                    #pragma unroll
                                    for(int a=0;a<Ci;++a) if(iorig[a]==io) keep&=~(1U<<a);
                                }
                            }
                            if(central) j|=1<<23;
                        }
                        out.append(warp,used,j,keep);
                    }
                }
            }
            out.finish(warp,used);
            return;
        }
    }
#endif
    for (int iz = 0; iz < zs.size(); ++iz)
    {
        const int z = zs.at(iz);
        for (int iy = 0; iy < ys.size(); ++iy)
        {
            const int base = (z * g.ny + ys.at(iy)) * g.nx;
            for (int part = 0; part < 1 + (xs.d != xs.c); ++part)
            {
                const int lo = max(start[base + (part ? xs.c : xs.a)], cfg.fullList ? 0 : i0 + 1);
                const int hi = start[base + (part ? xs.d : xs.b)];
                for (int offset = lo; offset < hi; offset += 32)
                {
                    int j = offset + lane;
                    unsigned mask = 0;
                    if (j < hi)
                    {
                        const float4 jx = slots.x[j];
                        unsigned legal = fullMask;
                        if (!cfg.fullList && j - i0 < Ci)
                            legal &= (1U << (j - i0)) - 1;
                        if (cfg.fullList && static_cast<unsigned>(j-i0) < Ci)
                            legal &= ~(1U << (j - i0));
                        unsigned near = 0;
                        #pragma unroll
                        for (int a = 0; a < Ci; ++a)
                            near |= (b.distance2(ix[a], jx) < cutoff) << a;
                        if ((near & legal) && ex.start)
                        {
                            const int jo = slots.origOfSlot[j];
                            const int end = ex.start[jo+1];
                            for (int k = ex.start[jo]; k < end; ++k)
                            {
                                const int io = ex.atoms[k];
                                #pragma unroll
                                for (int a = 0; a < Ci; ++a)
                                    if (iorig[a] == io)
                                        legal &= ~(1U << a);
                            }
                        }
                        mask = near & legal;
                        if (mask && cfg.maskMode == CgMaskMode::Cluster)
                            mask = legal;
#ifdef GMX5X_LIST_V2
                        else if (mask)
                        {
                            unsigned direct=0;
                            #pragma unroll
                            for (int a=0;a<Ci;++a)
                                direct |= (Box::direct2(ix[a],jx)<cutoff)<<a;
                            if ((mask&direct)==mask) j|=1<<23;
                        }
#endif
                    }
                    out.append(warp, used, j, mask);
                }
            }
        }
    }
    out.finish(warp, used);
}

struct Target
{
    CgPairList* list;
    unsigned*   entries;
    int*        start;
#ifdef GMX5X_LIST_V5
    std::uint16_t* compressed = nullptr;
    int lanes = 0;
#endif
};

#ifdef GMX5X_LIST_V4
// Upper-bound spans for the outer list remove two full list transfers
// (a second read + write) and the global CSR prefix sum. The downstream
// kernels see only the active entries in [rowStart[i], rowEnd[i]).
__global__ void setupSpans(Target t,Rows data,int ng,int ci,float r)
{
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<=ng) t.start[i]=i*data.capacity;
    if(i==0) *t.list=CgPairList{t.start,t.entries,ng,ng*data.capacity,ci,r,data.count};
}

// Share coalesced j loads between successive Morton-sorted atoms without
// creating a cluster pair list. Each atom keeps its own ordered mask.
// Resolve exclusions from the i-side, which avoids accessing j metadata
// for every solvent pair. Under PBC, |d| and L-|d| are sufficient for
// wrapped atoms. The general image calculation covers unwrapped fixtures.
template<int Batch>
__global__ void findAtomRows(CgSlots slots,const double* box,CgListConfig cfg,CgExclusions ex,
                             const unsigned* keys,const Grid* grid,const int* start,Rows out)
{
    const int i0=((blockIdx.x*blockDim.x+threadIdx.x)>>5)*Batch;
    const int lane=threadIdx.x&31;
    const int n=cfg.nAtoms;
    if(i0>=n) return;
    const Box b(box);
    const Grid g=*grid;
    float4 x[Batch];
    int beginEx[Batch],endEx[Batch];
    int used[Batch]={};
    int xl=g.nx,xh=0,yl=g.ny,yh=0,zl=g.nz,zh=0;
    int maxEx=0;
    bool inBox=true;
    #pragma unroll
    for(int a=0;a<Batch;++a)
    {
        const int i=min(i0+a,n-1);
        x[a]=slots.x[i];
        const int orig=slots.origOfSlot[i];
        beginEx[a]=ex.start?ex.start[orig]:0;
        endEx[a]=ex.start?ex.start[orig+1]:0;
        maxEx=max(maxEx,endEx[a]-beginEx[a]);
        inBox=inBox && x[a].x>=0 && x[a].x<b.length.x && x[a].y>=0 && x[a].y<b.length.y
                    && x[a].z>=0 && x[a].z<b.length.z;
        const int cell=keys[i]>>kLow;
        const int yz=cell/g.nx,iz=yz/g.ny,iy=yz-iz*g.ny,ix=cell-yz*g.nx;
        xl=min(xl,ix); xh=max(xh,ix); yl=min(yl,iy); yh=max(yh,iy); zl=min(zl,iz); zh=max(zh,iz);
    }
    const int r=cfg.cellsPerRlist;
    const Span xs(xl,xh,r,g.nx),ys(yl,yh,r,g.ny),zs(zl,zh,r,g.nz);
    const float r2=cfg.outer*cfg.outer;
    for(int iz=0;iz<zs.size();++iz)
    for(int iy=0;iy<ys.size();++iy)
    {
        const int base=(zs.at(iz)*g.ny+ys.at(iy))*g.nx;
        for(int part=0;part<1+(xs.d!=xs.c);++part)
        {
            const int lo=start[base+(part?xs.c:xs.a)];
            const int hi=start[base+(part?xs.d:xs.b)];
            for(int pos=lo;pos<hi;pos+=32)
            {
                const int j=pos+lane;
                const float4 y=slots.x[min(j,n-1)];
                const bool simple=inBox && y.x>=0 && y.x<b.length.x && y.y>=0 && y.y<b.length.y
                                        && y.z>=0 && y.z<b.length.z;
                unsigned near=0,direct=0;
                if(simple)
                {
                    #pragma unroll
                    for(int a=0;a<Batch;++a)
                    {
                        const float dx=fabsf(x[a].x-y.x),dy=fabsf(x[a].y-y.y),dz=fabsf(x[a].z-y.z);
                        const float sx=fminf(dx,b.length.x-dx),sy=fminf(dy,b.length.y-dy),sz=fminf(dz,b.length.z-dz);
                        near|=(fmaf(sx,sx,fmaf(sy,sy,sz*sz))<r2)<<a;
                        direct|=(fmaf(dx,dx,fmaf(dy,dy,dz*dz))<r2)<<a;
                    }
                }
                else
                {
                    #pragma unroll
                    for(int a=0;a<Batch;++a)
                    {
                        near|=(b.distance2(x[a],y)<r2)<<a;
                        direct|=(Box::direct2(x[a],y)<r2)<<a;
                    }
                }
                if(maxEx && near && j<hi)
                {
                    const int jo=slots.origOfSlot[j];
                    #pragma unroll
                    for(int a=0;a<Batch;++a)
                    {
                        for(int e=beginEx[a];e<endEx[a];++e)
                            if(ex.atoms[e]==jo) near&=~(1u<<a);
                    }
                }
                #pragma unroll
                for(int a=0;a<Batch;++a)
                {
                    const int i=i0+a;
                    const bool ok=j<hi && i<n && j!=i && (near&(1U<<a));
                    out.append(i,used[a],j|(((direct>>a)&1)<<23),unsigned(ok));
                }
            }
        }
    }
    #pragma unroll
    for(int a=0;a<Batch;++a)
        if(i0+a<n) out.finish(i0+a,used[a]);
}
#endif

template<int Ci>
__global__ void filterInner(const float4* x, const double* box, CgListConfig cfg,
                            const CgPairList* list, Rows out, Target target)
{
#ifndef GMX5X_LIST_V2
    (void)target;
#else
    (void)out;
#endif
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int i0 = warp * Ci;
    if (i0 >= cfg.nAtoms)
        return;
    const int lane = threadIdx.x & 31;
    const Box b(box);
    float4 ix[Ci];
    #pragma unroll
    for (int a = 0; a < Ci; ++a)
        ix[a] = x[min(i0+a, cfg.nAtoms-1)];
    int used = 0;
    const float cutoff = cfg.inner * cfg.inner;
    const int start = list->rowStart[warp];
    const int end = pairEnd(*list,warp);
    for (int offset = start; offset < end; offset += 32)
    {
        const int p = offset + lane;
        unsigned mask = 0;
        int j = 0;
        if (p < end)
        {
            const unsigned entry = list->entries[p];
            j = pairJ(entry);
            const float4 jx = x[j];
            unsigned near = 0;
            if (pairCentral(entry))
            {
                #pragma unroll
                for (int a=0; a<Ci; ++a)
                    near |= (Box::direct2(ix[a],jx) < cutoff) << a;
                j |= 1<<23;
            }
            else
            {
                #pragma unroll
                for (int a=0; a<Ci; ++a)
                    near |= (b.distance2(ix[a],jx) < cutoff) << a;
            }
            mask = near & pairMask(entry);
            if (mask && cfg.maskMode == CgMaskMode::Cluster)
                mask = pairMask(entry);
        }
#ifdef GMX5X_LIST_V2
        // Every output consumes a distinct surviving outer entry. This
        // warp's compacted output cannot overlap the next outer row.
        const unsigned votes=__ballot_sync(kWarp,mask!=0);
        if(mask)
        {
            const int dest=start+used+__popc(votes&((1U<<lane)-1));
            target.entries[dest]=packPair(j,mask);
        }
        used+=__popc(votes);
#else
        out.append(warp, used, j, mask);
#endif
    }
#ifdef GMX5X_LIST_V2
    if(lane==0)
    {
        target.start[warp]=start+used;
        if(warp==0)
            *target.list=CgPairList{list->rowStart,target.entries,list->nGroups,list->nEntries,
                                    Ci,cfg.inner,target.start};
    }
#else
    out.finish(warp, used);
#endif
}

#ifdef GMX5X_LIST_V3
// Split a spatially compact outer row into exact per-atom inner rows in
// one pass. The force consumer can then use one small lane group per atom
// and no force scatter. For these systems each lane needs at most 17 index
// bits, so the v2 central-image tag remains available. Capacities are
// upper bounds checked on the GPU, not assumptions about local density.
template<int Ci,int Lanes=0>
__global__ void splitInner(const float4* x,const double* box,CgListConfig cfg,
                           const CgPairList* outer,Target inner,int cap,int* failure)
{
    const int row=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    const int i0=row*Ci;
    const int lane=threadIdx.x & 31;
    if(i0>=cfg.nAtoms) return;
    const Box b(box);
    int* end=inner.start+cfg.nAtoms+1;
    const int stop=pairEnd(*outer,row);
    const float limit=cfg.inner*cfg.inner;
    float4 ix[Ci];
    int used[Ci]={};
    #pragma unroll
    for(int a=0;a<Ci;++a) ix[a]=x[min(i0+a,cfg.nAtoms-1)];
    for(int p=outer->rowStart[row];p<stop;p+=32)
    {
        const unsigned entry=p+lane<stop?outer->entries[p+lane]:0;
        const int j=pairJ(entry);
        const float4 xj=x[j];
        const bool central=pairCentral(entry);
        unsigned near=0;
#if defined(GMX5X_LIST_V9) && !defined(GMX5X_LIST_V10)
        unsigned shift[Ci];
        #pragma unroll
        for(int a=0;a<Ci;++a) shift[a]=21;
#endif
        if(central)
        {
            #pragma unroll
            for(int a=0;a<Ci;++a)
                near|=(Box::direct2(ix[a],xj)<limit)<<a;
        }
        else
        {
            #pragma unroll
            for(int a=0;a<Ci;++a)
#if defined(GMX5X_LIST_V9) && !defined(GMX5X_LIST_V10)
            {
                const float dx=ix[a].x-xj.x,dy=ix[a].y-xj.y,dz=ix[a].z-xj.z;
                const float qx=rintf(dx*b.inv.x),qy=rintf(dy*b.inv.y),qz=rintf(dz*b.inv.z);
                const float rx=fmaf(-qx,b.length.x,dx),ry=fmaf(-qy,b.length.y,dy),rz=fmaf(-qz,b.length.z,dz);
                near|=(fmaf(rx,rx,fmaf(ry,ry,rz*rz))<limit)<<a;
                // 21 is the central shift. Larger codes shift i and
                // smaller codes shift j, exactly as in NBNXM.
                shift[a]=fmaxf(fabsf(qx),fmaxf(fabsf(qy),fabsf(qz)))>1.f
                        ? 63 : __float2uint_rn(21.f+qx+4.f*qy+16.f*qz);
            }
#else
                near|=(b.distance2(ix[a],xj)<limit)<<a;
#endif
        }
        const unsigned keep=near & pairMask(entry);
        #pragma unroll
        for(int a=0;a<Ci;++a)
        {
            const bool retained=(keep&(1U<<a))!=0;
            const unsigned votes=__ballot_sync(kWarp,retained);
            const int idx=used[a]+__popc(votes&((1U<<lane)-1));
            if(retained && idx<cap)
#if defined(GMX5X_LIST_V9)
            {
                const unsigned ti=__float_as_uint(ix[a].w),tj=__float_as_uint(xj.w);
                if((ti|tj)>=16) atomicOr(failure,DeltaOverflow);
                const unsigned types=((ti&15)<<4)|(tj&15);
#ifdef GMX5X_LIST_V10
                const int at=typedIndex(i0+a,idx,cap,cfg.nAtoms);
                inner.entries[at]=unsigned(j)|(types<<17)|(unsigned(!central)<<31);
#else
                inner.entries[(i0+a)*cap+idx]=unsigned(j)|(types<<17)|(shift[a]<<25);
#endif
            }
#elif defined(GMX5X_LIST_V5)
            {
                const int i=i0+a;
                const int d=circularDelta(i,j,cfg.nAtoms);
                if(!deltaFits(d)) atomicOr(failure,DeltaOverflow);
#if defined(GMX5X_LIST_V6)
                const int index=i*cap+idx;
#elif defined(GMX5X_LIST_V7)
                const int index=compactIndex(i,idx,Lanes,cap);
#else
                const int index=compactIndex(i,idx,inner.lanes,cap);
#endif
                inner.compressed[index]=compactCode(d,central);
            }
#else
                inner.entries[(i0+a)*cap+idx]=(entry&0xffffff00U)|1U;
#endif
            used[a]+=__popc(votes);
        }
    }
    if(lane==0)
    {
        #pragma unroll
        for(int a=0;a<Ci;++a)
        {
            const int i=i0+a;
            if(i<cfg.nAtoms)
            {
                if(used[a]>cap) atomicOr(failure,RowOverflow);
                inner.start[i]=i*cap;
                end[i]=i*cap+min(used[a],cap);
            }
        }
        if(row==0)
        {
            inner.start[cfg.nAtoms]=cfg.nAtoms*cap;
            *inner.list=CgPairList{inner.start,inner.entries,cfg.nAtoms,cfg.nAtoms*cap,1,cfg.inner,end
#ifdef GMX5X_LIST_V9
                                   ,cap
#endif
#ifdef GMX5X_LIST_V5
                                   ,inner.compressed,inner.lanes,cap
#endif
                                  };
        }
    }
}
#endif

__global__ void compact(Rows data, Target target, int nGroups, int ci, float radius)
{
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= nGroups)
        return;
    const int lane = threadIdx.x & 31;
    const int begin = target.start[warp];
    const int n = target.start[warp+1] - begin;
    if (warp == 0 && lane == 0)
        *target.list = CgPairList{target.start, target.entries, nGroups, target.start[nGroups], ci, radius};
    for (int k = lane; k < n; k += 32)
        target.entries[begin+k] = data.entries[warp * data.capacity + k];
}
} // namespace list_impl

using namespace list_impl;

struct DeviceList::Impl
{
    CgListConfig cfg{};
    int nGroups{}, blocks{}, splitCap=0;
    std::size_t allocated = 0;
    std::vector<void*> buffers;
    Scratch tmp{};
    unsigned* keys = nullptr;
    int* order = nullptr;
    Rows rows{};
    Target outer{}, inner{};
#ifdef GMX5X_ROLLING
    Target spare{};
#endif
    void* workspace = nullptr;
    std::size_t sortBytes = 0, scanBytes = 0;

    template<typename T>
    T* allocate(std::size_t count)
    {
        void* ptr = nullptr;
        check(cudaMalloc(&ptr, sizeof(T) * count));
        buffers.push_back(ptr);
        allocated += sizeof(T) * count;
        return static_cast<T*>(ptr);
    }

    ~Impl()
    {
        for (void* b : buffers)
            (void)cudaFree(b);
    }

    void init(CgListConfig c, int rowCapacity)
    {
        if (c.nAtoms <= 0 || c.nAtoms > kMaxListAtoms || (c.Ci != 1 && c.Ci != 4 && c.Ci != 8)
            || !(c.outer >= c.inner && c.inner >= 1.1f && std::isfinite(c.outer))
            || c.pruneStride < 1 || (c.cellsPerRlist != 1 && c.cellsPerRlist != 2)
            || (c.maskMode != CgMaskMode::AtomExact && c.maskMode != CgMaskMode::Cluster))
            throw std::invalid_argument("Invalid gmx5x list configuration");
        cfg = c;
        nGroups = (cfg.nAtoms + cfg.Ci - 1) / cfg.Ci;
        blocks = (nGroups + kWarps - 1) / kWarps;
        if (rowCapacity < 1 || rowCapacity > std::numeric_limits<int>::max() / nGroups)
            throw std::invalid_argument("Invalid gmx5x list capacity");
        const int capacity = rowCapacity * nGroups;
        const int n = cfg.nAtoms;
        buffers.reserve(24);
        tmp = Scratch{allocate<float4>(n), allocate<float4>(n), allocate<int>(n),
                      allocate<unsigned>(n), allocate<int>(n), allocate<Grid>(1), allocate<int>(kCells+1)};
        keys = allocate<unsigned>(n);
        order = allocate<int>(n);
        rows = Rows{allocate<unsigned>(capacity), allocate<int>(nGroups+1), rowCapacity, allocate<int>(1)};
        check(cudaMemset(rows.error, 0, sizeof(int)));
        check(cudaMemset(rows.count+nGroups, 0, sizeof(int)));
#ifdef GMX5X_LIST_V4
        outer = Target{allocate<CgPairList>(1),rows.entries,allocate<int>(nGroups+1)};
        setupSpans<<<(nGroups+kBlock)/kBlock,kBlock>>>(outer,rows,nGroups,c.Ci,c.outer);
        check(cudaPeekAtLastError());
#else
        outer = Target{allocate<CgPairList>(1),allocate<unsigned>(capacity),allocate<int>(nGroups+1)};
#endif
#ifdef GMX5X_LIST_V3
        if(c.fullList && c.Ci!=1 && c.maskMode==CgMaskMode::AtomExact)
        {
            splitCap=c.inner<=1.27f ? 192 : (c.inner<=1.40f ? 256 : 384);
#if defined(GMX5X_LIST_V15) || defined(GMX5X_LIST_V16)
            // Four-lane rows on the larger grids use compact capacities.
            // Every producer checks overflow and invalidates the batch.
            if(c.nAtoms>=32768 && c.inner<=1.27f) splitCap=144;
#endif
#ifdef GMX5X_LIST_V18
            if(c.nAtoms>=32768 && c.inner>1.27f && c.inner<=1.36f) splitCap=192;
#endif
            if(n>std::numeric_limits<int>::max()/splitCap)
                throw std::overflow_error("Inner row capacity exceeds addressable list");
        }
#endif
#ifdef GMX5X_LIST_V5
        if(splitCap)
        {
            const int lanes=n>=32768 ? 4 : 8;
            const int group=32/lanes;
            const int padded=((n+group-1)/group)*group;
            if(padded>std::numeric_limits<int>::max()/splitCap)
                throw std::overflow_error("Compressed neighbor span exceeds addressable list");
            inner=Target{allocate<CgPairList>(1),nullptr,allocate<int>(2*n+1),
                         allocate<std::uint16_t>(padded*splitCap),lanes};
        }
        else
#endif
        {
            int paddedAtoms=n;
#ifdef GMX5X_LIST_V10
            if(n>=32768) paddedAtoms=((n+7)/8)*8;
#endif
            inner = Target{allocate<CgPairList>(1),allocate<unsigned>(splitCap?paddedAtoms*splitCap:capacity),
                           allocate<int>(splitCap?2*n+1:nGroups+1)};
#ifdef GMX5X_ROLLING
            if(n>=32768 && c.Ci==4 && splitCap>0 && splitCap<=192)
                spare=Target{allocate<CgPairList>(1),allocate<unsigned>(paddedAtoms*splitCap),
                             allocate<int>(2*n+1)};
#endif
        }
        const auto range=SortRange::get(cfg);
        check(cub::DeviceRadixSort::SortPairs(nullptr, sortBytes, tmp.keys, keys, tmp.previous, order, n,
                                              range.begin,range.end));
#ifndef GMX5X_LIST_V4
        check(cub::DeviceScan::ExclusiveSum(nullptr, scanBytes, rows.count, outer.start, nGroups+1));
#endif
        workspace = allocate<unsigned char>(std::max(sortBytes, scanBytes));
        // Finish initialization before use with a cudaStreamNonBlocking stream.
        check(cudaStreamSynchronize(nullptr));
    }

    void pack(Target target, float radius, cudaStream_t stream)
    {
        std::size_t bytes = scanBytes;
        check(cub::DeviceScan::ExclusiveSum(workspace, bytes, rows.count, target.start, nGroups+1, stream));
        compact<<<blocks,kBlock,0,stream>>>(rows, target, nGroups, cfg.Ci, radius);
        check(cudaPeekAtLastError());
    }

    template<int Ci>
    void search(CgSlots slots, const double* box, CgExclusions ex, cudaStream_t stream)
    {
#ifdef GMX5X_LIST_V16
        if constexpr(Ci==4)
        {
            if(cfg.fullList && cfg.maskMode==CgMaskMode::AtomExact)
            {
#ifdef GMX5X_UNIFORM
                if(cfg.cellsPerRlist==2 && cfg.nAtoms>=32768)
                {
#ifdef GMX5X_SEAM
#if defined(GMX5X_LIST_V65)
                    uniformStrips<2,2,2><<<blocks*2,kBlock/2,0,stream>>>(slots,cfg,ex,keys,tmp.grid,tmp.start,rows);
#else
                    uniformStrips<4,2,2><<<blocks,kBlock,0,stream>>>(slots,cfg,ex,keys,tmp.grid,tmp.start,rows);
#endif
#else
                    uniformStrips<1,2,2><<<blocks,kBlock,0,stream>>>(slots,cfg,ex,keys,tmp.grid,tmp.start,rows);
#endif
                    findFour<3,2,0><<<blocks,kBlock,0,stream>>>(slots,box,cfg,ex,keys,tmp.grid,tmp.start,rows);
                    return;
                }
#endif
                findFour<2,2,0><<<blocks,kBlock,0,stream>>>(slots,box,cfg,ex,keys,tmp.grid,tmp.start,rows);
                return;
            }
        }
#endif
        findNeighbors<Ci><<<blocks,kBlock,0,stream>>>(slots, box, cfg, ex, keys, tmp.grid, tmp.start, rows);
    }

    template<int Ci>
    void prune(const float4* x, const double* box, cudaStream_t stream)
    {
#ifdef GMX5X_LIST_V18
        if constexpr(Ci==4)
        {
            if(cfg.nAtoms>=32768 && cfg.fullList && cfg.maskMode==CgMaskMode::AtomExact
               && (splitCap==144 || splitCap==192))
            {
                launchFastPrune(x,box,cfg,outer.list,{inner.list,inner.entries,inner.start},
                                splitCap,rows.error,stream);
                return;
            }
        }
#endif
#ifdef GMX5X_LIST_V3
        if(splitCap)
        {
#ifdef GMX5X_LIST_V7
            if(inner.lanes==4)
                splitInner<Ci,4><<<blocks,kBlock,0,stream>>>(x,box,cfg,outer.list,inner,splitCap,rows.error);
            else
                splitInner<Ci,8><<<blocks,kBlock,0,stream>>>(x,box,cfg,outer.list,inner,splitCap,rows.error);
#else
            splitInner<Ci><<<blocks,kBlock,0,stream>>>(x,box,cfg,outer.list,inner,splitCap,rows.error);
#endif
            return;
        }
#endif
        filterInner<Ci><<<blocks,kBlock,0,stream>>>(x, box, cfg, outer.list, rows, inner);
    }
};

DeviceList::DeviceList(CgListConfig config, int rowCapacity)
{
    std::unique_ptr<Impl> p(new Impl);
    p->init(config, rowCapacity);
    impl_ = p.release();
}

DeviceList::~DeviceList() { delete impl_; }

void DeviceList::rebuild(CgSlots slots, const double* box, CgExclusions exclusions, cudaStream_t stream)
{
    auto& p = *impl_;
    const int n = p.cfg.nAtoms;
    const int blocks = (n + kBlock - 1) / kBlock;
    makeKeys<<<blocks,kBlock,0,stream>>>(slots, box, p.cfg, p.tmp, p.rows.error);
    std::size_t bytes = p.sortBytes;
    const auto range=SortRange::get(p.cfg);
    check(cub::DeviceRadixSort::SortPairs(p.workspace, bytes, p.tmp.keys, p.keys, p.tmp.previous,
                                          p.order, n, range.begin, range.end, stream));
    gather<<<blocks,kBlock,0,stream>>>(slots, n, p.tmp, p.keys, p.order, p.cfg.cellBits==14);
#ifdef GMX5X_LIST_V4
    if(p.cfg.fullList && p.cfg.Ci==1 && p.cfg.maskMode==CgMaskMode::AtomExact)
    {
        constexpr int batch=4;
        findAtomRows<batch><<<(p.blocks+batch-1)/batch,kBlock,0,stream>>>(
                slots,box,p.cfg,exclusions,p.keys,p.tmp.grid,p.tmp.start,p.rows);
        check(cudaPeekAtLastError());
        return;
    }
#endif
    switch (p.cfg.Ci)
    {
        case 1: p.search<1>(slots, box, exclusions, stream); break;
        case 4: p.search<4>(slots, box, exclusions, stream); break;
        case 8: p.search<8>(slots, box, exclusions, stream); break;
    }
#ifdef GMX5X_LIST_V4
    check(cudaPeekAtLastError());
#else
    p.pack(p.outer, p.cfg.outer, stream);
#endif
}

void DeviceList::prune(const float4* x, const double* box, cudaStream_t stream)
{
    auto& p = *impl_;
    switch (p.cfg.Ci)
    {
        case 1: p.prune<1>(x, box, stream); break;
        case 4: p.prune<4>(x, box, stream); break;
        case 8: p.prune<8>(x, box, stream); break;
    }
#ifdef GMX5X_LIST_V2
    check(cudaPeekAtLastError());
#else
    p.pack(p.inner, p.cfg.inner, stream);
#endif
}

const CgPairList* DeviceList::outer() const { return impl_->outer.list; }
const CgPairList* DeviceList::inner() const { return impl_->inner.list; }
int DeviceList::innerWidth() const { return impl_->splitCap ? 1 : impl_->cfg.Ci; }

CgListTarget DeviceList::innerTarget() const
{
    if(impl_->splitCap) throw std::logic_error("Fused pruning requires matching row widths");
    return {impl_->inner.list,impl_->inner.entries,impl_->inner.start};
}
int* DeviceList::errorBuffer() { return impl_->rows.error; }
const int* DeviceList::error() const { return impl_->rows.error; }
#ifdef GMX5X_DIRECT_ROWS
CgListTarget DeviceList::splitTarget() const
{
    if(!impl_->splitCap) throw std::logic_error("Direct access requires split atom rows");
    return {impl_->inner.list,impl_->inner.entries,impl_->inner.start};
}
int DeviceList::splitCapacity() const {return impl_->splitCap;}
#endif
#ifdef GMX5X_ROLLING
CgListTarget DeviceList::bank(int index) const
{
    const auto& target=index?impl_->spare:impl_->inner;
    if(!target.list || (index!=0 && index!=1)) throw std::logic_error("Missing rolling-list bank");
    return {target.list,target.entries,target.start};
}
int DeviceList::bankCapacity() const {return impl_->spare.list?impl_->splitCap:0;}
void DeviceList::roll(const float4* x,const double* box,int dest,int part,int parts,cudaStream_t stream)
{
    launchRollingPrune(x,box,impl_->cfg,impl_->outer.list,bank(dest),bankCapacity(),
                       impl_->rows.error,part,parts,stream);
}
#endif
std::size_t DeviceList::bytes() const { return impl_->allocated; }

int DeviceList::getError(cudaStream_t stream) const
{
    int result = 0;
    check(cudaMemcpyAsync(&result, error(), sizeof(int), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    return result;
}
} // namespace gmx5x
