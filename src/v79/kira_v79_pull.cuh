// CG-V79: pulling on the device (KIRA). Plan and formulas are in kira_v79_pull.hpp.
//
//   sums of the groups     blocks at the end of the launch of the bonded terms, one per chunk of about 1,000 beads; they only read positions
//   sums of the cylinders  a launch of its own, only with geometry cylinder: it needs the centre of the other group
//   coordinates and forces one launch: every block finds the centres and works out all coordinates for itself, one thread each, then pushes its beads. Block 0 writes the row.
//
// A block adds up the FP32 numbers of its chunk pair by pair, and these sums are added in FP64 in the order of the plan. The plan is the same for every card, and so are the
// bits. Nothing is kept from step to step but the rows; with pull-pbc-ref-prev-step-com the centre of the last step is read from its row. So when the loop goes back to
// an earlier step, there is nothing to restore.
#ifndef GMX5X_KIRA_V79_PULL_CUH
#define GMX5X_KIRA_V79_PULL_CUH

#include "kira_v79_common.cuh"
#include "kira_v79_pull.hpp"

namespace gmx5x
{
namespace v79
{

constexpr int kPullRows = 1024; // row of step s: s modulo 1,024

namespace kira
{

struct PullDev
{
    const PullCoordPlan* coords    = nullptr;
    const PullGroupPlan* groups    = nullptr;
    const float*         weights   = nullptr;
    const PullChunk *    chunks = nullptr, *cylinderChunks = nullptr;
    const int*           chunkStart = nullptr; // [groups + 1] of `chunks`
    const int*           cylinderStart = nullptr; // [coords + 1] of `cylinderChunks`
    const int*           shareStart = nullptr;
    const PullShare*     shares    = nullptr;
    double*              sums      = nullptr; // [chunks][4]
    double*              cylinderSums = nullptr; // [cylinderChunks][8]
    double*              rows      = nullptr; // [kPullRows][values]
    const int *          slots = nullptr, *targets = nullptr; // of PullPlan::beads and ::target, from the table of the owner
    int                  nCoords = 0, nGroups = 0, nChunks = 0, nCylinderChunks = 0, nTargets = 0, values = 0;
    double               cylinderRadius = 0.0, startTime = 0.0, dt = 0.0;
    bool                 previousCentre = false;
    static_assert(kMaxPullChunks <= 256, "pullKernel has a thread for each chunk");

    void upload(Arrays& a, const PullPlan& p)
    {
        nCoords = int(p.coords.size()), nGroups = int(p.groups.size()), nChunks = int(p.chunks.size()), nCylinderChunks = int(p.cylinderChunks.size());
        nTargets = int(p.target.size()), values = p.values();
        cylinderRadius = p.cylinderRadius, startTime = p.startTime, dt = p.dt, previousCentre = p.previousCentre;
        std::vector<int> start, cylinder;
        for (int g = 0, n = 0; g <= nGroups; ++g)
        {
            while (n < nChunks && p.chunks[std::size_t(n)].owner < g) ++n;
            start.push_back(n);
        }
        for (int c = 0, n = 0; c <= nCoords; ++c)
        {
            while (n < nCylinderChunks && p.cylinderChunks[std::size_t(n)].owner < c) ++n;
            cylinder.push_back(n);
        }
        coords = a.upload(p.coords), groups = a.upload(p.groups), weights = a.upload(p.weights), chunks = a.upload(p.chunks), cylinderChunks = a.upload(p.cylinderChunks);
        chunkStart = a.upload(start), cylinderStart = a.upload(cylinder), shareStart = a.upload(p.shareStart), shares = a.upload(p.shares);
        sums = a.make<double>(std::size_t(nChunks) * 4), cylinderSums = a.make<double>(std::size_t(nCylinderChunks) * 8);
        rows  = a.upload(std::vector<double>(std::size_t(kPullRows) * std::size_t(values), 0.0));
    }
};

#ifdef __CUDACC__
constexpr int kPullBlock = 256;

__device__ __forceinline__ Cell<double> cellInDouble(const State& st)
{
    return { { st.box[0], st.box[1], st.box[2] }, double(st.tilt.xy), double(st.tilt.xz), double(st.tilt.yz) };
}
__device__ __forceinline__ double* pullRow(const PullDev& d, int64_t step) { return d.rows + std::size_t((step % kPullRows + kPullRows) % kPullRows) * std::size_t(d.values); }

// Where the images of a group are taken around
__device__ __forceinline__ Vec<float> pullOrigin(const PullDev& d, const State& st, const Step& k, int g, const PullGroupPlan& q)
{
    if (!d.previousCentre) return xyz(st.x[d.slots[q.reference]]);
    const double* old = pullRow(d, *st.epochStart + k.offset - 1) + pullrow::centre(d.nCoords, g);
    return { float(old[0]), float(old[1]), float(old[2]) };
}
// Sum of weight * mass * distance from the origin, over one chunk. All threads of the block.
template<int Threads>
__device__ __forceinline__ void sumOfChunk(const PullDev& d, const State& st, const Step& k, const int chunk)
{
    const PullChunk     c = d.chunks[chunk];
    const PullGroupPlan q = d.groups[c.owner];
    float               sum[3] = {};
    if (q.count > 1)
    {
        const Cell<float> cell = cellOf(st);
        const Vec<float>  o    = pullOrigin(d, st, k, c.owner, q);
        for (int n = c.first + int(threadIdx.x); n < c.first + c.count; n += Threads)
        {
            const Vec<float> dx = d.weights[n] * nearestOfAll(xyz(st.x[d.slots[n]]) - o, cell);
            sum[0] += dx.x, sum[1] += dx.y, sum[2] += dx.z;
        }
    }
    double* to = d.sums + 4 * chunk;
    blockSum<3, Threads>(sum, [&](int n, float s) { to[n] = double(s); });
}
// Centre of group g, from the sums of its chunks: sumOf(n), n = 0 to the number of chunks of all groups
template<class Sums>
__device__ __forceinline__ Vec<double> pullCentre(const PullDev& d, const State& st, const Step& k, int g, Sums sumOf)
{
    const PullGroupPlan q = d.groups[g];
    if (!q.centre) return { 0.0, 0.0, 0.0 };
    if (q.count == 1) return convert<double>(xyz(st.x[d.slots[q.first]]));
    Vec<double> sum{ 0.0, 0.0, 0.0 };
    for (int n = d.chunkStart[g], stop = d.chunkStart[g + 1]; n < stop; ++n) sum = sum + sumOf(n);
    return q.scale * sum + convert<double>(pullOrigin(d, st, k, g, q));
}
__device__ __forceinline__ double pullTime(const PullDev& d, const State& st, const Step& k) { return d.startTime + double(*st.epochStart + k.offset) * d.dt; }

template<int = 0>
__global__ void __launch_bounds__(kPullBlock) cylinderKernel(const State st, const Step k, const PullDev d)
{
    __shared__ CylinderShape<float> shape;
    __shared__ Vec<float>           place;
    const PullChunk                 part = d.cylinderChunks[blockIdx.x];
    if (threadIdx.x == 0)
    {
        const PullCoordPlan c  = d.coords[part.owner];
        bool                ok = true;
        place = convert<float>(cylinderPlace(c, pullReference(c, pullTime(d, st, k), ok), pullCentre(d, st, k, c.group[1], [&](int n) { return Vec<double>{ d.sums[4 * n], d.sums[4 * n + 1], d.sums[4 * n + 2] }; })));
        shape = cylinderShape<float>(c, d.cylinderRadius);
    }
    const Cell<float> cell = cellOf(st);
    // the first bead of every thread is read while thread 0 is at work
    int        n = part.first + int(threadIdx.x);
    Vec<float> x = n < part.first + part.count ? xyz(st.x[d.slots[n]]) : Vec<float>{ 0, 0, 0 };
    __syncthreads();
    CylinderSums<float> s;
    while (n < part.first + part.count)
    {
        addToCylinder(shape, nearestOfAll(x - place, cell), d.weights[n], s);
        n += kPullBlock;
        if (n < part.first + part.count) x = xyz(st.x[d.slots[n]]);
    }
    const float all[8] = { s.mass, s.axial, s.slope.x, s.slope.y, s.slope.z, s.slopeAxial.x, s.slopeAxial.y, s.slopeAxial.z };
    double*     to     = d.cylinderSums + 8 * int(blockIdx.x);
    blockSum<8, kPullBlock>(all, [&](int m, float v) { to[m] = double(v); });
}

struct PullBead // that a thread is at
{
    float4     f;
    Vec<float> x;
    int        slot, share, shares;
};
struct PullShared
{
    union // one after the other
    {
        Vec<double> chunk[kMaxPullChunks];
        double      cylinderChunk[kMaxPullChunks][8];
        PullResult  result[kMaxPullCoords];
    };
    Vec<double>          centre[kMaxPullGroups];
    Vec<float>           force[kMaxPullGroups]; // of a group, divided by its mass
    Vec<float>           place[kMaxPullCoords]; // cylinders: where their distances start
    CylinderShape<float> shape[kMaxPullCoords];
    CylinderPush<float>  push[kMaxPullCoords];
    double               sums[kMaxPullCoords][8]; // of a whole cylinder
    PullBead             first[kPullBlock];       // of each thread: read early, but kept out of the registers
};
template<int = 0>
__global__ void __launch_bounds__(kPullBlock) pullKernel(const State st, const Step k, const PullDev d)
{
    __shared__ PullShared sm;
    const int             t = int(threadIdx.x);
    int                   i = int(blockIdx.x) * kPullBlock + t; // the bead of this thread, see the end
    const auto            fetch = [&](int n) {
        const int s = d.targets[n];
        return PullBead{ st.f[s], xyz(st.x[s]), s, d.shareStart[n], d.shareStart[n + 1] };
    };
    if (i < d.nTargets) sm.first[t] = fetch(i);
    if (t < d.nChunks) sm.chunk[t] = { d.sums[4 * t], d.sums[4 * t + 1], d.sums[4 * t + 2] };
    __syncthreads();
    if (t < d.nGroups) sm.centre[t] = pullCentre(d, st, k, t, [&](int n) { return sm.chunk[n]; });
    __syncthreads();
    if (t < d.nCylinderChunks)
        for (int n = 0; n < 8; ++n) sm.cylinderChunk[t][n] = d.cylinderSums[8 * t + n];
    if (d.nCylinderChunks)
    {
        __syncthreads();
        if (t < d.nCoords)
        {
            const int from = d.cylinderStart[t], stop = d.cylinderStart[t + 1];
            KIRA_UNROLL
            for (int m = 0; m < 8; ++m)
            {
                double s = 0.0;
                for (int n = from; n < stop; ++n) s += sm.cylinderChunk[n][m];
                sm.sums[t][m] = s;
            }
        }
        __syncthreads();
    }
    const double time = pullTime(d, st, k);
    if (t < d.nCoords)
    {
        const PullCoordPlan c = d.coords[t];
        Vec<double>         of[6];
        KIRA_UNROLL
        for (int n = 0; n < 6; ++n) of[n] = n < c.groups ? sm.centre[c.group[n]] : Vec<double>{ 0.0, 0.0, 0.0 };
        CylinderSums<double> s;
        const bool           cylinder = c.geometry == int(PullGeometry::Cylinder);
        if (cylinder)
        {
            bool ok     = true;
            sm.place[t] = convert<float>(cylinderPlace(c, pullReference(c, time, ok), of[1])), sm.shape[t] = cylinderShape<float>(c, d.cylinderRadius);
            const double* q = sm.sums[t];
            s = { q[0], q[1], { q[2], q[3], q[4] }, { q[5], q[6], q[7] } };
        }
        PullResult r;
        const bool ok = pullCoordinate(c, cellInDouble(st), time, of, s, k.energies || k.couple.pressure, r);
        sm.result[t]  = r;
        if (cylinder) sm.push[t] = cylinderPush<float>(r);
        if (blockIdx.x == 0)
        {
            if (!ok) atomicOr(&st.acc->flags, uint32_t(kGeometry));
            double* row = pullRow(d, *st.epochStart + k.offset) + pullrow::coord(t);
            row[pullrow::kValue] = r.value, row[pullrow::kReference] = r.reference, row[pullrow::kForce] = r.force;
            row[pullrow::kD01] = r.d01.x, row[pullrow::kD01 + 1] = r.d01.y, row[pullrow::kD01 + 2] = r.d01.z;
            row[pullrow::kD23] = r.d23.x, row[pullrow::kD23 + 1] = r.d23.y, row[pullrow::kD23 + 2] = r.d23.z;
            row[pullrow::kD45] = r.d45.x, row[pullrow::kD45 + 1] = r.d45.y, row[pullrow::kD45 + 2] = r.d45.z;
            row[pullrow::kCylinder] = r.cylinder.x, row[pullrow::kCylinder + 1] = r.cylinder.y, row[pullrow::kCylinder + 2] = r.cylinder.z;
        }
    }
    __syncthreads();
    if (t < d.nGroups)
    {
        Vec<double> f{ 0.0, 0.0, 0.0 };
        for (int c = 0; c < d.nCoords; ++c)
        {
            const PullCoordPlan& q = d.coords[c];
            for (int n = q.geometry == int(PullGeometry::Cylinder) ? 1 : 0; n < q.groups; ++n)
                if (q.group[n] == t) f = f + sm.result[c].f[n];
        }
        sm.force[t] = convert<float>(d.groups[t].scale * f);
        if (blockIdx.x == 0)
        {
            double* row = pullRow(d, *st.epochStart + k.offset);
            double* to  = row + pullrow::centre(d.nCoords, t);
            to[0] = sm.centre[t].x, to[1] = sm.centre[t].y, to[2] = sm.centre[t].z;
            if (t == 0) row[pullrow::kStep] = double(*st.epochStart + k.offset);
        }
    }
    if (blockIdx.x == 0 && t < 10 && (k.energies || k.couple.pressure)) // one thread per sum
    {
        double s = 0.0;
        for (int c = 0; c < d.nCoords; ++c) s += t < 9 ? sm.result[c].virial[t] : sm.result[c].energy;
        if (t < 9) addExactly(&st.acc->sums.virialPull[t], s);
        else if (k.energies) addExactly(&st.acc->energy[kEnPull], s);
    }
    __syncthreads();
    const Cell<float> cell = cellOf(st);
    for (bool first = true; i < d.nTargets; i += int(gridDim.x) * kPullBlock, first = false)
    {
        const PullBead b = first ? sm.first[t] : fetch(i);
        Vec<float>     f{ 0.0f, 0.0f, 0.0f };
        for (int n = b.share; n < b.shares; ++n)
        {
            const PullShare a = d.shares[n];
            if (a.group >= 0) f = f + a.weight * sm.force[a.group];
            else
            {
                const int c = -1 - a.group;
                f = f + cylinderForce(sm.shape[c], nearestOfAll(b.x - sm.place[c], cell), a.weight, sm.push[c]);
            }
        }
        st.f[b.slot] = make_float4(b.f.x + f.x, b.f.y + f.y, b.f.z + f.z, b.f.w); // every bead is in the list once, so nobody else is here
    }
}
#endif // __CUDACC__

} // namespace kira
} // namespace v79
} // namespace gmx5x

#endif // GMX5X_KIRA_V79_PULL_CUH
