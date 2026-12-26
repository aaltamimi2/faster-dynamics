// CG-V79: pulling on the device (KIRA). Plan and formulas are in kira_v79_pull.hpp.
//
//   sums of the groups     blocks at the end of the launch of the bonded terms, one per chunk of about 1,000 beads; they only read positions
//   sums of the cylinders  a launch of its own, only with geometry cylinder: it needs the centre of the other group
//   coordinates and forces one launch: every block finds the centres and works out all coordinates for itself, one thread each, then pushes its beads. Block 0 writes the row.
//                          Simple plans don't need it on ordinary steps: the block that ends its sum last does this work, and the update pushes the beads, see ridingPull()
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
    double               startTime = 0.0, dt = 0.0;
    int*                 done      = nullptr; // blocks that have their sum in memory
    float4*              force     = nullptr; // [groups] on their way to the update, divided by the mass of the group
    float                cylinderInverse2 = 0.0f; // 1 / radius^2, see CylinderShape
    bool                 previousCentre = false, rare = false; // rare: see isRare()
    static_assert(kMaxPullChunks <= 256 && 3 * kMaxPullGroups <= 256 && 8 * kMaxPullCoords <= 256, "pullKernel has a thread for each chunk, for each number of a centre and for each sum of a cylinder");

    void upload(Arrays& a, const PullPlan& p)
    {
        nCoords = int(p.coords.size()), nGroups = int(p.groups.size()), nChunks = int(p.chunks.size()), nCylinderChunks = int(p.cylinderChunks.size());
        nTargets = int(p.target.size()), values = p.values();
        cylinderInverse2 = p.cylinderRadius > 0.0 ? float(1.0 / (p.cylinderRadius * p.cylinderRadius)) : 0.0f, startTime = p.startTime, dt = p.dt, previousCentre = p.previousCentre;
        for (const PullCoordPlan& c : p.coords) rare = rare || isRare(c.geometry);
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
        rows  = a.upload(std::vector<double>(std::size_t(kPullRows) * std::size_t(values), 0.0)), done = a.upload(std::vector<int>(1, 0));
    }
};

// Both Terms, which writes these forces, and Update, which reads them, are made from the same System, so they find the memory through its PullSetup
inline float4* pullForces(const PullSetup& s)
{
    if (!s.onCard)
    {
        void* p = nullptr;
        if (cudaMalloc(&p, kFewPullGroups * sizeof(float4)) != cudaSuccess) throw NoRoom("the forces on the pull groups");
        s.onCard = std::shared_ptr<void>(p, [](void* q) { cudaFree(q); });
    }
    return static_cast<float4*>(s.onCard.get());
}

#ifdef __CUDACC__
constexpr int kPullBlock = 256;

__device__ __forceinline__ Cell<double> cellInDouble(const State& st)
{
    return { { st.box[0], st.box[1], st.box[2] }, double(st.tilt.xy), double(st.tilt.xz), double(st.tilt.yz) };
}
__device__ __forceinline__ double* pullRow(const PullDev& d, int64_t step) { return d.rows + std::size_t((step % kPullRows + kPullRows) % kPullRows) * std::size_t(d.values); }

// Four beads of a thread, `Threads` places apart in the plan, all on the way at once: one by one a thread would wait twice for each of them, for its slot and for its position.
template<int Threads>
struct FourBeads
{
    int        slot[4]; // -1: behind the last one
    float      weight[4];
    Vec<float> x[4];

    __device__ __forceinline__ void slots(const PullDev& d, int n, int stop)
    {
        KIRA_UNROLL
        for (int m = 0; m < 4; ++m) slot[m] = n + m * Threads < stop ? d.slots[n + m * Threads] : -1;
        KIRA_UNROLL
        for (int m = 0; m < 4; ++m) weight[m] = n + m * Threads < stop ? d.weights[n + m * Threads] : 0.0f;
    }
    __device__ __forceinline__ void places(const State& st)
    {
        KIRA_UNROLL
        for (int m = 0; m < 4; ++m) x[m] = slot[m] >= 0 ? xyz(st.x[slot[m]]) : Vec<float>{ 0.0f, 0.0f, 0.0f };
    }
    template<class Use>
    __device__ __forceinline__ void each(Use use) const // in the order of the plan
    {
        KIRA_UNROLL
        for (int m = 0; m < 4; ++m)
            if (slot[m] >= 0) use(x[m], weight[m]);
    }
};
// nearestOfAll(), with the reciprocals from the start
template<bool Tilted>
struct NearestOfAll
{
    Cell<float> cell;
    Vec<float>  inverse;
    __device__ __forceinline__ explicit NearestOfAll(const State& st) : cell(cellOf(st)), inverse{ 1.0f / cell.edge.x, 1.0f / cell.edge.y, 1.0f / cell.edge.z } {}
    __device__ __forceinline__ Vec<float> operator()(Vec<float> d) const
    {
        if (Tilted) return nearestOfAll(d, cell);
        return { fused(-nearestWhole(d.x * inverse.x), cell.edge.x, d.x), fused(-nearestWhole(d.y * inverse.y), cell.edge.y, d.y), fused(-nearestWhole(d.z * inverse.z), cell.edge.z, d.z) };
    }
};
// Where the images of a group are taken around: its bead of reference, or its centre in the last step
__device__ __forceinline__ const double* centreBefore(const PullDev& d, int64_t step, int g) { return pullRow(d, step - 1) + pullrow::centre(d.nCoords, g); }
__device__ __forceinline__ Vec<float> originOf(const PullDev& d, const State& st, int64_t step, int g, int at) // at: slot of the bead, -1 none
{
    if (at >= 0) return xyz(st.x[at]);
    const double* old = centreBefore(d, step, g);
    return { float(old[0]), float(old[1]), float(old[2]) };
}
// Sum of weight * mass * distance from the origin, over one chunk (0 for a group of a single bead). All threads of the block.
template<int Threads, bool Tilted>
__device__ __forceinline__ void sumOfChunk(const PullDev& d, const State& st, const Step& k, const int chunk)
{
    const PullChunk    c    = d.chunks[chunk];
    const int64_t      step = *st.epochStart + k.offset;
    const int          stop = c.first + c.count, at = c.origin >= 0 ? d.slots[c.origin] : -1;
    int                n    = c.first + int(threadIdx.x);
    float              sum[3] = {};
    FourBeads<Threads> four;
    four.slots(d, n, stop);
    const Vec<float> o = originOf(d, st, step, c.group, at);
    four.places(st);
    const NearestOfAll<Tilted> near(st); // it begins with the numbers of the box, so it comes behind everything that is on the way by now
    while (n < stop)
    {
        four.each([&](Vec<float> x, float weight) {
            const Vec<float> dx = near(x - o);
            sum[0] = fused(weight, dx.x, sum[0]), sum[1] = fused(weight, dx.y, sum[1]), sum[2] = fused(weight, dx.z, sum[2]);
        });
        n += 4 * Threads;
        if (n < stop) four.slots(d, n, stop), four.places(st);
    }
    double* to = d.sums + 4 * chunk;
    blockSum<3, Threads>(sum, [&](int n, float s) { to[n] = double(s); });
}
// One number (x, y or z) of the centre of a group, from the sums of its chunks: sumOf(n), n = 0 to the number of chunks of all groups. origin: the same number of the bead of reference
template<class Sums>
__device__ __forceinline__ double pullCentre(const PullGroupPlan& q, int from, int to, float origin, Sums sumOf)
{
    if (!q.centre) return 0.0;
    if (q.count == 1) return double(origin);
    double sum = 0.0;
    KIRA_ROLL
    for (int n = from; n < to; ++n) sum = sum + sumOf(n);
    return fused(q.scale, sum, double(origin));
}
__device__ __forceinline__ Vec<double> readSum(const PullDev& d, int chunk) { return { d.sums[4 * chunk], d.sums[4 * chunk + 1], d.sums[4 * chunk + 2] }; }

// Both kernels read everything that they need from memory first, all numbers of a kind together: a warp doesn't go on before the first number that it uses has arrived, and a launch as short
// as these waits longer for memory than it works.
template<bool Tilted>
__global__ void __launch_bounds__(kPullBlock) cylinderKernel(const State st, const Step k, const PullDev d)
{
    __shared__ CylinderShape<float> shape;
    __shared__ Vec<float>           place;
    __shared__ Vec<double>          chunk[kMaxPullChunks];
    const int                       t    = int(threadIdx.x);
    const PullChunk                 part = d.cylinderChunks[blockIdx.x];
    const int64_t                   step = *st.epochStart + k.offset;
    const int                       stop = part.first + part.count;
    int                             n    = part.first + t;
    FourBeads<kPullBlock>           four;
    PullCoordPlan                   c{};
    PullGroupPlan                   q{};
    int                             from = 0, to = 0, at = -1;
    Vec<float>                      origin{ 0.0f, 0.0f, 0.0f };
    Vec<double>                     sum{ 0.0, 0.0, 0.0 };
    four.slots(d, n, stop);
    if (t < d.nChunks) sum = readSum(d, t);
    if (t == 0) c = d.coords[part.owner], q = d.groups[part.group], from = d.chunkStart[part.group], to = d.chunkStart[part.group + 1], at = part.origin >= 0 ? d.slots[part.origin] : -1;
    four.places(st);
    if (t == 0) origin = originOf(d, st, step, part.group, at);
    const NearestOfAll<Tilted> near(st);
    if (t < d.nChunks) chunk[t] = sum;
    __syncthreads();
    if (t == 0)
    {
        bool              ok = true;
        const Vec<double> centre{ pullCentre(q, from, to, origin.x, [&](int m) { return chunk[m].x; }), pullCentre(q, from, to, origin.y, [&](int m) { return chunk[m].y; }),
                                  pullCentre(q, from, to, origin.z, [&](int m) { return chunk[m].z; }) };
        place = convert<float>(cylinderPlace(c, pullReference<false>(c, fused(double(step), d.dt, d.startTime), ok), centre));
        shape = { convert<float>(c.vec), d.cylinderInverse2 };
    }
    __syncthreads();
    CylinderSums<float> s;
    while (n < stop)
    {
        four.each([&](Vec<float> x, float weight) { addToCylinder(shape, near(x - place), weight, s); });
        n += 4 * kPullBlock;
        if (n < stop) four.slots(d, n, stop), four.places(st);
    }
    const float all[8] = { s.mass, s.axial, s.slope.x, s.slope.y, s.slope.z, s.slopeAxial.x, s.slopeAxial.y, s.slopeAxial.z };
    double*     out    = d.cylinderSums + 8 * int(blockIdx.x);
    blockSum<8, kPullBlock>(all, [&](int m, float v) { out[m] = double(v); });
}

// Coordinate t from the centres in sm.centre: its value, its force and the forces on its groups go to sm.result. writes: this block writes the row of the step
template<bool Tilted, bool Rare, bool Cylinders, class Shared>
__device__ __forceinline__ void pullOne(const State& st, const Step& k, const PullDev& d, Shared& sm, int t, int64_t step, const Cell<double>& cell, const Cell<float>& cellF, bool writes)
{
    const PullCoordPlan c = sm.coord[t];
    Vec<double>         of[6];
    KIRA_UNROLL
    for (int n = 0; n < 6; ++n) of[n] = n < c.groups ? sm.centre[c.group[n]] : Vec<double>{ 0.0, 0.0, 0.0 };
    CylinderSums<double> s;
    const double         time     = fused(double(step), d.dt, d.startTime);
    const bool           cylinder = Cylinders && c.geometry == int(PullGeometry::Cylinder);
    if constexpr (Cylinders)
        if (cylinder)
        {
            bool ok     = true;
            sm.place[t] = convert<float>(cylinderPlace(c, pullReference<Rare>(c, time, ok), of[1])), sm.shape[t] = { convert<float>(c.vec), d.cylinderInverse2 };
            const double* q = sm.cylinder[t];
            s = { q[0], q[1], { q[2], q[3], q[4] }, { q[5], q[6], q[7] } };
        }
    PullResult r;
    const bool ok = pullCoordinate<Tilted, Rare, Cylinders>(c, cell, cellF, time, of, s, k.energies || k.couple.pressure, r);
    sm.result[t]  = r;
    if constexpr (Cylinders)
        if (cylinder) sm.push[t] = cylinderPush<float>(r);
    if (!writes) return;
    if (!ok) atomicOr(&st.acc->flags, uint32_t(kGeometry));
    double* row = pullRow(d, step) + pullrow::coord(t);
    row[pullrow::kValue] = r.value, row[pullrow::kReference] = r.reference, row[pullrow::kForce] = r.force;
    row[pullrow::kD01] = r.d01.x, row[pullrow::kD01 + 1] = r.d01.y, row[pullrow::kD01 + 2] = r.d01.z;
    row[pullrow::kD23] = r.d23.x, row[pullrow::kD23 + 1] = r.d23.y, row[pullrow::kD23 + 2] = r.d23.z;
    row[pullrow::kD45] = r.d45.x, row[pullrow::kD45 + 1] = r.d45.y, row[pullrow::kD45 + 2] = r.d45.z;
    row[pullrow::kCylinder] = r.cylinder.x, row[pullrow::kCylinder + 1] = r.cylinder.y, row[pullrow::kCylinder + 2] = r.cylinder.z;
}
// One number of the force on group g, divided by the mass of the group; and that of its centre into the row
template<class Shared>
__device__ __forceinline__ float pullOnGroup(const PullDev& d, const Shared& sm, double scale, int g, int axis, int64_t step, bool writes)
{
    double f = 0.0;
    KIRA_ROLL
    for (int c = 0; c < d.nCoords; ++c)
    {
        const PullCoordPlan& p = sm.coord[c];
        KIRA_ROLL
        for (int n = p.geometry == int(PullGeometry::Cylinder) ? 1 : 0; n < p.groups; ++n)
            if (p.group[n] == g) f += (&sm.result[c].f[n].x)[axis];
    }
    if (writes)
    {
        double* row = pullRow(d, step);
        row[pullrow::centre(d.nCoords, g) + axis] = (&sm.centre[g].x)[axis];
        if (g == 0 && axis == 0) row[pullrow::kStep] = double(step);
    }
    return float(scale * f);
}
// Virial and energy, one thread for each number
template<class Shared>
__device__ __forceinline__ void pullSums(const State& st, const Step& k, const PullDev& d, const Shared& sm, int t)
{
    if (t >= 10 || !(k.energies || k.couple.pressure)) return;
    double s = 0.0;
    KIRA_ROLL
    for (int c = 0; c < d.nCoords; ++c) s += t < 9 ? sm.result[c].virial[t] : sm.result[c].energy;
    if (t < 9) addExactly(&st.acc->sums.virialPull[t], s);
    else if (k.energies) addExactly(&st.acc->energy[kEnPull], s);
}

struct PullBead // that a thread is at
{
    float4     f;
    Vec<float> x;
    int        slot, share, shares;
    PullShare  part; // the first one; most beads have no other
};
struct PullShared
{
    union // one after the other
    {
        struct
        {
            Vec<double> chunk[kMaxPullChunks];
            double      cylinder[kMaxPullChunks][8];
        } sum;
        PullResult result[kMaxPullCoords];
    };
    PullCoordPlan        coord[kMaxPullCoords];
    Vec<double>          centre[kMaxPullGroups];
    Vec<float>           force[kMaxPullGroups]; // of a group, divided by its mass
    Vec<float>           place[kMaxPullCoords]; // cylinders: where their distances start
    CylinderShape<float> shape[kMaxPullCoords];
    CylinderPush<float>  push[kMaxPullCoords];
    double               cylinder[kMaxPullCoords][8]; // sums of a whole one
    PullBead             first[kPullBlock];       // of each thread: read early, but kept out of the registers
};
// FP64 is slow on most cards, and a warp needs the same time for one thread that works with it and for 32 of them. So each number (axis) of the centre of a group (g) and of the force
// on it has a thread of its own, and so has each sum (moment) over the cylinder of a coordinate (owner).
template<bool Tilted, bool Rare>
__global__ void __launch_bounds__(kPullBlock, Rare ? 1 : 2) pullKernel(const State st, const Step k, const PullDev d)
{
    __shared__ PullShared sm;
    const int             t = int(threadIdx.x), g = t / 3, axis = t - 3 * g, owner = t >> 3, moment = t & 7;
    int                   i = int(blockIdx.x) * kPullBlock + t; // the bead of this thread, see the end
    // ---- the plan, the sums, the beads and the box
    const int64_t step = *st.epochStart + k.offset;
    PullGroupPlan q{};
    int           first = 0, last = 0, from = 0, stop = 0; // chunks of the group and of the cylinder
    float         origin = 0.0f;
    {
        PullBead      bead{ {}, {}, -1, 0, 0, {} };
        Vec<double>   chunk{ 0.0, 0.0, 0.0 };
        double        cylinder[8] = {};
        PullCoordPlan c{};
        int           at = -1;
        if (i < d.nTargets) bead.slot = d.targets[i], bead.share = d.shareStart[i], bead.shares = d.shareStart[i + 1];
        if (t < d.nChunks) chunk = readSum(d, t);
        if (g < d.nGroups) q = d.groups[g], first = d.chunkStart[g], last = d.chunkStart[g + 1];
        if (owner < d.nCoords) from = d.cylinderStart[owner], stop = d.cylinderStart[owner + 1];
        if (t < d.nCoords) c = d.coords[t];
        if (t < d.nCylinderChunks)
        {
            KIRA_UNROLL
            for (int n = 0; n < 8; ++n) cylinder[n] = d.cylinderSums[8 * t + n];
        }
        if (bead.slot >= 0) bead.f = st.f[bead.slot], bead.x = xyz(st.x[bead.slot]), bead.part = d.shares[bead.share];
        if (q.centre && !(q.count > 1 && d.previousCentre)) at = d.slots[q.count > 1 ? q.reference : q.first];
        if (at >= 0) origin = (&st.x[at].x)[axis];
        else if (q.centre) origin = float(centreBefore(d, step, g)[axis]);
        if (t < d.nChunks) sm.sum.chunk[t] = chunk;
        if (t < d.nCoords) sm.coord[t] = c;
        if (t < d.nCylinderChunks)
        {
            KIRA_UNROLL
            for (int n = 0; n < 8; ++n) sm.sum.cylinder[t][n] = cylinder[n];
        }
        if (bead.slot >= 0) sm.first[t] = bead;
    }
    const Cell<double>         cell = cellInDouble(st);
    const NearestOfAll<Tilted> near(st);
    __syncthreads();
    // ---- centres, and the sums of whole cylinders
    if (g < d.nGroups) (&sm.centre[g].x)[axis] = pullCentre(q, first, last, origin, [&](int n) { return (&sm.sum.chunk[n].x)[axis]; });
    if (from < stop)
    {
        double s = 0.0;
        KIRA_ROLL
        for (int n = from; n < stop; ++n) s += sm.sum.cylinder[n][moment];
        sm.cylinder[owner][moment] = s;
    }
    __syncthreads();
    // ---- coordinates
    if (t < d.nCoords) pullOne<Tilted, Rare, true>(st, k, d, sm, t, step, cell, near.cell, blockIdx.x == 0);
    __syncthreads();
    // ---- forces on the groups
    if (g < d.nGroups) (&sm.force[g].x)[axis] = pullOnGroup(d, sm, q.scale, g, axis, step, blockIdx.x == 0);
    if (blockIdx.x == 0) pullSums(st, k, d, sm, t);
    __syncthreads();
    // ---- forces on the beads
    for (bool first = true; i < d.nTargets; i += int(gridDim.x) * kPullBlock, first = false)
    {
        PullBead b;
        if (first) b = sm.first[t];
        else
        {
            b.slot = d.targets[i], b.share = d.shareStart[i], b.shares = d.shareStart[i + 1];
            b.f = st.f[b.slot], b.x = xyz(st.x[b.slot]), b.part = d.shares[b.share];
        }
        Vec<float> f = xyz(b.f);
        for (int n = b.share; n < b.shares; ++n)
        {
            const PullShare a = n == b.share ? b.part : d.shares[n];
            if (a.group >= 0) f = fused(a.weight, sm.force[a.group], f);
            else
            {
                const int c = -1 - a.group;
                f = f + cylinderForce(sm.shape[c], near(b.x - sm.place[c]), a.weight, sm.push[c]);
            }
        }
        st.f[b.slot] = make_float4(f.x, f.y, f.z, b.f.w); // every bead is in the list once, so nobody else is here
    }
}

// The same in the launch of the terms, for plans that ride. Each of the blocks that add up a chunk counts itself when its sum is in memory, and the last one goes on with the coordinates.
// No block waits for another one.
struct FewPulls
{
    union // one after the other
    {
        Vec<double> chunk[kFewPullChunks];
        PullResult  result[kFewPullCoords];
    };
    PullCoordPlan coord[kFewPullCoords];
    Vec<double>   centre[kFewPullGroups];
    int           last; // 1: this is the last block
};
template<int Threads, bool Tilted>
__device__ __forceinline__ void finishPull(const PullDev& d, const State& st, const Step& k)
{
    static_assert(Threads >= kFewPullChunks && Threads >= 3 * kFewPullGroups && Threads >= 10, "a thread for each chunk, for each number of a centre and for each sum");
    __shared__ FewPulls sm;
    const int           t = int(threadIdx.x), g = t / 3, axis = t - 3 * g;
    __syncthreads(); // its own sum is written
    if (t == 0)
    {
        __threadfence(); // for the others before the count goes up
        const int before = atomicAdd(d.done, 1);
        sm.last          = before == d.nChunks - 1;
        if (sm.last) atomicAdd(d.done, -d.nChunks); // for the next step
        __threadfence(); // and their sums before this block reads them
    }
    __syncthreads();
    if (!sm.last) return;
    // ---- the plan, the sums and the box, first everything on its way and then into shared memory
    const int64_t step = *st.epochStart + k.offset;
    PullGroupPlan q{};
    int           first = 0, last = 0;
    float         origin = 0.0f;
    {
        Vec<double>   chunk{ 0.0, 0.0, 0.0 };
        PullCoordPlan c{};
        int           at = -1;
        if (t < d.nChunks) chunk = readSum(d, t);
        if (g < d.nGroups) q = d.groups[g], first = d.chunkStart[g], last = d.chunkStart[g + 1];
        if (t < d.nCoords) c = d.coords[t];
        if (q.centre && !(q.count > 1 && d.previousCentre)) at = d.slots[q.count > 1 ? q.reference : q.first];
        if (at >= 0) origin = (&st.x[at].x)[axis];
        else if (q.centre) origin = float(centreBefore(d, step, g)[axis]);
        if (t < d.nChunks) sm.chunk[t] = chunk;
        if (t < d.nCoords) sm.coord[t] = c;
    }
    const Cell<double> cell  = cellInDouble(st);
    const Cell<float>  cellF = cellOf(st);
    __syncthreads();
    if (g < d.nGroups) (&sm.centre[g].x)[axis] = pullCentre(q, first, last, origin, [&](int n) { return (&sm.chunk[n].x)[axis]; });
    __syncthreads();
    if (t < d.nCoords) pullOne<Tilted, false, false>(st, k, d, sm, t, step, cell, cellF, true);
    __syncthreads();
    if (g < d.nGroups) (&d.force[g].x)[axis] = pullOnGroup(d, sm, q.scale, g, axis, step, true);
    pullSums(st, k, d, sm, t);
}
#endif // __CUDACC__

} // namespace kira
} // namespace v79
} // namespace gmx5x

#endif // GMX5X_KIRA_V79_PULL_CUH
