// CG-V79.2: the forces between few charges with Ewald's sum, each pair calculated once (ORION)
//
// Small work for the launch of the bonded terms (moreKernel in orion_v79_loop.cuh), on steps without energies; the excluded pairs come in the same pieces. directKernel in atlas_v79_nb.cuh, which steps
// with energies use, calculates every pair twice, once for each partner.
//
// The charges stand in rows of 32. A warp has a row in its lanes, and the lanes of a second row go round: in every step each lane has another partner, which then moves on to the next lane together
// with the force on it. Row a meets itself (16 steps) and the rows a + 1, a + 2 ... behind it, counted around, up to half way (32 steps each). With an even number of rows the last ones meet from both
// sides, with 16 steps each. So every row has 16 steps for each row that there is, and every pair comes once.
//
// 4 perRow warps share the steps of a row evenly. Each of them rounds what it adds to a force to the grid of all forces: the last bits depend on perRow, which only the number of charges decides.
#ifndef GMX5X_ORION_V79_HALF_CUH
#define GMX5X_ORION_V79_HALF_CUH

#include "atlas_v79_nb.cuh"
#include "solis_v79_sums.cuh"

namespace gmx5x
{
namespace v79
{
namespace nb
{
template<int M = Force> // Force, or with the virial as in atlas_v79_nb.cuh: Planar or Virial
struct HalfWork
{
    static_assert(ewald::ChargeSums::kThreads == kPiece && Force == 0 && Planar == 1 && Virial == 2 && M >= 0 && M <= 2, "no energies here; the loop uses these numbers");
    DirectArgs   d{}; // but for split, which is not used
    ExcludedArgs x{};
    int          rows = 0, perRow = 1, excluded = 0; // of 32 charges; pieces for a row; pieces for the excluded pairs
    ewald::ChargeSums sums{};                        // set: the forces of the pairs go there, not to the beads, see shareSums()

    static constexpr int kPieceWarps = kPiece / 32, kMostPerRow = 8;
    // A warp should have eight steps or more: it has to fetch its own charges and those of the other row first
    static int piecesFor(int rows) { return std::max(1, std::min(kMostPerRow, 16 * rows / (8 * kPieceWarps))); }
    void       prepare(const DirectArgs& direct, const ExcludedArgs& pairs, int wish = 0) // wish: pieces for a row, 0: as usual
    {
        d = direct, x = pairs, rows = (d.n + 31) / 32, perRow = wish > 0 ? wish : piecesFor(rows), excluded = (x.n + kPiece - 1) / kPiece;
    }
    // Into so many parts at most falls the force on one of n charges, each rounded by itself: one for each warp of its own row; as a partner one for each row that comes by, and one more for each place
    // where two warps share such a row
    static int partsFor(int n, int wish = 0)
    {
        const int rows = (n + 31) / 32;
        return 2 * kPieceWarps * (wish > 0 ? wish : piecesFor(rows)) + rows / 2 + 1;
    }

    __host__ __device__ int         blocks() const { return rows * perRow + excluded; }
    __host__ __device__ int         adding() const { return rows * perRow; } // pieces that add to the sums
    __host__ __device__ std::size_t shared() const { return 0; }
    __device__ __forceinline__ void run(int piece) const // in a block of kPiece threads
    {
        run(piece, static_cast<int>(threadIdx.x));
        if (sums.d_sum && piece < adding()) sums.finish(adding(), d.of.f);
    }
    __device__ __forceinline__ void run(const int piece, const int thread) const // the pieces don't wait for each other
    {
        const int pieces = rows * perRow;
        if (piece >= pieces) return excludedPart<M, Ewald>(x, (piece - pieces) * kPiece + thread);
        const Args& k = d.of;
        const int   lane = thread & 31, row = piece / perRow, part = (piece - row * perRow) * kPieceWarps + (thread >> 5), warps = perRow * kPieceWarps, next = (lane + 1) & 31;
        const int   end = 16 * rows * (part + 1) / warps, i = 32 * row + lane;
        int         u   = 16 * rows * part / warps; // the first step of this warp
        const auto  point = [&](int at) { return at < d.n ? __ldg(sums.d_point + at) : make_uint4(0u, 0u, 0u, 0u); }; // position and charge
        const int   me = i < d.n ? 0 : -1;
        const float3 step = make_float3(static_cast<float>(k.box[0]) * 0x1p-32f, static_cast<float>(k.box[1]) * 0x1p-32f, static_cast<float>(k.box[2]) * 0x1p-32f);
        const uint4  a    = point(i);
        const float  qa   = __fmul_rn(sums.pairUnit, __uint_as_float(a.w)); // as in Args::charge
        Vec          f{ 0.0f, 0.0f, 0.0f };
        Sums<M>      q;
        const auto   add = [&](int at, const Vec& v) {
            if (at >= d.n) return;
            if (sums.d_sum) return sums.add(at, v.x, v.y, v.z);
            float4* to = k.f + __ldg(k.own + at);
            atomicAdd(&to->x, onGrid(v.x)), atomicAdd(&to->y, onGrid(v.y)), atomicAdd(&to->z, onGrid(v.z));
        };
        struct Visit // of the row that the steps from u on meet
        {
            int      other, till, first;
            uint4    b;
            uint32_t out;
        };
        const auto visit = [&](const int u) {
            Visit     v;
            const int away = u < 16 ? 0 : 1 + ((u - 16) >> 5); // this row meets the one so many rows behind it
            v.other = row + away < rows ? row + away : row + away - rows, v.till = min(end, 16 + 32 * away);
            const int turn = u < 16 ? u + 1 : ((u - 16) & 31) + (2 * away == rows && row >= away ? 1 : 0); // lane l has partner l + turn. The upper half begins one further: both rows meet like this
            v.first = (lane + turn) & 31;
            const bool there = u < end;
            v.b   = there ? point(32 * v.other + v.first) : make_uint4(0u, 0u, 0u, 0u);
            v.out = there && me >= 0 ? __ldg(d.mask + static_cast<std::size_t>(v.other) * static_cast<std::size_t>(d.n) + i) : ~0u; // bit l: no pair with charge l of the other row. The table is the same both ways
            return v;
        };
        const auto endOf = [&](const int u) { return min(end, u < 16 ? 16 : 16 + 32 * (1 + ((u - 16) >> 5))); };
        Visit      now = visit(u), then = visit(endOf(u)); // the reads for the next row are on their way while the warp works on this one
        while (u < end)
        {
            const int  other = now.other, till = now.till;
            int        at    = 0;
            const int  first = now.first;
            uint4      b     = now.b;
            float      qb    = __fmul_rn(sums.pairUnit, __uint_as_float(b.w));
            uint32_t   out   = now.out;
            Vec        g{ 0.0f, 0.0f, 0.0f }; // the force on the partner that is here now
            out = (out >> first) | (out << ((32 - first) & 31));
            const int  steps = till - u;
            for (int s = 0;; ++s)
            {
                const float du = __int2float_rn(static_cast<int>(a.x - b.x)), dv = __int2float_rn(static_cast<int>(a.y - b.y)), dw = __int2float_rn(static_cast<int>(a.z - b.z));
                const float dx = __fmul_rn(__fmaf_rn(k.tilt.xz, dw, __fmaf_rn(k.tilt.xy, dv, du)), step.x), dy = __fmul_rn(__fmaf_rn(k.tilt.yz, dw, dv), step.y), dz = __fmul_rn(dw, step.z);
                const float r2 = __fmaf_rn(dz, dz, __fmaf_rn(dy, dy, __fmul_rn(dx, dx))), ri = rsqrtFtz(r2), u3 = __fmul_rn(__fmul_rn(ri, ri), ri);
                const float all = __fmul_rn(__fmul_rn(qa, qb), __fsub_rn(u3, smoothForce(k.e, r2)));
                const float fs = r2 < k.e.rc2 && (out & 1u) == 0u ? all : 0.0f, back = u + s == 15 ? 0.0f : -fs; // 16 lanes apart in the row itself: both of them have this pair
                f.x = __fmaf_rn(dx, fs, f.x), f.y = __fmaf_rn(dy, fs, f.y), f.z = __fmaf_rn(dz, fs, f.z);
                g.x = __fmaf_rn(dx, back, g.x), g.y = __fmaf_rn(dy, back, g.y), g.z = __fmaf_rn(dz, back, g.z);
                if constexpr (M != Force)
                {
                    const float both = __fsub_rn(fs, back); // what the pair does to its two beads: counted twice, as in the other kernels
                    if constexpr (M == Planar) q.v[0] = __fmaf_rn(r2, both, q.v[0]), q.v[1] = __fmaf_rn(__fmul_rn(dz, dz), both, q.v[1]);
                    else
                    {
                        const float ax = __fmul_rn(dx, both), ay = __fmul_rn(dy, both), az = __fmul_rn(dz, both);
                        q.v[0] = __fmaf_rn(dx, ax, q.v[0]), q.v[1] = __fmaf_rn(dy, ay, q.v[1]), q.v[2] = __fmaf_rn(dz, az, q.v[2]);
                        q.v[3] = __fmaf_rn(dx, ay, q.v[3]), q.v[4] = __fmaf_rn(dx, az, q.v[4]), q.v[5] = __fmaf_rn(dy, az, q.v[5]);
                    }
                }
                if (s + 1 == steps) break;
                b.x = __shfl_sync(~0u, b.x, next), b.y = __shfl_sync(~0u, b.y, next), b.z = __shfl_sync(~0u, b.z, next), qb = __shfl_sync(~0u, qb, next);
                g.x = __shfl_sync(~0u, g.x, next), g.y = __shfl_sync(~0u, g.y, next), g.z = __shfl_sync(~0u, g.z, next);
                out >>= 1;
            }
            at = 32 * other + ((first + steps - 1) & 31);
            add(at, g);
            u = till, now = then;
            if (u < end) then = visit(endOf(u));
        }
        add(i, f);
        if (!(fabsf(f.x + f.y + f.z) < 3.0e38f)) atomicOr(k.flags, static_cast<uint32_t>(kNonFinite));
        if constexpr (M != Force)
        {
            if constexpr (M == Planar) q.v[0] = __fsub_rn(q.v[0], q.v[1]); // xx + yy, and zz
            constexpr int terms = M == Planar ? 2 : 6;
#pragma unroll
            for (int c = 0; c < terms; ++c)
            {
                const double z = exactWarpSum(q.v[c]);
                if (lane == 0) addExactly(k.vir6 + (M == Planar ? 2 * c : c), -0.25 * z);
            }
        }
    }
};
} // namespace nb
} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_HALF_CUH
