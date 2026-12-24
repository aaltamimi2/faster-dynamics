// AA-v3: the end of a step (KIRA). Kick with fNb + weight * mesh force, drift, SETTLE, LINCS, and fNb back to zero.
//
//   launch "coupled constraints"  only if the system has constraints outside of stars (aa_v3_lincs_general.cuh)
//   launch "update"               blocks of 128 threads: stars and free atoms | atoms of the coupled constraints | waters
//
// The update is the only one that writes positions and velocities and the only one that clears fNb. What a step has to sum up is known on the
// host (AaStepV3), so a plain step has a kernel without any sums. Kinetic energies and momenta go to the groups of the atoms: the items are
// sorted by group, and a block loops over the few groups it really has.
#ifndef GMX5X_AA_V3_UPDATE_CUH
#define GMX5X_AA_V3_UPDATE_CUH

#include "aa_v3_lincs_general.cuh"
#include "aa_v3_settle4.cuh"

namespace gmx5x
{
namespace aa
{
namespace v3
{

constexpr int kUpdateBlock = 128;

// First and last group of the solute atoms in a block.
struct AaBlockGroups
{
    uint8_t tcFirst = 255, tcLast = 0, comFirst = 255, comLast = 0;
    void    take(int tc, int com) // host
    {
        tcFirst = uint8_t(std::min<int>(tcFirst, tc)), tcLast = uint8_t(std::max<int>(tcLast, tc));
        comFirst = uint8_t(std::min<int>(comFirst, com)), comLast = uint8_t(std::max<int>(comLast, com));
    }
};

struct AaUpdatePlan
{
    AaConstraintPlan           constraints;
    AaWaterMotion              water{};
    std::vector<AaBlockGroups> groups;                          // [starBlocks + coupledBlocks]
    int                        starBlocks = 0, coupledBlocks = 0, waterBlocks = 0;
    int                        nWaters = 0, nSolute = 0;
    int blocks() const { return starBlocks + coupledBlocks + waterBlocks; }
};

inline AaUpdatePlan aaPlanUpdate(const AaSystem& s)
{
    AaUpdatePlan p;
    p.nWaters = s.nWaters, p.nSolute = s.nSolute;
    if (!(s.run.dt > 0.0)) throw std::runtime_error("AA-v3 update: the time step has to be positive");
    if (s.nWaters) p.water = aaWaterMotion(s.water, float(s.run.dt));
    p.constraints       = aaPlanConstraints(s);
    const auto& c       = p.constraints;
    const auto  blocks  = [](size_t n) { return int((n + kUpdateBlock - 1) / kUpdateBlock); };
    p.starBlocks        = blocks(c.stars.atoms.size());
    p.coupledBlocks     = blocks(c.coupledAtom.size());
    p.waterBlocks       = blocks(size_t(s.nWaters));
    p.groups.resize(size_t(p.starBlocks) + size_t(p.coupledBlocks));
    const auto take = [&](size_t block, int atom) {
        if (atom >= 0) p.groups[block].take(s.solTc[size_t(atom)], s.solCom[size_t(atom)]);
    };
    for (size_t k = 0; k < c.stars.atoms.size(); ++k)
        for (int a : { c.stars.atoms[k].x, c.stars.atoms[k].y, c.stars.atoms[k].z, c.stars.atoms[k].w, c.stars.more[k].x }) take(k / kUpdateBlock, a);
    for (size_t k = 0; k < c.coupledAtom.size(); ++k) take(size_t(p.starBlocks) + k / kUpdateBlock, c.coupledAtom[k]);
    return p;
}

constexpr AaLaunchInfo kUpdateLaunches[] = {
    // writes only buffers of its own, which the update reads
    { "coupled constraints", kBufSolX | kBufSolV | kBufSolFNb | kBufPot | kBufBox | kBufCouple, kBufAcc, 0, kEveryStep },
    { "update", kBufSolX | kBufSolV | kBufWatX | kBufWatV | kBufSolFNb | kBufWatFNb | kBufPot | kBufBox | kBufCouple, kBufAcc | kBufCouple,
      kBufSolX | kBufSolV | kBufWatX | kBufWatV | kBufSolFNb | kBufWatFNb, kEveryStep },
};

inline size_t aaUpdateDeviceBytes(const AaUpdatePlan& p)
{
    return aaConstraintDeviceBytes(p.constraints) + p.groups.size() * sizeof(AaBlockGroups) + size_t(p.nSolute) * sizeof(float);
}

#ifdef __CUDACC__
struct AaUpdateDev
{
    int                  nStars = 0, nCoupled = 0, starBlocks = 0, coupledBlocks = 0, nPme = 1;
    AaLincsView          stars{};                 // order, iterations, warning angle, star table
    AaWaterMotion        water{};
    float                dt = 0.0f, invdt = 0.0f;
    const AaBlockGroups* d_groups = nullptr;
    const float*         d_mass   = nullptr;      // [solute atoms]
    const int32_t*       d_coupledAtom = nullptr;
    const float4*        d_newX = nullptr;
    const float4*        d_newV = nullptr;
};

// What a thread has moved, for the sums of a full step.
struct AaMoved
{
    int    n = 0;                    // atoms
    float3 v[1 + c_starMaxArms];
    float  mass[1 + c_starMaxArms];
    int    tc[1 + c_starMaxArms], com[1 + c_starMaxArms];
    double virial[6] = {};
};

AA_D void aaKeepWarnings(AaAccumulatorsV3* __restrict__ acc, int warnings, bool finite, bool off)
{
    if (warnings) atomicAdd(&acc->base.constraintWarnings, warnings);
    if (!finite) aaRaiseNonFinite(&acc->base);
    if (off) atomicOr(&acc->base.overflowFlags, int(kFlagConstraint));
}
template<class Mesh>
AA_D float3 aaMeshOf(const Mesh& mesh, int atom, bool wanted) { return wanted ? mesh.solute(atom) : make_float3(0.0f, 0.0f, 0.0f); }
AA_D float3 aaKickOf(const float4& f, const float3& m, float w) { return make_float3(fmaf(w, m.x, f.x), fmaf(w, m.y, f.y), fmaf(w, m.z, f.z)); }

// An atom with its constrained partners, or a free atom.
template<bool Full, class Mesh>
AA_D void aaMoveStar(int item, const AaStepV3& k, float weight, const AaUpdateDev& U, const AaSoluteArrays& S, const AaGroupsDev& G, const Mesh& mesh, float3 box, float3 invBox,
                     const gmx5x::CouplingState* __restrict__ cs, AaAccumulatorsV3* __restrict__ acc, AaMoved& moved)
{
    constexpr int nAt = 1 + c_starMaxArms;
    const AaStar  s   = aaLoadStar(U.stars, item);
    const bool    twice = Full && k.energies && weight != 1.0f;
    float3        x0[nAt], v0[nAt], f[nAt], m[nAt];
    float         im[nAt], q[nAt], lambda[nAt];
#    pragma unroll
    for (int a = 0; a < nAt; ++a)
    {
        x0[a] = v0[a] = f[a] = m[a] = make_float3(0.0f, 0.0f, 0.0f);
        im[a] = q[a] = 0.0f, lambda[a] = 1.0f;
        if (a <= s.n)
        {
            const int    g  = s.atom[a];
            const float4 xq = S.xq[g], vm = S.vm[g];
            f[a]  = aaXyz(S.fNb[g]);
            m[a]  = aaMeshOf(mesh, g, weight != 0.0f || twice);
            x0[a] = aaXyz(xq), q[a] = xq.w, v0[a] = aaXyz(vm), im[a] = vm.w;
            S.fNb[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (Full)
            {
                moved.tc[a]  = G.d_tc ? G.d_tc[g] : 0;
                moved.com[a] = G.d_com ? G.d_com[g] : 0;
                if (k.scaleV) lambda[a] = cs->lambda[moved.tc[a]];
            }
        }
    }
    float3 xp[nAt], v[nAt], rc[c_starMaxArms];
    float  lagrange[c_starMaxArms];
    int    warnings = 0;
    for (int pass = twice ? 0 : 1; pass < 2; ++pass) // pass 0: only the virial, with the plain mesh force
    {
        const float w = pass ? weight : 1.0f;
#    pragma unroll
        for (int a = 0; a < nAt; ++a)
        {
            xp[a] = x0[a], v[a] = v0[a];
            if (a <= s.n) aaLeapFrogAtom(xp[a], v[a], aaKickOf(make_float4(f[a].x, f[a].y, f[a].z, 0.0f), m[a], w), im[a], U.dt, lambda[a], Full && k.scaleV);
        }
        warnings = aaStarLincs(s, U.stars.order, U.stars.iter, U.stars.warnFac, U.invdt, box, invBox, x0, xp, v, im, rc, lagrange);
        if (Full && k.energies && (pass == 0 || !twice))
        {
            double sum[6] = {};
            aaStarVirial(s, rc, lagrange, sum); // xx, xy, xz, yy, yz, zz
            const double scale = double(0.5F / (U.dt * U.dt));
            moved.virial[0] = scale * sum[0], moved.virial[1] = scale * sum[3], moved.virial[2] = scale * sum[5];
            moved.virial[3] = scale * sum[1], moved.virial[4] = scale * sum[2], moved.virial[5] = scale * sum[4];
        }
    }
    bool finite = true, off = false;
#    pragma unroll
    for (int a = 0; a < nAt; ++a)
    {
        if (a <= s.n)
        {
            const int g = s.atom[a];
            finite      = finite && aaFinite3(xp[a]) && aaFinite3(v[a]);
            S.xq[g]     = make_float4(xp[a].x, xp[a].y, xp[a].z, q[a]);
            S.vm[g]     = make_float4(v[a].x, v[a].y, v[a].z, im[a]);
            if (Full)
            {
                moved.v[a] = v[a], moved.mass[a] = U.d_mass[g];
                if (a > 0) off = off || aaConstraintOff(xp[0], xp[a], s.len[a - 1], box, invBox);
            }
        }
    }
    if (Full) moved.n = s.n + 1;
    aaKeepWarnings(acc, warnings, finite, off);
}

// An atom whose new place the launch in front has found.
template<bool Full>
AA_D void aaMoveCoupled(int item, const AaUpdateDev& U, const AaSoluteArrays& S, const AaGroupsDev& G, AaAccumulatorsV3* __restrict__ acc, AaMoved& moved)
{
    const int    g = U.d_coupledAtom[item];
    const float4 x = U.d_newX[item], v = U.d_newV[item];
    S.xq[g] = x, S.vm[g] = v;
    S.fNb[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (Full)
    {
        moved.n = 1, moved.v[0] = aaXyz(v), moved.mass[0] = U.d_mass[g];
        moved.tc[0] = G.d_tc ? G.d_tc[g] : 0, moved.com[0] = G.d_com ? G.d_com[g] : 0;
    }
    aaKeepWarnings(acc, 0, aaFinite3(aaXyz(x)) && aaFinite3(aaXyz(v)), false);
}

template<bool Full, class Mesh>
AA_D void aaMoveOneWater(int w, const AaStepV3& k, float weight, const AaUpdateDev& U, const AaWaterArrays& W, const AaGroupsDev& G, const Mesh& mesh, float3 box, float3 invBox,
                         const gmx5x::CouplingState* __restrict__ cs, AaAccumulatorsV3* __restrict__ acc, AaMoved& moved)
{
    const bool   twice = Full && k.energies && weight != 1.0f;
    const float4 xO = W.wO[w], xH1 = W.wH1[w], xH2 = W.wH2[w], zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 fO = W.fNbO[w], fH1 = W.fNbH1[w], fH2 = W.fNbH2[w];
    float3       x[3] = { aaXyz(xO), aaXyz(xH1), aaXyz(xH2) }, v[3] = { aaXyz(W.vO[w]), aaXyz(W.vH1[w]), aaXyz(W.vH2[w]) };
    float3       m[3] = { aaXyz(zero), aaXyz(zero), aaXyz(zero) };
    if (weight != 0.0f || twice) mesh.water(w, m);
    W.fNbO[w] = W.fNbH1[w] = W.fNbH2[w] = zero;
    const float  lambda = Full && k.scaleV ? cs->lambda[G.waterTc] : 1.0f;
    const float3 f[3]   = { aaKickOf(fO, m[0], weight), aaKickOf(fH1, m[1], weight), aaKickOf(fH2, m[2], weight) };
    double       unused[6];
    bool         warned;
    if (twice)
    {
        const float3 plain[3] = { aaKickOf(fO, m[0], 1.0f), aaKickOf(fH1, m[1], 1.0f), aaKickOf(fH2, m[2], 1.0f) };
        float3       y[3] = { x[0], x[1], x[2] }, u[3] = { v[0], v[1], v[2] };
        aaMoveWater<true>(U.water, box, invBox, lambda, k.scaleV, y, u, plain, moved.virial);
    }
    if (Full && k.energies && !twice) warned = aaMoveWater<true>(U.water, box, invBox, lambda, k.scaleV, x, v, f, moved.virial);
    else warned = aaMoveWater<false>(U.water, box, invBox, lambda, Full && k.scaleV, x, v, f, unused);
    W.wO[w]  = make_float4(x[0].x, x[0].y, x[0].z, xO.w);
    W.wH1[w] = make_float4(x[1].x, x[1].y, x[1].z, xH1.w);
    W.wH2[w] = make_float4(x[2].x, x[2].y, x[2].z, xH2.w);
    W.vO[w]  = make_float4(v[0].x, v[0].y, v[0].z, 0.0f);
    W.vH1[w] = make_float4(v[1].x, v[1].y, v[1].z, 0.0f);
    W.vH2[w] = make_float4(v[2].x, v[2].y, v[2].z, 0.0f);
    if (Full)
    {
        moved.n = 3;
#    pragma unroll
        for (int a = 0; a < 3; ++a) moved.v[a] = v[a], moved.mass[a] = a ? U.water.settle.mH : U.water.settle.mO, moved.tc[a] = G.waterTc, moved.com[a] = G.waterCom;
    }
    aaKeepWarnings(acc, warned, aaWaterFinite(x, v), Full && aaWaterOff(U.water, x));
}

template<bool Full, class Mesh>
__global__ void __launch_bounds__(kUpdateBlock) aaUpdateV3Kernel(const AaStepV3 k, const AaUpdateDev U, const AaWaterArrays W, const AaSoluteArrays S, const AaGroupsDev G, const Mesh mesh,
                                                                 const AaBoxState* __restrict__ d_box, gmx5x::CouplingState* __restrict__ cs, AaAccumulatorsV3* __restrict__ acc)
{
    const float3 box = d_box->box, invBox = d_box->invBox;
    const float  weight = k.mesh ? k.meshWeight : 0.0f;
    const int    block = blockIdx.x, coupled = block - U.starBlocks, water = coupled - U.coupledBlocks;
    AaMoved      moved;
    if (coupled < 0)
    {
        const int item = block * kUpdateBlock + threadIdx.x;
        if (item < U.nStars) aaMoveStar<Full>(item, k, weight, U, S, G, mesh, box, invBox, cs, acc, moved);
    }
    else if (water < 0)
    {
        const int item = coupled * kUpdateBlock + threadIdx.x;
        if (item < U.nCoupled) aaMoveCoupled<Full>(item, U, S, G, acc, moved);
    }
    else
    {
        const int w = water * kUpdateBlock + threadIdx.x;
        if (w < W.nWaters) aaMoveOneWater<Full>(w, k, weight, U, W, G, mesh, box, invBox, cs, acc, moved);
    }
    if (Full)
    {
        AaBlockGroups g;
        if (water < 0) g = U.d_groups[block];
        else g.tcFirst = g.tcLast = uint8_t(G.waterTc), g.comFirst = g.comLast = uint8_t(G.waterCom);
        if (k.energies)
        {
            aaBlockReduce<6, kUpdateBlock>(moved.virial, [&](int n, double sum) { aaAtomicAddDouble(&acc->base.virialConstraint[n], sum); });
            __syncthreads();
        }
        for (int group = g.tcFirst; k.kinetic && group <= g.tcLast; ++group)
        {
            double sum[6] = {};
            for (int a = 0; a < moved.n; ++a)
            {
                if (moved.tc[a] != group) continue;
                const double h = 0.5 * double(moved.mass[a]), x = moved.v[a].x, y = moved.v[a].y, z = moved.v[a].z;
                sum[0] += h * x * x, sum[1] += h * y * y, sum[2] += h * z * z, sum[3] += h * x * y, sum[4] += h * x * z, sum[5] += h * y * z;
            }
            aaBlockReduce<6, kUpdateBlock>(sum, [&](int n, double all) { aaAtomicAddDouble(&cs->ekinAccum[group][n], all); });
            __syncthreads();
        }
        for (int group = g.comFirst; k.stopCom && group <= g.comLast && group < kMaxComGroups; ++group)
        {
            double sum[4] = {};
            for (int a = 0; a < moved.n; ++a)
            {
                if (moved.com[a] != group) continue;
                const double h = double(moved.mass[a]);
                sum[0] += h * moved.v[a].x, sum[1] += h * moved.v[a].y, sum[2] += h * moved.v[a].z, sum[3] += h;
            }
            aaBlockReduce<4, kUpdateBlock>(sum, [&](int n, double all) { aaAtomicAddDouble(&acc->com[group][n], all); });
            __syncthreads();
        }
    }
    if (block == 0 && threadIdx.x == 0)
    {
        const int64_t step = cs->currentStep;
        // a captured graph played at the wrong step would give the mesh force a wrong weight
        if (U.nPme > 1 && weight != (step % U.nPme ? 0.0f : float(U.nPme))) atomicOr(&acc->base.overflowFlags, int(kFlagPmePhase));
        if (!k.tail()) cs->currentStep = step + 1;
    }
}

class AaUpdate
{
public:
    AaUpdate() = default;
    AaUpdate(const AaUpdate&) = delete;
    AaUpdate& operator=(const AaUpdate&) = delete;
    ~AaUpdate() { release(); }

    // Everything the update will ever need. Waits for its copies; the pointers never change afterwards. Throws.
    void allocate(const AaSystem& s, const AaCard& card)
    {
        release();
        plan_ = aaPlanUpdate(s);
        const AaConstraintPlan& c = plan_.constraints;
        if (!c.patches.empty() && card.sharedBytes && card.sharedBytes < sizeof(AaPatchShared) + 1024) throw std::runtime_error("AA-v3 update: this card has too little shared memory for coupled constraints");
        const float dt = float(s.run.dt);
        U_.nStars = int(c.stars.atoms.size()), U_.nCoupled = int(c.coupledAtom.size());
        U_.starBlocks = plan_.starBlocks, U_.coupledBlocks = plan_.coupledBlocks;
        U_.water = plan_.water, U_.dt = dt, U_.invdt = 1.0f / dt, U_.nPme = s.run.nPme;
        U_.stars.order = s.run.lincsOrder, U_.stars.iter = s.run.lincsIter, U_.stars.warnFac = aaLincsWarnFac(s.run.lincsWarnAngle);
        U_.stars.nStars    = U_.nStars;
        U_.stars.starAtoms = put(c.stars.atoms), U_.stars.starMore = put(c.stars.more), U_.stars.starLen = put(c.stars.len), U_.stars.starMu = put(c.stars.mu);
        U_.d_groups = put(plan_.groups), U_.d_mass = put(s.solMass);
        if (!c.patches.empty())
        {
            P_.nPatches = int(c.patches.size()), P_.order = s.run.lincsOrder, P_.iter = s.run.lincsIter, P_.triangles = c.triangles;
            P_.warnFac = U_.stars.warnFac, P_.dt = dt, P_.invdt = U_.invdt;
            P_.d_head = put(c.patches), P_.d_cons = put(c.cons), P_.d_atom = put(c.atoms);
            P_.d_newX = room<float4>(c.coupledAtom.size()), P_.d_newV = room<float4>(c.coupledAtom.size());
            U_.d_coupledAtom = put(c.coupledAtom), U_.d_newX = P_.d_newX, U_.d_newV = P_.d_newV;
        }
    }
    void release()
    {
        for (void* p : owned_) cudaFree(p);
        owned_.clear();
        U_ = AaUpdateDev{}, P_ = AaPatchDev{}, plan_ = AaUpdatePlan{}, bytes_ = 0;
    }

    bool                hasCoupled() const { return P_.nPatches > 0; }
    size_t              deviceBytes() const { return bytes_; }
    const AaUpdatePlan& plan() const { return plan_; }

    // In front of enqueue() in every step if hasCoupled()
    template<class Mesh>
    void enqueueCoupled(const AaStepV3& k, const AaWaterArrays&, const AaSoluteArrays& S, const AaGroupsDev& groups, const Mesh& mesh, const AaBoxState* d_box, gmx5x::CouplingState* d_state,
                        AaAccumulatorsV3* d_acc, cudaStream_t stream) const
    {
        if (!P_.nPatches) return;
        if (k.energies || k.scaleV || k.tail()) aaCoupledConstraintsKernel<true, Mesh><<<P_.nPatches, kPatchBlock, 0, stream>>>(k, P_, S, groups, mesh, d_box, d_state, d_acc);
        else aaCoupledConstraintsKernel<false, Mesh><<<P_.nPatches, kPatchBlock, 0, stream>>>(k, P_, S, groups, mesh, d_box, d_state, d_acc);
        check(cudaGetLastError());
    }
    template<class Mesh>
    void enqueue(const AaStepV3& k, const AaWaterArrays& W, const AaSoluteArrays& S, const AaGroupsDev& groups, const Mesh& mesh, const AaBoxState* d_box, gmx5x::CouplingState* d_state,
                 AaAccumulatorsV3* d_acc, cudaStream_t stream) const
    {
        const int blocks = plan_.blocks();
        if (k.scaleV || k.tail()) aaUpdateV3Kernel<true, Mesh><<<blocks, kUpdateBlock, 0, stream>>>(k, U_, W, S, groups, mesh, d_box, d_state, d_acc);
        else aaUpdateV3Kernel<false, Mesh><<<blocks, kUpdateBlock, 0, stream>>>(k, U_, W, S, groups, mesh, d_box, d_state, d_acc);
        check(cudaGetLastError());
    }

private:
    static void check(cudaError_t e)
    {
        if (e != cudaSuccess) throw std::runtime_error(std::string("AA-v3 update: ") + cudaGetErrorString(e));
    }
    template<class T>
    T* room(size_t n)
    {
        void* d = nullptr;
        check(cudaMalloc(&d, std::max<size_t>(1, n) * sizeof(T)));
        owned_.push_back(d), bytes_ += n * sizeof(T);
        return static_cast<T*>(d);
    }
    template<class T>
    const T* put(const std::vector<T>& h)
    {
        T* d = room<T>(h.size());
        if (!h.empty()) check(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
        return d;
    }

    AaUpdatePlan       plan_;
    AaUpdateDev        U_{};
    AaPatchDev         P_{};
    std::vector<void*> owned_;
    size_t             bytes_ = 0;
};
#endif // __CUDACC__

} // namespace v3
} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V3_UPDATE_CUH
