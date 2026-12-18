// CUDA implementation of the opt-in single-rank GROMACS mdrun path.
#include "astra_md_gpu.hpp"
#include "astra_device_list.cuh"
#include "astra_step.cuh"
#ifdef GMX5X_CHECK_ALL_PAIRS
#    include "astra_pair_audit.cuh"
#    include <cstdlib>
#    include <cstring>
#endif
#ifdef GMX5X_ROLLING
#    include "astra_roll_schedule.hpp"
#endif
#include "astra_ref_kernels.cuh"
#ifdef GMX5X_LIST_V14
#    include "astra_group_nb.cuh"
#endif
#if defined(GMX5X_LIST_V5) || defined(GMX5X_LIST_V9)
#    include "astra_compact_nb.cuh"
#endif
#ifdef GMX5X_SHORT_ROWS
#    include "neon_i16_nb.cuh"
#    ifdef GMX5X_SHORT_PRUNE
#        include "opus_short_prune.cuh"
#        ifdef GMX5X_INITIAL_MASK
#            include "opus_initial_prune.cuh"
#        endif
#    endif
#endif

#ifdef GMX5X_OPUS_NB
#include "opus_nonbonded.cuh"
#endif
#ifdef GMX5X_OPUS_BONDED
#include "opus_bonded.cuh"
#endif
#ifdef GMX5X_EWALD
#include "astra_ewald.cuh"
#include "neon_ewald_plan.cuh"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace gmx5x
{
namespace engine
{
#ifdef GMX5X_OPUS_BONDED
namespace bonded = ::gmx5x;
#else
namespace bonded = ::gmx5x::ref;
#endif
#ifdef GMX5X_OPUS_NB
namespace nonbonded = ::gmx5x;
#else
namespace nonbonded = ::gmx5x::ref;
#endif
constexpr int kRing=128;
#ifdef GMX5X_EWALD
constexpr int kAccumulatorCount=19;
#else
constexpr int kAccumulatorCount=18;
#endif
#ifdef GMX5X_SHORT_ROWS
#ifdef GMX5X_PREDICT_PRUNE
// A clipped ballistic center is used only to decide list membership.
// Displacing either endpoint by < (Rinner-rc)/2 gives a strict triangle
// bound: no pair already inside rc is lost by this centering operation.
// Future contacts, as for an ordinary buffered Verlet list, are statistical.
// No change to force coordinates, integration, outer list or TPR settings.
__global__ void centerPrune(int n,const float4* __restrict__ x,const float4* __restrict__ v,
                             float4* __restrict__ center,float tau,float cap,int* failure)
{
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n) return;
    const float4 a=x[i],b=v[i];
    const float v2=b.x*b.x+b.y*b.y+b.z*b.z;
    if(!isfinite(v2)) atomicOr(failure,2);
    const float dt=v2*tau*tau<=cap*cap ? tau : cap*rsqrtf(v2);
    center[i]=make_float4(a.x+b.x*dt,a.y+b.y*dt,a.z+b.z*dt,a.w);
}
#endif
#if defined(GMX5X_SHORT_GHOST) && !defined(GMX5X_EWALD)
// Shorter non-owning ghost spans. Both producers check every stored
// offset, mark DeltaOverflow and replace out-of-range entries by zero.
constexpr int kPad=12288;
#else
constexpr int kPad=16384;
#endif
#ifndef GMX5X_SHORT_PRUNE
// Isolate I16 force and coordinate packing changes before switching the
// producer. The production producer can emit these offsets directly.
__global__ void compressRows(CgStep s,short* __restrict__ deltas,unsigned char* __restrict__ water)
{
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    const int group=id/32,lane=id%32,i=id/4,n=s.nAtoms;
    const int end=i<n?s.ends[i]-i*s.rowCapacity:0;
    bool pure=i<n && s.waterType>=0 && s.waterType<16;
    const int base=group*8*s.rowCapacity+lane;
    int bad=0;
    for(int k=id&3,pos=base;k<end;k+=4,pos+=32)
    {
        const unsigned c=s.codes[pos];
        int d=int(c&131071)-i;
        d=d>n/2?d-n:(d<-n/2?d+n:d);
        if(!d || abs(d)>kPad) { bad=1;d=0; }
        pure&=((c>>17)&255)==unsigned(17*s.waterType);
        deltas[pos]=short(d);
    }
    const unsigned same=__all_sync(0xffffffffU,pure);
    if(bad) atomicOr(s.failure,16);
    if(lane==0 && i<n)water[group]=same;
}
#endif
#endif
inline void gpu(cudaError_t code)
{
    if(code!=cudaSuccess)
        throw std::runtime_error(std::string("gmx5x CUDA: ")+cudaGetErrorString(code));
}
inline void need(bool ok,const char* what)
{
    if(!ok) throw std::runtime_error(what);
}

struct Stream
{
    cudaStream_t s = nullptr;
    Stream() { gpu(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking)); }
    ~Stream() { (void)cudaStreamDestroy(s); }
};

#ifdef GMX5X_LIST_V12
struct Dependency
{
    cudaEvent_t event=nullptr;
    Dependency() { gpu(cudaEventCreateWithFlags(&event,cudaEventDisableTiming)); }
    ~Dependency() { (void)cudaEventDestroy(event); }
    void record(cudaStream_t src) { gpu(cudaEventRecord(event,src)); }
    void wait(cudaStream_t dest) { gpu(cudaStreamWaitEvent(dest,event,0)); }
};
#endif

struct Memory
{
    std::vector<void*> device,pinned;
    Memory() { device.reserve(32); pinned.reserve(8); }
    ~Memory()
    {
        for(void* ptr : device) (void)cudaFree(ptr);
        for(void* ptr : pinned) (void)cudaFreeHost(ptr);
    }
    template<typename T>
    T* array(std::size_t n,const void* src=nullptr)
    {
        if(!n) return nullptr;
        T* ptr=nullptr;
        gpu(cudaMalloc(&ptr,n*sizeof(T)));
        device.push_back(ptr);
        if(src) gpu(cudaMemcpy(ptr,src,n*sizeof(T),cudaMemcpyHostToDevice));
        else gpu(cudaMemset(ptr,0,n*sizeof(T)));
        return ptr;
    }
    template<typename T>
    T* host(std::size_t n)
    {
        T* ptr=nullptr;
        gpu(cudaMallocHost(&ptr,n*sizeof(T)));
        pinned.push_back(ptr);
        return ptr;
    }
};

// Filled on the stream after all the steps of the current batch retire.
struct Status
{
    int listFailure, forceFailure, nSamples, muWarnings;
    unsigned rngMiss;
    int64_t nextStep;
};
__global__ void collectStatus(const int* listError,const int* failure,int* count,
                              const CouplingState* state,Status* result)
{
    result->listFailure=*listError;
    result->forceFailure=*failure;
    result->nSamples=*count;
    result->muWarnings=state->muWarningCount;
    result->rngMiss=state->rngCacheMissCount;
    result->nextStep=state->epochStartStep;
    *count=0;
}

// Same per-atom wrapping as single-rank doPairSearch on NS steps.
// Do not wrap between list rebuilds. Bonded interactions use ordinary PBC.
__global__ void putInBox(int n,float4* x,const double* box,int* failure)
{
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float4 xi=x[i];
    float u[3]={xi.x,xi.y,xi.z};
    #pragma unroll
    for(int d=0;d<3;++d)
    {
        const float l=static_cast<float>(box[d]);
        if(!(l>0 && fabsf(u[d])<16*l)) { atomicOr(failure,2); return; }
        while(u[d]<0) u[d]+=l;
        while(u[d]>=l) u[d]-=l;
    }
    x[i]=make_float4(u[0],u[1],u[2],xi.w);
}

__global__ void snapshot(CgSlots slots,int n,OutputVector* data,const CouplingState* cs,
                         CouplingState* saved,int* failure)
{
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)
    {
        const int slot=slots.slotOfOrig[i];
        const float4 x=slots.x[slot],v=slots.v[slot],f=slots.f[slot];
        if(!(isfinite(x.x)&&isfinite(x.y)&&isfinite(x.z)&&isfinite(v.x)&&isfinite(v.y)&&isfinite(v.z)
             &&isfinite(f.x)&&isfinite(f.y)&&isfinite(f.z)))
            atomicOr(failure,2);
        data[i]={x.x,x.y,x.z};
        data[n+i]={v.x,v.y,v.z};
        data[2*n+i]={f.x,f.y,f.z};
    }
    if (i==0) *saved=*cs;
}

struct Graph
{
    cudaGraphExec_t exec=nullptr;
    std::vector<uint16_t> flags;
    ~Graph() { if(exec) (void)cudaGraphExecDestroy(exec); }
};

struct Frame
{
    RawEnergySample samples[kRing];
    CouplingState saved;
    Status status;
};

} // namespace engine

using namespace engine;

struct MdGpu::Impl
{
    EngineOptions opt;
#ifdef GMX5X_CHECK_ALL_PAIRS
    pair_audit::Workspace audit{};
#endif
    Stream owner;
#ifdef GMX5X_LIST_V12
    Stream bondedStream;
    Dependency forkEvent,joinEvent;
    unsigned bondedTypes=0;
#endif
#ifdef GMX5X_SHORT_ROWS
    uint4* packedX=nullptr;
    unsigned char* pureWater=nullptr;
#ifdef GMX5X_NATIVE_U32
    unsigned char* typeSlot=nullptr;
#endif
#ifdef GMX5X_PREDICT_PRUNE
    float4* centeredX=nullptr;
#endif
#ifndef GMX5X_SHORT_PRUNE
    short* offsets=nullptr;
#endif
#endif
#ifdef GMX5X_ROLLING
    Stream pruneStream;
    Dependency pruneReady,pruneDone;
#endif
#ifdef GMX5X_LIST_V20
    float4* alternateX=nullptr;
    int* bondedOrig=nullptr;
    int bondedCount=0;
#endif
    cudaStream_t stream;
    Memory mem;
    DeviceList list;
    std::unique_ptr<bonded::CgBondedTopology,decltype(&bonded::destroyBondedTopology)>
                topology{nullptr,&bonded::destroyBondedTopology};
    CgStep k{};
    CgExclusions ex{};
#ifdef GMX5X_EWALD
    CgEwaldInput electro{};
    // Destroy graph handles before their scratch, then free the charge table.
    std::unique_ptr<void,decltype(&destroySparseEwaldPlan)>
            electroPlan{nullptr,&destroySparseEwaldPlan};
#endif
    const float* mass=nullptr;
    CouplingParams* params=nullptr;
    CouplingState* state=nullptr;
    int* ringCount=nullptr;
    Frame *dev=nullptr,*host=nullptr;
    OutputVector *devOut=nullptr,*hostOut=nullptr;
    std::unordered_map<uint64_t,Graph> graphs;
    int64_t nextStep=0, replays=0, builds=0, prunes=0, energies=0;
    int pending=0;
    std::array<int64_t,kRing> expected{};
    int blocks=0,reduceBlocks=0;

    Impl(const HostSystem& h,const CouplingParams& p,const CouplingState& initial,const EngineOptions& options)
        :opt(options),stream(owner.s),list(opt.list,opt.capacity)
    {
        const int n=h.size();
#ifdef GMX5X_LIST_V9
        need(h.nTypes<=16 && h.nTypes>0,"Unsupported number of LJ types in packed rows");
#endif
#ifdef GMX5X_LIST_V12
        for(const auto& b:h.bonded)
        {
            need(b.nAtoms>0 && b.nAtoms<=4,"Unexpected bonded arity");
            for(int a=0;a<b.nAtoms;++a)
            {
                const int ti=h.x.at(b.atoms[a]).type;
                need(ti>=0 && ti<h.nTypes,"Bad bonded atom type");
                bondedTypes|=1U<<ti;
            }
        }
#endif
        need(h.qAllZero==h.charge.empty() && n==opt.list.nAtoms && n==int(h.mass.size()) && n==int(h.tcGroup.size())
             && n==int(h.v.size()) && n+1==int(h.exclStart.size()) && int(h.lj.size())==h.nTypes*h.nTypes,
             "Incomplete native system");
        need(p.ngtc==(opt.constrained?2:1) && h.rvdw*h.rvdw==opt.cutoff2 && h.dispShift==opt.dispShift
             && h.repShift==opt.repShift && opt.list.inner>=h.rvdw,"Mismatched coupling or nonbonded data");
#ifndef GMX5X_OPUS_LINCS
        need(!opt.constrained,"A requires GPU LINCS");
#endif
        blocks=(n+c_couplingBlockSize-1)/c_couplingBlockSize;
        int device=0,smCount=0;
        gpu(cudaGetDevice(&device));
        gpu(cudaDeviceGetAttribute(&smCount,cudaDevAttrMultiProcessorCount,device));
#ifdef GMX5X_BALANCE_KE
        reduceBlocks=std::min(blocks,smCount*2);
#else
        reduceBlocks=std::min(blocks,smCount*3/2);
#endif
        std::vector<int> id(n);
        std::iota(id.begin(),id.end(),0);
        std::vector<unsigned short> tc(h.tcGroup.begin(),h.tcGroup.end());
        for(auto group : tc) need(group<p.ngtc,"Invalid temperature coupling group");
        for(int i=0;i<n;++i)
        {
            need(h.mass[i]>0 || (opt.constrained && h.mass[i]==0),"Invalid particle mass");
            need(h.mass[i] ? 1.f/h.v[i].invMass==h.mass[i] : h.v[i].invMass==0.f,
                 "Cannot reconstruct the TPR mass from the slot reciprocal");
        }
        params=mem.array<CouplingParams>(1,&p);
        state=mem.array<CouplingState>(1,&initial);
        nextStep=initial.epochStartStep;
        // Leave mass null to use __frcp_rn() from the sorted v.w instead
        // of gathering mass from a second, unsorted array.
        ringCount=mem.array<int>(1);
        dev=mem.array<Frame>(1);
        host=mem.host<Frame>(1);
        devOut=mem.array<OutputVector>(3*n);
        hostOut=mem.host<OutputVector>(3*n);
        k.nAtoms=n; k.nTypes=h.nTypes; k.waterType=h.waterType;
        k.isotropic=p.pcoupleType==PCoupleType::Isotropic;
#ifdef GMX5X_EWALD
        if(!h.qAllZero)
        {
            need(k.isotropic && opt.list.Ci==4 && opt.list.fullList,
                 "Sparse Ewald requires isotropic full 4x1 rows");
            const auto q=h.compactCharges();
            // Charged ions can have no bonded interactions. Both the LJ
            // atomic add and the update of x/f must include these types.
            for(int i:q.orig)
            {
                const int ti=h.x.at(i).type;
                need(ti>=0 && ti<k.nTypes && ti!=h.waterType,"Charged type cannot be implicit water");
                bondedTypes|=1U<<ti;
            }
            electro.nCharged=int(q.orig.size());
            electro.chargedOrig=mem.array<int>(q.orig.size(),q.orig.data());
            electro.chargedQ=mem.array<float>(q.q.size(),q.q.data());
            electro.exclStart=mem.array<int>(q.start.size(),q.start.data());
            electro.exclAtoms=mem.array<int>(q.excluded.size(),q.excluded.data());
            electro.nExcl=int(q.excluded.size());
            electro.sumQ2=q.sumQ2;
            electro.epsfac=h.epsfac;
            electro.betaStock=h.betaStock;
            electro.rcStock=h.rcStock;
            electro.shiftStock=h.shiftStock;
        }
#else
        need(h.qAllZero,"Charged systems need an electrostatics build");
#endif
        need(k.isotropic==!opt.constrained &&
             (k.isotropic || p.pcoupleType==PCoupleType::SemiIsotropic),
             "Unsupported pressure coupling for this integration path");
        k.slots={mem.array<float4>(n,h.x.data()),mem.array<float4>(n,h.v.data()),
                 mem.array<float4>(n),mem.array<int>(n,id.data()),mem.array<int>(n,id.data())};
#ifdef GMX5X_LIST_V20
        if(k.isotropic && n>=32768 && opt.list.Ci==4 && opt.list.fullList)
        {
            std::vector<int> affected;
            for(int i=0;i<n;++i)
                if((bondedTypes>>h.x[i].type)&1U) affected.push_back(i);
            bondedCount=int(affected.size());
            need(bondedCount>0 && bondedCount<n && k.waterType>=0 &&
                 k.waterType<h.nTypes && !(bondedTypes&(1U<<k.waterType)),
                 "Fused update needs disjoint solvent and solute types");
            bondedOrig=mem.array<int>(affected.size(),affected.data());
            alternateX=mem.array<float4>(n);
            gpu(cudaStreamSynchronize(nullptr));
        }
#endif
        k.list=list.inner(); k.box=state->box;
        k.epochStartStep=&state->epochStartStep;
        k.lj=mem.array<float2>(h.lj.size(),h.lj.data());
#ifdef GMX5X_LIST_V10
        std::array<float2,256> lookup{};
        for(int a=0;a<h.nTypes;++a) for(int b=0;b<h.nTypes;++b)
        {
            const auto c=h.lj[a*h.nTypes+b];
            lookup[16*a+b]=make_float2(c.c6x6,c.c12x12);
        }
        k.typedLj=mem.array<float2>(lookup.size(),lookup.data());
        gpu(cudaStreamSynchronize(nullptr));
#endif
        k.lambda=state->lambda;
        k.tcGroup=mem.array<unsigned short>(n,tc.data());
        k.forceVir6=mem.array<double>(kAccumulatorCount);
        k.shakeVir6=k.forceVir6+6; k.potTerms6=k.forceVir6+12;
        k.constrRmsd=mem.array<float>(1);
        k.failure=mem.array<int>(1);
        k.cutoff2=opt.cutoff2; k.dispShift=opt.dispShift; k.repShift=opt.repShift;
        k.dt=static_cast<float>(p.dt);
        k.ci=list.innerWidth(); k.fullList=opt.list.fullList;
#ifdef GMX5X_DIRECT_ROWS
        if(list.splitCapacity())
        {
            const auto target=list.splitTarget();
            k.codes=target.entries;
            k.ends=target.rowEnd+n+1;
            k.rowCapacity=list.splitCapacity();
#ifdef GMX5X_SHORT_ROWS
            if(k.isotropic && opt.list.Ci==4 && k.fullList && n>=32768 && n>=2*kPad
               && (k.rowCapacity==144 || k.rowCapacity==192))
            {
                packedX=mem.array<uint4>(n+2*kPad)+kPad;
                pureWater=mem.array<unsigned char>((n+7)/8);
#ifdef GMX5X_NATIVE_U32
                typeSlot=mem.array<unsigned char>(n);
#endif
#ifdef GMX5X_PREDICT_PRUNE
                centeredX=mem.array<float4>(n);
#endif
#ifndef GMX5X_SHORT_PRUNE
                offsets=mem.array<short>(std::size_t((n+7)/8)*8*k.rowCapacity);
#endif
            }
#endif
        }
#endif
#ifdef GMX5X_ROLLING
        k.rollCap=list.bankCapacity();
        if(k.rollCap)
        {
            for(int bank=0;bank<2;++bank)
            {
                const CgListTarget target=list.bank(bank);
                k.rollCodes[bank]=target.entries;
                k.rollEnds[bank]=target.rowEnd+n+1;
            }
        }
#endif
        ex={mem.array<int>(h.exclStart.size(),h.exclStart.data()),
            mem.array<int>(h.exclAtoms.size(),h.exclAtoms.data())};
#ifdef GMX5X_CHECK_ALL_PAIRS
        if(const char* auditFlag=std::getenv("GMX5X_LIST_AUDIT"))
        {
            need(std::string(auditFlag)=="1" && packedX && k.isotropic && k.rowCapacity<=192,
                 "Contact audit requires the B short-row path");
            audit.counts=mem.array<int>(pair_audit::nCells);
            audit.slots=mem.array<int>(pair_audit::nCells*pair_audit::maxCell);
            audit.bins=mem.array<pair_audit::Bin>(opt.list.pruneStride);
        }
#endif
        gpu(cudaStreamSynchronize(nullptr));
        topology.reset(bonded::createBondedTopology(h,stream));
#ifdef GMX5X_EWALD
        if(electro.nCharged)
        {
            need(packedX!=nullptr,"Sparse Ewald needs packed LJ rows and explicit solute positions");
            electroPlan.reset(createSparseEwaldPlan(electro,h.box.data(),stream));
            need(electroPlan!=nullptr,"Failed to allocate sparse electrostatics plan");
            electro.plan=electroPlan.get();
        }
#endif
        advanceEpochAndPrefetchRngKernel<<<1,64,0,stream>>>(params,state,0);
        gpu(cudaStreamSynchronize(stream));
    }

    ~Impl() { (void)cudaStreamSynchronize(stream); }

    template<bool Apply,bool Ke,bool Stop,bool Pressure,bool PreTc,bool Record,bool Full>
    void update(int offset)
    {
        static_assert(!Record || Full);
        using M=EkinReduceMode;
        if(opt.constrained)
        {
            if constexpr(Ke)
            {
                fusedReduceAndCoupleFloat4Kernel<2,Stop,(Pressure || Record),Pressure,PreTc,Record,
                                                true,(Full ? M::Full6 : M::Diag3)>
                    <<<blocks,c_couplingBlockSize,0,stream>>>(k.nAtoms,k.slots.v,k.slots.origOfSlot,
                    mass,nullptr,k.tcGroup,params,state,k.forceVir6,k.shakeVir6,k.potTerms6,
                    k.constrRmsd,dev->samples,ringCount,kRing,offset);
                if constexpr(Pressure || Record)
                    gpu(cudaMemsetAsync(k.forceVir6,0,kAccumulatorCount*sizeof(double),stream));
            }
        }
        else
        {
#if defined(GMX5X_LIST_V10) && !defined(GMX5X_LIST_V12)
            constexpr bool clearAfterUpdate=false;
#else
            constexpr bool clearAfterUpdate=true;
#endif
#ifdef GMX5X_SELECTIVE_ZERO
            // The full 1x1 producer overwrites every unbonded force. The
            // next step may overlap with bonded work even if this one did
            // not. Use the topology mask, independent of k.bondedTypes.
            const unsigned clearMask=(k.ci==1 && opt.list.Ci!=1 && k.fullList) ? bondedTypes : ~0u;
#ifdef GMX5X_NATIVE_U32
            // The thermostat acts on velocities; C-rescale leaves
            // fractional coordinates unchanged. Keep a Cartesian shadow
            // only for types read in the bonded stream.
            fusedLeapFrogZeroFAndCoupleFloat4Kernel<1,Apply,clearAfterUpdate,Ke,Stop,(Pressure || Record),Pressure,
                                                   PreTc,Record,true,(Full ? M::Full6 : M::Trace1),true,false,true>
                <<<(Ke ? reduceBlocks : blocks),c_couplingBlockSize,0,stream>>>(k.nAtoms,k.slots.x,k.slots.v,k.slots.f,k.dt,
                k.slots.origOfSlot,mass,nullptr,k.tcGroup,params,state,k.forceVir6,k.shakeVir6,
                k.potTerms6,dev->samples,ringCount,kRing,offset,clearMask,packedX,kPad,k.failure);
#elif defined(GMX5X_FRACTIONAL_UPDATE)
            // On C-rescale steps pack only after the final box/particle
            // rescaling to include exactly the same FP32 rounding as x.
            fusedLeapFrogZeroFAndCoupleFloat4Kernel<1,Apply,clearAfterUpdate,Ke,Stop,(Pressure || Record),Pressure,
                                                   PreTc,Record,true,(Full ? M::Full6 : M::Trace1),true,!Pressure>
                <<<(Ke ? reduceBlocks : blocks),c_couplingBlockSize,0,stream>>>(k.nAtoms,k.slots.x,k.slots.v,k.slots.f,k.dt,
                k.slots.origOfSlot,mass,nullptr,k.tcGroup,params,state,k.forceVir6,k.shakeVir6,
                k.potTerms6,dev->samples,ringCount,kRing,offset,clearMask,packedX,kPad);
#else
            fusedLeapFrogZeroFAndCoupleFloat4Kernel<1,Apply,clearAfterUpdate,Ke,Stop,(Pressure || Record),Pressure,
                                                   PreTc,Record,true,(Full ? M::Full6 : M::Trace1),true>
                <<<(Ke ? reduceBlocks : blocks),c_couplingBlockSize,0,stream>>>(k.nAtoms,k.slots.x,k.slots.v,k.slots.f,k.dt,
                k.slots.origOfSlot,mass,nullptr,k.tcGroup,params,state,k.forceVir6,k.shakeVir6,
                k.potTerms6,dev->samples,ringCount,kRing,offset,clearMask);
#endif
#else
            fusedLeapFrogZeroFAndCoupleFloat4Kernel<1,Apply,clearAfterUpdate,Ke,Stop,(Pressure || Record),Pressure,
                                                   PreTc,Record,true,(Full ? M::Full6 : M::Trace1)>
                <<<(Ke ? reduceBlocks : blocks),c_couplingBlockSize,0,stream>>>(k.nAtoms,k.slots.x,k.slots.v,k.slots.f,k.dt,
                k.slots.origOfSlot,mass,nullptr,k.tcGroup,params,state,k.forceVir6,k.shakeVir6,
                k.potTerms6,dev->samples,ringCount,kRing,offset);
#endif
        }
#ifdef GMX5X_NATIVE_U32
        if constexpr(Pressure || Stop)
        {
            if(packedX)
                postCoupleScaleAndStopCmFloat4Kernel<Stop,Pressure,false,Pressure>
                    <<<blocks,c_couplingBlockSize,0,stream>>>(k.nAtoms,k.slots.x,k.slots.v,state,nullptr,
                                                              packedX,0,bondedTypes,typeSlot);
            else
                postCoupleScaleAndStopCmFloat4Kernel<Stop,Pressure>
                    <<<blocks,c_couplingBlockSize,0,stream>>>(k.nAtoms,k.slots.x,k.slots.v,state);
        }
#elif defined(GMX5X_PACK_AT_POST)
        if constexpr(Pressure || Stop)
        {
            if(packedX)
                postCoupleScaleAndStopCmFloat4Kernel<Stop,Pressure,true>
                    <<<blocks,c_couplingBlockSize,0,stream>>>(k.nAtoms,k.slots.x,k.slots.v,state,nullptr,
                                                               packedX,kPad);
            else
                postCoupleScaleAndStopCmFloat4Kernel<Stop,Pressure>
                    <<<blocks,c_couplingBlockSize,0,stream>>>(k.nAtoms,k.slots.x,k.slots.v,state);
        }
#else
        if constexpr(Pressure || Stop)
            postCoupleScaleAndStopCmFloat4Kernel<Stop,Pressure>
                <<<blocks,c_couplingBlockSize,0,stream>>>(k.nAtoms,k.slots.x,k.slots.v,state);
#ifdef GMX5X_FRACTIONAL_UPDATE
        if constexpr(Pressure)
            if(packedX)launchPackU32Ghost(k.slots.x,k.box,k.nAtoms,kPad,packedX,stream);
#endif
#endif
    }

    // Only combinations generated by the locked MDPs. An unexpected triplet
    // is an unsupported schedule, never silently downgraded.
    void epilogue(const StepFlags& f,int offset)
    {
        const int id=int(f.doTC) | (int(f.needKE)<<1) | (int(f.bStopCM)<<2) | (int(f.doPC)<<3)
                    | (int(f.precomputeNextTC)<<4) | (int(f.bCalcEner)<<5);
#define GMX5X_CASE(a,b,c,d,e,g) case a+2*b+4*c+8*d+16*e+32*g:                 \
        if constexpr(b && !g) {                                                 \
            if(f.needFullEkinTensor) { update<a,b,c,d,e,g,true>(offset); break; }\
        }                                                                       \
        update<a,b,c,d,e,g,bool(g)>(offset); break
        switch(id)
        {
            GMX5X_CASE(0,0,0,0,0,0); // plain
            GMX5X_CASE(1,0,0,0,0,0); // apply thermostat
            GMX5X_CASE(0,1,0,0,0,0); // prepare KE
            GMX5X_CASE(1,1,0,0,0,0);
            GMX5X_CASE(0,1,0,1,0,0); // B, step%10 == 5
            GMX5X_CASE(0,1,0,1,1,0);
            GMX5X_CASE(0,1,1,1,1,0); // stop CM
            GMX5X_CASE(0,1,1,1,1,1); // scheduled energy
            GMX5X_CASE(0,1,0,1,1,1);
            GMX5X_CASE(0,1,1,1,0,1); // last energy at COM step
            GMX5X_CASE(0,1,0,1,0,1);
            GMX5X_CASE(0,1,0,0,0,1);
            GMX5X_CASE(1,1,0,0,0,1);
            default: throw std::invalid_argument("Unrecognized GROMACS coupling schedule");
        }
#undef GMX5X_CASE
    }

    void submit(const EpochPlan& ep,int frameOffset)
    {
#ifdef GMX5X_ROLLING
        const int stride=opt.list.pruneStride;
#ifdef GMX5X_LIST_V21
        const int parts=(stride==6 || stride==8)?4:(stride==4?2:1);
#else
        const int parts=1;
#endif
        const RollSchedule roll{stride,parts,ep.length};
        // On an incomplete epoch keep the ordinary in-place pruner. This
        // avoids carrying a second bank across resets or split final frames.
        const bool rolling=k.rollCap && ep.steps.front().bNS && ep.length==50 && roll.valid();
        k.bankBits=0;
        k.rollParts=rolling?parts:0;
#endif
#ifdef GMX5X_LIST_V20
        float4* const originalX=k.slots.x;
        float4* nextX=alternateX;
#endif
        for(int i=0;i<ep.length;++i)
        {
            StepFlags f=ep.steps[i];
            // Wall-time checkpoints can request a force snapshot even on
            // steps with no scheduled trajectory or final-state output.
            f.doPreUpdateOutput |= (i==frameOffset);
            if(f.needKE && frameOffset>=0 && (i==frameOffset || i+1==frameOffset))
                f.needFullEkinTensor=true;
            k.epochOffset=i;
#ifdef GMX5X_OPUS_LINCS
            // At an epoch boundary the previous epoch may be a partial
            // graph, so let the device freshness flag decide in that case.
            if(opt.constrained && (i==0 || !bonded::updateConstructsVsites(ep.steps[i-1],topology.get())))
                bonded::launchConstructVsitesA(k,topology.get(),stream);
#endif
            if(f.bNS)
            {
#ifdef GMX5X_NATIVE_U32
                // Step zero reads TPR coordinates. Further searches
                // materialize [0,L) before sorting, including solute.
                if(packedX && !f.isFirstStep)
                    launchUnpackU32ToX(packedX,k.box,k.nAtoms,k.slots.x,stream,false,0U,k.failure);
                else
#endif
                putInBox<<<blocks,c_couplingBlockSize,0,stream>>>(k.nAtoms,k.slots.x,k.box,k.failure);
                list.rebuild(k.slots,k.box,ex,stream);
                bonded::remapBondedToSlots(topology.get(),k.slots.slotOfOrig,stream);
            }
#ifdef GMX5X_ROLLING
            const bool doPrune=f.bNS || (f.doPrune && !rolling);
            const int part=rolling?roll.nextPart(i):-1;
            if(part>=0)
            {
                // The gather and pruner only read x until the join. The
                // new stripe writes the opposite bank from the current NB.
                const int target=1-int((k.bankBits>>part)&1U);
                pruneReady.record(stream);
                pruneReady.wait(pruneStream.s);
                list.roll(k.slots.x,k.box,target,part,parts,pruneStream.s);
                pruneDone.record(pruneStream.s);
            }
#else
            const bool doPrune=f.bNS || f.doPrune;
#endif
#ifdef GMX5X_NATIVE_U32
            // Inside an epoch use continuous images for the pruner.
            // Optional checkpoints must not perturb the bonded state.
            if(packedX && !f.bNS && (doPrune || f.doPreUpdateOutput))
                launchUnpackU32ToX(packedX,k.box,k.nAtoms,k.slots.x,stream,true,bondedTypes,k.failure);
#endif
#if defined(GMX5X_LIST_V10) && !defined(GMX5X_LIST_V12)
            // Packed full rows overwrite each force before bonded work.
            // Paths that add to the old buffer still need an explicit zero.
            if(!opt.constrained && !(opt.list.Ci!=1 && k.ci==1))
                gpu(cudaMemsetAsync(k.slots.f,0,k.nAtoms*sizeof(float4),stream));
#endif
#ifdef GMX5X_LIST_V12
            // Snapshot and separate spread steps preserve the serial
            // order. Otherwise the fused spread starts after both force
            // streams complete, with atomics only on bonded types.
            const bool overlap=opt.list.Ci!=1 && k.ci==1 && !f.doPreUpdateOutput
                             && (!opt.constrained || bonded::fusedSpreadThisStep(f,topology.get()));
            k.bondedTypes=overlap ? bondedTypes : 0;
#ifdef GMX5X_LIST_V20
            k.nextX=(overlap && nextX && !f.bCalcVir && !f.needKE && !f.doPC && !f.bStopCM
                     && !f.precomputeNextTC && !f.bCalcEner && !f.doPreUpdateOutput) ? nextX : nullptr;
#endif
            if(overlap)
            {
                forkEvent.record(stream);
                forkEvent.wait(bondedStream.s);
                bonded::launchBonded(k,f,topology.get(),bondedStream.s);
#ifdef GMX5X_EWALD
                if(electro.nCharged) launchSparseEwald(k,f,electro,bondedStream.s);
#endif
                joinEvent.record(bondedStream.s);
            }
#endif
#ifdef GMX5X_SHORT_ROWS
            if(packedX)
            {
#ifdef GMX5X_FRACTIONAL_UPDATE
                if(f.bNS)
#endif
#ifdef GMX5X_NATIVE_U32
                    launchPackU32Ghost(k.slots.x,k.box,k.nAtoms,kPad,packedX,stream,typeSlot);
#else
                    launchPackU32Ghost(k.slots.x,k.box,k.nAtoms,kPad,packedX,stream);
#endif
                CgStep active=k;
#ifdef GMX5X_SHORT_PRUNE
#ifdef GMX5X_INITIAL_MASK
                if(f.bNS)
                    launchInitialShortPrune(k.slots.x,opt.list,list.outer(),list.splitTarget(),
                                            k.rowCapacity,list.errorBuffer(),kPad,k.waterType,pureWater,stream);
                else
#endif
                if(doPrune)
                {
                    const float4* pruneX=k.slots.x;
#ifdef GMX5X_PREDICT_PRUNE
                    const float horizon=k.dt*(opt.list.pruneStride-1);
                    const float cap=(opt.list.inner-std::sqrt(k.cutoff2))*0.5F-0.001F;
                    centerPrune<<<blocks,c_couplingBlockSize,0,stream>>>(k.nAtoms,k.slots.x,k.slots.v,
                                centeredX,GMX5X_PREDICT_FRACTION*horizon,cap,k.failure);
                    pruneX=centeredX;
#endif
                    launchShortPrune(pruneX,k.box,opt.list,list.outer(),list.splitTarget(),
                                     k.rowCapacity,list.errorBuffer(),kPad,k.waterType,pureWater,stream);
                }
#else
                if(doPrune)
                {
                    list.prune(k.slots.x,k.box,stream);
                    compressRows<<<(k.nAtoms+31)/32,128,0,stream>>>(k,offsets,pureWater);
                }
                active.codes=reinterpret_cast<const unsigned*>(offsets);
#endif
                launchI16Nonbonded(active,f,packedX,pureWater,stream);
#ifdef GMX5X_CHECK_ALL_PAIRS
                if(audit.bins)
                {
                    gpu(cudaMemsetAsync(audit.counts,0,pair_audit::nCells*sizeof(int),stream));
                    pair_audit::insertCells<<<blocks,c_couplingBlockSize,0,stream>>>(
                            audit,packedX,k.nAtoms,k.box,k.failure);
                    pair_audit::countContacts<<<(k.nAtoms+3)/4,128,0,stream>>>(
                            audit,packedX,k,ex,opt.list.pruneStride);
                }
#endif
            }
            else
#endif
#ifdef GMX5X_FUSE_PRUNE
            // Only the same-width directed 1x1 path can write into its
            // outer spans. Split rows have a different layout and width.
            if(doPrune && opt.list.Ci==1 && k.fullList)
                nonbonded::launchPruneAndNonbonded(k,f,list.outer(),list.innerTarget(),opt.list.inner,stream);
            else
#endif
            {
                if(doPrune) list.prune(k.slots.x,k.box,stream);
#ifdef GMX5X_LIST_V14
                if(!k.fullList && k.ci==4)
                    grouped::launchNonbonded(k,f,stream);
                else
#endif
#if defined(GMX5X_LIST_V5) || defined(GMX5X_LIST_V9)
                if(opt.list.Ci!=1 && k.ci==1)
                    compact::launchNonbonded(k,f,stream);
                else
#endif
                    nonbonded::launchNonbonded(k,f,stream);
            }
#ifdef GMX5X_LIST_V12
            if(overlap) joinEvent.wait(stream);
            else
#endif
            {
                bonded::launchBonded(k,f,topology.get(),stream);
#ifdef GMX5X_EWALD
                if(electro.nCharged) launchSparseEwald(k,f,electro,stream);
#endif
            }
#ifdef GMX5X_ROLLING
            if(part>=0)
            {
                pruneDone.wait(stream);
                k.bankBits^=1U<<part;
            }
#endif
#ifdef GMX5X_LIST_V20
            if(k.nextX)
            {
                const int nblocks=(bondedCount+127)/128;
                if(f.doTC) compact::completeBonded<true><<<nblocks,128,0,stream>>>(k,bondedOrig,bondedCount);
                else compact::completeBonded<false><<<nblocks,128,0,stream>>>(k,bondedOrig,bondedCount);
                std::swap(k.slots.x,nextX);
                k.nextX=nullptr;
                continue;
            }
#endif
            if(i==frameOffset)
                snapshot<<<blocks,c_couplingBlockSize,0,stream>>>(k.slots,k.nAtoms,devOut,state,
                                                                  &dev->saved,k.failure);
#ifdef GMX5X_OPUS_LINCS
            if(opt.constrained) bonded::launchConstrainedUpdateA(k,f,topology.get(),stream);
#endif
            epilogue(f,i);
        }
#ifdef GMX5X_LIST_V20
        // A full B epoch has 30 eligible steps. A truncated epoch can
        // have odd parity. Restore stable graph addresses at the boundary.
        if(k.slots.x!=originalX)
        {
            gpu(cudaMemcpyAsync(originalX,k.slots.x,k.nAtoms*sizeof(float4),cudaMemcpyDeviceToDevice,stream));
            k.slots.x=originalX;
        }
#endif
        advanceEpochAndPrefetchRngKernel<<<1,64,0,stream>>>(params,state,ep.length);
        gpu(cudaPeekAtLastError());
    }

    void launch(const EpochPlan& ep,int frameOffset)
    {
        if(!opt.enableGraph || !ep.canGraphWholeEpoch || frameOffset>=0)
        {
            submit(ep,frameOffset);
            return;
        }
        auto& graph=graphs[ep.graphKey];
        if(!graph.exec)
        {
            for(auto& flags:ep.steps)
                graph.flags.push_back(packGraphStepMask(flags));
            cudaGraph_t g=nullptr;
            gpu(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            try
            {
                submit(ep,-1);
                gpu(cudaStreamEndCapture(stream,&g));
#if CUDART_VERSION < 12000
                gpu(cudaGraphInstantiate(&graph.exec,g,nullptr,nullptr,0));
#else
                gpu(cudaGraphInstantiate(&graph.exec,g,0));
#endif
                gpu(cudaGraphDestroy(g));
            }
            catch(...)
            {
                if (!g) (void)cudaStreamEndCapture(stream,&g);
                if (g) (void)cudaGraphDestroy(g);
                throw;
            }
        }
        else
        {
            need(graph.flags.size()==ep.steps.size(),"Graph length mismatch");
            for(int i=0;i<ep.length;++i)
                need(graph.flags[i]==packGraphStepMask(ep.steps[i]),"Graph phase mismatch");
        }
        gpu(cudaGraphLaunch(graph.exec,stream));
        ++replays;
    }

    EpochResult advance(const EpochPlan& ep,int checkpointOffset,bool flush)
    {
        need(ep.startStep==nextStep && ep.length==int(ep.steps.size()) && ep.length>0
             && checkpointOffset>=-1 && checkpointOffset<ep.length,"Nonconsecutive epoch or invalid checkpoint step");
        int frameOffset=checkpointOffset;
        for(int i=0;i<ep.length;++i)
        {
            const auto& f=ep.steps[i];
            if(f.bNS) ++builds;
            if(f.bNS || f.doPrune) ++prunes;
            if(f.doPreUpdateOutput)
            {
                need(frameOffset<0 || frameOffset==i,"Split epoch before second trajectory output");
                frameOffset=i;
            }
            if(f.bCalcEner)
            {
                need(pending<kRing,"Energy ring overflow");
                expected[pending++]=ep.startStep+i;
                ++energies;
            }
            flush=flush || f.doLog || f.doEne || f.isLastStep;
        }
        launch(ep,frameOffset);
        nextStep+=ep.length;
        EpochResult r;
        if(!flush && frameOffset<0 && pending<kRing-2) return r;
        collectStatus<<<1,1,0,stream>>>(list.error(),k.failure,ringCount,state,&dev->status);
        auto download=[&](void* dest,const void* src,std::size_t n){
            gpu(cudaMemcpyAsync(dest,src,n,cudaMemcpyDeviceToHost,stream));
        };
        download(&host->status,&dev->status,sizeof(Status));
        if(pending) download(host->samples,dev->samples,pending*sizeof(RawEnergySample));
        if(frameOffset>=0)
        {
            download(hostOut,devOut,3*k.nAtoms*sizeof(OutputVector));
            download(&host->saved,&dev->saved,sizeof(CouplingState));
        }
        gpu(cudaStreamSynchronize(stream));
        const Status& status=host->status;
#ifdef GMX5X_CHECK_ALL_PAIRS
        if(audit.bins && ep.steps.back().isLastStep)
        {
            std::vector<pair_audit::Bin> bins(opt.list.pruneStride);
            gpu(cudaMemcpy(bins.data(),audit.bins,bins.size()*sizeof(bins[0]),cudaMemcpyDeviceToHost));
            for(std::size_t i=0;i<bins.size();++i)
            {
                const auto& b=bins[i];
                float peak=0;
                std::memcpy(&peak,&b.maxMissForce,sizeof(float));
                std::fprintf(stderr,"GMX5X_AUDIT %zu %d %llu %llu %llu %.14g %.14g %.9g %.14g",
                             i,b.steps,b.actual,b.missing,b.extra,b.lostPotential,b.missForce2,
                             peak,b.invVolume);
                for(auto count:b.shells)std::fprintf(stderr," %llu",count);
                std::fputc('\n',stderr);
            }
        }
#endif
        if(status.listFailure || status.forceFailure || status.muWarnings || status.rngMiss)
            throw std::runtime_error("gmx5x unsafe epoch ending before "+std::to_string(nextStep)
                     +" list flags "+std::to_string(status.listFailure)
                     +" force/LINCS flags "+std::to_string(status.forceFailure)
                     +" pressure warnings "+std::to_string(status.muWarnings)
                     +" RNG misses "+std::to_string(status.rngMiss));
        need(status.nextStep==nextStep && status.nSamples==pending,"Mismatched GPU step or energy count");
        for(int i=0;i<pending;++i)
        {
            const auto& sample=host->samples[i];
            need(sample.step==expected[i],"Wrong GPU energy sample step");
#ifdef GMX5X_EWALD
            need(std::isfinite(sample.coulRecip),"Nonfinite reciprocal energy");
#endif
            for(int j=0;j<6;++j)
                need(std::isfinite(sample.potTerms[j]) && std::isfinite(sample.pres[j])
                      && std::isfinite(sample.forceVir[j]) && std::isfinite(sample.shakeVir[j]),
                      "Nonfinite energy or pressure data");
        }
        r.completedThrough=nextStep-1;
        r.samples=host->samples;
        r.numSamples=pending;
        pending=0;
        if(frameOffset>=0)
        {
            r.snapshotStep=ep.startStep+frameOffset;
            r.x=hostOut; r.v=hostOut+k.nAtoms; r.f=hostOut+2*k.nAtoms;
            r.preUpdate=host->saved;
        }
        return r;
    }
};

MdGpu::MdGpu(const HostSystem& h,const CouplingParams& p,const CouplingState& s,const EngineOptions& opt)
    :impl_(std::make_unique<Impl>(h,p,s,opt)) {}
MdGpu::~MdGpu()=default;
EpochResult MdGpu::advance(const EpochPlan& plan,int checkpointOffset,bool flush)
{
    return impl_->advance(plan,checkpointOffset,flush);
}
int MdGpu::graphCount() const { return static_cast<int>(impl_->graphs.size()); }
int64_t MdGpu::replayCount() const { return impl_->replays; }
int64_t MdGpu::nsCount() const { return impl_->builds; }
int64_t MdGpu::pruneCount() const { return impl_->prunes; }
int64_t MdGpu::energyCount() const { return impl_->energies; }
} // namespace gmx5x
