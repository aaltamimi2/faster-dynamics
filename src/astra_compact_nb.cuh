// Dedicated force consumer for packed directed atom lists. V5 uses
// signed offsets. V9 stores LJ indices and periodic images at pruning.
// Both use the original floating-point LJ law with potential shift.
#ifndef GMX5X_ASTRA_COMPACT_NB_CUH
#define GMX5X_ASTRA_COMPACT_NB_CUH
#include "astra_step.cuh"
#include "astra_pbc.cuh"

namespace gmx5x::compact
{
constexpr int kThreads=128;
constexpr unsigned kAll=0xffffffffu;

#ifdef GMX5X_LIST_V20
template<bool Apply>
__device__ __forceinline__ void advanceOne(const CgStep& s,int i,float4 x,float fx,float fy,float fz)
{
    float4 v=s.slots.v[i];
    if constexpr(Apply)
    {
        const float lambda=s.lambda[0];
        v.x*=lambda; v.y*=lambda; v.z*=lambda;
    }
    const float imdt=v.w*s.dt;
    v.x+=imdt*fx; v.y+=imdt*fy; v.z+=imdt*fz;
    x.x+=s.dt*v.x; x.y+=s.dt*v.y; x.z+=s.dt*v.z;
    s.slots.v[i]=v;
    s.nextX[i]=x;
}

// The bonded stream has joined, so affected solute slots now have both
// forces. Other slots have already advanced to nextX in their NB warps.
template<bool Apply>
__global__ void completeBonded(CgStep s,const int* orig,int count)
{
    const int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=count) return;
    const int i=s.slots.slotOfOrig[orig[t]];
    float4 f=s.slots.f[i];
    advanceOne<Apply>(s,i,s.slots.x[i],f.x,f.y,f.z);
    s.slots.f[i]=make_float4(0,0,0,0);
}
#endif

template<int Lanes,bool Vir,bool Ener,bool Trace=false,bool Fuse=false,bool Apply=false>
__global__ void __launch_bounds__(kThreads) lj(CgStep s)
{
    static_assert(!Trace || (Vir && !Ener));
    static_assert(!Fuse || (!Vir && !Ener));
    const int tid=blockIdx.x*kThreads+threadIdx.x;
    const int lane=threadIdx.x%32;
    const int i=tid/Lanes;
    const int sub=lane%Lanes;
    const float4* __restrict__ x=s.slots.x;
    float4* __restrict__ f=s.slots.f;
#ifndef GMX5X_DIRECT_ROWS
    const auto& v=*s.list;
#endif
    const int n=s.nAtoms;
    const float3 box=make_float3(s.box[0],s.box[1],s.box[2]);
    const float3 inv=make_float3(1.f/box.x,1.f/box.y,1.f/box.z);
    float fx=0,fy=0,fz=0;
    float acc[7]={};
#ifdef GMX5X_LIST_V10
    // Padded to 16 atom types on the host. Codes carry both type
    // indices so the LJ and coordinate loads need not depend on each other.
    const float2* __restrict__ params=s.typedLj;
#elif defined(GMX5X_LIST_V9)
    __shared__ float2 params[256];
    __shared__ float4 shifts[64];
    for(int t=threadIdx.x;t<256;t+=kThreads)
    {
        const int ti=t>>4,tj=t&15;
        if(ti<s.nTypes && tj<s.nTypes)
            params[t]=s.lj[ti*s.nTypes+tj];
    }
    if(threadIdx.x<64)
    {
        const int q=threadIdx.x;
        shifts[q]=make_float4(((q&3)-1)*box.x,(((q>>2)&3)-1)*box.y,((q>>4)-1)*box.z,0.f);
    }
#else
    extern __shared__ float2 params[];
    for(int t=threadIdx.x;t<s.nTypes*s.nTypes;t+=kThreads) params[t]=s.lj[t];
#endif
#ifndef GMX5X_LIST_V10
    __syncthreads();
#endif
    if(i<n)
    {
        const float4 a=x[i];
#ifdef GMX5X_DIRECT_ROWS
        const unsigned* entries=s.codes;
        const int cap=s.rowCapacity;
        const int count=s.ends[i]-i*cap;
#elif defined(GMX5X_ROLLING)
        const unsigned* entries;
        int cap,count;
        if(s.rollParts)
        {
            const unsigned bit=((i>>3)&(s.rollParts-1));
            const int bank=(s.bankBits>>bit)&1U;
            entries=bank?s.rollCodes[1]:s.rollCodes[0];
            cap=s.rollCap;
            count=(bank?s.rollEnds[1]:s.rollEnds[0])[i]-i*cap;
        }
        else
        {
            entries=v.entries;
            cap=v.capacity;
            count=v.rowEnd[i]-i*cap;
        }
#else
        const int count=v.rowEnd[i]-i*v.capacity;
#endif
#ifdef GMX5X_LIST_V10
        constexpr bool stripe=Lanes==4;
#if defined(GMX5X_ROLLING) || defined(GMX5X_DIRECT_ROWS)
        const int start=stripe ? (tid/32)*(cap*8)+lane : i*cap+sub;
        const auto* __restrict__ codes=entries+start;
#else
        const int start=stripe ? (tid/32)*(v.capacity*8)+lane : i*v.capacity+sub;
        const auto* __restrict__ codes=v.entries+start;
#endif
        constexpr int step=stripe?32:Lanes;
#elif defined(GMX5X_LIST_V9)
        const auto* __restrict__ codes=v.entries+i*v.capacity+sub;
        constexpr int step=Lanes;
#else
        const int base=__float_as_int(a.w)*s.nTypes;
#ifdef GMX5X_LIST_V6
        const auto* __restrict__ codes=v.compressed+i*v.capacity+sub;
        constexpr int step=Lanes;
#else
        const auto* __restrict__ codes=v.compressed+(tid/32)*(v.capacity*(32/Lanes))+lane;
        constexpr int step=32;
#endif
#endif
#ifdef GMX5X_SHORT_LJ
        #pragma unroll 2
#else
        #pragma unroll 4
#endif
        for(int k=sub;k<count;k+=Lanes,codes+=step)
        {
#ifdef GMX5X_LIST_V9
            const unsigned code=*codes;
            const float4 b=x[code&0x1ffffU];
            float3 d=make_float3(a.x-b.x,a.y-b.y,a.z-b.z);
#ifdef GMX5X_LIST_V10
            if(code>>31) d=nbnxmDisplacement(a,b,box,inv);
#else
            const unsigned q=code>>25;
            if(q!=21)
            {
                const float4 t=shifts[q&63];
                d=(q>21) ? make_float3((a.x-t.x)-b.x,(a.y-t.y)-b.y,(a.z-t.z)-b.z)
                         : make_float3(a.x-(b.x+t.x),a.y-(b.y+t.y),a.z-(b.z+t.z));
                if(q==63) d=nbnxmDisplacement(a,b,box,inv);
            }
#endif
#else
            const std::uint16_t code=*codes;
            const int j=compactSlot(i,code,n);
            const float4 b=x[j];
            const float3 d=(code&0x8000) ? make_float3(a.x-b.x,a.y-b.y,a.z-b.z)
                                          : nbnxmDisplacement(a,b,box,inv);
#endif
            const float rr=d.x*d.x+d.y*d.y+d.z*d.z;
#ifdef GMX5X_LIST_V10
            if((!Vir && !Ener) || Trace || rr<s.cutoff2)
#else
            if(rr<s.cutoff2)
#endif
            {
#ifdef GMX5X_LIST_V9
                const float2 p=params[(code>>17)&255];
#else
                const float2 p=params[base+__float_as_int(b.w)];
#endif
#if defined(GMX5X_LJ_RCP)
                float r2;
                if constexpr (Lanes==4)
                {
                    // Normal-range bead separations, as with the NBNXM
                    // reciprocal-square-root approximation. Apply the cutoff
                    // test to rr directly, independently of this estimate.
                    asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(r2) : "f"(rr));
                }
                else { const float r1=rsqrtf(rr); r2=r1*r1; }
                const float r6=r2*r2*r2;
#elif defined(GMX5X_LIST_V15)
                const float r2=__frcp_rn(rr),r6=r2*r2*r2;
#else
                const float r1=rsqrtf(rr);
                const float r2=r1*r1,r6=r2*r2*r2;
#endif
                const float factor=rr<s.cutoff2 ? (p.y*r6-p.x)*r6*r2 : 0.f;
                const float ax=d.x*factor,ay=d.y*factor,az=d.z*factor;
                fx+=ax; fy+=ay; fz+=az;
                if constexpr(Trace)
                    acc[0]+=rr*factor;
                else if constexpr(Vir)
                {
                    acc[0]+=d.x*ax; acc[1]+=d.y*ay; acc[2]+=d.z*az;
                    acc[3]+=d.x*ay; acc[4]+=d.x*az; acc[5]+=d.y*az;
                }
                if constexpr(Ener)
                    acc[6]+=p.y*(r6*r6+s.repShift)*(1.f/12.f)-p.x*(r6+s.dispShift)*(1.f/6.f);
            }
        }
    }
    #pragma unroll
    for(int k=Lanes/2;k>0;k/=2)
    {
        fx+=__shfl_xor_sync(kAll,fx,k);
        fy+=__shfl_xor_sync(kAll,fy,k);
        fz+=__shfl_xor_sync(kAll,fz,k);
    }
    // One lane owns the directed row. Overlapping bonded kernels use
    // atomic updates for all interacting particles, as must this lane.
    if(i<n && sub==0)
    {
        if(!(isfinite(fx)&&isfinite(fy)&&isfinite(fz))) atomicOr(s.failure,2);
#ifdef GMX5X_LIST_V12
        if((s.bondedTypes>>__float_as_uint(x[i].w))&1U)
        {
            atomicAdd(&f[i].x,fx);
            atomicAdd(&f[i].y,fy);
            atomicAdd(&f[i].z,fz);
        }
        else
#endif
#ifdef GMX5X_LIST_V20
        if constexpr(Fuse)
            advanceOne<Apply>(s,i,x[i],fx,fy,fz);
        else
#endif
            f[i]=make_float4(fx,fy,fz,0);
    }
    if constexpr(Vir || Ener)
    {
        constexpr int count=Trace?1:(Ener?7:6);
        __shared__ float partial[kThreads/32][count];
        #pragma unroll
        for(int a=0;a<count;++a)
        {
            #pragma unroll
            for(int k=16;k>0;k/=2) acc[a]+=__shfl_xor_sync(kAll,acc[a],k);
            if(lane==0) partial[threadIdx.x/32][a]=acc[a];
        }
        __syncthreads();
        if(threadIdx.x<count)
        {
            const int term=threadIdx.x;
            double z=0;
            #pragma unroll
            for(int w=0;w<kThreads/32;++w) z+=partial[w][term];
            if(term<6) atomicAdd(s.forceVir6+term,-.25*z);
            else atomicAdd(s.potTerms6,.5*z);
        }
    }
}

template<int Lanes>
inline void launch(const CgStep& s,const StepFlags& flags,cudaStream_t stream)
{
    const int blocks=(s.nAtoms*Lanes+kThreads-1)/kThreads;
#ifdef GMX5X_LIST_V9
    constexpr int bytes=0;
#else
    const int bytes=s.nTypes*s.nTypes*sizeof(float2);
#endif
    if(flags.bCalcEner) lj<Lanes,true,true><<<blocks,kThreads,bytes,stream>>>(s);
#if defined(GMX5X_LIST_V15) || defined(GMX5X_LIST_V16)
    else if(flags.bCalcVir && !flags.needFullEkinTensor && s.isotropic)
        lj<Lanes,true,false,true><<<blocks,kThreads,bytes,stream>>>(s);
#endif
    else if(flags.bCalcVir) lj<Lanes,true,false><<<blocks,kThreads,bytes,stream>>>(s);
#ifdef GMX5X_LIST_V20
    else if(s.nextX)
    {
        if(flags.doTC) lj<Lanes,false,false,false,true,true><<<blocks,kThreads,bytes,stream>>>(s);
        else lj<Lanes,false,false,false,true,false><<<blocks,kThreads,bytes,stream>>>(s);
    }
#endif
    else lj<Lanes,false,false><<<blocks,kThreads,bytes,stream>>>(s);
}
inline void launchNonbonded(const CgStep& s,const StepFlags& flags,cudaStream_t stream)
{
    if(s.nAtoms>=32768) launch<4>(s,flags,stream);
    else launch<8>(s,flags,stream);
}
} // namespace gmx5x::compact
#endif
