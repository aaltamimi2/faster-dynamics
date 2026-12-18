// Half-list evaluation on exact 4-by-1 rows, one thread per candidate j.
// The lane accumulates all four i contributions and scatters j only once.
#ifndef GMX5X_ASTRA_GROUP_NB_CUH
#define GMX5X_ASTRA_GROUP_NB_CUH

#include "astra_step.cuh"
#include "astra_pbc.cuh"

namespace gmx5x::grouped
{
constexpr int block=128;
constexpr unsigned all=0xffffffffU;
enum class Reduction { None, Trace, Full, Energy };

__device__ __forceinline__ void add(float4* f,int i,float x,float y,float z)
{
    atomicAdd(&f[i].x,x);
    atomicAdd(&f[i].y,y);
    atomicAdd(&f[i].z,z);
}

// A zero shift can be shared by all four i particles. At a box face the
// reference image is selected separately for every active interaction.
template<int T,Reduction R,bool Predicated,bool Reciprocal=false>
__global__ void __launch_bounds__(block) force(CgStep s)
{
    constexpr int width=4;
    constexpr int terms=R==Reduction::Energy?7:(R==Reduction::Full?6:(R==Reduction::Trace?1:0));
    const int tid=blockIdx.x*block+threadIdx.x;
    const int row=tid/T;
    const int i0=row*width;
    const int n=s.nAtoms;
    const int sub=tid%T;
    const auto* __restrict__ x=s.slots.x;
    auto* __restrict__ f=s.slots.f;
    const auto* __restrict__ lj=s.lj;
    const auto& v=*s.list;
    const float3 box=make_float3(s.box[0],s.box[1],s.box[2]);
    const float3 inv=make_float3(1.f/box.x,1.f/box.y,1.f/box.z);
    float3 sum[width]={};
    [[maybe_unused]] float reductions[7]={};
    if(i0<n)
    {
        float4 a[width];
        int types[width];
        #pragma unroll
        for(int l=0;l<width;++l)
        {
            a[l]=x[min(i0+l,n-1)];
            types[l]=__float_as_int(a[l].w)*s.nTypes;
        }
        const int end=pairEnd(v,row);
        #pragma unroll 2
        for(int k=v.rowStart[row]+sub;k<end;k+=T)
        {
            const unsigned word=v.entries[k];
            const int j=pairJ(word);
            const unsigned mask=pairMask(word);
            const float4 b=x[j];
            const int type=__float_as_int(b.w);
            float3 back=make_float3(0,0,0);
            bool touched=false;
            #pragma unroll
            for(int l=0;l<width;++l)
            {
                const float3 d=pairCentral(word)?make_float3(a[l].x-b.x,a[l].y-b.y,a[l].z-b.z)
                                                  :nbnxmDisplacement(a[l],b,box,inv);
                const float rr=d.x*d.x+d.y*d.y+d.z*d.z;
                const bool active=(mask&(1U<<l)) && rr<s.cutoff2;
                if((Predicated && R!=Reduction::Energy) || active)
                {
                    const float2 c=lj[types[l]+type];
                    const float r=active?rr:1.f;
                    const float ri=rsqrtf(r);
                    const float r2=Reciprocal?__frcp_rn(r):ri*ri;
                    const float r6=r2*r2*r2;
                    const float w=active ? (c.y*r6-c.x)*r6*r2 : 0.f;
                    const float fx=d.x*w,fy=d.y*w,fz=d.z*w;
                    sum[l].x+=fx; sum[l].y+=fy; sum[l].z+=fz;
                    back.x-=fx; back.y-=fy; back.z-=fz;
                    touched|=active;
                    if constexpr(R==Reduction::Trace)
                        reductions[0]+=d.x*fx+d.y*fy+d.z*fz;
                    if constexpr(R==Reduction::Full || R==Reduction::Energy)
                    {
                        reductions[0]+=d.x*fx; reductions[1]+=d.y*fy; reductions[2]+=d.z*fz;
                        reductions[3]+=d.x*fy; reductions[4]+=d.x*fz; reductions[5]+=d.y*fz;
                    }
                    if constexpr(R==Reduction::Energy)
                        reductions[6]+=c.y*(r6*r6+s.repShift)*(1.f/12.f)-c.x*(r6+s.dispShift)*(1.f/6.f);
                }
            }
            if(touched) add(f,j,back.x,back.y,back.z);
        }
    }
    #pragma unroll
    for(int l=0;l<width;++l)
    {
        float3 q=sum[l];
        #pragma unroll
        for(int k=T/2;k;k>>=1)
        {
            q.x+=__shfl_xor_sync(all,q.x,k);
            q.y+=__shfl_xor_sync(all,q.y,k);
            q.z+=__shfl_xor_sync(all,q.z,k);
        }
        if(sub==0 && i0+l<n)
        {
            if(!(isfinite(q.x)&&isfinite(q.y)&&isfinite(q.z))) atomicOr(s.failure,2);
            add(f,i0+l,q.x,q.y,q.z);
        }
    }
    if constexpr(terms>0)
    {
        __shared__ float part[block/32][terms];
        #pragma unroll
        for(int l=0;l<terms;++l)
        {
            float v0=reductions[l];
            #pragma unroll
            for(int k=16;k;k>>=1) v0+=__shfl_xor_sync(all,v0,k);
            if(threadIdx.x%32==0) part[threadIdx.x/32][l]=v0;
        }
        __syncthreads();
        if(threadIdx.x<terms)
        {
            const int l=threadIdx.x;
            double z=0;
            #pragma unroll
            for(int w=0;w<block/32;++w) z+=part[w][l];
            if(l==6) atomicAdd(s.potTerms6,z);
            else atomicAdd(s.forceVir6+l,-.5*z);
        }
    }
}

template<int T,Reduction R,bool Predicated,bool Reciprocal=false>
inline void launch(const CgStep& s,cudaStream_t stream)
{
    const int groups=(s.nAtoms+3)/4;
    force<T,R,Predicated,Reciprocal><<<(groups*T+block-1)/block,block,0,stream>>>(s);
}
#ifdef GMX5X_LIST_V14
inline void launchNonbonded(const CgStep& s,const StepFlags& flags,cudaStream_t stream)
{
    // Only B has a single TC group and an isotropic cell. For its non-output
    // steps both pressure and pressure-work use the sum of the diagonals.
    if(flags.bCalcEner) launch<16,Reduction::Energy,false>(s,stream);
    else if(flags.bCalcVir && (!s.isotropic || flags.needFullEkinTensor))
        launch<16,Reduction::Full,true>(s,stream);
    else if(flags.bCalcVir) launch<16,Reduction::Trace,true>(s,stream);
    else launch<16,Reduction::None,true>(s,stream);
}
#endif
} // namespace gmx5x::grouped
#endif
