// Pair consecutive i particles to reuse the x[j] load. Each entry encodes
// a 17-bit j, 12 bits of LJ types, two exact retention bits and a PBC flag.
#ifndef GMX5X_ASTRA_DUO_NB_CUH
#define GMX5X_ASTRA_DUO_NB_CUH
#include "astra_step.cuh"
#include "astra_pbc.cuh"
namespace gmx5x::duo
{
constexpr int block=128;

struct Table
{
    const unsigned* words;
    const int* size;
    int capacity;
    const float4* params;
};

template<int T>
__host__ __device__ constexpr int at(int row,int k,int cap)
{
    constexpr int span=32/T;
    return row/span*span*cap + k/T*32 + row%span*T + k%T;
}

template<int T,bool Recip,bool SplitWrites,int Unroll>
__global__ void __launch_bounds__(block) force(CgStep s,Table v)
{
    const int id=blockIdx.x*block+threadIdx.x,sub=id%T,row=id/T;
    const int i=row*2,n=s.nAtoms;
    const float4* __restrict__ x=s.slots.x;
    const float4* __restrict__ p=v.params;
    const unsigned* __restrict__ list=v.words;
    const float3 box=make_float3(s.box[0],s.box[1],s.box[2]);
    const float3 inv=make_float3(1.f/box.x,1.f/box.y,1.f/box.z);
    float3 acc[2]={};
    if(i<n)
    {
        const float4 a[2]={x[i],x[min(n-1,i+1)]};
        const int count=v.size[row];
        const unsigned* iter=list+at<T>(row,sub,v.capacity);
        #pragma unroll Unroll
        for(int k=sub;k<count;k+=T,iter+=32)
        {
            const unsigned code=*iter;
            const float4 b=x[code&0x1ffffU];
            const float4 nb=p[(code>>17)&4095];
            const float2 params[2]={{nb.x,nb.y},{nb.z,nb.w}};
            #pragma unroll
            for(int j=0;j<2;++j)
            {
                float3 d=make_float3(a[j].x-b.x,a[j].y-b.y,a[j].z-b.z);
                if(code>>31) d=nbnxmDisplacement(a[j],b,box,inv);
                const float rr=d.x*d.x+d.y*d.y+d.z*d.z;
                // In a same-row pair a masked distance can be exactly zero.
                const bool active=((code>>(29+j))&1U) && rr<s.cutoff2;
                const float r=active?rr:1.f;
                const float ri=rsqrtf(r),r2=Recip?__frcp_rn(r):ri*ri,r6=r2*r2*r2;
                const float w=active?(params[j].y*r6-params[j].x)*r6*r2:0.f;
                acc[j].x+=d.x*w;acc[j].y+=d.y*w;acc[j].z+=d.z*w;
            }
        }
    }
    #pragma unroll
    for(int j=0;j<2;++j)
    {
        float3 q=acc[j];
        #pragma unroll
        for(int k=T/2;k;k/=2)
        {
            q.x+=__shfl_xor_sync(0xffffffffU,q.x,k);
            q.y+=__shfl_xor_sync(0xffffffffU,q.y,k);
            q.z+=__shfl_xor_sync(0xffffffffU,q.z,k);
        }
        if(i+j<n && sub==(SplitWrites?j:0))
        {
            if(!isfinite(q.x+q.y+q.z)) atomicOr(s.failure,2);
            s.slots.f[i+j]=make_float4(q.x,q.y,q.z,0);
        }
    }
}
}
#endif
