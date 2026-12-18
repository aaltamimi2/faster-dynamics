// Separate, untimed list audit for the cubic B fixture. Build independent
// current-coordinate cells every force step. No search, radius, membership
// test or temporal reuse from the actual Verlet producer is used here.
#pragma once
#include "astra_step.cuh"
#include <cstdio>

namespace gmx5x::pair_audit
{
constexpr int side=16, nCells=side*side*side, maxCell=64, hashSize=256;
constexpr unsigned full=0xffffffffU;
struct Bin
{
    unsigned long long actual,missing,extra;
    double lostPotential,missForce2;
    unsigned maxMissForce;
    int steps;
    double invVolume;
    unsigned long long shells[20];
};
struct Workspace
{
    int* counts=nullptr;
    int* slots=nullptr;
    Bin* bins=nullptr;
};
__device__ int cell(int ix,int iy,int iz)
{
    return ((iz&15)*16+(iy&15))*16+(ix&15);
}
__global__ void insertCells(Workspace w,const uint4* p,int n,const double* box,int* failure)
{
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    if(i==0 && !(box[0]>17.93 && box[1]>17.93 && box[2]>17.93))atomicOr(failure,128);
    const auto u=p[i];
    const int c=cell(u.x>>28,u.y>>28,u.z>>28);
    const int l=atomicAdd(w.counts+c,1);
    if(l<maxCell)w.slots[c*maxCell+l]=i;
    else atomicOr(failure,128);
}
__device__ inline bool excluded(int io,int jo,CgExclusions ex)
{
    for(int a=ex.start[io];a<ex.start[io+1];++a)
        if(ex.atoms[a]==jo)return true;
    return false;
}
__device__ inline unsigned hash(int j) { return (unsigned(j)*2654435769U)>>24; }
__global__ void countContacts(Workspace w,const uint4* __restrict__ p,CgStep s,CgExclusions ex,int stride)
{
    constexpr int blockSize=128;
    __shared__ int seen[blockSize/32][hashSize];
    const int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    const int lane=threadIdx.x&31;
    if(i>=s.nAtoms)return;
    Bin* b=w.bins+((*s.epochStartStep+s.epochOffset)%50)%stride;
    if(i==0 && lane==0)
    {
        atomicAdd(&b->steps,1);
        atomicAdd(&b->invVolume,1.0/(s.box[0]*s.box[1]*s.box[2]));
    }
    int* keys=seen[threadIdx.x/32];
    #pragma unroll
    for(int k=lane;k<hashSize;k+=32)keys[k]=-1;
    __syncwarp();
    const int count=s.ends[i]-i*s.rowCapacity;
#ifdef GMX5X_SHORT_OUTPUT_V2
    constexpr int width=8;
#else
    constexpr int width=4;
#endif
    const short* row=reinterpret_cast<const short*>(s.codes)+(i/8)*8*s.rowCapacity+(i%8)*width;
    const auto ai=p[i];
    const auto io=s.slots.origOfSlot[i];
    int inRange=0;
    const float sx=float(s.box[0])*0x1p-32f,sy=float(s.box[1])*0x1p-32f,sz=float(s.box[2])*0x1p-32f;
    auto dist2=[&](uint4 u) {
        const float dx=float(int(ai.x-u.x))*sx;
        const float dy=float(int(ai.y-u.y))*sy;
        const float dz=float(int(ai.z-u.z))*sz;
        return fmaf(dx,dx,fmaf(dy,dy,dz*dz));
    };
    for(int k=lane;k<count;k+=32)
    {
        int j=i+int(row[(k/width)*width*8+(k%width)]);
        if(j<0)j+=s.nAtoms;
        if(j>=s.nAtoms)j-=s.nAtoms;
        unsigned h=hash(j);
        int old;
        do
        {
            old=atomicCAS(keys+h,-1,j);
            h=(h+1)&255;
        } while(old!=-1 && old!=j);
        if(old==j || j==i || excluded(io,s.slots.origOfSlot[j],ex))atomicOr(s.failure,128);
        inRange+=dist2(p[j])<s.cutoff2;
    }
    __syncwarp();
    int actual=0,miss=0;
    float fx=0,fy=0,fz=0;
    const int ix=ai.x>>28,iy=ai.y>>28,iz=ai.z>>28;
    for(int d=0;d<27;d++)
    {
        const int c=cell(ix+d%3-1,iy+(d/3)%3-1,iz+d/9-1);
        const int size=min(w.counts[c],maxCell);
        for(int k=lane;k<size;k+=32)
        {
            const int j=w.slots[c*maxCell+k];
            const uint4 aj=p[j];
            const float rr=dist2(aj);
            if(i==j || rr>=1.12f*1.12f)continue;
            if(excluded(io,s.slots.origOfSlot[j],ex))continue;
            if(rr>=1.08f*1.08f)
            {
                const int bin=int((sqrtf(rr)-1.08f)*500.f);
                if(unsigned(bin)<20)atomicAdd(b->shells+bin,1ULL);
            }
            if(rr>=s.cutoff2)continue;
            actual++;
            unsigned h=hash(j);
            while(keys[h]!=-1 && keys[h]!=j)h=(h+1)&255;
            if(keys[h]==j) continue;
            miss++;
            const float2 c6c12=s.typedLj[ai.w*16+aj.w];
            const float ir2=1.f/rr,ir6=ir2*ir2*ir2;
            const float f=(c6c12.y*ir6-c6c12.x)*ir6*ir2;
            fx+=f*(float(int(ai.x-aj.x))*sx);
            fy+=f*(float(int(ai.y-aj.y))*sy);
            fz+=f*(float(int(ai.z-aj.z))*sz);
            const double pot=double(c6c12.y)*(ir6*ir6+s.repShift)/12.0-double(c6c12.x)*(ir6+s.dispShift)/6.0;
            atomicAdd(&b->lostPotential,pot*.5);
        }
    }
    #pragma unroll
    for(int k=16;k;k/=2)
    {
        actual+=__shfl_down_sync(full,actual,k);
        miss+=__shfl_down_sync(full,miss,k);
        inRange+=__shfl_down_sync(full,inRange,k);
        fx+=__shfl_down_sync(full,fx,k);
        fy+=__shfl_down_sync(full,fy,k);
        fz+=__shfl_down_sync(full,fz,k);
    }
    if(!lane)
    {
        atomicAdd(&b->actual,static_cast<unsigned long long>(actual));
        if(miss)
        {
            const float ff=fx*fx+fy*fy+fz*fz;
            atomicAdd(&b->missing,static_cast<unsigned long long>(miss));
            atomicAdd(&b->missForce2,double(ff));
            atomicMax(&b->maxMissForce,__float_as_uint(sqrtf(ff)));
        }
        if(inRange+miss!=actual)
        {
            atomicAdd(&b->extra,1ULL);
            atomicOr(s.failure,128);
        }
    }
}
} // namespace gmx5x::pair_audit
