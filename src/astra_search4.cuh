// Included inside gmx5x::list_impl. 4 x 1 directed B outer list.
// A warp loads 32 ordered, disjoint x strips (one y,z pair per strip,
// two when the periodic x interval straddles the end of a box).
// Flattening their variable lengths removes the short tail on every strip.
#ifndef GMX5X_ASTRA_SEARCH4_CUH
#define GMX5X_ASTRA_SEARCH4_CUH

// At the search step the first prune uses exactly the same x. Cache
// its four validity bits in the otherwise unused high bits of j. The
// final intersection with the outer mask excludes self, topology
// exclusions, padding and every i beyond a partial row.
struct SearchMask
{
    unsigned outer=0;
#ifdef GMX5X_INITIAL_MASK
    unsigned inner=0;
#endif
    __device__ __forceinline__ void set(float d2,int bit,float r2,float inside2)
    {
        outer|=unsigned(d2<r2)<<bit;
#ifdef GMX5X_INITIAL_MASK
        inner|=unsigned(d2<inside2)<<bit;
#else
        (void)inside2;
#endif
    }
    __device__ __forceinline__ int tag(int j,float w,int water) const
    {
#ifdef GMX5X_INITIAL_MASK
        static_assert(kMaxListAtoms<=1<<17);
        j|=int(inner&outer&15U)<<17;
        j|=int(__float_as_int(w)==water)<<21;
#else
        (void)w; (void)water;
#endif
        return j;
    }
};

struct DirectedQuery
{
    float4 a[4];
    int orig[4];
    CgSlots slots;
    CgExclusions ex;
    Box box;
    Rows out;
    float rr;
    int n,row;
    bool interior,tight,excluded;
    float inner2=0;
    int water=-1;

    template<int Image>
    __device__ __forceinline__ void visit(int j,int& used) const
    {
        SearchMask bits;
        unsigned& keep=bits.outer;
        if(j<n)
        {
            const auto u=slots.x[j];
            bool direct=interior;
            if(interior)
            {
                #pragma unroll
                for(int l=0;l<4;++l)
                    bits.set(Box::direct2(a[l],u),l,rr,inner2);
            }
            else if(tight)
            {
                const float3 inv=box.inv;
                const float qx=-rintf((a[0].x-u.x)*inv.x);
                const float qy=-rintf((a[0].y-u.y)*inv.y);
                const float qz=-rintf((a[0].z-u.z)*inv.z);
                direct=(qx==0 && qy==0 && qz==0);
                const float3 boxSize=box.length;
                const float3 t=make_float3(qx*boxSize.x,qy*boxSize.y,qz*boxSize.z);
                #pragma unroll
                for(int l=0;l<4;++l)
                {
                    const float rx=a[l].x-u.x,ry=a[l].y-u.y,rz=a[l].z-u.z;
                    const float dx=Image==0?fmaf(qx,boxSize.x,rx):(rx+t.x);
                    const float dy=Image==0?fmaf(qy,boxSize.y,ry):(ry+t.y);
                    const float dz=Image==0?fmaf(qz,boxSize.z,rz):(rz+t.z);
                    bits.set(fmaf(dx,dx,fmaf(dy,dy,dz*dz)),l,rr,inner2);
                }
            }
            else
            {
                #pragma unroll
                for(int l=0;l<4;++l)
                    bits.set(box.distance2(a[l],u),l,rr,inner2);
            }
            if((j>>2)==row) keep&=~(1U<<(j&3));
            if(excluded && keep)
            {
                const int jo=slots.origOfSlot[j];
                const int end=ex.start[jo+1];
                for(int k=ex.start[jo];k<end;++k)
                {
                    const int b=ex.atoms[k];
                    #pragma unroll
                    for(int l=0;l<4;++l) if(orig[l]==b) keep&=~(1U<<l);
                }
            }
            if(row*4+4>n) keep&=(1U<<(n-row*4))-1U;
            j=bits.tag(j,u.w,water);
            if(direct) j|=1<<23;
        }
        out.append(row,used,j,keep);
    }
};

template<int Pack,int Trim,int Image>
__global__ void __launch_bounds__(kBlock)
findFour(CgSlots slots,const double* lengths,CgListConfig cfg,CgExclusions ex,
         const unsigned* keys,const Grid* grid,const int* __restrict__ start,Rows out)
{
    const int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    const int i0=row*4,n=cfg.nAtoms,lane=threadIdx.x&31;
    if(i0>=n) return;
    if constexpr(Pack==3)
        if(out.count[row]!=-1) return; // already emitted by the uniform strip pass
    const Grid g=*grid;
    const Box b(lengths);
    const auto size=b.length;
    const int r=cfg.cellsPerRlist;
    const float safe=cfg.outer+1.e-5f;
    int xmin=g.nx,xmax=0,ymin=g.ny,ymax=0,zmin=g.nz,zmax=0;
#ifdef GMX5X_SEAM
    int xlow=g.nx,xhigh=0,ylow=g.ny,yhigh=0;
#endif
    DirectedQuery query{{},{},slots,ex,b,out,cfg.outer*cfg.outer,n,row,!g.images,!g.images,false};
#ifdef GMX5X_INITIAL_MASK
    query.inner2=cfg.inner*cfg.inner;
    query.water=cfg.waterType;
#endif
    float xl=size.x,xh=0;
    #pragma unroll
    for(int l=0;l<4;++l)
    {
        const int i=min(i0+l,n-1);
        const unsigned cell=keys[i]>>kLow;
        const int yz=cell/g.nx,z=yz/g.ny,x=cell-yz*g.nx,y=yz-z*g.ny;
        xmin=min(xmin,x); xmax=max(xmax,x);
        ymin=min(ymin,y); ymax=max(ymax,y);
        zmin=min(zmin,z); zmax=max(zmax,z);
#ifdef GMX5X_SEAM
        // A cluster that straddles two adjacent linearized strips often
        // spans the last and first x cell. Test the equivalent lifted arc
        // so those four atoms don't trigger a scan of the entire box.
        const int xp=x+(x<g.nx/2?g.nx:0),yp=y+(y<g.ny/2?g.ny:0);
        xlow=min(xlow,xp);xhigh=max(xhigh,xp);
        ylow=min(ylow,yp);yhigh=max(yhigh,yp);
#endif
        const auto a=slots.x[i];
        const int o=slots.origOfSlot[i];
        query.a[l]=a;
        query.orig[l]=o;
        query.excluded|=ex.start && ex.start[o]!=ex.start[o+1];
        query.interior &= a.x>=safe && a.x<=size.x-safe && a.y>=safe && a.y<=size.y-safe
                       && a.z>=safe && a.z<=size.z-safe;
        query.tight &= fabsf(a.x-query.a[0].x)<.5f*size.x-safe
                    && fabsf(a.y-query.a[0].y)<.5f*size.y-safe
                    && fabsf(a.z-query.a[0].z)<.5f*size.z-safe;
        xl=fminf(xl,a.x); xh=fmaxf(xh,a.x);
    }
#ifdef GMX5X_SEAM
    if(xhigh-xlow<xmax-xmin){xmin=xlow;xmax=xhigh;}
    if(yhigh-ylow<ymax-ymin){ymin=ylow;ymax=yhigh;}
#endif
    const Span xs(xmin,xmax,r,g.nx),ys(ymin,ymax,r,g.ny),zs(zmin,zmax,r,g.nz);
    const int ny=ys.size(),split=xs.c!=xs.d,segments=(ny*zs.size())<<split;
    [[maybe_unused]] const int laneMask=lane==31?-1:int((2U<<lane)-1);
    int used=0;
    for(int base=0;base<segments;base+=32)
    {
        const int index=base+lane;
        int lo=0,hi=0;
        if(index<segments)
        {
            const int yz=index>>split,k=yz/ny,iy=ys.at(yz-k*ny),iz=zs.at(k);
            const int cell=(iz*g.ny+iy)*g.nx;
            bool live=true;
            int x0=(index&split)?xs.c:xs.a;
            int x1=(index&split)?xs.d:xs.b;
            if constexpr(Trim>0)
            {
                if(!g.images)
                {
                    const float hy=size.y/g.ny,hz=size.z/g.nz;
                    const float cy=(iy+.5f)*hy,cz=(iz+.5f)*hz;
                    float dmin=1.e20f;
                    #pragma unroll
                    for(int l=0;l<4;++l)
                    {
                        const float y=fabsf(query.a[l].y-cy),z=fabsf(query.a[l].z-cz);
                        const float dy=fmaxf(0.f,fminf(y,size.y-y)-hy*.5f);
                        const float dz=fmaxf(0.f,fminf(z,size.z-z)-hz*.5f);
                        dmin=fminf(dmin,dy*dy+dz*dz);
                    }
                    const float pad=cfg.outer+1.e-4f;
                    const float reach2=pad*pad-dmin;
                    live=reach2>=0;
                    if constexpr(Trim>1)
                    {
                        if(!split && xl>pad && xh<size.x-pad && live)
                        {
                            const float rx=sqrtf(reach2),scale=g.nx/size.x;
                            x0=max(x0,__float2int_rd((xl-rx)*scale));
                            x1=min(x1,__float2int_rd((xh+rx)*scale)+1);
                        }
                    }
                }
            }
            if(live && x0<x1)
            {
                lo=start[cell+x0];
                hi=start[cell+x1];
            }
        }
        if constexpr(Pack==0)
        {
            for(int seg=0;seg<min(32,segments-base);++seg)
            {
                const int begin=__shfl_sync(kWarp,lo,seg),end=__shfl_sync(kWarp,hi,seg);
                for(int k=begin;k<end;k+=32)
                    query.visit<Image>(k+lane<end?k+lane:n,used);
            }
        }
        else
        {
            // Represent a zero-width strip by one invalid j. This keeps the
            // prefix sums strictly increasing so REDUX.OR preserves all ends.
            const int length=index<segments?max(1,hi-lo):0;
            int end=length;
            #pragma unroll
            for(int i=1;i<=16;i*=2)
            {
                const int d=__shfl_up_sync(kWarp,end,i);
                if(lane>=i) end+=d;
            }
            const int count=__shfl_sync(kWarp,end,31);
            const int bias=(lo<hi?lo:n)-end+length;
            for(int offset=0;offset<count;offset+=32)
            {
                const int k=offset+lane;
                int owner=0;
                if constexpr(Pack==1)
                {
                    #pragma unroll
                    for(int bit=16;bit;bit>>=1)
                    {
                        int limit=__shfl_sync(kWarp,end,owner+bit-1);
                        if(k>=limit) owner+=bit;
                    }
                }
                else
                {
                    const int t=end-offset;
                    const unsigned marker=(t>0 && t<32)?(1U<<t):0;
#if __CUDA_ARCH__ >= 800
                    const unsigned jumps=__reduce_or_sync(kWarp,marker);
#else
                    unsigned jumps=marker;
                    #pragma unroll
                    for(int b0=16;b0;b0/=2) jumps|=__shfl_xor_sync(kWarp,jumps,b0);
#endif
                    const int before=__popc(__ballot_sync(kWarp,t<=0));
                    owner=before+__popc(jumps&laneMask);
                }
                const int j=__shfl_sync(kWarp,bias,owner&31)+k;
                query.visit<Image>(k<count?j:n,used);
            }
        }
    }
    out.finish(row,used);
}
#endif
