// Specialization of the full, atom-masked search for a four-atom row
// within one yz column. Split off rows requiring arbitrary exclusions or
// spanning several columns. The general search remains the oracle/fallback.
#ifndef GMX5X_ASTRA_UNIFORM_CUH
#define GMX5X_ASTRA_UNIFORM_CUH
template<int Unroll,int Pbc,int Clip>
__global__ void __launch_bounds__(kBlock)
uniformStrips(CgSlots slots,CgListConfig cfg,CgExclusions ex,const unsigned* __restrict__ keys,
              const Grid* grid,const int* __restrict__ start,Rows out)
{
    const int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    const int i=row*4,n=cfg.nAtoms,lane=threadIdx.x&31;
    if(i>=n) return;
    const Grid g=*grid;
    const auto box=g.length;
    const float4* __restrict__ x=slots.x;
    const int first=keys[i]>>kLow,last=keys[min(i+3,n-1)]>>kLow;
    const int yz=first/g.nx,iz0=yz/g.ny,iy0=yz-iz0*g.ny;
    const int ix0=first-yz*g.nx,ix1=last-yz*g.nx;
    bool slow=i+3>=n || g.images || cfg.cellsPerRlist!=2 || min(g.nx,min(g.ny,g.nz))<8
             || ix1>=g.nx || ix1>ix0+1;
#ifdef GMX5X_FINE_COLUMN
    slow|=cfg.cellBits!=14;
    constexpr int scale=4,origin=kFineBase;
#else
    constexpr int scale=1,origin=0;
#endif
    if(!slow && ex.start)
    {
        #pragma unroll
        for(int m=0;m<4;++m)
        {
            const int o=slots.origOfSlot[i+m];
            slow|=ex.start[o]!=ex.start[o+1];
        }
    }
    if(slow)
    {
        if(!lane)out.count[row]=-1;
        return;
    }
    float4 a[4];
    float xl=box.x,xh=0,yl=box.y,yh=0,zl=box.z,zh=0;
    #pragma unroll
    for(int m=0;m<4;++m)
    {
        a[m]=x[i+m];
        xl=fminf(xl,a[m].x);xh=fmaxf(xh,a[m].x);
        yl=fminf(yl,a[m].y);yh=fmaxf(yh,a[m].y);
        zl=fminf(zl,a[m].z);zh=fmaxf(zh,a[m].z);
    }
    const auto xs=Span(ix0,ix1,2,g.nx),ys=Span(iy0,iy0,2,g.ny),zs=Span(iz0,iz0,2,g.nz);
    const int split=xs.c!=xs.d;
    const bool plain=ix0>=2&&ix1<g.nx-2&&iy0>=2&&iy0<g.ny-2&&iz0>=2&&iz0<g.nz-2;
    const float rr=cfg.outer*cfg.outer;
#ifdef GMX5X_INITIAL_MASK
    const int water=cfg.waterType;
#else
    constexpr int water=-1;
#endif
    const int segments=25<<split;
    const float hy=box.y/g.ny,hz=box.z/g.nz,invX=g.nx/box.x;
    const float pad=cfg.outer+0.0001f;
    const unsigned before=(1U<<lane)-1U,through=before|(1U<<lane);
    int used=0;
    for(int base=0;base<segments;base+=32)
    {
        const int k=lane+base,seq=k>>split,iy=ys.at(seq%5),iz=zs.at(seq/5);
        // A strip has a single periodic shift for all four particles.
        const int qx=split?((k&1)?int(ix0<2):-int(ix1>=g.nx-2)):0;
        const int qy=int(iy-iy0>2)-int(iy0-iy>2),qz=int(iz-iz0>2)-int(iz0-iz>2);
        const float sy=qy*box.y,sz=qz*box.z,sx=qx*box.x;
        [[maybe_unused]] const int shift=21+qx+4*qy+16*qz;
        int lo=0,len=0;
        if(k<segments)
        {
            int b=(k&split)?xs.c:xs.a,e=(k&split)?xs.d:xs.b;
            b*=scale; e*=scale;
            const float y=(iy+.5f)*hy-sy,z=(iz+.5f)*hz-sz;
            float reach=-1.f;
#ifdef GMX5X_TIGHT_X
            float left=box.x+pad,right=-pad;
            #pragma unroll
            for(int m=0;m<4;++m)
            {
                const float dy=fmaxf(0.f,fabsf(y-a[m].y)-.5f*hy);
                const float dz=fmaxf(0.f,fabsf(z-a[m].z)-.5f*hz);
                const float q=pad*pad-(dy*dy+dz*dz);
                const float dx=sqrtf(fmaxf(q,0.f));
                if(q>=0)
                {
                    left=fminf(left,a[m].x-dx);
                    right=fmaxf(right,a[m].x+dx);
                }
                reach=fmaxf(reach,q);
            }
            b=max(b,__float2int_rd((left+sx)*invX*scale));
            e=min(e,1+__float2int_rd((right+sx)*invX*scale));
#else
            if constexpr(Clip<2)
            {
                const float dy=fmaxf(0.f,fmaxf(y-yh,yl-y)-.5f*hy);
                const float dz=fmaxf(0.f,fmaxf(z-zh,zl-z)-.5f*hz);
                reach=pad*pad-(dy*dy+dz*dz);
            }
            else
            {
                #pragma unroll
                for(int m=0;m<4;++m)
                {
                    const float dy=fmaxf(0.f,fabsf(y-a[m].y)-.5f*hy);
                    const float dz=fmaxf(0.f,fabsf(z-a[m].z)-.5f*hz);
                    reach=fmaxf(reach,pad*pad-(dy*dy+dz*dz));
                }
            }
            if constexpr(Clip)
            {
                const float dx=sqrtf(fmaxf(0.f,reach));
                b=max(b,__float2int_rd((xl+sx-dx)*invX*scale));
                e=min(e,1+__float2int_rd((xh+sx+dx)*invX*scale));
            }
#endif
            if(reach>=0 && e>b)
            {
                const int pos=origin+(iz*g.ny+iy)*g.nx*scale;
                lo=start[pos+b];len=start[pos+e]-lo;
            }
        }
        // Non-repeated prefix offsets make the REDUX.OR owner search
        // well-defined even when rows have empty or rejected strips.
        if(!len)lo=n;
        len=k<segments?max(1,len):0;
        int end=len;
        #pragma unroll
        for(int s=1;s<=16;s*=2)
        {
            int q=__shfl_up_sync(kWarp,end,s);
            if(lane>=s)end+=q;
        }
        const int count=__shfl_sync(kWarp,end,31),bias=lo-end+len;
        #pragma unroll Unroll
        for(int offset=0;offset<count;offset+=32)
        {
            const int pos=lane+offset,t=end-offset;
            unsigned marks=t>0&&t<32?(1U<<t):0;
#if __CUDA_ARCH__ >= 800
            marks=__reduce_or_sync(kWarp,marks);
#else
            #pragma unroll
            for(int b=1;b<32;b*=2) marks|=__shfl_xor_sync(kWarp,marks,b);
#endif
            const int owner=(__popc(__ballot_sync(kWarp,t<=0))+__popc(through&marks))&31;
            const int slot=pos+__shfl_sync(kWarp,bias,owner);
            const bool valid=pos<count && slot<n;
            const int j=valid?slot:0;
            const auto u=x[j];
            SearchMask bits;
            unsigned& mask=bits.outer;
            bool central=true;
            if(Pbc!=2 && plain)
            {
                #pragma unroll
                for(int m=0;m<4;++m) bits.set(Box::direct2(a[m],u),m,rr,cfg.inner*cfg.inner);
            }
            else
            {
                float3 d;
                if constexpr(Pbc==1)
                {
                    const int q=__shfl_sync(kWarp,shift,owner);
                    d=make_float3(((q&3)-1)*box.x,(((q>>2)&3)-1)*box.y,((q>>4)-1)*box.z);
                    central=q==21;
                }
                else
                {
                    d=make_float3(__shfl_sync(kWarp,sx,owner),__shfl_sync(kWarp,sy,owner),
                                  __shfl_sync(kWarp,sz,owner));
                    central=(d.x==0&&d.y==0&&d.z==0);
                }
                #pragma unroll
                for(int m=0;m<4;++m)
                {
                    const float dx=(a[m].x-u.x)+d.x,dy=(a[m].y-u.y)+d.y,dz=(a[m].z-u.z)+d.z;
                    bits.set(fmaf(dx,dx,fmaf(dy,dy,dz*dz)),m,rr,cfg.inner*cfg.inner);
                }
            }
            if((j>>2)==row)mask&=~(1U<<(j&3));
            const unsigned votes=__ballot_sync(kWarp,valid&&mask);
            const int dest=used+__popc(votes&before);
            if(valid&&mask&&dest<out.capacity)
                out.entries[row*out.capacity+dest]=packPair(bits.tag(j,u.w,water),mask)|(unsigned(central)<<31);
            used+=__popc(votes);
        }
    }
    out.finish(row,used);
}
#endif
