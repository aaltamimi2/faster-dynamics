// Force-only, frozen-frame design experiments. This standalone tool uses
// the actual V8 list on a sorted production frame and checks each variant
// against an independent scalar double-precision force calculation.
// Nothing from this executable qualifies as a full simulation timing.
#define GMX5X_LIST_FIXTURES_ONLY
#include "astra_test_list.cu"
#include "astra_pbc.cuh"
#include <array>

namespace lab
{
struct Data
{
    int n,cap,water;
    float cutoff2;
    float3 box,inv;
    float2 ww;
    const float2* lj;
    const int* sizes;
    const unsigned* codes;
    const float4* x;
    float4* f;
};
constexpr int threads=128;

template<int T,bool Stripe,int Mode,bool Mask>
__global__ void __launch_bounds__(threads) force(Data d)
{
    const int id=blockIdx.x*threads+threadIdx.x, lane=id&31, i=id/T, sub=lane%T;
    float fx=0,fy=0,fz=0;
    const float4* __restrict__ x=d.x;
    const unsigned* __restrict__ words=d.codes;
    const float2* __restrict__ lj=d.lj;
    if(i<d.n)
    {
        const float4 a=x[i];
        const int flags=d.sizes[i];
        const int n=flags&0xffff;
        const int base=Stripe ? (id/32)*(d.cap*(32/T))+lane : i*d.cap+sub;
        constexpr int advance=Stripe?32:T;
        // Dispatch entire pure solvent groups outside the neighbor loop.
        // Tail groups automatically take the ordinary path.
        if constexpr(Mode>=2)
        {
            if((flags>>16)==3)
            {
                const float2 p=d.ww;
                const auto* c=words+base;
                #pragma unroll 4
                for(int k=sub;k<n;k+=T,c+=advance)
                {
                    const float4 b=x[*c&0x1ffffu];
                    const float u=a.x-b.x,v=a.y-b.y,w=a.z-b.z;
                    const float rr=u*u+v*v+w*w;
                    if(Mask || rr<d.cutoff2)
                    {
                        const float r=rsqrtf(rr),s=r*r,t=s*s*s;
                        const float f=rr<d.cutoff2 ? (p.y*t-p.x)*t*s : 0.f;
                        fx=fmaf(u,f,fx); fy=fmaf(v,f,fy); fz=fmaf(w,f,fz);
                    }
                }
            }
        }
        if(Mode<2 || (flags>>16)!=3)
        {
            const auto* c=words+base;
            #pragma unroll 4
            for(int k=sub;k<n;k+=T,c+=advance)
            {
                const unsigned code=*c;
                const float4 b=x[code&0x1ffffu];
                float3 z=make_float3(a.x-b.x,a.y-b.y,a.z-b.z);
                const int q=code>>25;
                if constexpr(Mode==1 || Mode==3)
                {
                    const int si=max(q,21),sj=min(q,21);
                    // Each component is 0 or +/- box. Shift the correct
                    // atom before subtraction for the stock FP32 image.
                    z.x=fmaf(float(1-(si&3)),d.box.x,a.x)-fmaf(float((sj&3)-1),d.box.x,b.x);
                    z.y=fmaf(float(1-((si>>2)&3)),d.box.y,a.y)-fmaf(float(((sj>>2)&3)-1),d.box.y,b.y);
                    z.z=fmaf(float(1-(si>>4)),d.box.z,a.z)-fmaf(float((sj>>4)-1),d.box.z,b.z);
                }
                else if(q!=21)
                    z=nbnxmDisplacement(a,b,d.box,d.inv);
                const float rr=z.x*z.x+z.y*z.y+z.z*z.z;
                if(Mask || rr<d.cutoff2)
                {
                    const float2 p=lj[(code>>17)&255];
                    const float r=rsqrtf(rr),s=r*r,t=s*s*s;
                    const float f=rr<d.cutoff2 ? (p.y*t-p.x)*t*s : 0.f;
                    fx=fmaf(z.x,f,fx); fy=fmaf(z.y,f,fy); fz=fmaf(z.z,f,fz);
                }
            }
        }
    }
    #pragma unroll
    for(int s=T/2;s;s/=2)
    {
        fx+=__shfl_xor_sync(0xffffffff,fx,s);
        fy+=__shfl_xor_sync(0xffffffff,fy,s);
        fz+=__shfl_xor_sync(0xffffffff,fz,s);
    }
    if(i<d.n && sub==0) d.f[i]=make_float4(fx,fy,fz,0.f);
}

struct Trial
{
    Data d{};
    cudaStream_t stream;
    std::vector<unsigned> flat;
    std::vector<std::array<double,3>> ref;
    int stride;

    template<int T,bool Stripe,int Mode,bool Mask>
    void measure()
    {
        const int blocks=(d.n*T+threads-1)/threads;
        auto launch=[&](){ force<T,Stripe,Mode,Mask><<<blocks,threads,0,stream>>>(d); };
        check(cudaMemsetAsync(d.f,0xff,sizeof(float4)*d.n,stream));
        launch();
        check(cudaStreamSynchronize(stream));
        const auto out=read(d.f,d.n);
        double e2=0,s2=0;
        for(int i=0;i<d.n;++i)
        {
            const float f[3]={out[i].x,out[i].y,out[i].z};
            for(int k=0;k<3;++k)
            {
                const double z=f[k]-ref[i][k];
                e2+=z*z;s2+=ref[i][k]*ref[i][k];
            }
        }
        const double rel=std::sqrt(e2/s2);
        if(!(rel<2.e-4))
            std::fprintf(stderr,"n=%d p=%d lanes=%d stripe=%d mode=%d mask=%d error=%g\n",
                         d.n,stride,T,int(Stripe),Mode,int(Mask),rel);
        require(rel<2.e-4,"Mismatch against independent LJ reference");
        const float time=timeGraph(stream,24,[&](){for(int k=0;k<12;++k) launch();})/12;
        std::printf("%d\t%d\t%d\t%d\t%d\t%d\t%.4f\t%.5g\n",d.n,stride,T,int(Stripe),Mode,int(Mask),time,rel);
        std::fflush(stdout);
    }

    template<int T,bool Stripe>
    void variants()
    {
        if(Stripe)
        {
            constexpr int group=32/T;
            std::vector<unsigned> dest(flat.size());
            for(int i=0;i<d.n;++i)
                for(int k=0;k<d.cap;++k)
                    dest.at((i/group)*(d.cap*group)+(k/T)*32+(i%group)*T+k%T)=flat[i*d.cap+k];
            check(cudaMemcpyAsync(const_cast<unsigned*>(d.codes),dest.data(),dest.size()*4,cudaMemcpyHostToDevice,stream));
            check(cudaStreamSynchronize(stream));
        }
        else
            check(cudaMemcpyAsync(const_cast<unsigned*>(d.codes),flat.data(),flat.size()*4,cudaMemcpyHostToDevice,stream));
        measure<T,Stripe,0,false>(); measure<T,Stripe,0,true>();
        measure<T,Stripe,1,true>();
        measure<T,Stripe,2,false>(); measure<T,Stripe,2,true>();
        measure<T,Stripe,3,true>();
    }

    template<class F>
    void runWith(HostSystem h,int p,F bench)
    {
        stride=p;
        const int n=h.size();
        const bool A=(n==5259);
        require((A || n==67566) && h.qAllZero && h.nTypes<=16 && h.waterType>=0,"Unexpected system");
        require(p==4 || p==8,"Unexpected pruning stride");
        for(auto& a:h.x)
        {
            auto wrap=[](float& v,float l){while(v<0) v+=l;while(v>=l) v-=l;};
            wrap(a.x,h.box[0]);wrap(a.y,h.box[1]);wrap(a.z,h.box[2]);
        }
        Fixture f(h);
        stream=f.stream;
        DeviceList list({n,4,A?1.411f:1.841f,A?(p==4?1.153f:1.224f):(p==4?1.170f:1.263f),
                         p,CgMaskMode::AtomExact,true,A?1:2},1536);
        list.rebuild(f.slots,f.box,f.ex,stream);
        list.prune(f.slots.x,f.box,stream);
        require(!list.getError(stream),"Bad fixture list");
        const auto a=read(list.inner(),1).front();
        const auto start=read(a.rowStart,n+1),end=read(a.rowEnd,n);
        const auto entries=materialize(a);
        const auto ids=read(f.slots.origOfSlot,n);
        const int cap=start[1];
        require(a.Ci==1 && cap%32==0,"Unsupported split layout");
        std::vector<int> sizes(n);
        flat.resize(((n+31)/32)*32*cap);
        ref.resize(n);
        int centerRows=0,pureRows=0;
        const float box[3]={float(h.box[0]),float(h.box[1]),float(h.box[2])};
        for(int i=0;i<n;++i)
        {
            const auto xi=h.x[ids[i]];
            bool direct=true,water=(xi.type==h.waterType);
            for(int k=start[i];k<end[i];++k)
            {
                const int j=pairJ(entries[k]);
                const auto xj=h.x[ids[j]];
                const float u[3]={xi.x,xi.y,xi.z},v[3]={xj.x,xj.y,xj.z};
                int q[3]={};
                for(int c=0;c<3;++c) q[c]=int(std::nearbyint((u[c]-v[c])/box[c]));
                const int shift=21+q[0]+4*q[1]+16*q[2];
                require(shift>=0 && shift<=42,"Unexpected periodic image");
                const unsigned types=(xi.type<<4)|xj.type;
                flat[k]=unsigned(j)|(types<<17)|(unsigned(shift)<<25);
                water&=(xj.type==h.waterType);
                direct&=shift==21;
                double r[3],rr=0;
                for(int c=0;c<3;++c)
                {
                    r[c]=shift>=21 ? double(u[c]-q[c]*box[c])-v[c] : double(u[c])-(v[c]+q[c]*box[c]);
                    rr+=r[c]*r[c];
                }
                if(rr<double(h.rvdw)*h.rvdw)
                {
                    const auto l=h.lj.at(xi.type*h.nTypes+xj.type);
                    const double s=1./rr, t=s*s*s;
                    const double factor=(l.c12x12*t-l.c6x6)*t*s;
                    for(int c=0;c<3;++c) ref[i][c]+=r[c]*factor;
                }
            }
            sizes[i]=(end[i]-start[i])|(int(direct)<<16)|(int(water)<<17);
            centerRows+=direct;
            pureRows+=water&&direct;
        }
        std::fprintf(stderr,"n=%d stride=%d central=%d central-water=%d\n",n,p,centerRows,pureRows);
        std::vector<float2> tab(256);
        for(int i=0;i<h.nTypes;++i) for(int j=0;j<h.nTypes;++j)
        {
            const auto c=h.lj.at(i*h.nTypes+j);
            tab[16*i+j]={c.c6x6,c.c12x12};
        }
        d={n,cap,h.waterType,h.rvdw*h.rvdw,make_float3(box[0],box[1],box[2]),
           make_float3(1.f/box[0],1.f/box[1],1.f/box[2]),tab.at(17*h.waterType),
           f.b.copy(tab),f.b.copy(sizes),f.b.copy(flat),f.slots.x,f.slots.f};
        check(cudaDeviceSynchronize());
        bench(*this);
    }
};
} // namespace lab

#ifndef GMX5X_FORCE_FIXTURES_ONLY
int main(int argc,char** argv)
{
    try
    {
        require(argc==2,"Usage: force_lab fixture.cgl");
        std::puts("n\tstride\tlanes\tstripe\tmode\tmask\tforce_us\trel_force");
        for(int p:{4,8}) lab::Trial{}.runWith(HostSystem::load(argv[1]),p,[](lab::Trial& t){
            t.variants<4,false>(); t.variants<4,true>(); t.variants<8,false>(); t.variants<8,true>();
            t.variants<2,false>(); t.variants<2,true>(); t.variants<1,false>(); t.variants<1,true>();
            t.variants<16,false>(); t.variants<16,true>();
        });
        return 0;
    }
    catch(const std::exception& e){ std::fprintf(stderr,"FAIL: %s\n",e.what());return 1; }
}
#endif
