// Frozen positions, complete 1x1 directed rows. Controlled ablations use
// the same physical data and force reference as the first force lab.
#define GMX5X_FORCE_FIXTURES_ONLY
#include "astra_force_lab.cu"

namespace stream_lab
{
using namespace gmx5x;
constexpr int block=128;
constexpr unsigned all=0xffffffff;
struct Arguments
{
    lab::Data d;
    const int* order;
};
template<int T,int V,int U,int Mode,bool Approx,int Cache>
__global__ void __launch_bounds__(block) evaluate(Arguments arg)
{
    const auto& d=arg.d;
    const float4* __restrict__ x=d.x;
    const auto* __restrict__ words=d.codes;
    const float2* __restrict__ lj=d.lj;
    const int id=blockIdx.x*block+threadIdx.x,lane=threadIdx.x&31,sub=id%T;
    const int source=id/T;
    const int i=source>=d.n?d.n:(arg.order?arg.order[source]:source);
    const int flags=i<d.n?d.sizes[i]:0;
    const int count=flags&0xffff;
    const bool pure=__all_sync(all,(flags>>16)==3);
    const bool direct=__all_sync(all,(flags>>16)&1);
    float ax=0,ay=0,az=0;
    if(i<d.n)
    {
        const auto a=x[i];
        const auto* token=words+(id/32)*((32/T)*d.cap)+lane*V;
        #pragma unroll U
        for(int k=sub*V;k<count;k+=T*V,token+=32*V)
        {
            unsigned code[V];
            if constexpr(V==1) code[0]=token[0];
            else if constexpr(V==2)
            {
                const uint2 t=*reinterpret_cast<const uint2*>(token);
                code[0]=t.x; code[1]=t.y;
            }
            else
            {
                const uint4 t=*reinterpret_cast<const uint4*>(token);
                code[0]=t.x;code[1]=t.y;code[2]=t.z;code[3]=t.w;
            }
            #pragma unroll
            for(int q=0;q<V;++q)
            {
                const unsigned c=code[q];
                const int j=c&0x1ffff;
                float4 b;
                if constexpr(Cache==0) b=x[j];
                if constexpr(Cache==1) b=__ldcg(&x[j]);
                if constexpr(Cache==2) b=__ldg(&x[j]);
                float3 r=make_float3(a.x-b.x,a.y-b.y,a.z-b.z);
                if constexpr(Mode==0)
                {
                    if(c>>31) r=nbnxmDisplacement(a,b,d.box,d.inv);
                }
                else if constexpr(Mode==1 || Mode==2)
                {
                    if(!direct && (c>>31)) r=nbnxmDisplacement(a,b,d.box,d.inv);
                }
                else if constexpr(Mode==3)
                {
                    const int shift=(c>>25)&63;
                    if(c>>31)
                    {
                        const float3 shiftVec=make_float3(((shift&3)-1)*d.box.x,
                              (((shift>>2)&3)-1)*d.box.y,((shift>>4)-1)*d.box.z);
                        r=shift>21 ? make_float3((a.x-shiftVec.x)-b.x,(a.y-shiftVec.y)-b.y,(a.z-shiftVec.z)-b.z)
                                   : make_float3(a.x-(b.x+shiftVec.x),a.y-(b.y+shiftVec.y),a.z-(b.z+shiftVec.z));
                    }
                }
                const float2 p=(Mode==2 && pure)?d.ww:lj[(c>>17)&255];
                const float rr=r.x*r.x+r.y*r.y+r.z*r.z;
                float r2;
                if constexpr(Approx) asm("rcp.approx.f32 %0, %1;" : "=f"(r2) : "f"(rr));
                else { const float ri=rsqrtf(rr); r2=ri*ri; }
                const float r6=r2*r2*r2;
                const bool valid=V==1 || q+k<count;
                const float w=valid && rr<d.cutoff2 ? (p.y*r6-p.x)*r6*r2 : 0.f;
                ax=fmaf(w,r.x,ax); ay=fmaf(w,r.y,ay); az=fmaf(w,r.z,az);
            }
        }
    }
    #pragma unroll
    for(int step=T/2;step;step/=2)
    {
        ax+=__shfl_xor_sync(all,ax,step);
        ay+=__shfl_xor_sync(all,ay,step);
        az+=__shfl_xor_sync(all,az,step);
    }
    if(i<d.n && sub==0) d.f[i]={ax,ay,az,0.f};
}

struct Study
{
    lab::Trial& t;
    Arguments arg;
    int sorted=0;

    template<int T,int V,int U,int Mode,bool Approx,int Cache=0>
    void measure()
    {
        const auto n=t.d.n;
        auto issue=[&](){evaluate<T,V,U,Mode,Approx,Cache><<<(n*T+block-1)/block,block,0,t.stream>>>(arg);};
        check(cudaMemsetAsync(t.d.f,0xff,n*sizeof(float4),t.stream));
        issue();
        check(cudaStreamSynchronize(t.stream));
        const auto out=read(t.d.f,n);
        double rel=0,norm=0;
        for(int i=0;i<n;++i)
        {
            const float vals[3]={out[i].x,out[i].y,out[i].z};
            for(int c=0;c<3;++c)
            {
                const double want=t.ref[i][c],err=vals[c]-want;
                rel+=err*err; norm+=want*want;
            }
        }
        rel=std::sqrt(rel/norm);
        require(rel<5.e-5,"Bad force against FP64 reference");
        const auto us=timeGraph(t.stream,12,[&](){for(int p=0;p<6;++p) issue();})/6;
        std::printf("%d\t%d\t%d\t%d\t%d\t%.4f\t%d\t%d\t%d\t%d\t%.7g\n",
           n,t.stride,T,V,U,us,Mode,int(Approx),Cache,sorted,rel);
        std::fflush(stdout);
    }

    template<int T,int V>
    void layout()
    {
        const int n=t.d.n;
        const auto sizes=read(t.d.sizes,n);
        std::vector<int> ids(n);
        std::iota(ids.begin(),ids.end(),0);
        if(sorted)
        {
            // Group central and pure rows within a local band. Include
            // a version sorted globally by neighborhood size.
            const int band=sorted==1?128:n;
            for(int base=0;base<n;base+=band)
                std::stable_sort(ids.begin()+base,ids.begin()+std::min(n,base+band),
                                 [&](int a,int b){return sizes[a]<sizes[b];});
        }
        const int span=32/T;
        int cap=0;
        for(int k:sizes) cap=std::max(cap,k&0xffff);
        cap=((cap+T*V-1)/(T*V))*(T*V);
        arg.d.cap=cap;
        std::vector<unsigned> dest(((n+span-1)/span)*span*cap);
        for(int i=0;i<n;++i)
        {
            const int j=ids[i];
            const int kmax=sizes[j]&0xffff;
            for(int k=0;k<((kmax+V-1)/V)*V;++k)
            {
                const unsigned c=t.flat.at(j*t.d.cap+std::min(k,kmax-1));
                const auto ix=(i/span)*span*cap+(k/(T*V))*32*V+(i%span)*T*V+k%(T*V);
                dest.at(ix)=c|(unsigned((c>>25)!=21)<<31);
            }
        }
        check(cudaMemcpy(const_cast<unsigned*>(arg.d.codes),dest.data(),dest.size()*4,cudaMemcpyHostToDevice));
        Buffers buffers;
        arg.order=sorted?buffers.copy(ids):nullptr;
        check(cudaDeviceSynchronize());
        if(sorted==0)
        {
            measure<T,V,1,0,false>(); measure<T,V,2,0,false>(); measure<T,V,4,0,false>();
            measure<T,V,1,0,true>(); measure<T,V,2,0,true>(); measure<T,V,4,0,true>();
            measure<T,V,2,0,true,1>(); measure<T,V,2,0,true,2>();
            measure<T,V,2,3,true>();
        }
        measure<T,V,2,1,true>(); measure<T,V,2,2,true>();
    }
    void run()
    {
        for(int mode:{0,1,2})
        {
            sorted=mode;
            layout<4,1>();layout<4,2>();layout<4,4>();
            layout<8,1>();layout<8,2>();
            if(mode==0){ layout<2,1>();layout<2,2>();layout<2,4>(); }
        }
    }
};
}

int main(int argc,char** argv)
{
    try
    {
        require(argc==2,"Usage: stream_lab fixture.cgl");
        std::puts("n\tstride\tlanes\tvector\tunroll\tforce_us\tmode\trcp\tcache\tsort\trel_force");
        for(int p:{4,8}) lab::Trial{}.runWith(HostSystem::load(argv[1]),p,[](lab::Trial& t){
            stream_lab::Study{t,{t.d,nullptr}}.run();
        });
        return 0;
    }
    catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
