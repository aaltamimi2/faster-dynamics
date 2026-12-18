// B row experiment. Encode central solvent neighbors as signed 16-bit
// displacements and leave every other contact in the full-precision generic
// loop. Position, force, cutoff and type arithmetic are unmodified.
#define GMX5X_FORCE_FIXTURES_ONLY
#include "astra_force_lab.cu"
namespace waterlab
{
using namespace gmx5x;
constexpr unsigned all=0xffffffffU;
constexpr int block=128;
struct Data
{
    lab::Data d;
    const int* counts;
    const short* water;
    const unsigned* other;
    int capW,capO;
};

template<int T,int U,int V,bool Fast,bool First>
__global__ void __launch_bounds__(block) force(Data arg)
{
    const auto& d=arg.d;
    const int id=blockIdx.x*block+threadIdx.x,i=id/T,lane=id&31,sub=id%T;
    const auto* __restrict__ x=d.x;
    const auto* __restrict__ lj=d.lj;
    float ax=0,ay=0,az=0;
    if(i<d.n)
    {
        const float4 a=x[i];
        const int counts=arg.counts[i];
        const int nw=counts&65535,no=counts>>16;
        #pragma unroll
        for(int step=0;step<2;++step)
        {
            if(step==int(!First))
            {
                const auto* it=arg.water+id/32*(32/T*arg.capW)+lane*V;
                const float2 p=d.ww;
                #pragma unroll U
                for(int k=sub*V;k<nw;k+=T*V,it+=32*V)
                {
                    int delta[V];
                    if constexpr(V==1) delta[0]=it[0];
                    else if constexpr(V==2)
                    {
                        const auto word=*reinterpret_cast<const short2*>(it);
                        delta[0]=word.x; delta[1]=word.y;
                    }
                    else
                    {
                        const auto word=*reinterpret_cast<const short4*>(it);
                        delta[0]=word.x; delta[1]=word.y;
                        delta[2]=word.z; delta[3]=word.w;
                    }
                    #pragma unroll
                    for(int e=0;e<V;++e)
                    {
                        const auto b=x[i+delta[e]];
                        const float u=a.x-b.x,v=a.y-b.y,w=a.z-b.z,rr=u*u+v*v+w*w;
                        float r;
                        if constexpr(Fast) asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(rr));
                        else r=rsqrtf(rr);
                        const float s=r*r,t=s*s*s;
                        const float f=(V==1 || k+e<nw) && rr<d.cutoff2 ? (p.y*t-p.x)*t*s : 0.f;
                        ax=fmaf(u,f,ax);ay=fmaf(v,f,ay);az=fmaf(w,f,az);
                    }
                }
            }
            else
            {
                const auto* it=arg.other+id/32*(32/T*arg.capO)+lane;
                #pragma unroll 2
                for(int k=sub;k<no;k+=T,it+=32)
                {
                    const unsigned word=*it;
                    const auto b=x[word&0x1ffffU];
                    const float2 p=lj[(word>>17)&255];
                    const float3 r=(word>>25)==21 ? make_float3(a.x-b.x,a.y-b.y,a.z-b.z)
                                                     :nbnxmDisplacement(a,b,d.box,d.inv);
                    const float rr=r.x*r.x+r.y*r.y+r.z*r.z;
                    const float inv=rsqrtf(rr),s=inv*inv,t=s*s*s;
                    const float f=rr<d.cutoff2?(p.y*t-p.x)*t*s:0.f;
                    ax=fmaf(r.x,f,ax);ay=fmaf(r.y,f,ay);az=fmaf(r.z,f,az);
                }
            }
        }
    }
    #pragma unroll
    for(int j=T/2;j;j/=2)
    {
        ax+=__shfl_xor_sync(all,ax,j);ay+=__shfl_xor_sync(all,ay,j);az+=__shfl_xor_sync(all,az,j);
    }
    if(i<d.n && !sub) d.f[i]=make_float4(ax,ay,az,0.f);
}
struct Trial
{
    lab::Trial& base;
    Data arg;
    std::vector<int> counts;
    std::vector<short> water;
    std::vector<unsigned> other;

    template<int T,int U,int V,bool Fast,bool First>
    void measure()
    {
        const auto n=arg.d.n;
        auto issue=[&](){force<T,U,V,Fast,First><<<(n*T+block-1)/block,block,0,base.stream>>>(arg);};
        check(cudaMemsetAsync(arg.d.f,0xff,n*sizeof(float4),base.stream));
        issue();
        check(cudaStreamSynchronize(base.stream));
        const auto out=read(arg.d.f,n);
        double rel=0,norm=0;
        for(int i=0;i<n;++i)
        {
            const float vals[3]={out[i].x,out[i].y,out[i].z};
            for(int c=0;c<3;++c)
            {
                const double want=base.ref[i][c],err=vals[c]-want;
                rel+=err*err; norm+=want*want;
            }
        }
        rel=std::sqrt(rel/norm);
        require(rel<5.e-5,"Water force mismatch");
        const auto us=timeGraph(base.stream,16,[&](){for(int p=0;p<6;++p) issue();})/6;
        std::printf("%d\t%d\t%d\t%d\t%d\t%.4f\t%d\t%d\t%.7g\n",
                    n,base.stride,T,V,U,us,int(Fast),int(First),rel);
        std::fflush(stdout);
    }

    template<int T,int V>
    void layout()
    {
        const int n=arg.d.n;
        constexpr int width=32/T;
        const int rows=((n+width-1)/width)*width;
        std::vector<unsigned> longList(rows*arg.capO);
        std::vector<short> shortList(rows*arg.capW);
        for(int i=0;i<n;++i)
        {
            const int nw=counts[i]&65535,no=counts[i]>>16;
            for(int k=0;k<((nw+V-1)/V)*V;++k)
            {
                const int at=i/width*width*arg.capW+(k/(T*V))*32*V+(i%width)*T*V+k%(T*V);
                shortList.at(at)=water[i*arg.capW+std::min(k,nw-1)];
            }
            for(int k=0;k<no;++k)
                longList.at(i/width*width*arg.capO+(k/T)*32+(i%width)*T+k%T)=other[i*arg.capO+k];
        }
        Buffers b;
        arg.water=b.copy(shortList);arg.other=b.copy(longList);arg.counts=b.copy(counts);
        check(cudaDeviceSynchronize());
        measure<T,1,V,true,true>();measure<T,2,V,true,true>();measure<T,4,V,true,true>();
        measure<T,2,V,false,true>();measure<T,2,V,true,false>();
    }
    void run()
    {
        const auto& d=arg.d;
        const auto sizes=read(d.sizes,d.n);
        arg.capW=arg.capO=d.cap;
        counts.resize(d.n);
        water.resize(d.n*d.cap);
        other.resize(d.n*d.cap);
        int w=0,o=0;
        for(int i=0;i<d.n;++i)
        {
            int a=0,b=0;
            for(int k=0;k<(sizes[i]&65535);++k)
            {
                unsigned c=base.flat[i*d.cap+k];
                const int delta=int(c&0x1ffffU)-i;
                if((c>>25)==21 && int((c>>17)&255)==17*d.water && delta>=-32768 && delta<=32767)
                    water[i*d.cap+a++]=short(delta);
                else
                    other[i*d.cap+b++]=c;
            }
            counts[i]=(b<<16)|a;
            w+=a; o+=b;
        }
        std::fprintf(stderr,"p=%d central_water=%d generic=%d\n",base.stride,w,o);
        layout<2,1>();layout<2,2>();layout<2,4>();
        layout<4,1>();layout<4,2>();layout<4,4>();
        layout<8,1>();layout<8,2>();layout<8,4>();
    }
};
}
int main(int argc,char** argv)
{
    try
    {
        require(argc==2,"Usage: water_lab fixture.cgl");
        std::puts("n\tstride\tlanes\tvector\tunroll\tforce_us\tfast\twater_first\trel_force");
        for(int p:{4,8}) lab::Trial{}.runWith(HostSystem::load(argv[1]),p,[](lab::Trial& t){
            waterlab::Trial{t,{t.d,nullptr,nullptr,nullptr,0,0},{},{},{}}.run();
        });
        return 0;
    }
    catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
