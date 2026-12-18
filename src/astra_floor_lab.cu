// Frozen-frame probes and equivalent periodic coordinate transformations.
// Probe-only paths omit work to locate the performance floor. They are
// intentionally isolated from both the MD driver and performance claims.
#define GMX5X_FORCE_FIXTURES_ONLY
#include "astra_force_lab.cu"

namespace floor_lab
{
using namespace gmx5x;
constexpr int threads=128;
constexpr unsigned all=0xffffffffu;
struct Args
{
    lab::Data d;
    const uint4* coord;
};

template<int T,int U,int Mode,int Reciprocal>
__global__ void __launch_bounds__(threads) force(Args a)
{
    const auto& d=a.d;
    const auto* __restrict__ x=d.x;
    const auto* __restrict__ p=a.coord;
    const auto* __restrict__ table=d.lj;
    const auto* __restrict__ words=d.codes;
    const int tid=blockIdx.x*threads+threadIdx.x,i=tid/T,id=tid%T;
    float fx=0.f,fy=0.f,fz=0.f;
    if(i<d.n)
    {
        const int n=d.sizes[i]&65535;
        const auto* it=words+(tid/32)*(d.cap*(32/T))+(tid&31);
        const float4 xi=x[i];
        [[maybe_unused]] const uint4 pi=p[i];
        #pragma unroll U
        for(int k=id;k<n;k+=T,it+=32)
        {
            const unsigned c=*it;
            if constexpr(Mode==8) { fx+=float(c); continue; }
            const int j=c&131071;
            const float4 xj=x[j];
            if constexpr(Mode==7)
            {
                fx+=xj.x;
                fy+=xj.y;
                fz+=xj.z;
                continue;
            }
            float3 r=make_float3(xi.x-xj.x,xi.y-xj.y,xi.z-xj.z);
            if constexpr(Mode==0)
            {
                if(c>>31) r=nbnxmDisplacement(xi,xj,d.box,d.inv);
            }
            if constexpr(Mode==1)
            {
                r.x-=rintf(r.x*d.inv.x)*d.box.x;
                r.y-=rintf(r.y*d.inv.y)*d.box.y;
                r.z-=rintf(r.z*d.inv.z)*d.box.z;
            }
            if constexpr(Mode==2)
            {
                const uint4 pj=p[j];
                r.x=float(int(pi.x-pj.x))*(d.box.x*0x1p-32f);
                r.y=float(int(pi.y-pj.y))*(d.box.y*0x1p-32f);
                r.z=float(int(pi.z-pj.z))*(d.box.z*0x1p-32f);
            }
            if constexpr(Mode==3)
            {
                if(c>>31)
                {
                    const unsigned q=(c>>25)&63;
                    r.x-=float(int(q&3)-1)*d.box.x;
                    r.y-=float(int((q>>2)&3)-1)*d.box.y;
                    r.z-=float(int(q>>4)-1)*d.box.z;
                }
            }
            if constexpr(Mode==4)
            {
                const unsigned q=(c>>25)&63;
                const float3 v=make_float3((int(q&3)-1)*d.box.x,
                                    (int((q>>2)&3)-1)*d.box.y,(int(q>>4)-1)*d.box.z);
                r=q>=21 ? make_float3((xi.x-v.x)-xj.x,(xi.y-v.y)-xj.y,(xi.z-v.z)-xj.z)
                        : make_float3(xi.x-(xj.x+v.x),xi.y-(xj.y+v.y),xi.z-(xj.z+v.z));
            }
            const float2 param=(Mode==6)?d.ww:table[(c>>17)&255];
            const float rr=r.x*r.x+r.y*r.y+r.z*r.z;
            float inv2;
            if constexpr(Reciprocal==0) {const float s=rsqrtf(rr); inv2=s*s;}
            if constexpr(Reciprocal==1) asm("rcp.approx.ftz.f32 %0,%1;":"=f"(inv2):"f"(rr));
            if constexpr(Reciprocal==2) {float s;asm("rsqrt.approx.ftz.f32 %0,%1;":"=f"(s):"f"(rr));inv2=s*s;}
            const float inv6=inv2*inv2*inv2;
            const float f=rr<d.cutoff2?(param.y*inv6-param.x)*inv6*inv2:0.0f;
            fx=fmaf(r.x,f,fx);fy=fmaf(r.y,f,fy);fz=fmaf(r.z,f,fz);
        }
    }
    #pragma unroll
    for(int v=T/2;v;v/=2)
    {
        fx+=__shfl_xor_sync(all,fx,v);
        fy+=__shfl_xor_sync(all,fy,v);
        fz+=__shfl_xor_sync(all,fz,v);
    }
    if(id==0&&i<d.n) d.f[i]=make_float4(fx,fy,fz,0.f);
}

struct Study
{
    lab::Trial& t;
    Args a;
    template<int T,int U,int M,int P>
    void run()
    {
        const int n=t.d.n;
        auto issue=[&](){force<T,U,M,P><<<(n*T+threads-1)/threads,threads,0,t.stream>>>(a);};
        check(cudaMemsetAsync(t.d.f,0xff,n*sizeof(float4),t.stream));
        issue();
        check(cudaStreamSynchronize(t.stream));
        const auto out=read(t.d.f,n);
        double rel=0,norm=0;
        for(int i=0;i<n;++i)
        {
            const float f[3]={out[i].x,out[i].y,out[i].z};
            for(int c=0;c<3;++c)
            {
                const double ref=t.ref[i][c],err=ref-f[c];
                rel+=err*err; norm+=ref*ref;
            }
        }
        rel=std::sqrt(rel/norm);
        if(M==0||M==2||M==4) require(rel<5e-5,"FP64 force mismatch on periodic alternative");
        const auto us=timeGraph(t.stream,20,[&](){for(int k=0;k<12;++k) issue();})/12;
        std::printf("%d\t%d\t%d\t%d\t%d\t%.4f\t%d\t%.7g\t%s\n",n,t.stride,T,U,M,us,P,rel,
                    M>=5?"probe":rel<5e-5?"PASS":"FAIL");
        std::fflush(stdout);
    }
    template<int T,int U>
    void modes()
    {
        run<T,U,8,0>();run<T,U,7,0>();
        run<T,U,6,1>();run<T,U,5,1>();
        run<T,U,0,0>();run<T,U,0,1>();run<T,U,0,2>();
        run<T,U,1,1>();run<T,U,2,0>();run<T,U,2,1>();run<T,U,2,2>();
        run<T,U,3,1>();run<T,U,4,1>();
    }
    template<int T>
    void execute()
    {
        const int n=t.d.n,cap=t.d.cap;
        const auto sizes=read(t.d.sizes,n);
        const auto x=read(t.d.x,n);
        std::vector<uint4> fixed(n);
        auto scale=[](float v,float box){return unsigned(std::llrint(v*0x1p32/double(box)));};
        std::vector<unsigned> words(t.flat.size());
        for(int i=0;i<n;++i)
        {
            fixed[i]=make_uint4(scale(x[i].x,t.d.box.x),scale(x[i].y,t.d.box.y),scale(x[i].z,t.d.box.z),0);
            for(int k=0;k<(sizes[i]&65535);++k)
            {
                const unsigned c=t.flat[i*cap+k];
                const int idx=(i/(32/T))*(cap*(32/T))+(k/T)*32+(i%(32/T))*T+k%T;
                words.at(idx)=c|(unsigned((c>>25)!=21)<<31);
            }
        }
        Buffers b;
        a.coord=b.copy(fixed);
        check(cudaMemcpy(const_cast<unsigned*>(a.d.codes),words.data(),4*words.size(),cudaMemcpyHostToDevice));
        check(cudaDeviceSynchronize());
        modes<T,2>();modes<T,4>();modes<T,8>();
    }
};
}
int main(int argc,char** argv)
{
    try
    {
        require(argc==2,"Usage: floor_lab fixture.cgl");
        std::puts("n\tstride\tlanes\tunroll\tmode\tforce_us\trecip\trel_force\tstatus");
        for(int p:{4,8}) lab::Trial{}.runWith(HostSystem::load(argv[1]),p,[](lab::Trial& t){
            floor_lab::Study s{t,{t.d,nullptr}};
            s.execute<4>();s.execute<8>();s.execute<2>();
        });
        return 0;
    }
    catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
