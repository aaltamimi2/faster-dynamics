// Compare contiguous block ranges with transposed CTA schedules to encourage
// reuse of x[j] among waves assigned to the same multiprocessor. Every
// permutation is a bijection. Correctness is also verified against FP64.
#define GMX5X_FORCE_FIXTURES_ONLY
#include "astra_force_lab.cu"

namespace swizzle
{
using namespace gmx5x;
static constexpr int pad=16384;
struct View
{
    lab::Data d;
    const unsigned short* codes;
    const uint4* p;
    const unsigned char* pure;
#ifdef GMX5X_CART_LAB
    const float4* shifted;
    const unsigned short* flags;
#endif
};
template<int Block,int Mode,int U>
__global__ void __launch_bounds__(Block) force(View data,int pitch)
{
    const auto& d=data.d;
    const int physical=blockIdx.x;
    int block=physical;
    if(pitch>1)
    {
        const unsigned y=unsigned(physical)/unsigned(pitch),x=physical-y*pitch;
        const unsigned height=gridDim.x/unsigned(pitch);
        block=y+x*height+min(x,gridDim.x-height*pitch);
    }
    const int id=block*Block+threadIdx.x,i=id>>2,w=id>>5,lane=id&31;
    float fx=0,fy=0,fz=0;
    const auto* __restrict__ x=d.x;
    const auto* __restrict__ p=data.p;
    const auto* __restrict__ lj=d.lj;
    const auto* __restrict__ c=d.codes;
    const auto* __restrict__ shortCodes=data.codes;
    if(i<d.n)
    {
        const int count=d.sizes[i]&65535;
        const int start=w*8*d.cap+lane;
        constexpr bool cube=(Mode>=20 && Mode<=23) || Mode==31 || Mode==33;
        const float scale=d.box.x*0x1p-32f;
        const float scale2=scale*scale;
        auto add=[&](float u,float v,float z,float2 l){
            const float dot=u*u+v*v+z*z;
            float rr=cube ? dot*scale2 : dot;
            float s;
            if constexpr(Mode==21 || Mode==23)
            {
                asm("rcp.approx.ftz.f32 %0,%1;":"=f"(s):"f"(dot));
                s*=1.0f/scale2;
            }
            else asm("rcp.approx.ftz.f32 %0,%1;":"=f"(s):"f"(rr));
            const float t=s*s*s;
            const bool live=Mode==22 || Mode==23 ? dot<d.cutoff2/scale2 : rr<d.cutoff2;
            const float f=live ? (l.y*t-l.x)*t*s:0.f;
            fx=fmaf(u,f,fx);fy=fmaf(v,f,fy);fz=fmaf(z,f,fz);
        };
        if constexpr(Mode==0)
        {
            const auto a=x[i];
            #pragma unroll U
            for(int k=lane&3,j=start;k<count;k+=4,j+=32)
            {
                const auto code=c[j];
                const auto b=x[code&131071U];
                const auto d0=code>>31?nbnxmDisplacement(a,b,d.box,d.inv):
                               make_float3(a.x-b.x,a.y-b.y,a.z-b.z);
                add(d0.x,d0.y,d0.z,lj[(code>>17)&255U]);
            }
        }
        else if constexpr(Mode==1 || cube || Mode>=30)
        {
            const uint4 a=p[i];
            auto eval=[&](uint4 b,float2 l){
                add(float(int(a.x-b.x))*(cube?1.f:d.box.x*0x1p-32f),
                    float(int(a.y-b.y))*(cube?1.f:d.box.y*0x1p-32f),
                    float(int(a.z-b.z))*(cube?1.f:d.box.z*0x1p-32f),l);
            };
            const unsigned base=a.w*16;
            if constexpr(Mode>=30)
            {
                const int sub=lane&3, j0=start+sub+28*(sub>>1);
                auto run=[&](auto pure){
                    auto one=[&](int dl){
                        const uint4 b=p[i+dl];
                        if constexpr(decltype(pure)::value) eval(b,d.ww);
                        else eval(b,lj[base+b.w]);
                    };
                    #pragma unroll U
                    for(int k=2*sub,j=j0;k<count;k+=8,j+=64)
                    {
                        const short2 word=*reinterpret_cast<const short2*>(shortCodes+j);
                        if constexpr(Mode>=32)
                        {
                            const int dl=k+1<count?word.y:0;
                            one(word.x);
                            if(dl) one(dl);
                        }
                        else
                        {
                            one(word.x);
                            if(k+1<count) one(word.y);
                        }
                    }
                };
                if(data.pure[w])run(std::true_type{});
                else run(std::false_type{});
            }
            else if(data.pure[w])
            {
                #pragma unroll U
                for(int k=lane&3,j=start;k<count;k+=4,j+=32)
                {
                    const int delta=short(shortCodes[j]);
                    eval(p[i+delta],d.ww);
                }
            }
            else
            {
                #pragma unroll U
                for(int k=lane&3,j=start;k<count;k+=4,j+=32)
                {
                    const int delta=short(shortCodes[j]);
                    const uint4 b=p[i+delta];
                    eval(b,lj[base+b.w]);
                }
            }
        }
#ifdef GMX5X_CART_LAB
        else
        {
            constexpr bool ghost=Mode>=10;
            constexpr int policy=Mode%10;
            constexpr bool flagged=policy==2 || policy==3;
            const unsigned short* __restrict__ values=flagged?data.flags:shortCodes;
            const int correction=i<d.n/2?d.n:-d.n;
            const float4 a=x[i];
            const unsigned ti=__float_as_uint(a.w)<<4;
            const auto calc=[&](int word,auto params) {
                const int delta=flagged?int(unsigned(word)<<17)>>17:short(word);
                const int j=i+delta;
                const float4 b=ghost?data.shifted[j]:x[unsigned(j)>=unsigned(d.n)?j+correction:j];
                const float2 par=params(b);
                float3 r=make_float3(a.x-b.x,a.y-b.y,a.z-b.z);
                const bool image=flagged?bool(word>>15):
                    (policy==4||policy==5?r.x*r.x+r.y*r.y+r.z*r.z>4.f:true);
                if(image)
                {
                    if constexpr(Mode%2==1)
                    {
                        r.x-=rintf(r.x*d.inv.x)*d.box.x;
                        r.y-=rintf(r.y*d.inv.y)*d.box.y;
                        r.z-=rintf(r.z*d.inv.z)*d.box.z;
                    }
                    else r=nbnxmDisplacement(a,b,d.box,d.inv);
                }
                add(r.x,r.y,r.z,par);
            };
            if(data.pure[w])
            {
                #pragma unroll U
                for(int k=lane&3,j=start;k<count;k+=4,j+=32)
                    calc(values[j],[&](float4){return d.ww;});
            }
            else
            {
                #pragma unroll U
                for(int k=lane&3,j=start;k<count;k+=4,j+=32)
                    calc(values[j],[&](float4 b){return lj[ti+__float_as_uint(b.w)];});
            }
        }
#endif
    }
    #pragma unroll
    for(int k=2;k;k/=2)
    {
        fx+=__shfl_xor_sync(0xffffffffU,fx,k);
        fy+=__shfl_xor_sync(0xffffffffU,fy,k);
        fz+=__shfl_xor_sync(0xffffffffU,fz,k);
    }
    if(i<d.n&&!(lane&3))
    {
        const float factor=(Mode>=20 && Mode<=23) || Mode==31 || Mode==33 ? d.box.x*0x1p-32f : 1.f;
        d.f[i]=make_float4(factor*fx,factor*fy,factor*fz,0);
    }
}

struct Trial
{
    lab::Trial& t;
    View v{};
    template<int B,int M,int U>
    void sweep()
    {
        const int n=v.d.n,blocks=(n*4+B-1)/B;
#if defined(GMX5X_CART_LAB) || defined(GMX5X_CUBIC_LAB) || defined(GMX5X_VECTOR_LAB)
        for(int pitch:{1,396,660})
#else
        for(int pitch:{1,2,3,4,6,8,12,16,22,32,33,44,48,64,65,66,67,68,72,88,99,128,132,144,198,256,264,330,396,528,660,792})
#endif
        {
            if(pitch>=blocks)continue;
            auto issue=[&](){force<B,M,U><<<blocks,B,0,t.stream>>>(v,pitch);};
            check(cudaMemsetAsync(v.d.f,0xff,sizeof(float4)*n,t.stream));
            issue();
            check(cudaStreamSynchronize(t.stream));
            const auto f=read(v.d.f,n);
            double err=0,norm=0;
            for(int i=0;i<n;++i)
            {
                const float a[3]={f[i].x,f[i].y,f[i].z};
                for(int k=0;k<3;++k)
                {
                    const double r=t.ref[i][k];
                    err+=(a[k]-r)*(a[k]-r);norm+=r*r;
                }
            }
            const double rel=std::sqrt(err/norm);
            require(rel<5e-5,"FP64 swizzle mismatch");
            const float us=timeGraph(t.stream,15,[&](){for(int k=0;k<8;++k)issue();})/8;
            std::printf("%d\t%d\t%d\t%d\t%d\t%.5f\t%d\t%.7g\n",n,t.stride,M,B,pitch,us,U,rel);
        }
    }
    template<int B>
    void runBlock()
    {
        sweep<B,0,2>();sweep<B,1,2>();sweep<B,1,4>();
#ifdef GMX5X_VECTOR_LAB
        require(v.d.box.x==v.d.box.y && v.d.box.z==v.d.box.x,"Cubic test needs a cube");
        sweep<B,30,1>();sweep<B,31,1>();sweep<B,32,1>();sweep<B,33,1>();
        sweep<B,30,2>();sweep<B,31,2>();sweep<B,32,2>();sweep<B,33,2>();
#endif
#ifdef GMX5X_CUBIC_LAB
        require(v.d.box.x==v.d.box.y && v.d.box.z==v.d.box.x,"Cubic test needs a cube");
        sweep<B,20,2>();sweep<B,21,2>();sweep<B,22,2>();sweep<B,23,2>();
        sweep<B,20,4>();sweep<B,21,4>();sweep<B,22,4>();sweep<B,23,4>();
#endif
#ifdef GMX5X_CART_LAB
        sweep<B,2,2>();sweep<B,3,2>();sweep<B,4,2>();sweep<B,5,2>();sweep<B,6,2>();sweep<B,7,2>();
        sweep<B,12,2>();sweep<B,13,2>();sweep<B,14,2>();sweep<B,15,2>();sweep<B,16,2>();sweep<B,17,2>();
        sweep<B,2,4>();sweep<B,7,4>();sweep<B,12,4>();sweep<B,17,4>();
#endif
    }
    void run()
    {
        v.d=t.d;
        const int n=t.d.n;
        require(n>=pad*2,"Need full B fixture");
        const auto sizes=read(t.d.sizes,n);
        const auto x=read(t.d.x,n);
        const int cap=144;
        v.d.cap=cap;
        std::vector<uint4> p(n+2*pad);
        auto q=[](float a,float b){return unsigned(std::llrint(a*0x1p32/double(b)));};
        std::vector<unsigned> large(((n+7)/8)*8*cap);
        std::vector<unsigned short> small(large.size());
#ifdef GMX5X_CART_LAB
        std::vector<float4> padded(n+2*pad);
        std::vector<unsigned short> flagged(large.size());
        for(int i=-pad;i<n+pad;++i)padded[i+pad]=x[(i+n)%n];
#endif
        std::vector<unsigned char> pure((n+7)/8,1);
        for(int i=0;i<n;++i)
        {
            const auto r=x[i];
            uint4 pos=make_uint4(q(r.x,t.d.box.x),q(r.y,t.d.box.y),q(r.z,t.d.box.z),0);
            std::memcpy(&pos.w,&r.w,4);
            p[i+pad]=pos;
            if(i<pad)p[i+pad+n]=pos;
            if(i>=n-pad)p[i+pad-n]=pos;
            const int count=sizes[i]&65535;
            require(count<=cap,"Swizzle cap");
            for(int k=0;k<count;++k)
            {
                const auto c=t.flat.at(i*t.d.cap+k);
                const int j=c&131071;
                const int raw=j-i;
                const int delta=raw>n/2?raw-n:(raw<-n/2?raw+n:raw);
                require(delta && std::abs(delta)<=pad,"Swizzle pad");
                const int addr=(i/8)*8*cap+(k/4)*32+(i%8)*4+k%4;
                pure[i/8]&=int((c>>17)&255)==17*t.d.water;
                large.at(addr)=c|(unsigned((c>>25)!=21)<<31);
                small.at(addr)=static_cast<unsigned short>(delta);
#ifdef GMX5X_CART_LAB
                require(delta<16384 && delta>=-16384,"Signed 15-bit overflow");
                flagged.at(addr)=(unsigned(delta)&32767U)|(unsigned((c>>25)!=21)<<15);
#endif
            }
        }
        Buffers b;
        v.d.codes=b.copy(large);v.codes=b.copy(small);v.p=b.copy(p)+pad;v.pure=b.copy(pure);
#ifdef GMX5X_CART_LAB
        v.shifted=b.copy(padded)+pad;v.flags=b.copy(flagged);
#endif
        check(cudaDeviceSynchronize());
#ifdef GMX5X_CART_LAB
        runBlock<64>();runBlock<128>();runBlock<256>();
#else
        runBlock<64>();runBlock<128>();runBlock<256>();runBlock<512>();runBlock<1024>();
#endif
    }
};
}
int main(int argc,char** argv)
{
    try
    {
        require(argc==2,"Usage: swizzle_lab B.cgl");
        std::puts("n\tstride\tmode\tblock\tpitch\tforce_us\tunroll\trel_force");
        for(int p:{8,4})lab::Trial{}.runWith(HostSystem::load(argv[1]),p,[](auto& t){swizzle::Trial{t}.run();});
        return 0;
    }
    catch(const std::exception& e){std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}
}
