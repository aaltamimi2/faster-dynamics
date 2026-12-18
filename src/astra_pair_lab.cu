// Compare 2x1 exact atom masks with periodized integer coordinates,
// independent of list construction and integrator time.
#define GMX5X_DUO_FIXTURES_ONLY
#include "astra_duo_lab.cu"

namespace pair_lab
{
using namespace gmx5x;
constexpr int block=128;
struct Data
{
    const uint4* q;
    const float4* x;
    float4* f;
    duo::Table table;
    float3 box,inv;
    float rrMax;
    int n;
};
__device__ __forceinline__ float3 diff(uint4 a,uint4 b,float3 box)
{
    return make_float3(float(int(a.x-b.x))*(0x1p-32f*box.x),
                       float(int(a.y-b.y))*(0x1p-32f*box.y),
                       float(int(a.z-b.z))*(0x1p-32f*box.z));
}
template<int T,int U,int Mode,int Mask>
__global__ void __launch_bounds__(block) force(Data d)
{
    const int id=blockIdx.x*block+threadIdx.x,row=id/T,sub=id%T;
    const int i=row*2;
    const uint4* __restrict__ q=d.q;
    const float4* __restrict__ x=d.x;
    const float4* __restrict__ lj=d.table.params;
    const unsigned* __restrict__ codes=d.table.words;
    float3 out[2]={};
    if(i<d.n)
    {
        const float4 a[2]={x[i],x[i+1]};
        const uint4 ia[2]={q[i],q[i+1]};
        const int count=d.table.size[row];
        const auto* it=codes+duo::at<T>(row,sub,d.table.capacity);
        #pragma unroll U
        for(int k=sub;k<count;k+=T,it+=32)
        {
            const unsigned c=*it;
            const unsigned j=c&0x1ffff;
            const uint4 ib=q[j];
            const float4 b=x[j];
            const float4 table=lj[(c>>17)&4095];
            const float2 params[2]={{table.x,table.y},{table.z,table.w}};
            #pragma unroll
            for(int l=0;l<2;++l)
            {
                float3 r;
                if constexpr(Mode==0)
                    r=c>>31?nbnxmDisplacement(a[l],b,d.box,d.inv):
                                make_float3(a[l].x-b.x,a[l].y-b.y,a[l].z-b.z);
                if constexpr(Mode==1)
                    r=diff(ia[l],ib,d.box);
                if constexpr(Mode==2)
                {
                    r=make_float3(a[l].x-b.x,a[l].y-b.y,a[l].z-b.z);
                    r.x-=rintf(r.x*d.inv.x)*d.box.x;
                    r.y-=rintf(r.y*d.inv.y)*d.box.y;
                    r.z-=rintf(r.z*d.inv.z)*d.box.z;
                }
                const float rr=r.x*r.x+r.y*r.y+r.z*r.z;
                const bool keep=((c>>(29+l))&1);
                float s;
                asm("rcp.approx.ftz.f32 %0,%1;":"=f"(s):"f"(rr));
                const float r6=s*s*s;
                const float scale=(params[l].y*r6-params[l].x)*r6*s;
                float f;
                if constexpr(Mask==0) f=keep&&rr<d.rrMax?scale:0.f;
                if constexpr(Mask==1) f=rr<(keep?d.rrMax:0.f)?scale:0.f;
                out[l].x=fmaf(r.x,f,out[l].x);out[l].y=fmaf(r.y,f,out[l].y);out[l].z=fmaf(r.z,f,out[l].z);
            }
        }
    }
    #pragma unroll
    for(int l=0;l<2;++l)
    {
        float3 z=out[l];
        #pragma unroll
        for(int k=T/2;k>0;k/=2)
        {
            z.x+=__shfl_xor_sync(0xffffffffU,z.x,k);
            z.y+=__shfl_xor_sync(0xffffffffU,z.y,k);
            z.z+=__shfl_xor_sync(0xffffffffU,z.z,k);
        }
        if(i<d.n&&sub==l)d.f[i+l]=make_float4(z.x,z.y,z.z,0);
    }
}

struct Trial
{
    duo_lab::Trial& t;
    Data d;
    template<int T,int U,int Mode,int Mask>
    void measure()
    {
        auto issue=[&](){force<T,U,Mode,Mask><<<(d.n/2*T+block-1)/block,block,0,t.stream>>>(d);};
        check(cudaMemsetAsync(d.f,0xff,d.n*sizeof(float4),t.stream));
        issue();
        check(cudaStreamSynchronize(t.stream));
        const auto f=read(d.f,d.n);
        double error=0,norm=0;
        for(int i=0;i<d.n;++i)
        {
            const float v[3]={f[i].x,f[i].y,f[i].z};
            for(int k=0;k<3;++k)
            {
                const double z=v[k]-t.ref[i][k];
                error+=z*z;norm+=t.ref[i][k]*t.ref[i][k];
            }
        }
        const double rel=std::sqrt(error/norm);
        require(rel<5.e-5,"2x1 PBC mismatch against FP64");
        const float us=timeGraph(t.stream,18,[&](){for(int k=0;k<10;++k)issue();})/10;
        std::printf("%d\t%d\t%d\t%d\t%d\t%.5f\t%d\t%.8g\n",d.n,t.stride,T,U,Mode,us,Mask,rel);
    }
    template<int T,int U>
    void choose()
    {
        measure<T,U,0,0>();measure<T,U,0,1>();
        measure<T,U,1,0>();measure<T,U,1,1>();
        measure<T,U,2,0>();measure<T,U,2,1>();
    }
    template<int T>
    void rows()
    {
        const int span=32/T,cap=d.table.capacity;
        std::vector<unsigned> flat(((t.rows.size()+span-1)/span)*span*cap);
        for(int row=0;row<int(t.rows.size());++row)
            for(int k=0;k<int(t.rows[row].size());++k)
                flat.at(duo::at<T>(row,k,cap))=t.rows[row][k];
        check(cudaMemcpy(const_cast<unsigned*>(d.table.words),flat.data(),4*flat.size(),cudaMemcpyHostToDevice));
        check(cudaDeviceSynchronize());
        choose<T,1>();choose<T,2>();choose<T,4>();
    }
    void run()
    {
        require(t.s.nAtoms%2==0,"2x1 fixed-point lab requires even atom count");
        const auto box=read(t.s.box,3);
        const float3 l=make_float3(box[0],box[1],box[2]);
        const auto x=read(t.s.slots.x,t.s.nAtoms);
        std::vector<uint4> u;
        auto q=[](float r,float s){return unsigned(std::llrint(r*0x1p32/double(s)));};
        for(auto a:x)u.push_back(make_uint4(q(a.x,l.x),q(a.y,l.y),q(a.z,l.z),0));
        Buffers b;
        d={b.copy(u),t.s.slots.x,t.s.slots.f,t.table,l,make_float3(1/l.x,1/l.y,1/l.z),
           t.s.cutoff2,t.s.nAtoms};
        rows<4>();rows<8>();rows<16>();rows<32>();
    }
};
}
int main(int argc,char** argv)
{
    try
    {
        require(argc==2,"Usage: pair_lab B.cgl");
        std::puts("n\tstride\tlanes\tunroll\tmode\tforce_us\tmask\trel_force");
        for(int p:{4,8})duo_lab::Trial{}.runWith(HostSystem::load(argv[1]),p,[](auto& t){
            pair_lab::Trial{t,{}}.run();
        });
        return 0;
    }
    catch(const std::exception& e){std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}
}
