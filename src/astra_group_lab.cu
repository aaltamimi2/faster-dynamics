// Compile with -DGMX5X_LIST_V14 and link the matching list object. This is a
// force-only experiment on frozen coordinates. Repeated launches accumulate
// in the same destination. Every accuracy test starts from zero.
#define GMX5X_LIST_FIXTURES_ONLY
#include "astra_test_list.cu"
#include "astra_group_nb.cuh"

namespace half_lab
{
using namespace gmx5x;
using grouped::Reduction;
struct Trial
{
    int stride=0;
    CgStep s{};
    cudaStream_t stream=nullptr;
    std::vector<std::array<double,3>> ref;
    double e=0,vir[6]={};

    void reference(const HostSystem& h,const CgPairList& v)
    {
        const int n=s.nAtoms;
        const auto ids=read(s.slots.origOfSlot,n);
        const auto start=read(v.rowStart,v.nGroups+1);
        const auto entries=materialize(v);
        const auto end=v.rowEnd?read(v.rowEnd,v.nGroups):std::vector<int>(start.begin()+1,start.end());
        std::int64_t count=0,active=0;
        require(v.Ci==4 && v.nGroups==(n+3)/4,"Unexpected layout");
        ref.resize(n);
        for(int row=0;row<v.nGroups;++row)
            for(int k=start[row];k<end[row];++k)
            {
                ++count;
                const unsigned word=entries[k];
                const int j=pairJ(word);
                const auto y=h.x.at(ids.at(j));
                for(int l=0;l<4;++l) if(pairMask(word)&(1U<<l))
                {
                    const int i=4*row+l;
                    require(i<j,"Invalid half-list pair");
                    const auto x=h.x.at(ids.at(i));
                    const float a[3]={x.x,x.y,x.z},b[3]={y.x,y.y,y.z};
                    int q[3];
                    for(int c=0;c<3;++c) q[c]=int(std::nearbyint((a[c]-b[c])/h.box[c]));
                    const int shift=q[0]+4*q[1]+16*q[2];
                    double d[3],rr=0;
                    for(int c=0;c<3;++c)
                    {
                        const float t=q[c]*float(h.box[c]);
                        d[c]=shift>=0 ? double(a[c]-t)-b[c] : double(a[c])-(b[c]+t);
                        rr+=d[c]*d[c];
                    }
                    if(rr>=double(h.rvdw)*h.rvdw) continue;
                    ++active;
                    const auto u=h.lj.at(x.type*h.nTypes+y.type);
                    const double r2=1./rr,r6=r2*r2*r2;
                    const double w=(u.c12x12*r6-u.c6x6)*r6*r2;
                    e+=u.c12x12*(r6*r6+h.repShift)/12.-u.c6x6*(r6+h.dispShift)/6.;
                    for(int c=0;c<3;++c)
                    {
                        ref[i][c]+=d[c]*w;
                        ref[j][c]-=d[c]*w;
                        vir[c]-=.5*d[c]*d[c]*w;
                    }
                    vir[3]-=.5*d[0]*d[1]*w;
                    vir[4]-=.5*d[0]*d[2]*w;
                    vir[5]-=.5*d[1]*d[2]*w;
                }
            }
        std::fprintf(stderr,"n=%d stride=%d entries=%lld active=%lld e=%.9g vir=%.9g\n",
                     n,stride,(long long)count,(long long)active,e,vir[0]+vir[1]+vir[2]);
    }

    template<int T,Reduction R,bool Pred,bool Recip>
    void measure()
    {
        auto launch=[&](){ grouped::launch<T,R,Pred,Recip>(s,stream); };
        check(cudaMemsetAsync(s.slots.f,0,s.nAtoms*sizeof(float4),stream));
        check(cudaMemsetAsync(s.forceVir6,0,sizeof(double)*6,stream));
        check(cudaMemsetAsync(s.potTerms6,0,sizeof(double)*6,stream));
        launch();
        check(cudaStreamSynchronize(stream));
        const auto out=read(s.slots.f,s.nAtoms);
        const auto v=read(s.forceVir6,6);
        const auto p=read(s.potTerms6,6);
        double f2=0,d2=0,v2=0,dv2=0;
        for(int i=0;i<s.nAtoms;++i)
        {
            const float f[3]={out[i].x,out[i].y,out[i].z};
            for(int c=0;c<3;++c)
            {
                const double z=f[c]-ref[i][c];
                d2+=z*z; f2+=ref[i][c]*ref[i][c];
            }
        }
        for(int c=0;c<6;++c)
        {
            const double want=R==Reduction::None?0:R==Reduction::Trace?(c==0?vir[0]+vir[1]+vir[2]:0):vir[c];
            const double z=v[c]-want;
            v2+=want*want; dv2+=z*z;
        }
        const double df=std::sqrt(d2/f2),dv=std::sqrt(dv2/std::max(v2,1.));
        const double de=R==Reduction::Energy?std::abs((p[0]-e)/e):std::abs(p[0]);
        const bool ok=df<2.e-4 && dv<1.e-4 && de<5.e-5 && !read(s.failure,1)[0];
        const float us=ok?timeGraph(stream,16,[&](){for(int k=0;k<8;++k) launch();})/8:-1;
        std::printf("%d\t%d\t%d\t%d\t%d\t%d\t%.4f\t%.6g\t%.6g\t%.6g\n",
                    s.nAtoms,stride,T,int(R),int(Pred),int(Recip),us,df,dv,de);
        std::fflush(stdout);
        require(ok,"Force, virial or potential mismatch");
    }

    template<int T>
    void variants()
    {
        measure<T,Reduction::None,false,false>(); measure<T,Reduction::None,true,false>();
        measure<T,Reduction::None,true,true>(); measure<T,Reduction::Trace,true,false>();
        measure<T,Reduction::Full,true,false>(); measure<T,Reduction::Energy,false,false>();
    }

    void run(HostSystem h,int p)
    {
        stride=p;
        const int n=h.size();
        const bool A=n==5259;
        require((A || n==67566) && h.qAllZero,"Unexpected fixture");
        for(auto& a:h.x)
        {
            auto wrap=[](float& x,float l){while(x<0) x+=l;while(x>=l) x-=l;};
            wrap(a.x,h.box[0]);wrap(a.y,h.box[1]);wrap(a.z,h.box[2]);
        }
        Fixture f(h);
        stream=f.stream;
        CgListConfig cfg{n,4,A?1.411f:1.841f,A?(p==4?1.153f:1.224f):(p==4?1.170f:1.263f),
                         p,CgMaskMode::AtomExact,false,A?1:2};
        DeviceList list(cfg,1536);
        auto rebuild=[&](){list.rebuild(f.slots,f.box,f.ex,stream);};
        auto prune=[&](){list.prune(f.slots.x,f.box,stream);};
        rebuild(); prune();
        require(!list.getError(stream),"Invalid list");
        CpuReference oracle(h,cfg,f.slots);
        oracle.verify(list.outer());
        oracle.verify(list.inner(),&h);
        s.nAtoms=n;s.nTypes=h.nTypes;s.waterType=h.waterType;s.slots=f.slots;
        s.list=list.inner();s.box=f.box;s.lj=reinterpret_cast<float2*>(f.b.copy(h.lj));
        s.potTerms6=f.b.copy<double>(nullptr,6);s.forceVir6=f.b.copy<double>(nullptr,6);
        s.failure=f.b.copy<int>(nullptr,1);s.cutoff2=h.rvdw*h.rvdw;s.dispShift=h.dispShift;s.repShift=h.repShift;
        s.ci=4;s.fullList=false;
        check(cudaDeviceSynchronize());
        reference(h,read(s.list,1).front());
        variants<4>(); variants<8>(); variants<16>(); variants<32>();
        const float inner=timeGraph(f.stream,64,prune);
        const float outer=timeGraph(f.stream,64,rebuild);
        std::fprintf(stderr,"n=%d stride=%d inner_us=%.3f outer_us=%.3f\n",n,p,inner,outer);
    }
};
}

#ifndef GMX5X_GROUP_FIXTURES_ONLY
int main(int argc,char** argv)
{
    try
    {
        require(argc==2,"Usage: group_lab fixture.cgl");
        std::puts("n\tstride\tlanes\treduction\tpred\trecip\tforce_us\trel_force\trel_vir\trel_pot");
        for(int p:{4,8}) half_lab::Trial{}.run(HostSystem::load(argv[1]),p);
        return 0;
    }
    catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
#endif
