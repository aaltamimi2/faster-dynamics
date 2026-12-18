// Standalone frozen-coordinate outer-search lab. Compare every i mask
// and j slot with the V10 producer after its independent CPU validation.
#define GMX5X_LIST_FIXTURES_ONLY
#include "astra_test_list.cu"
#include "astra_device_list.cu"
namespace gmx5x::list_impl
{
#include "astra_search4.cuh"
#ifdef GMX5X_UNIFORM_LAB
#    include "astra_uniform.cuh"
#endif

__global__ void crosscheck(const CgPairList* reference,Rows data)
{
    const int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(row>=reference->nGroups) return;
    const int end=pairEnd(*reference,row);
    if(end!=data.count[row])
    {
        atomicOr(data.error,16);return;
    }
    for(int k=reference->rowStart[row]+(threadIdx.x&31);k<end;k+=32)
    {
        const unsigned a=reference->entries[k],b=data.entries[k];
        if((a&0x7fffffffU)!=(b&0x7fffffffU) || (pairCentral(b)&&!pairCentral(a)))
            atomicOr(data.error,32);
    }
}
}
namespace gmx5x
{
struct SearchTrials
{
    DeviceList& list;
    Fixture& fixture;
    list_impl::Rows dest;
#ifdef GMX5X_UNIFORM_LAB
    template<int U,int P,int C>
    void sweep()
    {
        auto& d=*list.impl_;
        auto& f=fixture;
        auto common=[&](){list_impl::uniformStrips<U,P,C><<<d.blocks,list_impl::kBlock,0,f.stream>>>(
                    f.slots,d.cfg,f.ex,d.keys,d.tmp.grid,d.tmp.start,dest);};
        auto rest=[&](){list_impl::findFour<3,2,0><<<d.blocks,list_impl::kBlock,0,f.stream>>>(
                    f.slots,f.box,d.cfg,f.ex,d.keys,d.tmp.grid,d.tmp.start,dest);};
        list_impl::check(cudaMemsetAsync(dest.count,0xfe,sizeof(int)*d.nGroups,f.stream));
        common();
        list_impl::check(cudaStreamSynchronize(f.stream));
        const auto counts=read(dest.count,d.nGroups);
        const int holes=std::count(counts.begin(),counts.end(),-1);
        rest();
        list_impl::crosscheck<<<d.blocks,list_impl::kBlock,0,f.stream>>>(list.outer(),dest);
        list_impl::check(cudaStreamSynchronize(f.stream));
        const auto error=read(dest.error,1)[0];
        if(error)
        {
            std::fprintf(stderr,"FAIL U=%d P=%d C=%d code=%d holes=%d\n",U,P,C,error,holes);
            throw std::runtime_error("Uniform mask mismatch");
        }
        const float t=timeGraph(f.stream,30,[&](){common();rest();});
        const float fast=timeGraph(f.stream,30,common);
        std::printf("%d\t%d\t%d\t%d\t%d\t%.3f\t%.3f\t%d\n",d.cfg.nAtoms,d.cfg.cellsPerRlist,
                    U,P,C,t,fast,holes);
        std::fflush(stdout);
    }
    template<int U>
    void strips()
    {
        sweep<U,0,0>();sweep<U,0,1>();sweep<U,0,2>();
        sweep<U,1,1>();sweep<U,1,2>();sweep<U,2,1>();sweep<U,2,2>();
    }
#endif
    template<int Pack,int Trim,int Image>
    void measure()
    {
        auto& d=*list.impl_;
        auto& f=fixture;
        const auto launch=[&](){
            if constexpr(Pack<0)
                list_impl::findNeighbors<4><<<d.blocks,list_impl::kBlock,0,f.stream>>>(
                    f.slots,f.box,d.cfg,f.ex,d.keys,d.tmp.grid,d.tmp.start,dest);
            else
                list_impl::findFour<Pack,Trim,Image><<<d.blocks,list_impl::kBlock,0,f.stream>>>(
                    f.slots,f.box,d.cfg,f.ex,d.keys,d.tmp.grid,d.tmp.start,dest);
        };
        list_impl::check(cudaMemsetAsync(dest.count,0xff,sizeof(int)*d.nGroups,f.stream));
        launch();
        list_impl::crosscheck<<<d.blocks,list_impl::kBlock,0,f.stream>>>(list.outer(),dest);
        list_impl::check(cudaStreamSynchronize(f.stream));
        const auto error=read(dest.error,1)[0];
        if(error)
        {
            std::fprintf(stderr,"FAIL P=%d T=%d I=%d code=%d\n",Pack,Trim,Image,error);
            throw std::runtime_error("Mask mismatch");
        }
        const float us=timeGraph(f.stream,20,launch);
        std::printf("%d\t%d\t%d\t%d\t%d\t%.3f\n",
                    d.cfg.nAtoms,d.cfg.cellsPerRlist,Pack,Trim,Image,us);
        std::fflush(stdout);
    }
    template<int Pack>
    void variants()
    {
        measure<Pack,0,0>();measure<Pack,0,1>();
        measure<Pack,1,0>();measure<Pack,1,1>();
        measure<Pack,2,0>();measure<Pack,2,1>();
    }
    static void run(HostSystem h,int cpr)
    {
        const int n=h.size();
        const bool A=n==5259;
        require((A || n==67566) && h.qAllZero,"Unexpected fixture");
        for(auto& a:h.x)
        {
            auto wrap=[](float& x,float l){while(x<0) x+=l;while(x>=l) x-=l;};
            wrap(a.x,h.box[0]); wrap(a.y,h.box[1]); wrap(a.z,h.box[2]);
        }
        Fixture f(h);
        CgListConfig cfg{n,4,A?1.411f:1.841f,A?1.224f:1.263f,8,CgMaskMode::AtomExact,true,cpr};
        const int cap=1536,groups=(n+3)/4;
        DeviceList list(cfg,cap);
        list.rebuild(f.slots,f.box,f.ex,f.stream);
        require(!list.getError(f.stream),"Invalid reference");
        CpuReference oracle(h,cfg,f.slots);
        oracle.verify(list.outer());
        list_impl::Rows output{f.b.copy<unsigned>(nullptr,groups*cap),f.b.copy<int>(nullptr,groups+1),
                               cap,f.b.copy<int>(nullptr,1)};
        list_impl::check(cudaDeviceSynchronize());
        SearchTrials s{list,f,output};
#ifdef GMX5X_UNIFORM_LAB
        s.measure<2,2,0>();s.strips<1>();s.strips<2>();s.strips<4>();
#else
        s.measure<-1,0,0>();s.variants<0>();s.variants<1>();s.variants<2>();
#endif
    }
};
}

int main(int argc,char** argv)
{
    try
    {
        require(argc==2,"Usage: search_lab fixture.cgl");
#ifdef GMX5X_UNIFORM_LAB
        std::puts("n\tcpr\tunroll\tpbc\tclip\tsearch_us\tbulk_us\tfallback_rows");
        gmx5x::SearchTrials::run(HostSystem::load(argv[1]),2);
#else
        std::puts("n\tcpr\tpack\ttrim\timage\tsearch_us");
        for(int cpr:{2,1}) gmx5x::SearchTrials::run(HostSystem::load(argv[1]),cpr);
#endif
        return 0;
    }
    catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
