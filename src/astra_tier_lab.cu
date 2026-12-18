// Compare short vs nested pruning against identical, individually verified
// 1x1 radii. The two returned sets must match ordinary short pruning at
// each radius, including the order within the short prefix.
#define GMX5X_LIST_FIXTURES_ONLY
#include "astra_test_list.cu"
#include "astra_tier.cuh"

int main(int argc,char** argv)
try
{
    using namespace gmx5x;
    require(argc==2,"Expected B.cgl");
    auto h=HostSystem::load(argv[1]);
    const int n=h.size(),pad=12288,groups=(n+7)/8;
    require(n==67566 && h.waterType>=0,"Unexpected input");
    for(auto& a:h.x)
    {
        auto put=[](float& x,float box) { while(x<0)x+=box; while(x>=box)x-=box; };
        put(a.x,h.box[0]);put(a.y,h.box[1]);put(a.z,h.box[2]);
    }
    Fixture f(h);
    CgListConfig c{n,4,1.843f,1.266f,10,CgMaskMode::AtomExact,true,2};
    DeviceList d(c,1536);
    const int cap=d.splitCapacity();
    require(cap==144,"Bad cap");
    auto t=d.splitTarget();
    auto* water=f.b.copy<unsigned char>(nullptr,groups);
    auto* narrowEnd=f.b.copy<int>(nullptr,n);
    check(cudaDeviceSynchronize());
    d.rebuild(f.slots,f.box,f.ex,f.stream);
    require(d.getError(f.stream)==0,"Rebuild failed");
    std::puts("near_nm\tfar_nm\tnear_pairs\tfar_pairs\tshort_us\ttier_us\tus_per_step\tstatus");
    for(float near:{1.153f,1.172f,1.192f})
    {
        auto simple=[&](float r){
            auto cfg=c;
            cfg.inner=r;
            launchShortPrune(f.slots.x,f.box,cfg,d.outer(),t,cap,d.errorBuffer(),pad,h.waterType,water,f.stream);
        };
        auto tier=[&](){
            astra_tier::tierPrune<144><<<groups,64,0,f.stream>>>(f.slots.x,f.box,c,d.outer(),t,
                 d.errorBuffer(),pad,pad,unsigned(h.waterType),water,0,1,groups,near*near,narrowEnd);
            check(cudaPeekAtLastError());
        };
        auto rows=[&](int* ends){
            require(!d.getError(f.stream),"Prune failure");
            auto sizes=read(ends,n);
            auto buffer=read(reinterpret_cast<const short*>(t.entries),groups*cap*8);
            std::vector<std::vector<short>> v(n);
            for(int i=0;i<n;++i)
            {
                int count=sizes[i]-i*cap;
                require(count>=0 && count<=cap,"Bad end");
                for(int j=0;j<count;++j)
                    v[i].push_back(buffer.at((i/8)*cap*8+(j/4)*32+(i%8)*4+j%4));
            }
            return v;
        };
        auto end=t.rowEnd+n+1;
        simple(near);
        auto close=rows(end);
        simple(c.inner);
        auto full=rows(end);
        auto pure=read(water,groups);
        tier();
        auto prefix=rows(narrowEnd), both=rows(end);
        require(prefix==close,"Prefix order mismatch");
        require(read(water,groups)==pure,"Water flags differ");
        int a=0,b=0;
        for(int i=0;i<n;++i)
        {
            a+=close[i].size(); b+=full[i].size();
            std::sort(full[i].begin(),full[i].end());
            std::sort(both[i].begin(),both[i].end());
            require(full[i]==both[i],"Full row mismatch");
        }
        const float base=timeGraph(f.stream,256,[&](){simple(c.inner);});
        const float split=timeGraph(f.stream,256,tier);
        std::printf("%.3f\t%.3f\t%d\t%d\t%.3f\t%.3f\t%+.3f\tPASS\n",near,c.inner,a,b,base,split,(split-base)/10);
    }
    return 0;
}
catch(const std::exception& e)
{
    std::fprintf(stderr,"FAIL %s\n",e.what());
    return 2;
}
