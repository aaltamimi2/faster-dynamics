// Standalone CUDA test and timing executable. Correctness comparisons always
// run outside timing including complete mask inspection against a CPU oracle.
#include "astra_device_list.cuh"
#include "astra_system.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using namespace gmx5x;
void check(cudaError_t result)
{
    if (result!=cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(result));
}
void require(bool cond, const std::string& msg)
{
    if (!cond)
        throw std::runtime_error(msg);
}

struct Buffers
{
    std::vector<void*> p;
    ~Buffers() { for (auto ptr : p) (void)cudaFree(ptr); }
    template<typename T>
    T* copy(const T* src, std::size_t count)
    {
        if (!count) return nullptr;
        T* d = nullptr;
        check(cudaMalloc(&d, sizeof(T)*count));
        p.push_back(d);
        if (src)
            check(cudaMemcpy(d, src, sizeof(T)*count, cudaMemcpyHostToDevice));
        else
            check(cudaMemset(d, 0, sizeof(T)*count));
        return d;
    }
    template<typename T>
    T* copy(const std::vector<T>& v) { return copy(v.data(), v.size()); }
};

template<typename T>
std::vector<T> read(const T* src, int count)
{
    std::vector<T> v(count);
    if (count) check(cudaMemcpy(v.data(), src, sizeof(T)*count, cudaMemcpyDeviceToHost));
    return v;
}

std::vector<unsigned> materialize(const CgPairList& list,[[maybe_unused]] const HostSystem* sys=nullptr,
                                  [[maybe_unused]] const std::vector<int>* orig=nullptr)
{
#ifdef GMX5X_LIST_V9
    if(list.capacity)
    {
        const int n=list.nGroups;
        require(list.Ci==1 && list.rowEnd && list.capacity*n==list.nEntries,"Bad packed row metadata");
#ifdef GMX5X_LIST_V10
        const bool stripe=n>=32768;
        const auto physical=read(list.entries,(stripe?((n+7)/8)*8:n)*list.capacity);
        std::vector<unsigned> result(list.nEntries);
#else
        auto result=read(list.entries,list.nEntries);
#endif
        auto end=read(list.rowEnd,n);
        for(int i=0;i<n;++i)
        {
            require(end[i]>=i*list.capacity && end[i]<=(i+1)*list.capacity,"Invalid packed bounds");
            for(int p=i*list.capacity;p<end[i];++p)
            {
#ifdef GMX5X_LIST_V10
                const int k=p-i*list.capacity;
                const int addr=stripe ? (i/8)*list.capacity*8+(k/4)*32+(i%8)*4+k%4 : p;
                const unsigned word=physical.at(addr);
                const int j=word&131071;
                require(j<n && j!=i,"Bad j in packed list");
#else
                const unsigned word=result.at(p);
                const int j=word&131071, q=word>>25;
                require(j<n && j!=i && q<=63,"Bad j or image in packed list");
#endif
                if(sys && orig)
                {
                    const auto a=sys->x[orig->at(i)],b=sys->x[orig->at(j)];
                    require(int((word>>17)&255)==16*a.type+b.type,"Bad LJ table index");
                    const int x=int(std::nearbyint((double(a.x)-b.x)/sys->box[0]));
                    const int y=int(std::nearbyint((double(a.y)-b.y)/sys->box[1]));
                    const int z=int(std::nearbyint((double(a.z)-b.z)/sys->box[2]));
                    const int expected=std::max({abs(x),abs(y),abs(z)})>1 ? 63 : x+4*y+16*z+21;
#ifdef GMX5X_LIST_V10
                    require((word>>31) || expected==21,"Invalid direct-image tag");
#else
                    require(q==expected,"Bad periodic image");
#endif
                }
                result[p]=packPair(j,1U);
            }
        }
        return result;
    }
#endif
#ifdef GMX5X_LIST_V5
    if(list.compressed)
    {
        require(list.entries==nullptr && list.Ci==1 && list.rowEnd && list.capacity>0
                && (list.lanes==4 || list.lanes==8),"Bad compact metadata");
        const int n=list.nGroups,group=32/list.lanes;
        auto codes=read(list.compressed,((n+group-1)/group)*group*list.capacity);
        auto start=read(list.rowStart,n+1);
        auto end=read(list.rowEnd,n);
        std::vector<unsigned> result(list.nEntries);
        for(int i=0;i<n;++i)
        {
            require(start[i]==i*list.capacity && end[i]>=start[i] && end[i]<=start[i+1],
                    "Bad compact row bounds");
            for(int k=0;k<end[i]-start[i];++k)
            {
#ifdef GMX5X_LIST_V6
                const int pos=i*list.capacity+k;
#else
                // Independent decode of the transposed layout.
                const int tile=(i/group)*list.capacity*group;
                const int pos=tile+(k/list.lanes)*32+(i%group)*list.lanes+k%list.lanes;
#endif
                const unsigned c=codes.at(pos);
                const int delta=(c&0x4000)?int(c&0x7fff)-32768:int(c&0x7fff);
                const int j=(i+delta+n)%n;
                require(delta!=0 && j==compactSlot(i,c,n),"Invalid compact neighbor");
                result.at(start[i]+k)=packPair(j,1U)|((c&0x8000U)<<16);
            }
        }
        return result;
    }
#endif
    return read(list.entries,list.nEntries);
}

HostSystem synthetic(int n)
{
    HostSystem s;
    std::mt19937 rng(4782+n);
    std::uniform_real_distribution<float> random(-1.0f,1.0f);
    s.box = {3.45,5.99,6.726};
    s.nTypes=3;
    s.lj.resize(9);
    s.exclStart.push_back(0);
    for (int i=0; i<n; ++i)
    {
        s.x.push_back({random(rng)*4.83f,random(rng)*9.71f,random(rng)*13.4f,i%3});
        s.v.push_back({random(rng),random(rng),random(rng),i%5==0 ? 0.0f : 1.0f/72});
        s.tcGroup.push_back(i%2);
        if (i>0 && i%3!=0) s.exclAtoms.push_back(i-1);
        if (i+1<n && i%3!=2) s.exclAtoms.push_back(i+1);
        s.exclStart.push_back(static_cast<int>(s.exclAtoms.size()));
    }
    if (n>=4)
    {
        s.x[0]={0.0f,0.0f,0.0f,0};
        s.x[1]={0.1f,0.2f,0.3f,2}; // excluded from 0
        s.x[3]={-0.1f,5.98f,6.69f,1}; // periodic contact with 0
    }
    return s;
}

struct Fixture
{
    Buffers b;
    CgSlots slots{};
    CgExclusions ex{};
    double* box=nullptr;
    cudaStream_t stream=nullptr;

    explicit Fixture(const HostSystem& s)
    {
        std::vector<int> ids(s.size());
        std::iota(ids.begin(), ids.end(), 0);
        slots = {reinterpret_cast<float4*>(b.copy(s.x)),reinterpret_cast<float4*>(b.copy(s.v)),
                 b.copy<float4>(nullptr, s.size()), b.copy(ids), b.copy(ids)};
        ex = {b.copy(s.exclStart), b.copy(s.exclAtoms)};
        box = b.copy(s.box.data(), s.box.size());
        check(cudaDeviceSynchronize());
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    }
    ~Fixture() { (void)cudaStreamDestroy(stream); }

    void checkPermutation(const HostSystem& h)
    {
        auto orig=read(slots.origOfSlot,h.size()),slot=read(slots.slotOfOrig,h.size());
        const auto x=read(slots.x,h.size()),v=read(slots.v,h.size());
        for (int i=0; i<h.size(); ++i)
        {
            const int j=orig[i];
            require(j>=0 && j<h.size() && slot[j]==i, "Bad permutation");
            require(std::memcmp(&x[i],&h.x[j],16)==0 && std::memcmp(&v[i],&h.v[j],16)==0,
                    "Invalid reordered coordinates, velocity, type or mass");
        }
    }
};

// Independent scalar reference. Construct spatial buckets in original order,
// use double precision to wrap cell indices, disable bucketing on tiny boxes.
struct CpuReference
{
    const HostSystem& h;
    CgListConfig cfg;
    std::vector<int> orig,slot,head,next;
    int dims[3]{};
    int n,ci;
    bool all;

    CpuReference(const HostSystem& s,CgListConfig c,CgSlots d)
        :h(s),cfg(c),orig(read(d.origOfSlot,s.size())),slot(read(d.slotOfOrig,s.size())),
         next(s.size()),n(s.size()),ci(c.Ci),all(false)
    {
        for (int a=0; a<3; ++a)
        {
            dims[a]=std::max(1,int(s.box[a]/(c.outer+1.0e-5)));
            all=all || dims[a]<3;
        }
        head.resize(dims[0]*dims[1]*dims[2],-1);
        for (int j=0; j<n; ++j)
        {
            auto xyz=coord(h.x[j]);
            int cell=index(xyz[0],xyz[1],xyz[2]);
            next[j]=head[cell]; head[cell]=j;
        }
    }

    std::array<int,3> coord(PositionType a) const
    {
        auto cell=[&](double x,int d) {
            const double u=x/h.box[d];
            return std::min(dims[d]-1,int((u-std::floor(u))*dims[d]));
        };
        return {cell(a.x,0),cell(a.y,1),cell(a.z,2)};
    }
    int index(int x,int y,int z) const
    {
        return ((z+dims[2])%dims[2]*dims[1]+(y+dims[1])%dims[1])*dims[0]+(x+dims[0])%dims[0];
    }
    bool legal(int i,int j) const
    {
        if (i==j || (!cfg.fullList && j<i)) return false;
        const int a=orig[i];
        return !std::binary_search(h.exclAtoms.begin()+h.exclStart[a],h.exclAtoms.begin()+h.exclStart[a+1],orig[j]);
    }
    static bool near(const HostSystem& s,int i,int j,float r)
    {
        const auto& a=s.x[i]; const auto& b=s.x[j];
        // Same precision as the device at the final boundary. Integer
        // image count uses division on CPU and reciprocal multiplication on GPU.
        auto image=[](float x,float l){return std::fma(-std::nearbyint(x/l),l,x);};
        const float x=image(a.x-b.x,s.box[0]),y=image(a.y-b.y,s.box[1]),z=image(a.z-b.z,s.box[2]);
        return std::fma(x,x,std::fma(y,y,z*z))<r*r;
    }
    void verify(const CgPairList* device, const HostSystem* moved=nullptr)
    {
        const CgPairList list=read(device,1).front();
        const int ng=(n+ci-1)/ci;
        require(list.Ci==ci && list.nGroups==ng && list.rlist==(moved ? cfg.inner : cfg.outer),
                "List metadata mismatch");
        auto start=read(list.rowStart,ng+1);
        require(start[0]==0 && start.back()==list.nEntries && std::is_sorted(start.begin(),start.end()),
                "Bad CSR offsets");
        auto entries=materialize(list,moved ? moved : &h,&orig);
        std::vector<int> ends(start.begin()+1,start.end());
#ifdef GMX5X_LIST_V2
        if(list.rowEnd) ends=read(list.rowEnd,ng);
#endif
        for(int i=0;i<ng;++i)
            require(ends[i]>=start[i] && ends[i]<=start[i+1],"Row out of bounds");
        std::vector<unsigned> wanted(n,0);
        std::vector<int> pending;
        for (int row=0; row<ng; ++row)
        {
            const int i0=row*ci, end=std::min(n,i0+ci);
            for (int i=i0; i<end; ++i)
            {
                const int io=orig[i];
                auto visit=[&](int jo) {
                    const int j=slot[jo];
                    if (!legal(i,j) || !near(h,io,jo,cfg.outer)) return;
                    if (wanted[j]==0) pending.push_back(j);
                    wanted[j]|=1U<<(i-i0);
                };
                if (all)
                    for (int j=0;j<n;++j) visit(j);
                else
                {
                    const auto cell=coord(h.x[io]);
                    for (int z=cell[2]-1;z<=cell[2]+1;++z)
                        for (int y=cell[1]-1;y<=cell[1]+1;++y)
                            for (int x=cell[0]-1;x<=cell[0]+1;++x)
                                for (int j=head[index(x,y,z)]; j!=-1; j=next[j])
                                    visit(j);
                }
            }
            int expected=0;
            for (int j : pending)
            {
                if (cfg.maskMode==CgMaskMode::Cluster)
                    for (int i=i0;i<end;++i)
                        if (legal(i,j)) wanted[j]|=1U<<(i-i0);
                if (moved)
                {
                    unsigned mask=0;
                    for (int i=i0;i<end;++i)
                        if ((wanted[j] & (1U<<(i-i0))) && near(*moved,orig[i],orig[j],cfg.inner))
                            mask|=1U<<(i-i0);
                    if (cfg.maskMode==CgMaskMode::AtomExact || mask==0)
                        wanted[j]=mask;
                }
                expected+=(wanted[j]!=0);
            }
            int previous=-1;
            for (int p=start[row];p<ends[row];++p)
            {
                const int j=pairJ(entries[p]);
                if (!(j>previous && j<n && pairMask(entries[p]) && pairMask(entries[p])==wanted[j]))
                {
                    std::fprintf(stderr,"Invalid %s row %d previous %d j %d want %u got %u\n",
                                 moved?"inner":"outer", row,previous,j,j<n?wanted[j]:0,pairMask(entries[p]));
                    throw std::runtime_error("CSR mask or order mismatch");
                }
#ifdef GMX5X_INITIAL_MASK
                if(!moved && ci==4 && cfg.fullList && cfg.maskMode==CgMaskMode::AtomExact)
                {
                    unsigned initial=0;
                    for(int i=i0;i<end;++i)
                        if((wanted[j]&(1U<<(i-i0))) && near(h,orig[i],orig[j],cfg.inner))
                            initial|=1U<<(i-i0);
                    require(((entries[p]>>25)&15U)==initial,"Bad cached first-prune mask");
                    require(bool((entries[p]>>29)&1U)==(h.x[orig[j]].type==cfg.waterType),
                            "Bad cached water type tag");
                }
#endif
                if(pairCentral(entries[p]))
                {
                    require(cfg.maskMode==CgMaskMode::AtomExact,"Unexpected zero shift on a cluster");
                    for(int i=i0;i<end;++i) if(pairMask(entries[p]) & (1U<<(i-i0)))
                    {
                        auto xi=h.x[orig[i]],xj=h.x[orig[j]];
                        require(std::abs(xi.x-xj.x)<=h.box[0]/2 && std::abs(xi.y-xj.y)<=h.box[1]/2
                                && std::abs(xi.z-xj.z)<=h.box[2]/2,"Incorrect zero-shift tag");
                    }
                }
                previous=j;
            }
            if (expected!=ends[row]-start[row])
                throw std::runtime_error("Missing CSR entries at row "+std::to_string(row));
            for (int j:pending) wanted[j]=0;
            pending.clear();
        }
    }
};

void verify(const HostSystem& h,CgListConfig c,int cap)
{
    c.planGrid(h.box.data());
#ifdef GMX5X_INITIAL_MASK
    c.waterType=h.waterType;
#endif
    Fixture f(h);
    DeviceList d(c,cap);
    d.rebuild(f.slots,f.box,f.ex,f.stream);
    require(d.getError(f.stream)==0,"Rebuild rejected fixture");
    f.checkPermutation(h);
    CpuReference ref(h,c,f.slots);
    ref.verify(d.outer());
    HostSystem moved=h;
    std::vector<PositionType> sorted(h.size());
    for (int i=0;i<h.size();++i)
    {
        auto& p=moved.x[i];
        p.x+=0.015f*(i%5-2);
        p.y*=1.001f;
        p.z-=0.008f*(i%7-3);
        sorted[ref.slot[i]]=p;
    }
    moved.box[1]*=1.001;
    check(cudaMemcpyAsync(f.slots.x,sorted.data(),h.size()*sizeof(float4),cudaMemcpyHostToDevice,f.stream));
    check(cudaMemcpyAsync(f.box,moved.box.data(),3*sizeof(double),cudaMemcpyHostToDevice,f.stream));
    d.prune(f.slots.x,f.box,f.stream);
    require(d.getError(f.stream)==0,"Prune rejected fixture");
    if (d.innerWidth()==c.Ci)
        ref.verify(d.inner(),&moved);
    else
    {
        CgListConfig single=c;
        single.Ci=d.innerWidth();
        CpuReference(h,single,f.slots).verify(d.inner(),&moved);
    }
    d.rebuild(f.slots,f.box,f.ex,f.stream);
    require(d.getError(f.stream)==0,"Second rebuild failed");
    f.checkPermutation(moved);
    if (h.size()<1000)
        CpuReference(moved,c,f.slots).verify(d.outer());
}

void negative()
{
    for (int ci : {1,4,8})
    for (int reason : {RowOverflow,BadBox,BadCoordinate})
    {
        auto h=synthetic(193);
        if (reason==BadBox) h.box[0]=2;
        if (reason==BadCoordinate) h.x[2].z=std::numeric_limits<float>::quiet_NaN();
        Fixture f(h);
        DeviceList d({h.size(),ci,1.411f,1.153f,4,CgMaskMode::AtomExact,true,1},reason==RowOverflow?1:194);
        d.rebuild(f.slots,f.box,f.ex,f.stream);
        d.prune(f.slots.x,f.box,f.stream);
        require((d.getError(f.stream)&reason)!=0,"Failure not raised");
    }
}

template<class Enqueue>
float timeGraph(cudaStream_t stream, int reps, Enqueue enqueue)
{
    cudaGraph_t graph=nullptr;
    cudaGraphExec_t exec=nullptr;
    cudaEvent_t start,stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    enqueue();
    check(cudaStreamEndCapture(stream,&graph));
#if CUDART_VERSION < 12000
    check(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
#else
    check(cudaGraphInstantiate(&exec,graph,0));
#endif
    for (int i=0;i<5;++i)
        check(cudaGraphLaunch(exec,stream));
    std::vector<float> values;
    for (int round=0;round<3;++round)
    {
        check(cudaEventRecord(start,stream));
        for (int k=0;k<reps;++k)
            check(cudaGraphLaunch(exec,stream));
        check(cudaEventRecord(stop,stream));
        check(cudaEventSynchronize(stop));
        float ms=0;
        check(cudaEventElapsedTime(&ms,start,stop));
        values.push_back(ms*1000/reps);
    }
    check(cudaGraphExecDestroy(exec)); check(cudaGraphDestroy(graph));
    check(cudaEventDestroy(start)); check(cudaEventDestroy(stop));
    std::sort(values.begin(),values.end());
    return values[1];
}

void bench(const HostSystem& h,CgListConfig c,int cap,int reps,int ns)
{
    c.planGrid(h.box.data());
    Fixture f(h);
    DeviceList d(c,cap);
    auto rebuild=[&](){ d.rebuild(f.slots,f.box,f.ex,f.stream); };
    auto prune=[&](){ d.prune(f.slots.x,f.box,f.stream); };
    auto epoch=[&](){
        rebuild();
        for (int i=0;i<ns;i+=c.pruneStride)
            prune();
    };
    rebuild(); prune();
    require(d.getError(f.stream)==0,"List capacity or input invalid before timing");
    const float outer=timeGraph(f.stream,reps,rebuild);
    const float inner=timeGraph(f.stream,reps,prune);
    const float amort=timeGraph(f.stream,std::max(10,reps/3),epoch)/ns;
    require(d.getError(f.stream)==0,"Graph replay produced invalid lists");
    f.checkPermutation(h);
    auto l1=read(d.outer(),1).front(),l2=read(d.inner(),1).front();
    auto starts=read(l1.rowStart,l1.nGroups+1);
    std::vector<int> outerEnds(starts.begin()+1,starts.end());
#ifdef GMX5X_LIST_V2
    if(l1.rowEnd) outerEnds=read(l1.rowEnd,l1.nGroups);
#endif
    int maxRow=0,nOuter=0;
    for(int i=0;i<l1.nGroups;++i)
    {
        maxRow=std::max(maxRow,outerEnds[i]-starts[i]);
        nOuter+=outerEnds[i]-starts[i];
    }
    auto entries=materialize(l2);
    auto innerStart=read(l2.rowStart,l2.nGroups+1);
    std::vector<int> ends(innerStart.begin()+1,innerStart.end());
#ifdef GMX5X_LIST_V2
    if(l2.rowEnd) ends=read(l2.rowEnd,l2.nGroups);
#endif
    int valid=0;
    long long pairs=0;
    for (int g=0;g<l2.nGroups;++g)
    {
        valid+=ends[g]-innerStart[g];
        for (int p=innerStart[g];p<ends[g];++p) pairs+=__builtin_popcount(pairMask(entries[p]));
    }
    std::printf("%d\t%d\t%d\t%s\t%d\t%d\t%.3f\t%.3f\t%d\t%d\t%lld\t%d\t%zu\t%.3f\t%.3f\t%.3f\n",
                h.size(),c.Ci,c.cellsPerRlist,c.maskMode==CgMaskMode::AtomExact?"atom":"cluster",
                int(c.fullList),c.pruneStride,c.outer,c.inner,nOuter,valid,pairs,maxRow,
                d.bytes(),outer,inner,amort);
    std::fflush(stdout);
}

int run(int argc,char** argv)
{
    if (argc==1)
    {
#ifdef GMX5X_LIST_V5
        for(int n:{5,5259,67566})
        for(int i:{0,1,n/2,n-2,n-1})
        for(int j=0;j<n;++j)
        {
            const int d=circularDelta(i,j,n);
            if(deltaFits(d)) require(compactSlot(i,compactCode(d,true),n)==j,"Delta roundtrip");
        }
        require(!deltaFits(-16385) && !deltaFits(16384) && !deltaFits(0)
                && deltaFits(-16384) && deltaFits(16383),"Delta bounds");
#endif
        int cases=0;
#ifdef GMX5X_LIST_V8
        // Exercise interior and tight rows, isolated solvent, skewed
        // density, and groups straddling a periodic seam or a cell edge.
        for(int cpr:{1,2}) for(int seed:{101,273,576,1403})
        {
            auto h=synthetic(seed);
            h.box={9.25,10.0,11.0};
            if(seed%2==0 || seed==273)
            {
                std::fill(h.exclStart.begin(),h.exclStart.end(),0);
                h.exclAtoms.clear();
            }
            for(int i=0;i<h.size();++i)
            {
                auto& a=h.x[i];
                a.x=fmodf(fabsf(a.x)*3.1f,9.25f);
                a.y=fmodf(fabsf(a.y)*1.1f,10.f);
                a.z=fmodf(fabsf(a.z),11.f);
                if(i%9==2) a.x=i%2 ? 9.20f : 0.05f;
                if(i%5==3) { a.x=4.f+.01f*(i%7); a.y=5.f; }
            }
            verify(h,{seed,4,1.411f,1.153f,4,CgMaskMode::AtomExact,true,cpr},seed+1);
            ++cases;
        }
#endif
        for (int n : {1,3,7,35,193})
            for (int ci : {1,4,8})
                for (bool full : {false,true})
                    for (auto m : {CgMaskMode::AtomExact,CgMaskMode::Cluster})
                        for (int r : {1,2})
                        {
                            verify(synthetic(n),{n,ci,1.411f,1.153f,4,m,full,r},n+1);
                            ++cases;
                        }
        negative();
        std::printf("PASS %d exhaustive synthetic fixtures + 9 rejection cases\n",cases);
        return 0;
    }
    require(argc>=3 && argc<=5, "Usage: test_list [verify|bench fixture [reps [full]]]");
    const std::string mode=argv[1];
    require(mode=="verify" || mode=="bench", "Expected verify or bench");
    auto h=HostSystem::load(argv[2]);
    const bool a=h.size()==5259;
    require(a || h.size()==67566,"Unexpected test fixture");
    const int reps=argc>=4 ? std::stoi(argv[3]) : 50;
    const bool full=argc==5 && std::stoi(argv[4])==1;
    require(reps>0 && reps<=10000,"Invalid repeat count");
    if (mode=="bench")
        std::puts("natoms\tci\tcpr\tmask\tfull\tstride\touter\tinner\tnouter\tninner\tbits\tmaxrow\tbytes\tbuild_us\tprune_us\tamort_us");
    for (int ci : {1,4,8})
        for (int r : {1,2})
            for (auto m : {CgMaskMode::AtomExact,CgMaskMode::Cluster})
            {
                const bool atom=m==CgMaskMode::AtomExact;
                if (ci==1 && !atom) continue;
                const int cap=(ci==1 ? 512 : (ci==4 ? 1536 : 2560));
                CgListConfig cfg{h.size(),ci,atom ? (a?1.411f:1.841f) : (a?1.366f:1.758f),
                                atom ? (a?1.153f:1.170f) : (a?1.145f:1.148f),4,m,full,r};
                if (mode=="verify")
                {
                    if (r!=1+(ci==4)) continue;
                    verify(h,cfg,cap);
                    std::printf("PASS n=%d Ci=%d cpr=%d mode=%s full=%d\n",
                                h.size(),ci,r,atom?"atom":"cluster",int(full));
                    std::fflush(stdout);
                }
                else
                    bench(h,cfg,cap,reps,a?25:50);
            }
    return 0;
}
} // namespace

#ifndef GMX5X_LIST_FIXTURES_ONLY
int main(int argc,char** argv)
{
    try { return run(argc,argv); }
    catch (const std::exception& e)
    {
        std::fprintf(stderr,"FAIL: %s\n",e.what());
        return 1;
    }
}
#endif
