// Convert an independently checked 4x1 half list to various transposed 2x1
// directed rows on the CPU. This isolates the force kernel from list costs.
#define GMX5X_GROUP_FIXTURES_ONLY
#include "astra_group_lab.cu"
#include "astra_duo_nb.cuh"

namespace duo_lab
{
using namespace gmx5x;
struct Trial : half_lab::Trial
{
    duo::Table table{};
    std::vector<std::vector<unsigned>> rows;
    template<int T,bool Recip,bool Split,int Unroll>
    void measure()
    {
        const int blocks=(T*int(rows.size())+duo::block-1)/duo::block;
        auto launch=[&](){duo::force<T,Recip,Split,Unroll><<<blocks,duo::block,0,stream>>>(s,table);};
        check(cudaMemsetAsync(s.slots.f,0xff,s.nAtoms*sizeof(float4),stream));
        launch();
        check(cudaStreamSynchronize(stream));
        const auto out=read(s.slots.f,s.nAtoms);
        double f2=0,d2=0;
        for(int i=0;i<s.nAtoms;++i)
        {
            const float f[3]={out[i].x,out[i].y,out[i].z};
            for(int c=0;c<3;++c)
            {
                const double z=f[c]-ref[i][c];
                d2+=z*z; f2+=ref[i][c]*ref[i][c];
            }
        }
        const double rel=std::sqrt(d2/f2);
        require(rel<5.e-5 && !read(s.failure,1)[0],"Duo LJ force mismatch");
        const float us=timeGraph(stream,20,[&](){for(int k=0;k<8;++k) launch();})/8;
        std::printf("%d\t%d\t%d\t%d\t%d\t%d\t%.4f\t%.7g\n",
                    s.nAtoms,stride,T,int(Recip),int(Split),Unroll,us,rel);
        std::fflush(stdout);
    }
    template<int T>
    void variants()
    {
        const int span=32/T;
        std::vector<unsigned> dest(((int(rows.size())+span-1)/span)*span*table.capacity);
        for(int i=0;i<int(rows.size());++i)
            for(int k=0;k<int(rows[i].size());++k)
                dest.at(duo::at<T>(i,k,table.capacity))=rows[i][k];
        check(cudaMemcpyAsync(const_cast<unsigned*>(table.words),dest.data(),
                              dest.size()*sizeof(unsigned),cudaMemcpyHostToDevice,stream));
        check(cudaStreamSynchronize(stream));
        measure<T,false,false,2>(); measure<T,true,false,2>();
        measure<T,false,true,2>(); measure<T,true,true,2>();
        measure<T,false,false,4>(); measure<T,true,false,4>();
        measure<T,false,true,4>(); measure<T,true,true,4>();
    }

    template<class Bench>
    void runWith(HostSystem h,int p,Bench bench)
    {
        stride=p;
        const int n=h.size();
        const bool A=n==5259;
        require((A || n==67566) && h.qAllZero && h.nTypes<=16,"Unexpected fixture");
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
        list.rebuild(f.slots,f.box,f.ex,stream);
        list.prune(f.slots.x,f.box,stream);
        require(!list.getError(stream),"Invalid list");
        CpuReference oracle(h,cfg,f.slots);
        oracle.verify(list.inner(),&h);
        s.nAtoms=n;s.nTypes=h.nTypes;s.waterType=h.waterType;s.slots=f.slots;
        s.list=list.inner();s.box=f.box;s.failure=f.b.copy<int>(nullptr,1);s.cutoff2=h.rvdw*h.rvdw;
        check(cudaDeviceSynchronize());
        const auto v=read(s.list,1).front();
        reference(h,v);
        const auto start=read(v.rowStart,v.nGroups+1);
        const auto end=read(v.rowEnd,v.nGroups);
        const auto in=materialize(v);
        const auto ids=read(f.slots.origOfSlot,n);
        rows.resize((n+1)/2);
        auto insert=[&](int i,int j,bool central){
            rows[i/2].push_back((unsigned(j)<<3)|(1U<<(i&1))|(central?0U:4U));
        };
        for(int row=0;row<v.nGroups;++row)
            for(int k=start[row];k<end[row];++k)
            {
                const int j=pairJ(in[k]);
                for(int l=0;l<4;++l) if(pairMask(in[k])&(1U<<l))
                {
                    insert(4*row+l,j,pairCentral(in[k]));
                    insert(j,4*row+l,pairCentral(in[k]));
                }
            }
        std::vector<int> sizes;
        int maxSize=0;
        long long total=0;
        auto type=[&](int i){return unsigned(h.x.at(ids.at(std::min(i,n-1))).type);};
        for(int row=0;row<int(rows.size());++row)
        {
            auto& words=rows[row];
            std::sort(words.begin(),words.end());
            unsigned prefix=(type(row*2)<<8)|(type(row*2+1)<<4);
            int used=0;
            for(unsigned w:words)
            {
                const unsigned j=w>>3;
                const unsigned token=j|((prefix|type(j))<<17)|((w&7)<<29);
                if(used && j==(words[used-1]&0x1ffffu)) words[used-1]|=token;
                else words[used++]=token;
            }
            words.resize(used);
            total+=used;
            sizes.push_back(used);
            maxSize=std::max(maxSize,used);
        }
        const int cap=((maxSize+31)/32)*32;
        std::fprintf(stderr,"Duo n=%d p=%d max=%d cap=%d words=%lld\n",n,p,maxSize,cap,total);
        std::vector<float4> params(4096);
        for(int a=0;a<h.nTypes;++a) for(int b=0;b<h.nTypes;++b) for(int j=0;j<h.nTypes;++j)
        {
            const auto u=h.lj.at(a*h.nTypes+j),v2=h.lj.at(b*h.nTypes+j);
            params.at(256*a+16*b+j)=make_float4(u.c6x6,u.c12x12,v2.c6x6,v2.c12x12);
        }
        table={f.b.copy<unsigned>(nullptr,((rows.size()+15)/16)*16*cap),f.b.copy(sizes),cap,f.b.copy(params)};
        check(cudaDeviceSynchronize());
        bench(*this);
    }
    void run(HostSystem h,int p)
    {
        runWith(std::move(h),p,[](Trial& t){
            t.variants<2>(); t.variants<4>(); t.variants<8>(); t.variants<16>(); t.variants<32>();
        });
    }
};
}

#ifndef GMX5X_DUO_FIXTURES_ONLY
int main(int argc,char** argv)
{
    try
    {
        require(argc==2,"Usage: duo_lab fixture.cgl");
        std::puts("n\tstride\tlanes\trecip\tsplit_writes\tunroll\tforce_us\trel_force");
        for(int p:{4,8}) duo_lab::Trial{}.run(HostSystem::load(argv[1]),p);
        return 0;
    }
    catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
#endif
