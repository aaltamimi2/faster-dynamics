// Compare the two unmodified kernel implementations in the same executable.
// Use nvcc -std=c++17 -arch=sm_89 -O3 -Isrc -Iresults/neon_sysC_provenance.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

#define gmx5x prev
#include "neon_sparse_ewald_c01_f2d91ca7.cuh"
#undef gmx5x
#undef GMX5X_NEON_SPARSE_EWALD_CUH
#include "neon_sparse_ewald.cuh"

static void check(cudaError_t e)
{
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template<typename T>
struct Buffer
{
    T* d = nullptr;
    std::vector<T> h;
    explicit Buffer(int n) : h(n) { check(cudaMalloc(&d,n*sizeof(T))); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(d); }
    void push() const { check(cudaMemcpy(d,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice)); }
    void pull() { check(cudaMemcpy(h.data(),d,h.size()*sizeof(T),cudaMemcpyDeviceToHost)); }
    void compare(Buffer& ref)
    {
        pull();
        ref.pull();
        if (h.size()!=ref.h.size() || std::memcmp(h.data(),ref.h.data(),sizeof(T)*h.size())!=0)
            throw std::runtime_error("bit mismatch");
    }
};

int main(int argc,char** argv)
{
    if (argc!=2) return 2;
    std::ifstream f(argv[1]);
    std::string line;
    std::getline(f,line);
    struct Row { int id; float q,x,y,z; };
    std::vector<Row> rows;
    while (std::getline(f,line))
    {
        Row r{};
        if (!(std::istringstream(line)>>r.id>>r.q>>r.x>>r.y>>r.z)) return 3;
        rows.push_back(r);
    }
    const int m=static_cast<int>(rows.size());
    const int n=90483;
    if (m!=1156) return 4;
    Buffer<int> orig(m),slot(n),oldMap(m),newMap(m),a(1),b(1);
    Buffer<float> q(m);
    Buffer<float4> x(n),oldFrac(m),newFrac(m);
    Buffer<uint4> oldPos(m),newPos(m);
    Buffer<double> box(3);
    std::mt19937 gen(8179);
    std::uniform_real_distribution<float> noise(-2.0f,2.0f);
    std::iota(slot.h.begin(),slot.h.end(),0);
    for(int i=0;i<m;++i)
    {
        orig.h[i]=rows[i].id;
        q.h[i]=rows[i].q;
    }
    orig.push();q.push();
    constexpr double rc=9.89911336899;
    int comparisons=0;
    for(int epoch=0;epoch<24;++epoch)
    {
        std::shuffle(slot.h.begin(),slot.h.end(),gen);
        slot.push();
        for(int step=0;step<50;++step)
        {
            const double side=21.99803+0.06*std::sin((epoch*50+step)*0.2);
            box.h={side,side,side};
            box.push();
            for (int i=0;i<m;++i)
            {
                const Row& r=rows[i];
                const float scale=epoch==0 && step==0 ? 0.0f : static_cast<float>(side);
                x.h[slot.h[r.id]]=make_float4(r.x+scale*noise(gen),r.y+scale*noise(gen),
                                               r.z+scale*noise(gen),0.0f);
            }
            x.push();
            a.push();b.push();
            prev::ewald::gatherChargedFromOrigSlotsKernel<true><<<(m+255)/256,256>>>(
                m,orig.d,slot.d,q.d,x.d,box.d,rc,oldMap.d,oldPos.d,oldFrac.d,a.d);
            if(step==0)
                gmx5x::ewald::gatherChargedFromOrigSlotsKernel<true,true><<<(m+63)/64,64>>>(
                    m,orig.d,slot.d,q.d,x.d,box.d,rc,newMap.d,newPos.d,newFrac.d,b.d);
            else
                gmx5x::ewald::gatherChargedFromOrigSlotsKernel<true,false><<<(m+63)/64,64>>>(
                    m,nullptr,nullptr,q.d,x.d,box.d,rc,newMap.d,newPos.d,newFrac.d,b.d);
            check(cudaGetLastError());
            a.compare(b);
            if (a.h[0]) return 5;
            newMap.compare(oldMap);
            newPos.compare(oldPos);
            newFrac.compare(oldFrac);
            // Independently instantiate the production no-fraction path.
            check(cudaMemset(newPos.d,0xAA,sizeof(uint4)*m));
            if(step==0)
                gmx5x::ewald::gatherChargedFromOrigSlotsKernel<false,true><<<(m+63)/64,64>>>(
                    m,orig.d,slot.d,q.d,x.d,box.d,rc,newMap.d,newPos.d,nullptr,b.d);
            else
                gmx5x::ewald::gatherChargedFromOrigSlotsKernel<false,false><<<(m+63)/64,64>>>(
                    m,nullptr,nullptr,q.d,x.d,box.d,rc,newMap.d,newPos.d,nullptr,b.d);
            newPos.compare(oldPos);
            a.compare(b);
            comparisons+=m;
        }
    }
    for(int cause=0;cause<3;++cause)
    {
        check(cudaMemset(b.d,0,sizeof(int)));
        box.h[0]=(cause==0 ? 2*rc : cause==1 ? -1. : 22.);
        box.push();
        if(cause==2) check(cudaMemset(newMap.d,0xff,sizeof(int)*m));
        gmx5x::ewald::gatherChargedFromOrigSlotsKernel<false,false><<<(m+63)/64,64>>>(
            m,nullptr,nullptr,q.d,x.d,box.d,rc,newMap.d,newPos.d,nullptr,b.d);
        check(cudaGetLastError());
        b.pull();
        if(b.h[0]!=(cause==0 ? 65536 : 2)) return 6;
    }
    std::printf("PASS epochs=24 remap=24 cached=1176 charges=%d checked=%d "
                "slotMismatch=0 u32Mismatch=0 fracMismatch=0 invalidFlags=3/3\n",m,comparisons);
}
