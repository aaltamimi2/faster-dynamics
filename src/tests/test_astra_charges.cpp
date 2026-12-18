// g++ -O2 -std=c++17 -Wall -Wextra -Werror src/tests/test_astra_charges.cpp
#include "../astra_system.hpp"
#include "../astra_ewald.cuh"
#include <cassert>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

using gmx5x::HostSystem;
int main(int argc,char** argv)
{
    if(argc!=2) return 1;
    HostSystem h;
    h.nTypes=2; h.waterType=1;
    h.epsfac=9.262; h.betaStock=2.839; h.rcStock=1.1; h.shiftStock=9.09e-6;
    h.x.resize(6); h.v.resize(6); h.tcGroup.resize(6); h.mass.resize(6,35.453f); h.lj.resize(4);
    h.charge={0.f,1.f,0.f,-1.f,1.f,-1.f};
    h.exclStart={0,1,4,5,6,7,8};
    h.exclAtoms={1,0,2,3,1,1,5,4};
    const auto q=h.compactCharges();
    assert((q.orig==std::vector<int>{1,3,4,5}));
    assert((q.q==std::vector<float>{1.f,-1.f,1.f,-1.f}));
    assert((q.start==std::vector<int>{0,1,2,3,4}));
    assert((q.excluded==std::vector<int>{1,0,3,2}));
    assert(q.sumQ2==4.);
    assert(1.f/(1.f/h.mass[1])==h.mass[1]);
    const auto rejects=[&](auto edit) {
        auto bad=h;
        edit(bad);
        try { (void)bad.compactCharges(); } catch(const std::invalid_argument&) { return; }
        throw std::runtime_error("Malformed charge table accepted");
    };
    rejects([](auto& b){ b.qAllZero=true; });
    rejects([](auto& b){ b.charge.pop_back(); });
    rejects([](auto& b){ b.charge[3]=std::numeric_limits<float>::infinity(); });
    rejects([](auto& b){ b.charge[1]=0; });
    rejects([](auto& b){ b.charge.assign(6,0); });
    rejects([](auto& b){ b.betaStock=0; });
    rejects([](auto& b){ b.shiftStock=-1; });
    rejects([](auto& b){ b.exclStart[2]=9; });
    rejects([](auto& b){ b.exclStart.back()=0; });
    rejects([](auto& b){ b.exclAtoms[2]=0; });
    rejects([](auto& b){ b.exclAtoms[1]=-1; });
    rejects([](auto& b){ b.exclAtoms[3]=6; });
    rejects([](auto& b){ b.exclAtoms[5]=3; });
    rejects([](auto& b){ b.exclAtoms[5]=0; });
    const std::string path=argv[1];
    h.save(path);
    const auto c=HostSystem::load(path);
    assert(!c.qAllZero && c.charge==h.charge && c.shiftStock==h.shiftStock
           && c.compactCharges().excluded==q.excluded);
    h.qAllZero=true;
    h.charge.clear();
    h.save(path);
    const auto n=HostSystem::load(path);
    assert(n.qAllZero && n.charge.empty() && n.mass==h.mass && n.exclAtoms==h.exclAtoms);
    assert(std::remove(path.c_str())==0);
    assert(gmx5x::CgEwaldInput{}.plan==nullptr);
    std::puts("PASS CGL4/CGL5 roundtrip, symmetric charge CSR, 14 corrupt cases, CL and plan");
}
