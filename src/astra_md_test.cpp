// GPU graph smoke test for the unconstrained B fixture. No GROMACS timing
// claims or thermodynamics are derived here. The actual production path
// imports the kinetic tensors and coupling state from mdrun after initial COM.
#include "astra_md_gpu.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>

int main(int argc,char** argv)
{
    using namespace gmx5x;
    try
    {
        if(argc<3 || argc>6) throw std::invalid_argument("fixture forces [steps [ci [graph]]]");
        const HostSystem h=HostSystem::load(argv[1]);
        if(h.size()!=67566) throw std::invalid_argument("Expected system B");
        const int n=argc>=4?std::stoi(argv[3]):1001;
        const int ci=argc>=5?std::stoi(argv[4]):4;
        const bool graph=argc<6 || std::stoi(argv[5])!=0;
        if(n<0 || n>1000000) throw std::invalid_argument("Invalid diagnostic length");
        CouplingParams p{};
        p.refT[0]=300; p.nrdf[0]=202695; p.tauT[0]=1; p.ldSeed=723370;
        p.pcoupleType=PCoupleType::Isotropic;
        p.nstpcouple=5; p.nstcalcenergy=1000; p.nstenergy=25000;
        CouplingState s{};
        initCouplingState(s,h.box[0],h.box[1],h.box[2],1);
        for(int i=0;i<h.size();++i)
        {
            auto v=h.v[i];
            const double m=0.5*h.mass[i];
            s.ekinh[0][0]+=m*v.x*v.x; s.ekinh[0][1]+=m*v.y*v.y; s.ekinh[0][2]+=m*v.z*v.z;
            s.ekinh[0][3]+=m*v.x*v.y; s.ekinh[0][4]+=m*v.x*v.z; s.ekinh[0][5]+=m*v.y*v.z;
        }
        s.haveEkinhOld=1;
        EngineOptions o{{h.size(),ci,1.841f,1.170f,4,CgMaskMode::AtomExact,false,2},
                       ci==1?512:1024,h.rvdw*h.rvdw,h.dispShift,h.repShift,graph,false};
        MdGpu gpu(h,p,s,o);
        const auto sched=makeSystemBSchedule(n);
        int outputs=0;
        int64_t last=-1;
        for(int step=0;step<=n;)
        {
            auto plan=buildEpochPlan(sched,step);
            // A new output may be required on a final step one or more
            // iterations after the XTC frame in the same NS interval.
            if(plan.steps.front().doPreUpdateOutput && plan.hasMidEpochOutput)
                plan=buildEpochPlan(sched,step,1);
            auto r=gpu.advance(plan,-1,false);
            for(int i=0;i<r.numSamples;++i)
            {
                const auto& e=r.samples[i];
                if(e.step<=last) throw std::runtime_error("Out-of-order energy");
                last=e.step;
                std::printf("E %lld LJ %.9g Bond %.9g Angle %.9g P %.8g\n",static_cast<long long>(e.step),
                            e.potTerms[0],e.potTerms[2],e.potTerms[3],(e.pres[0]+e.pres[1]+e.pres[2])/3);
            }
            if(r.snapshotStep>=0)
            {
                ++outputs;
                if(r.snapshotStep==0)
                {
                    std::ofstream out;
                    out.exceptions(std::ios::badbit|std::ios::failbit);
                    out.open(argv[2],std::ios::binary);
                    out.write(reinterpret_cast<const char*>(r.f),sizeof(OutputVector)*h.size());
                    out.close();
                }
                if(r.snapshotStep==n)
                    std::printf("End at %d box %.8g %.8g %.8g temp %.5g\n",
                                n,r.preUpdate.box[0],r.preUpdate.box[1],r.preUpdate.box[2],r.preUpdate.tempFull);
            }
            step+=plan.length;
        }
        if(outputs!=n/10000+1+(n%10000!=0) || last!=n || gpu.nsCount()!=1+n/50 ||
           gpu.energyCount()!=1+n/1000+(n%1000!=0))
            throw std::runtime_error("Wrong iteration, output, or sampling count");
        std::printf("PASS steps=%d frames=%d graph_count=%d replays=%lld NS=%lld prunes=%lld\n",
                    n,outputs,gpu.graphCount(),static_cast<long long>(gpu.replayCount()),
                    static_cast<long long>(gpu.nsCount()),static_cast<long long>(gpu.pruneCount()));
        return 0;
    }
    catch(const std::exception& e)
    {
        std::fprintf(stderr,"FAIL %s\n",e.what());
        return 1;
    }
}
