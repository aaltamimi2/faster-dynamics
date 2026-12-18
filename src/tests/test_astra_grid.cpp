// Verify that compact radix keys cover every cell for a 5% linear expansion.
#include "../astra_pairlist.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <limits>

int main()
{
    using namespace gmx5x;
    CgListConfig c{1,4,1.411f,1.224f,8,CgMaskMode::AtomExact,true,1};
    double small[]={6.913,6.913,11.294}, large[]={20.08,20.08,20.08};
    for(int count:{1,8191,8192,32767,32768,65536,100003,kMaxListAtoms})
    {
        c.nAtoms=count;
        c.cellsPerRlist=1; c.outer=1.411f;
        c.planGrid(small);
        assert(c.cellBits==8);
        c.cellsPerRlist=2; c.outer=1.843f;
        c.planGrid(large);
        assert(c.cellBits==14);
    }
    int tested=0;
    for(int ratio:{1,2}) for(int x=3;x<50;++x) for(int y=3;y<50;++y)
        for(int z=3;z<70;++z)
        {
            c.cellsPerRlist=ratio;
            const double box[]={x+0.5,y+0.25,z+0.125};
            c.planGrid(box);
            assert(c.cellBits==8 || c.cellBits==14 || c.cellBits==17);
            if(c.cellBits==8) assert(ratio==1);
            int cells=1;
            for(double side:box) cells*=int(std::floor(side*1.05*ratio/c.outer));
            if(cells<=131072) assert(cells<=(1<<c.cellBits));
            else assert(c.cellBits==17);
            ++tested;
        }
    for(double bad:{0.0,-1.0,1e30,std::numeric_limits<double>::quiet_NaN()})
    {
        double box[]={10,10,bad};
        c.planGrid(box);
        assert(c.cellBits==17); // GPU validation must reject this box
    }
    std::printf("%d geometry checks passed\n",tested);
}
