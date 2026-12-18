#include "../astra_roll_schedule.hpp"
#include <initializer_list>
#include <cassert>
#include <cstdio>
int main()
{
    int tested=0;
    for(int n=1;n<=100;++n) for(int p=1;p<=25;++p) for(int parts:{1,2,4,8})
    {
        gmx5x::RollSchedule plan{p,parts,n};
        if(!plan.valid()) continue;
        ++tested;
        int next[8]={},last[8]={};
        unsigned bank=0;
        for(int i=0;i<n;++i)
        {
            const int r=plan.nextPart(i);
            assert(r>=-1 && r<parts);
            for(int t=0;t<parts;++t)
            {
                assert(i-last[t]<=p);
                assert(((bank>>t)&1U)==unsigned(next[t]%2));
            }
            if(r>=0)
            {
                last[r]=i;
                bank^=1U<<r;
                ++next[r];
            }
        }
        for(int t=0;t<parts;++t) assert(next[t]==(n-1)/p);
    }
    std::printf("PASS %d rolling epoch schedules\n",tested);
}
