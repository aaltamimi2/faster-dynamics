// Host-only scheduling. A graph never straddles a list boundary, an output
// requiring host coordinates, a checkpoint, the timing reset or the endpoint.
#ifndef GMX5X_AA_V2_GRAPH_PLAN_HPP
#define GMX5X_AA_V2_GRAPH_PLAN_HPP
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <tuple>
#include <map>
#include <stdexcept>
namespace gmx5x { namespace aa {
using AaGraphKey=std::tuple<int,int,bool,uint64_t,uint64_t,uint64_t>;
// Coprime coupling and output periods can produce thousands of masks.
// Keep the first 64 variants (at most 64 steps each). A hit always wins,
// even after saturation. Never hide a capture failure as a capacity miss.
constexpr std::size_t kAaGraphLimit=64;
template<class Handle,class Capture>
inline Handle aaCachedGraph(std::map<AaGraphKey,Handle>& cache,const AaGraphKey& key,Capture capture)
{
    if (const auto it=cache.find(key);it!=cache.end()) return it->second;
    if (cache.size()>=kAaGraphLimit) return {};
    const auto exec=capture();
    if (!exec) throw std::runtime_error("empty CUDA graph executable");
    cache.emplace(key,exec);
    return exec;
}

inline bool aaDue(int64_t s, int64_t interval) { return interval>0 && s%interval==0; }

// Only a list implementation with look-ahead margins may skip checks.
// Position resets at a mandatory list rebuild, never at a graph, output or
// checkpoint boundary. The graph key already includes this phase and the
// first chunk when a forced rebuild needs a distinct launch sequence.
struct AaShdCadence
{
    int checkStride, rebuildStride;
    static constexpr AaShdCadence select(bool hasMargins)
    {
        return hasMargins ? AaShdCadence{5,10} : AaShdCadence{1,1};
    }
    constexpr bool check(int pos) const { return pos>0 && pos%checkStride==0; }
    constexpr bool rebuild(int pos) const { return pos>0 && pos%rebuildStride==0; }
};

struct AaGraphPlan
{
    int64_t begin, end, reset, checkpointEvery;
    int nstlist, solXtc;
    bool plain;
    template<class IsHost>
    int length(int64_t s, const IsHost& needsHost) const
    {
        if (s>=end || needsHost(s)) return 0;
        int64_t n=std::min<int64_t>({64,end-s,nstlist-s%nstlist});
        if (s<reset) n=std::min(n,reset-s);
        if (checkpointEvery>0) n=std::min(n,checkpointEvery-s%checkpointEvery);
        if (solXtc>0) n=std::min<int64_t>(n,solXtc-s%solXtc);
        for (int i=1;i<n;++i) if (needsHost(s+i)) return i;
        return int(n);
    }
    template<class Integrator>
    AaGraphKey key(const Integrator& integ,int64_t s,int len,bool checkEpoch=false) const
    {
        // Every host-specialized choice must match. Device flags come from
        // currentStep. With nstlist=25, npme=2, consecutive epochs differ.
        uint64_t vir=0;
        for (int i=0;i<len;++i)
            if (integ.flags()[std::size_t(s+i)].calcVir) vir|=uint64_t(1)<<i;
        // An aligned SHD start skips the retrospective skin check. Later
        // aligned epochs with identical force masks must still execute it.
        return {int(s%nstlist),len,s==begin && (checkEpoch || s%nstlist!=0),plain?integ.plainMask(s,len):0,
                integ.pmeMask(s,len),vir};
    }
};
}} // namespace gmx5x::aa
#endif
