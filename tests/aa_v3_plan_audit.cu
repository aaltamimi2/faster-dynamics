// AA-v3: does every card find bricks for large systems, and what do the pair lists take? Host code only, no kernel runs (ORION).
//   cuda_on_cpu/build.sh aa_v3_plan_audit.cu OUT && OUT FILE.tpr X Y Z [ARCH]   (70, 75, 80, 86, 89 or 90: only this card)
#include "aa_v3_parts.cuh"
#include "aa_v3_replicate.hpp"
#include "aa_v3_topology_loader.hpp"
#include "aa_v3_tpr_reader.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

using namespace gmx5x::aa;
using namespace gmx5x::aa::v3;

int main(int argc, char** argv)
{
    if (argc != 5 && argc != 6) return std::printf("aa_v3_plan_audit FILE.tpr X Y Z [ARCH]\n"), 2;
    int bad = 0;
    try
    {
        const auto      now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        const int       nx = std::atoi(argv[2]), ny = std::atoi(argv[3]), nz = std::atoi(argv[4]);
        const RawSystem raw = tpr::read(argv[1]);
        const AaSystem  s = aaBuildSystem(nx * ny * nz > 1 ? aaReplicate(raw, nx, ny, nz, 0x1p-18) : raw);
        std::printf("%s, %d x %d x %d copies: %d solute atoms, %d waters with %d sites, box %.2f x %.2f x %.2f nm, cutoff %.2f nm\n", argv[1], nx, ny, nz, s.nSolute, s.nWaters, s.water.sites, double(s.box.box.x),
                    double(s.box.box.y), double(s.box.box.z), double(s.params.rc));
        const AaNbUnits u = aaNbMakeUnits(s, true);
        const AaNbSkins skins = aaNbDefaultSkins(s, u);
        // sm, multiprocessors, shared memory for a block (aaThisCard)
        for (const AaCard& card : { AaCard{ 80, 60000, 70 }, AaCard{ 68, 60000, 75 }, AaCard{ 108, 100000, 80 }, AaCard{ 56, 60000, 86 }, AaCard{ 76, 100000, 89 }, AaCard{ 132, 100000, 90 } })
        {
            if (argc == 6 && card.arch != std::atoi(argv[5])) continue;
            const double t = now();
            try
            {
                AaNbPlanner p(s, u, card, skins, aaNbLargestUnit(s, u), 0.0f, 0.985);
                p.choose({});
                const AaNbView& v = p.view;
                std::printf("  sm_%d, %3d multiprocessors: %2d x %2d x %2d bricks, %d at a time on each; %5.1f units and waters per brick; shared memory: planes %.1f, inner list %.1f, forces %.1f of %.1f KB; %.1f s\n",
                            card.arch, card.sms, v.nx, v.ny, v.nz, p.perSm, double(v.nUnits + v.nWaters) / v.nBricks, double(aaNbPlanBytes(v)) / 1000.0, double(p.pruneBytes) / 1000.0, double(v.pool) / 1000.0,
                            double(card.sharedBytes) / 1000.0, now() - t);
            }
            catch (const std::exception& e)
            {
                ++bad, std::printf("  sm_%d: FAIL, %s; %.1f s\n", card.arch, e.what(), now() - t);
            }
            std::fflush(stdout);
        }
    }
    catch (const std::exception& e)
    {
        ++bad, std::printf("FAIL: %s\n", e.what());
    }
    std::puts(bad ? "FAIL" : "PASS");
    return bad != 0;
}
