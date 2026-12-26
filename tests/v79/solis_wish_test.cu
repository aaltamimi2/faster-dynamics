// wish_test FILE.tpr FRAME.trr|- SMS ARCH SHARED [ROOM...]: the plans for one frame, made as the loop makes them; without ROOM only the cutoff and the mesh, switches from the environment (SOLIS). Reads the frame like ORION's charge_plan
#include "orion_v79_files.hpp"
#include "orion_v79_parts.cuh"
#include "orion_v79_tpr.hpp"
#include <chrono>
#include <limits>
using namespace gmx5x::v79;
using Parts = gmx5x::v79::Parts;

int main(int argc, char** argv)
{
    if (argc < 6) return 2;
    raw::Input in = tpr::read(argv[1]);
    if (std::string(argv[2]) != "-")
    {
        const HostFrame f = lastState(argv[2]);
        in.x.clear();
        for (const auto& x : f.x) in.x.push_back({ x[0], x[1], x[2] });
        for (std::size_t a = 0; a < 3; ++a)
        {
            const double scale = f.box.edge[a] / in.box[a][a];
            for (std::size_t b = 0; b < 3; ++b) in.box[b][a] *= scale;
        }
    }
    const System s = Importer(in)(Finishers{ Parts::sortTypes, Parts::tailCorrection, Parts::pull, Parts::markBeads });
    Frame        f;
    f.box = s.box, f.x = &s.x;
    const Card card{ std::atoi(argv[4]), std::atoi(argv[3]), std::atoi(argv[5]), std::size_t(30) << 30 };
    const char* set = std::getenv("GMX5X_CHARGES");
    const auto  begin = std::chrono::steady_clock::now();
    const ChargePlan c = Parts::planCharges(s, f, card, std::numeric_limits<double>::infinity());
    std::printf("GMX5X_CHARGES %-7s %d beads, box %.2f nm: %s, cutoff %.2f nm, mesh %d x %d x %d, chargesFit: %s\n", set ? set : "not set", s.size(), s.box.edge[0], c.direct ? "direct sum" : "mesh", c.rc, c.mesh[0], c.mesh[1], c.mesh[2],
                chargesFit(s, f, c.rc) ? "yes" : "no");
    std::fflush(stdout);
    int bad = 0;
    for (int k = 6; k < argc; ++k)
    {
        Room room;
        room.charges = float(std::atof(argv[k]));
        try
        {
            const PairPlan p = Parts::planPairs(s, f, c, card, room);
            if (p.directCharges) std::printf("  room %.2f: all pairs of charges\n", double(room.charges));
            else std::printf("  room %.2f: lists, %d bricks, radius %.2f nm, %d slots, %d rows\n", double(room.charges), p.charges.nBricks, double(p.chargeRadius), p.charges.slotStride, p.charges.groupRows);
        }
        catch (const NoRoom& e)
        {
            std::printf("  room %.2f: NO PLAN, %s\n", double(room.charges), e.what()), ++bad;
        }
        std::fflush(stdout);
    }
    std::printf("  %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
    return bad;
}
