// The wait between the phases of the mesh inside one launch (phaseAwait), on the CPU only: when it ends, after how many naps, and with which flag.
//   V79_SRC=FLAT cuda_on_cpu/build.sh tests/solis_joint_wait.cu OUT && OUT
static long long naps = 0;
#define __nanosleep(x) (++naps) // only counts: the emulator ends a launch in which every block waits for another one
#include "solis_v79_mesh.cuh"
using namespace gmx5x::v79;
__global__ void waitKernel(const int* done, int blocks, Accumulators* acc) { ewald::phaseAwait(done, blocks, acc); }
int main()
{
    struct Case
    {
        const char* what;
        int         done;
        uint32_t    before, after;
        long long   naps;
    };
    const long long all = 1LL << 20;
    int             bad = 0;
    for (const Case& c : { Case{ "the others are done", 4, 0u, 0u, 0 }, Case{ "the others are done, a flag is up", 4, uint32_t(kNonFinite), uint32_t(kNonFinite), 0 },
                           Case{ "in vain, a flag that stops the run is up", 3, uint32_t(kNonFinite), uint32_t(kNonFinite), 1023 },
                           Case{ "in vain, a list is full", 3, uint32_t(kRoomLists), uint32_t(kRoomLists), 1023 },
                           Case{ "in vain, only a warning is up", 3, uint32_t(kWarnFault), uint32_t(kWarnFault) | uint32_t(kLaunchOrder), all },
                           Case{ "in vain, no flag", 3, 0u, uint32_t(kLaunchOrder), all } })
    {
        static Accumulators acc;
        acc.flags = c.before, naps = 0;
        const int done = c.done;
        waitKernel<<<1, 1024>>>(&done, 4, &acc);
        const bool good = acc.flags == c.after && naps == c.naps;
        bad += !good;
        std::printf("%s  %-42s flags 0x%x, %lld naps\n", good ? "ok  " : "FAIL", c.what, acc.flags, naps);
    }
    return bad != 0;
}
