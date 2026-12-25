// Gaussian numbers of the C-rescale barostat, from stock GROMACS's own headers: barostat_noise SEED FIRST_STEP INTERVAL COUNT
// One line per coupling step: the first number (all axes; x and y with semi-isotropic coupling) and the second one (z with semi-isotropic coupling).
#include <cstdio>
#include <cstdlib>
#include "gromacs/random/normaldistribution.h"
#include "gromacs/random/seed.h"
#include "gromacs/random/threefry.h"
int main(int c, char** v)
{
    if (c != 5) return 2;
    gmx::ThreeFry2x64<64> rng(std::strtoll(v[1], nullptr, 10), gmx::RandomDomain::Barostat);
    const long first = std::atol(v[2]), every = std::atol(v[3]), n = std::atol(v[4]);
    for (long i = 0; i < n; i++)
    {
        gmx::NormalDistribution<float> g;
        rng.restart(first + i * every, 0);
        const float a = g(rng), b = g(rng);
        std::printf("%.9g %.9g\n", a, b);
    }
}
