// Host driver for test_aa_lincs.py (VERA). stdin:
//   natoms ncons dt lambda doTC Lx Ly Lz
//   natoms lines: x y z vx vy vz fx fy fz invMass mass   (float32 decimal, repr round-trip)
//   ncons lines:  i j len
// stdout: TOPO c n idx... factors...; X a x y z; V a vx vy vz; LAMBDA c value; VIRABI 6; DEV rms max (before/after);
//         WARN count (constraints past lincs-warnangle + non-finite atoms);
//         STAR stars atomsDifferent WARN virial(6), the same step star by star as on the device, or STARREFUSED why
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>

#include "../aa_lincs.cuh"

using namespace gmx5x::aa;

int main()
{
    int    na = 0, nc = 0, doTC = 0;
    float  dt = 0, lambda = 1, L[3];
    std::cin >> na >> nc >> dt >> lambda >> doTC >> L[0] >> L[1] >> L[2];
    std::vector<float3> x(static_cast<size_t>(na)), v(static_cast<size_t>(na)), f(static_cast<size_t>(na));
    std::vector<float>  im(static_cast<size_t>(na)), mass(static_cast<size_t>(na));
    for (int a = 0; a < na; ++a)
    {
        std::cin >> x[size_t(a)].x >> x[size_t(a)].y >> x[size_t(a)].z >> v[size_t(a)].x >> v[size_t(a)].y >>
                v[size_t(a)].z >> f[size_t(a)].x >> f[size_t(a)].y >> f[size_t(a)].z >> im[size_t(a)] >> mass[size_t(a)];
    }
    std::vector<int>   ci(static_cast<size_t>(nc)), cj(static_cast<size_t>(nc));
    std::vector<float> len(static_cast<size_t>(nc));
    for (int c = 0; c < nc; ++c)
    {
        std::cin >> ci[size_t(c)] >> cj[size_t(c)] >> len[size_t(c)];
    }
    if (!std::cin)
    {
        std::cerr << "bad input\n";
        return 2;
    }
    try
    {
        const AaLincsTopology t    = aaBuildLincsTopology(na, ci, cj, len, im);
        const AaLincsView     view = aaLincsHostView(t, mass);
        for (int c = 0; c < nc; ++c)
        {
            std::printf("TOPO %d %d", c, t.coupledStart[size_t(c) + 1] - t.coupledStart[size_t(c)]);
            for (int k = t.coupledStart[size_t(c)]; k < t.coupledStart[size_t(c) + 1]; ++k)
            {
                std::printf(" %d:%.9g", t.coupledIdx[size_t(k)], double(t.massFactor[size_t(k)]));
            }
            std::printf("\n");
        }
        const float3 box    = make_float3(L[0], L[1], L[2]);
        const float3 invBox = make_float3(1.0F / L[0], 1.0F / L[1], 1.0F / L[2]);
        std::vector<float3> xs = x, vs = v;
        double       rms0, max0, rms1, max1, vir[6];
        int          warnings = 0;
        aaLincsDeviationHost(view, x, box, invBox, &rms0, &max0);
        const std::vector<float> lam =
                aaSoluteStepHost(view, dt, 1.0F / dt, lambda, doTC != 0, box, invBox, x, v, f, im, vir, &warnings);
        aaLincsDeviationHost(view, x, box, invBox, &rms1, &max1);
        for (int a = 0; a < na; ++a)
        {
            std::printf("X %d %.9g %.9g %.9g\nV %d %.9g %.9g %.9g\n", a, double(x[size_t(a)].x), double(x[size_t(a)].y),
                        double(x[size_t(a)].z), a, double(v[size_t(a)].x), double(v[size_t(a)].y),
                        double(v[size_t(a)].z));
        }
        for (int c = 0; c < nc; ++c)
        {
            std::printf("LAMBDA %d %.9g\n", c, double(lam[size_t(c)]));
        }
        std::printf("VIRABI %.17g %.17g %.17g %.17g %.17g %.17g\n", vir[0], vir[1], vir[2], vir[3], vir[4], vir[5]);
        std::printf("DEV %.9g %.9g %.9g %.9g\n", rms0, max0, rms1, max1);
        std::printf("WARN %d\n", warnings);
        AaStarTable tab;
        try
        {
            tab = aaBuildStarTable(t);
        }
        catch (const std::exception& e)
        {
            std::printf("STARREFUSED %s\n", e.what());
            return 0;
        }
        int warnStar = 0, differ = 0;
        aaSoluteStepStarsHost(tab, 4, 1, view.warnFac, dt, 1.0F / dt, lambda, doTC != 0, box, invBox, xs, vs, f, im, vir,
                              &warnStar);
        for (size_t a = 0; a < x.size(); ++a)  // bit for bit, NaN included
        {
            differ += std::memcmp(&xs[a], &x[a], sizeof(float3)) != 0 || std::memcmp(&vs[a], &v[a], sizeof(float3)) != 0;
        }
        std::printf("STAR %d %d %d %.17g %.17g %.17g %.17g %.17g %.17g\n", int(tab.atoms.size()), differ, warnStar, vir[0],
                    vir[1], vir[2], vir[3], vir[4], vir[5]);
    }
    catch (const std::exception& e)
    {
        std::cerr << "ERROR " << e.what() << "\n";
        return 3;
    }
    return 0;
}
