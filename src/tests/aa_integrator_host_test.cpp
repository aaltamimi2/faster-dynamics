// Host emulation driver for src/aa_integrator.cuh (no GPU): reads waters from stdin, runs the stock-replica
// leap-frog + SETTLE water step, prints results. Driven by src/tests/test_aa_integrator.py.
#include <cstdio>
#include <vector>
#include "../aa_integrator.cuh"
using namespace gmx5x::aa;
int main()
{
    int n = 0;
    float mO, mH, dOH, dHH, dt, lambda, L;
    int scale = 0;
    if (scanf("%d %f %f %f %f %f %f %d %f", &n, &mO, &mH, &dOH, &dHH, &dt, &lambda, &scale, &L) != 9) return 2;
    const AaSettleParams sp = aaSettleParams(mO, mH, dOH, dHH);
    printf("PARAMS %.9e %.9e %.9e %.9e %.9e\n", sp.wh, sp.ra, sp.rb, sp.rc, sp.irc2);
    const float invMO = float(1.0 / double(mO)), invMH = float(1.0 / double(mH)), invdt = 1.0f / dt;
    const float3 box = make_float3(L, L, L), invBox = make_float3(1.0f / L, 1.0f / L, 1.0f / L);
    double virSum[6] = { 0, 0, 0, 0, 0, 0 };
    for (int w = 0; w < n; ++w)
    {
        float3 x[3], v[3], f[3];
        for (int a = 0; a < 3; ++a)
            if (scanf("%f %f %f %f %f %f %f %f %f", &x[a].x, &x[a].y, &x[a].z, &v[a].x, &v[a].y, &v[a].z,
                      &f[a].x, &f[a].y, &f[a].z) != 9) return 3;
        float vir[6] = { 0, 0, 0, 0, 0, 0 };
        aaWaterStep<true>(sp, dt, invdt, invMO, invMH, lambda, scale != 0, make_float3(0, 0, 0), false, box,
                          invBox, x, v, f, vir);
        for (int k = 0; k < 6; ++k) virSum[k] += vir[k];
        for (int a = 0; a < 3; ++a)
            printf("%.9e %.9e %.9e %.9e %.9e %.9e\n", x[a].x, x[a].y, x[a].z, v[a].x, v[a].y, v[a].z);
    }
    const double s = 0.5 / (double(dt) * double(dt));
    printf("VIR %.12e %.12e %.12e %.12e %.12e %.12e\n", s * virSum[0], s * virSum[1], s * virSum[2], s * virSum[3],
           s * virSum[4], s * virSum[5]);
    return 0;
}
