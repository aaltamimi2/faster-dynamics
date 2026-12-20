// Host emulation driver for src/aa_integrator.cuh (no GPU): reads waters from stdin, runs the stock-replica
// leap-frog + SETTLE water step, prints results. Driven by src/tests/test_aa_integrator.py.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "../aa_integrator.cuh"
using namespace gmx5x::aa;
// "flags nsteps nstcalcenergy nstenergy nstlog nsttcouple nstcomm nstlist": the tabulated step schedule, one line
// per step_rel: doTC needKE stopCM calcVir (NVT, no pressure coupling).
static int printFlags(int argc, char** argv)
{
    if (argc != 9) return 2;
    gmx5x::ScheduleConfig c;
    c.nsteps = std::atoll(argv[2]);
    c.nstcalcenergy = std::atoi(argv[3]);
    c.nstenergy = std::atoi(argv[4]);
    c.nstlog = std::atoi(argv[5]);
    c.nsttcouple = std::atoi(argv[6]);
    c.nstcomm = std::atoi(argv[7]);
    c.nstlist = std::atoi(argv[8]);
    c.nstxoutCompressed = 0;
    c.usePCouple = false;
    c.initStep = 0;
    for (const AaStepFlags& f : aaBuildFlagsTable(c))
        printf("%d %d %d %d\n", f.doTC, f.needKE, f.stopCM, f.calcVir);
    return 0;
}

int main(int argc, char** argv)
{
    if (argc > 1 && std::string(argv[1]) == "flags") return printFlags(argc, argv);
    int n = 0;
    float mO, mH, dOH, dHH, dt, lambda, L;
    int scale = 0;
    if (scanf("%d %f %f %f %f %f %f %d %f", &n, &mO, &mH, &dOH, &dHH, &dt, &lambda, &scale, &L) != 9) return 2;
    const AaSettleParams sp = aaSettleParams(mO, mH, dOH, dHH);
    printf("PARAMS %.9e %.9e %.9e %.9e %.9e\n", sp.wh, sp.ra, sp.rb, sp.rc, sp.irc2);
    const float invMO = float(1.0 / double(mO)), invMH = float(1.0 / double(mH)), invdt = 1.0f / dt;
    const float3 box = make_float3(L, L, L), invBox = make_float3(1.0f / L, 1.0f / L, 1.0f / L);
    double virSum[6] = { 0, 0, 0, 0, 0, 0 };
    double abiSum[6] = { 0, 0, 0, 0, 0, 0 };
    for (int w = 0; w < n; ++w)
    {
        float3 x[3], v[3], f[3];
        for (int a = 0; a < 3; ++a)
            if (scanf("%f %f %f %f %f %f %f %f %f", &x[a].x, &x[a].y, &x[a].z, &v[a].x, &v[a].y, &v[a].z,
                      &f[a].x, &f[a].y, &f[a].z) != 9) return 3;
        float vir[6] = { 0, 0, 0, 0, 0, 0 };
        aaWaterStep<true>(sp, dt, invdt, invMO, invMH, lambda, scale != 0, box, invBox, x, v, f, vir);
        for (int k = 0; k < 6; ++k) virSum[k] += vir[k];
        double abi[6];
        aaSettleVirToAbi(vir, 0.5 / (double(dt) * double(dt)), abi);
        for (int k = 0; k < 6; ++k) abiSum[k] += abi[k];
        for (int a = 0; a < 3; ++a)
            printf("%.9e %.9e %.9e %.9e %.9e %.9e\n", x[a].x, x[a].y, x[a].z, v[a].x, v[a].y, v[a].z);
    }
    const double s = 0.5 / (double(dt) * double(dt));
    printf("VIR %.12e %.12e %.12e %.12e %.12e %.12e\n", s * virSum[0], s * virSum[1], s * virSum[2], s * virSum[3],
           s * virSum[4], s * virSum[5]);
    printf("VIRABI %.12e %.12e %.12e %.12e %.12e %.12e\n", abiSum[0], abiSum[1], abiSum[2], abiSum[3], abiSum[4],
           abiSum[5]);
    return 0;
}
