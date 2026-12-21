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

// "pcouple L P_target_bar": one non-doPC and one doPC aaPcoupleStep from a cubic box of edge L under a virial chosen
// for the given pressure, beside the lab's updateCRescale on a copy of the same state (the oracle for mu and the
// integral). Prints: NOPC changed lastbox box; PC changed mu lastbox box invbox volume baros; LAB mu box baros
static int printPcouple(int argc, char** argv)
{
    if (argc != 4) return 2;
    const float L = float(std::atof(argv[2]));
    const double target = std::atof(argv[3]);
    gmx5x::CouplingParams p{};
    p.ngtc = 1; p.nsttcouple = 100; p.dt = 0.002; p.nrdf[0] = 42188; p.refT[0] = 300; p.tauT[0] = 1;
    p.ldSeed = 810456; p.pcoupleType = gmx5x::PCoupleType::Isotropic; p.nstpcouple = 100; p.tauP = 5;
    p.ensembleRefT = 300;
    for (int d = 0; d < 3; ++d) { p.refP[d] = 1.0; p.compress[d] = 4.5e-5; }
    std::vector<char> bytes(sizeof(gmx5x::CouplingState), 0);
    auto* cs = reinterpret_cast<gmx5x::CouplingState*>(bytes.data());
    gmx5x::initCouplingState(*cs, L, L, L, 1, 0);
    for (int k = 0; k < 3; ++k) { cs->ekinh[0][k] = 26000.0; cs->ekinhOld[0][k] = 26100.0; }
    // P_dd = 2/V (Ekin_dd - Xi_dd) * presfac: pick Xi_dd so every diagonal (and the scalar) pressure is the target
    const double V = double(L) * L * L, ek = 0.5 * (26000.0 + 26100.0);
    const double xi = ek - target * V / (2.0 * gmx5x::c_presfac);
    double fv[6] = { xi, xi, xi, 0, 0, 0 }, sv[6] = { 0, 0, 0, 0, 0, 0 };
    AaBoxState box = makeAaBoxState(L, L, L);
    cs->currentStep = 99;
    bool ch = aaPcoupleStep(p, *cs, false, fv, sv, box);
    printf("NOPC %d %.9g %.9g\n", ch ? 1 : 0, cs->lastBox[0], double(box.box.x));
    std::vector<char> labBytes = bytes;
    auto* lab = reinterpret_cast<gmx5x::CouplingState*>(labBytes.data());
    cs->currentStep = lab->currentStep = 100;
    ch = aaPcoupleStep(p, *cs, true, fv, sv, box);
    printf("PC %d %.9g %.9g %.9g %.9g %.9g %.17g %.17g\n", ch ? 1 : 0, double(cs->mu[0]), cs->lastBox[0],
           double(box.box.x), double(box.invBox.x), double(box.volume), cs->barosIntegral, cs->box[0]);
    cs->currentStep = 101;  // the next step runs with the scaled box: that is its lastbox
    ch = aaPcoupleStep(p, *cs, false, fv, sv, box);
    printf("NOPC2 %d %.17g %.9g\n", ch ? 1 : 0, cs->lastBox[0], double(box.box.x));
    gmx5x::computeFullEkinAndPressure(p, *lab, fv, sv);
    gmx5x::updateCRescale<float>(p, *lab, 100, fv, sv);
    printf("LAB %.9g %.17g %.17g %.17g\n", double(lab->mu[0]), lab->box[0], lab->barosIntegral, lab->scalarPres);
    return 0;
}

int main(int argc, char** argv)
{
    if (argc > 1 && std::string(argv[1]) == "flags") return printFlags(argc, argv);
    if (argc > 1 && std::string(argv[1]) == "pcouple") return printPcouple(argc, argv);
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
    std::vector<int> warned;
    for (int w = 0; w < n; ++w)
    {
        float3 x[3], v[3], f[3];
        for (int a = 0; a < 3; ++a)
            if (scanf("%f %f %f %f %f %f %f %f %f", &x[a].x, &x[a].y, &x[a].z, &v[a].x, &v[a].y, &v[a].z,
                      &f[a].x, &f[a].y, &f[a].z) != 9) return 3;
        float vir[6] = { 0, 0, 0, 0, 0, 0 };
        if (aaWaterStep<true>(sp, dt, invdt, invMO, invMH, lambda, scale != 0, box, invBox, x, v, f, vir))
            warned.push_back(w);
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
    printf("WARN %zu", warned.size());
    for (int w : warned) printf(" %d", w);
    printf("\n");
    return 0;
}
