// Recorded C-rescale events through the engine's own coupling header (host build; no particles, no integration).
// stdin:  iso seed nstpcouple dt tau_p ref_t compress[3] ref_p[3]          (first line)
//         step Lx Ly Lz pxx pyy pzz vxx vyy vzz                            (one event per line)
// stdout: mu_x mu_y mu_z W  mu_x mu_y mu_z W                               (cached path run by the kernels, then reference path)
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include "neon_coupling_kernels.cuh"
using namespace gmx5x;

static double rd()
{
    std::string s;
    if (!(std::cin >> s)) { std::fprintf(stderr, "short input\n"); std::exit(2); }
    char*        e = nullptr;
    const double v = std::strtod(s.c_str(), &e);
    if (e == s.c_str() || *e != '\0') { std::fprintf(stderr, "bad number %s\n", s.c_str()); std::exit(2); }
    return v;
}

int main()
{
    CouplingParams p{};
    int            iso = 0;
    if (!(std::cin >> iso >> p.ldSeed >> p.nstpcouple)) return 2;
    p.pcoupleType  = iso ? PCoupleType::Isotropic : PCoupleType::SemiIsotropic;
    p.dt           = rd();
    p.tauP         = rd();
    p.ensembleRefT = rd();
    for (double& c : p.compress) c = rd();
    for (double& r : p.refP) r = rd();
    int64_t step = 0;
    while (std::cin >> step)
    {
        double box[3], pr[3], vir[6] = {}, none[6] = {};
        for (double& b : box) b = rd();
        for (double& q : pr) q = rd();
        for (int d = 0; d < 3; ++d) vir[d] = rd();
        if (p.nstpcouple <= 0 || step % p.nstpcouple != 0) return 3;
        CouplingState s{};
        initCouplingState(s, box[0], box[1], box[2], 1, step);
        for (int d = 0; d < 3; ++d) s.pres[d] = pr[d];
        s.scalarPres = (pr[0] + pr[1] + pr[2]) / 3.0;
        CouplingState ref = s;
        // coefficients as in advanceEpochAndPrefetchRngKernel
        const double dtpc = static_cast<double>(p.nstpcouple) * p.dt;
        const double kt   = p.ensembleRefT * c_boltz;
        for (int d = 0; d < 3; ++d)
        {
            s.cDrift[d] = -(p.compress[d] * dtpc / p.tauP) / 3.0;
            s.cRefP[d]  = p.refP[d];
        }
        ThreeFry2x64<64> rng(static_cast<uint64_t>(p.ldSeed), static_cast<uint64_t>(kDomainBarostat));
        NormalDist<float> norm;
        rng.restart(static_cast<uint64_t>(step), 0ULL);
        const float  g0   = norm(rng);
        const float  g1   = iso ? 0.0f : norm(rng);
        const double fac0 = p.compress[0] * dtpc / p.tauP;
        const double fac2 = p.compress[2] * dtpc / p.tauP;
        s.cNoise[0][0]    = iso ? sqrt(2.0 * kt * fac0 * c_presfac) * static_cast<double>(g0) / 3.0
                                : sqrt((4.0 / 3.0) * kt * fac0 * c_presfac) * 0.5 * static_cast<double>(g0);
        s.cNoise[0][1]    = iso ? 0.0 : sqrt((2.0 / 3.0) * kt * fac2 * c_presfac) * static_cast<double>(g1);
        s.cRescaleUniform = 1;
        applyCRescaleCachedFast(p, s, 0, vir[0], vir[1], vir[2], 0.0, 0.0, 0.0, 1.0 / sqrt(box[0] * box[1] * box[2]));
        if (!updateCRescale<float>(p, ref, step, vir, none)) return 4;
        for (const CouplingState* q : { &s, &ref })
        {
            std::printf("%a %a %a %a%s", q->box[0] / box[0], q->box[1] / box[1], q->box[2] / box[2], q->barosIntegral, q == &s ? " " : "\n");
        }
    }
    return std::cin.eof() ? 0 : 5;
}
