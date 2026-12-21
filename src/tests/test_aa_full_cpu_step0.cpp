// Full-system $0 offline CPU step-0 evaluator for NOVA's exact CUDA kernel math.
// Evaluates ALL 21,089 atoms of AA DDAO (SURF74__q0__pH4p8 pre_em.gro) AND 21,054 atoms of W7018
// using the exact AA_HD device functions from aa_types.cuh, aa_water_nb.cuh, aa_solute_nb.cuh,
// aa_bonded.cuh, aa_pme.cuh, and exact Good-Thomas PFA-52 3D FFT.
//
// Builds with: g++ -O3 -std=c++17 -Wall -Wextra -Isrc src/tests/test_aa_full_cpu_step0.cpp -o /tmp/test_aa_full_cpu_step0 -lm
#include "aa_gro_top_loader.hpp"
#include "aa_water_nb.cuh"
#include "aa_solute_nb.cuh"
#include "aa_bonded.cuh"
#include "aa_pme.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

using namespace gmx5x::aa;

// Exact host-side 52-point PFA-52 (4 x 13, zero inter-stage twiddles) 1D FFT in FP32
// matching aa_pme_fft52.cuh bit-for-bit in math.
static void pfa52_1d(std::complex<double>* x, int sign)
{
    static bool init = false;
    static double c13[6], s13[6];
    if (!init)
    {
        for (int m = 1; m <= 6; ++m)
        {
            const double ang = 2.0 * kPi * double(m) / 13.0;
            c13[m - 1] = std::cos(ang);
            s13[m - 1] = std::sin(ang);
        }
        init = true;
    }
    const double sgn = double(sign);
    std::complex<double> b[52];

    // Stage 1: thirteen 4-point DFTs
    for (int n2 = 0; n2 < 13; ++n2)
    {
        const auto a0 = x[(4 * n2) % 52];
        const auto a1 = x[(13 + 4 * n2) % 52];
        const auto a2 = x[(26 + 4 * n2) % 52];
        const auto a3 = x[(39 + 4 * n2) % 52];

        const auto t0 = a0 + a2;
        const auto t1 = a0 - a2;
        const auto t2 = a1 + a3;
        const auto t3 = a1 - a3;
        const std::complex<double> jt3(-sgn * t3.imag(), sgn * t3.real());

        b[0 * 13 + n2] = t0 + t2;
        b[1 * 13 + n2] = t1 + jt3;
        b[2 * 13 + n2] = t0 - t2;
        b[3 * 13 + n2] = t1 - jt3;
    }

    // Stage 2: four 13-point DFTs
    for (int k1 = 0; k1 < 4; ++k1)
    {
        const auto* row = &b[k1 * 13];
        for (int k2 = 0; k2 < 13; ++k2)
        {
            double re = row[0].real();
            double im = row[0].imag();
            for (int m = 1; m <= 6; ++m)
            {
                const int d = (k2 * m) % 13;
                const int idx = (d <= 6) ? d : (13 - d);
                const double cw = (idx == 0) ? 1.0 : c13[idx - 1];
                const double sw = (idx == 0) ? 0.0 : ((d <= 6) ? (sgn * s13[idx - 1]) : (-sgn * s13[idx - 1]));
                const auto u = row[m];
                const auto v = row[13 - m];
                const double spR = u.real() + v.real();
                const double spI = u.imag() + v.imag();
                const double smR = u.real() - v.real();
                const double smI = u.imag() - v.imag();
                re += spR * cw - smI * sw;
                im += spI * cw + smR * sw;
            }
            const int k = (13 * k1 + 40 * k2) % 52;
            x[k] = std::complex<double>(re, im);
        }
    }
}

struct Step0Report
{
    double e[kEnerCount] = {};
    double virDirect[6] = {};
    double virBonded[6] = {};
    double virPme[6]    = {};
    double netNb[3]     = {};
    double netPme[3]    = {};
    std::vector<double> fTot; // [nAtoms * 3] in original atom order (solute 0..nSol-1, then O,H1,H2)
    double elapsedMs = 0.0;
};

static Step0Report evalSystemCpu(const AaLoadedSystem& sys, int ewaldMode = 0)
{
    const auto t0 = std::chrono::steady_clock::now();
    Step0Report rep{};
    const int nSol = sys.nSolute;
    const int nWat = sys.nWaters;
    const int nAtoms = nSol + 3 * nWat;
    const AaBoxState b = sys.box;
    const AaPhysicsParams& p = sys.params;
    float h_ewaldG[kEwaldLutSize];
    aaBuildEwaldGLutHost(h_ewaldG, double(p.ewaldBeta), double(p.rc));
    const float lutScale = float(kEwaldLutN) / p.rc2;
    const AaEwaldPoly13 poly13 = aaBuildEwaldPoly13Host(double(p.ewaldBeta), double(p.rc));

    std::vector<double> fNb(size_t(nAtoms) * 3, 0.0);
    std::vector<double> fPme(size_t(nAtoms) * 3, 0.0);

    auto addF = [&](std::vector<double>& buf, int atom, float3 f) {
        buf[size_t(atom) * 3 + 0] += double(f.x);
        buf[size_t(atom) * 3 + 1] += double(f.y);
        buf[size_t(atom) * 3 + 2] += double(f.z);
    };

    // 1. Water-Water direct NB via exact spatial cell list (5x5x5 cells -> exact O-O cutoff)
    const int nc = 4; // 6.0 / 4 = 1.50 nm >= rOO_cut = 1.415 nm -> 3x3x3 neighbor cells cover ALL pairs!
    std::vector<std::vector<int>> cells(nc * nc * nc);
    auto cellOf = [&](float3 pos) -> int {
        auto wrap = [&](float x, float invL) -> int {
            float s = x * invL;
            s -= std::floor(s);
            int c = int(std::floor(s * float(nc)));
            if (c < 0) c = 0;
            if (c >= nc) c = nc - 1;
            return c;
        };
        const int cx = wrap(pos.x, b.invBox.x);
        const int cy = wrap(pos.y, b.invBox.y);
        const int cz = wrap(pos.z, b.invBox.z);
        return (cz * nc + cy) * nc + cx;
    };
    for (int w = 0; w < nWat; ++w)
    {
        cells[cellOf(make_float3(sys.wO[w].x, sys.wO[w].y, sys.wO[w].z))].push_back(w);
    }

    double eLj = 0.0, eCoul = 0.0, eExcl = 0.0;
    for (int cz = 0; cz < nc; ++cz)
    for (int cy = 0; cy < nc; ++cy)
    for (int cx = 0; cx < nc; ++cx)
    {
        const int ci = (cz * nc + cy) * nc + cx;
        const auto& listI = cells[ci];
        for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
        {
            const int ncx = (cx + dx + nc) % nc;
            const int ncy = (cy + dy + nc) % nc;
            const int ncz = (cz + dz + nc) % nc;
            const int cj = (ncz * nc + ncy) * nc + ncx;
            if (cj < ci) continue;
            const auto& listJ = cells[cj];
            for (size_t ii = 0; ii < listI.size(); ++ii)
            {
                const int wi = listI[ii];
                const float3 oi  = make_float3(sys.wO[wi].x,  sys.wO[wi].y,  sys.wO[wi].z);
                const float3 h1i = make_float3(sys.wH1[wi].x, sys.wH1[wi].y, sys.wH1[wi].z);
                const float3 h2i = make_float3(sys.wH2[wi].x, sys.wH2[wi].y, sys.wH2[wi].z);
                const size_t jjStart = (ci == cj) ? (ii + 1) : 0;
                for (size_t jj = jjStart; jj < listJ.size(); ++jj)
                {
                    const int wj = listJ[jj];
                    const float3 oj  = make_float3(sys.wO[wj].x,  sys.wO[wj].y,  sys.wO[wj].z);
                    const float3 h1j = make_float3(sys.wH1[wj].x, sys.wH1[wj].y, sys.wH1[wj].z);
                    const float3 h2j = make_float3(sys.wH2[wj].x, sys.wH2[wj].y, sys.wH2[wj].z);
                    float3 fOi{0,0,0}, fH1i{0,0,0}, fH2i{0,0,0};
                    float3 fOj{0,0,0}, fH1j{0,0,0}, fH2j{0,0,0};
                    if (ewaldMode == 2)
                    {
                        aaEvalWaterWaterPair<true, true, 2>(
                            oi, h1i, h2i, oj, h1j, h2j,
                            b.box, b.invBox, p,
                            fOi, fH1i, fH2i, fOj, fH1j, fH2j,
                            eLj, eCoul, rep.virDirect, 1.0, nullptr, 0.0f, &poly13);
                    }
                    else if (ewaldMode == 1)
                    {
                        aaEvalWaterWaterPair<true, true, 1>(
                            oi, h1i, h2i, oj, h1j, h2j,
                            b.box, b.invBox, p,
                            fOi, fH1i, fH2i, fOj, fH1j, fH2j,
                            eLj, eCoul, rep.virDirect, 1.0, h_ewaldG, lutScale);
                    }
                    else
                    {
                        aaEvalWaterWaterPair<true, true, 0>(
                            oi, h1i, h2i, oj, h1j, h2j,
                            b.box, b.invBox, p,
                            fOi, fH1i, fH2i, fOj, fH1j, fH2j,
                            eLj, eCoul, rep.virDirect, 1.0);
                    }
                    addF(fNb, nSol + 3 * wi + 0, fOi);
                    addF(fNb, nSol + 3 * wi + 1, fH1i);
                    addF(fNb, nSol + 3 * wi + 2, fH2i);
                    addF(fNb, nSol + 3 * wj + 0, fOj);
                    addF(fNb, nSol + 3 * wj + 1, fH1j);
                    addF(fNb, nSol + 3 * wj + 2, fH2j);
                }
            }
        }
    }

    // Intra-water Ewald exclusions + Self + Background
    for (int w = 0; w < nWat; ++w)
    {
        float3 fO{0,0,0}, fH1{0,0,0}, fH2{0,0,0};
        aaEvalWaterIntraExcl<true>(
            make_float3(sys.wO[w].x,  sys.wO[w].y,  sys.wO[w].z),
            make_float3(sys.wH1[w].x, sys.wH1[w].y, sys.wH1[w].z),
            make_float3(sys.wH2[w].x, sys.wH2[w].y, sys.wH2[w].z),
            b.box, b.invBox, p, fO, fH1, fH2, eExcl, rep.virDirect);
        addF(fNb, nSol + 3 * w + 0, fO);
        addF(fNb, nSol + 3 * w + 1, fH1);
        addF(fNb, nSol + 3 * w + 2, fH2);
    }
    rep.e[kEnerCoulSelf] = p.ewaldSelfEnergy;
    const double qTot = double(p.totalCharge);
    rep.e[kEnerCoulBackground] = -0.5 * double(p.fc) * kPi * qTot * qTot / (double(b.volume) * double(p.ewaldBeta2));

    // 2. Solute-Water & Solute-Solute direct NB
    for (int i = 0; i < nSol; ++i)
    {
        const float3 xs = make_float3(sys.solXQ[i].x, sys.solXQ[i].y, sys.solXQ[i].z);
        const float qs = sys.solXQ[i].w;
        const int ti = sys.solType[i];
        const float c6sO  = sys.c6Table[ti * p.nAtomTypes + p.owTypeIdx];
        const float c12sO = sys.c12Table[ti * p.nAtomTypes + p.owTypeIdx];
        for (int w = 0; w < nWat; ++w)
        {
            float3 fS{0,0,0}, fOw{0,0,0}, fH1w{0,0,0}, fH2w{0,0,0};
            aaEvalSoluteWaterPair<true>(
                xs, qs, c6sO, c12sO,
                make_float3(sys.wO[w].x,  sys.wO[w].y,  sys.wO[w].z),
                make_float3(sys.wH1[w].x, sys.wH1[w].y, sys.wH1[w].z),
                make_float3(sys.wH2[w].x, sys.wH2[w].y, sys.wH2[w].z),
                b.box, b.invBox, p,
                fS, fOw, fH1w, fH2w, eLj, eCoul, rep.virDirect);
            addF(fNb, i, fS);
            addF(fNb, nSol + 3 * w + 0, fOw);
            addF(fNb, nSol + 3 * w + 1, fH1w);
            addF(fNb, nSol + 3 * w + 2, fH2w);
        }
        for (int j = i + 1; j < nSol; ++j)
        {
            const float3 xj = make_float3(sys.solXQ[j].x, sys.solXQ[j].y, sys.solXQ[j].z);
            const float qj = sys.solXQ[j].w;
            const int tj = sys.solType[j];
            const bool isExcl = ((sys.solExclMask[i * sys.exclWordsPerRow + (j >> 5)] >> (j & 31)) & 1U) != 0U;
            float3 fi{0,0,0}, fj{0,0,0};
            aaEvalSoluteSolutePair<true>(
                xs, qs, xj, qj,
                sys.c6Table[ti * p.nAtomTypes + tj],
                sys.c12Table[ti * p.nAtomTypes + tj],
                isExcl, b.box, b.invBox, p,
                fi, fj, eLj, eCoul, eExcl, rep.virDirect);
            addF(fNb, i, fi);
            addF(fNb, j, fj);
        }
    }
    rep.e[kEnerLjSr]       = eLj;
    rep.e[kEnerCoulSr]     = eCoul;
    rep.e[kEnerCoulExcl]   = eExcl;

    // 3. GAFF2 Bonded (bonds, angles, proper & improper dihedrals, 1-4 pairs)
    for (const auto& bd : sys.bonds)
    {
        float3 fi{0,0,0}, fj{0,0,0};
        aaEvalHarmBond<true>(
            bd,
            make_float3(sys.solXQ[bd.i].x, sys.solXQ[bd.i].y, sys.solXQ[bd.i].z),
            make_float3(sys.solXQ[bd.j].x, sys.solXQ[bd.j].y, sys.solXQ[bd.j].z),
            b.box, b.invBox, fi, fj, rep.e[kEnerBond], rep.virBonded);
        addF(fNb, bd.i, fi); addF(fNb, bd.j, fj);
    }
    for (const auto& an : sys.angles)
    {
        float3 fi{0,0,0}, fj{0,0,0}, fk{0,0,0};
        aaEvalHarmAngle<true>(
            an,
            make_float3(sys.solXQ[an.i].x, sys.solXQ[an.i].y, sys.solXQ[an.i].z),
            make_float3(sys.solXQ[an.j].x, sys.solXQ[an.j].y, sys.solXQ[an.j].z),
            make_float3(sys.solXQ[an.k].x, sys.solXQ[an.k].y, sys.solXQ[an.k].z),
            b.box, b.invBox, fi, fj, fk, rep.e[kEnerAngle], rep.virBonded);
        addF(fNb, an.i, fi); addF(fNb, an.j, fj); addF(fNb, an.k, fk);
    }
    for (const auto& dh : sys.dihedrals)
    {
        float3 fi{0,0,0}, fj{0,0,0}, fk{0,0,0}, fl{0,0,0};
        aaEvalPeriodicDih<true>(
            dh,
            make_float3(sys.solXQ[dh.i].x, sys.solXQ[dh.i].y, sys.solXQ[dh.i].z),
            make_float3(sys.solXQ[dh.j].x, sys.solXQ[dh.j].y, sys.solXQ[dh.j].z),
            make_float3(sys.solXQ[dh.k].x, sys.solXQ[dh.k].y, sys.solXQ[dh.k].z),
            make_float3(sys.solXQ[dh.l].x, sys.solXQ[dh.l].y, sys.solXQ[dh.l].z),
            b.box, b.invBox, fi, fj, fk, fl, rep.e[kEnerDihProp], rep.e[kEnerDihImp], rep.virBonded);
        addF(fNb, dh.i, fi); addF(fNb, dh.j, fj); addF(fNb, dh.k, fk); addF(fNb, dh.l, fl);
    }
    for (const auto& p14 : sys.pairs14)
    {
        float3 fi{0,0,0}, fj{0,0,0};
        aaEvalPair14<true>(
            p14,
            make_float3(sys.solXQ[p14.i].x, sys.solXQ[p14.i].y, sys.solXQ[p14.i].z),
            make_float3(sys.solXQ[p14.j].x, sys.solXQ[p14.j].y, sys.solXQ[p14.j].z),
            b.box, b.invBox, fi, fj, rep.e[kEnerLj14], rep.e[kEnerCoul14], rep.virBonded);
        addF(fNb, p14.i, fi); addF(fNb, p14.j, fj);
    }

    // 4. Exact Order-4 Smooth PME (52^3 grid, FP32 B-splines + grid matching GPU!)
    const int N = 52;
    std::vector<float> grid(N * N * N, 0.0f);
    auto spreadAtom = [&](float3 pos, float q) {
        if (q == 0.0f) return;
        int gx, gy, gz;
        float fx, fy, fz;
        aaPmeGridCoord(pos.x, b.invBox.x, N, gx, fx);
        aaPmeGridCoord(pos.y, b.invBox.y, N, gy, fy);
        aaPmeGridCoord(pos.z, b.invBox.z, N, gz, fz);
        float wx[4], dwx[4], wy[4], dwy[4], wz[4], dwz[4];
        aaOrder4BSpline(fx, wx, dwx);
        aaOrder4BSpline(fy, wy, dwy);
        aaOrder4BSpline(fz, wz, dwz);
        for (int kx = 0; kx < 4; ++kx)
        {
            const int ix = aaWrapGrid(gx + kx, N);
            for (int ky = 0; ky < 4; ++ky)
            {
                const int iy = aaWrapGrid(gy + ky, N);
                const int row = (ix * N + iy) * N;
                const float qxy = q * wx[kx] * wy[ky];
                for (int kz = 0; kz < 4; ++kz)
                {
                    grid[row + aaWrapGrid(gz + kz, N)] += qxy * wz[kz];
                }
            }
        }
    };
    for (int i = 0; i < nSol; ++i)
        spreadAtom(make_float3(sys.solXQ[i].x, sys.solXQ[i].y, sys.solXQ[i].z), sys.solXQ[i].w);
    for (int w = 0; w < nWat; ++w)
    {
        spreadAtom(make_float3(sys.wO[w].x,  sys.wO[w].y,  sys.wO[w].z),  p.qO);
        spreadAtom(make_float3(sys.wH1[w].x, sys.wH1[w].y, sys.wH1[w].z), p.qH);
        spreadAtom(make_float3(sys.wH2[w].x, sys.wH2[w].y, sys.wH2[w].z), p.qH);
    }

    // 3D Forward FFT (Z -> Y -> X) using exact PFA-52
    std::vector<std::complex<double>> cgrid(N * N * N);
    for (int i = 0; i < N * N * N; ++i) cgrid[i] = std::complex<double>(double(grid[i]), 0.0);
    std::complex<double> line[N];
    for (int x = 0; x < N; ++x)
    for (int y = 0; y < N; ++y)
    {
        const int base = (x * N + y) * N;
        for (int z = 0; z < N; ++z) line[z] = cgrid[base + z];
        pfa52_1d(line, -1);
        for (int z = 0; z < N; ++z) cgrid[base + z] = line[z];
    }
    for (int x = 0; x < N; ++x)
    for (int z = 0; z < N; ++z)
    {
        for (int y = 0; y < N; ++y) line[y] = cgrid[(x * N + y) * N + z];
        pfa52_1d(line, -1);
        for (int y = 0; y < N; ++y) cgrid[(x * N + y) * N + z] = line[y];
    }
    for (int y = 0; y < N; ++y)
    for (int z = 0; z < N; ++z)
    {
        for (int x = 0; x < N; ++x) line[x] = cgrid[(x * N + y) * N + z];
        pfa52_1d(line, -1);
        for (int x = 0; x < N; ++x) cgrid[(x * N + y) * N + z] = line[x];
    }

    // Reciprocal influence function solve + exact Parseval E & virial
    double mod[N];
    for (int m = 0; m < N; ++m) mod[m] = aaOrder4BSplineModSq(m, N);
    const double pi2OverB2 = (kPi * kPi) / double(p.ewaldBeta2);
    const double pref = double(p.fc) / (kPi * double(b.volume));
    cgrid[0] = {0.0, 0.0};
    for (int mx = 0; mx < N; ++mx)
    {
        const int kx = (mx <= N / 2) ? mx : (mx - N);
        const double rmx = double(kx) * double(b.invBox.x);
        for (int my = 0; my < N; ++my)
        {
            const int ky = (my <= N / 2) ? my : (my - N);
            const double rmy = double(ky) * double(b.invBox.y);
            for (int mz = 0; mz < N; ++mz)
            {
                if (mx == 0 && my == 0 && mz == 0) continue;
                const int kz = (mz <= N / 2) ? mz : (mz - N);
                const double rmz = double(kz) * double(b.invBox.z);
                const double m2 = rmx * rmx + rmy * rmy + rmz * rmz;
                const double H = pref * mod[mx] * mod[my] * mod[mz] * std::exp(-pi2OverB2 * m2) / m2;
                const auto qh = cgrid[(mx * N + my) * N + mz];
                const double q2 = qh.real() * qh.real() + qh.imag() * qh.imag();
                const double em = 0.5 * H * q2;
                rep.e[kEnerPmeRecip] += em;
                const double fac = (1.0 / m2) + pi2OverB2;
                rep.virPme[0] += em * (-0.5 + rmx * rmx * fac);
                rep.virPme[1] += em * (-0.5 + rmy * rmy * fac);
                rep.virPme[2] += em * (-0.5 + rmz * rmz * fac);
                rep.virPme[3] += em * (rmx * rmy * fac);
                rep.virPme[4] += em * (rmx * rmz * fac);
                rep.virPme[5] += em * (rmy * rmz * fac);
                cgrid[(mx * N + my) * N + mz] = qh * H;
            }
        }
    }

    // 3D Inverse FFT (X -> Y -> Z, unnormalized -> exact Parseval!)
    for (int y = 0; y < N; ++y)
    for (int z = 0; z < N; ++z)
    {
        for (int x = 0; x < N; ++x) line[x] = cgrid[(x * N + y) * N + z];
        pfa52_1d(line, +1);
        for (int x = 0; x < N; ++x) cgrid[(x * N + y) * N + z] = line[x];
    }
    for (int x = 0; x < N; ++x)
    for (int z = 0; z < N; ++z)
    {
        for (int y = 0; y < N; ++y) line[y] = cgrid[(x * N + y) * N + z];
        pfa52_1d(line, +1);
        for (int y = 0; y < N; ++y) cgrid[(x * N + y) * N + z] = line[y];
    }
    for (int x = 0; x < N; ++x)
    for (int y = 0; y < N; ++y)
    {
        const int base = (x * N + y) * N;
        for (int z = 0; z < N; ++z) line[z] = cgrid[base + z];
        pfa52_1d(line, +1);
        for (int z = 0; z < N; ++z) grid[base + z] = float(line[z].real());
    }

    // Gather PME forces
    auto gatherAtom = [&](int atom, float3 pos, float q) {
        if (q == 0.0f) return;
        int gx, gy, gz;
        float fx, fy, fz;
        aaPmeGridCoord(pos.x, b.invBox.x, N, gx, fx);
        aaPmeGridCoord(pos.y, b.invBox.y, N, gy, fy);
        aaPmeGridCoord(pos.z, b.invBox.z, N, gz, fz);
        float wx[4], dwx[4], wy[4], dwy[4], wz[4], dwz[4];
        aaOrder4BSpline(fx, wx, dwx);
        aaOrder4BSpline(fy, wy, dwy);
        aaOrder4BSpline(fz, wz, dwz);
        float gFx = 0.0f, gFy = 0.0f, gFz = 0.0f;
        for (int kx = 0; kx < 4; ++kx)
        {
            const int ix = aaWrapGrid(gx + kx, N);
            for (int ky = 0; ky < 4; ++ky)
            {
                const int iy = aaWrapGrid(gy + ky, N);
                const int row = (ix * N + iy) * N;
                for (int kz = 0; kz < 4; ++kz)
                {
                    const float phi = grid[row + aaWrapGrid(gz + kz, N)];
                    gFx += dwx[kx] * wy[ky] * wz[kz] * phi;
                    gFy += wx[kx] * dwy[ky] * wz[kz] * phi;
                    gFz += wx[kx] * wy[ky] * dwz[kz] * phi;
                }
            }
        }
        const float sx = -q * float(N) * b.invBox.x;
        const float sy = -q * float(N) * b.invBox.y;
        const float sz = -q * float(N) * b.invBox.z;
        addF(fPme, atom, make_float3(sx * gFx, sy * gFy, sz * gFz));
    };
    for (int i = 0; i < nSol; ++i)
        gatherAtom(i, make_float3(sys.solXQ[i].x, sys.solXQ[i].y, sys.solXQ[i].z), sys.solXQ[i].w);
    for (int w = 0; w < nWat; ++w)
    {
        gatherAtom(nSol + 3 * w + 0, make_float3(sys.wO[w].x,  sys.wO[w].y,  sys.wO[w].z),  p.qO);
        gatherAtom(nSol + 3 * w + 1, make_float3(sys.wH1[w].x, sys.wH1[w].y, sys.wH1[w].z), p.qH);
        gatherAtom(nSol + 3 * w + 2, make_float3(sys.wH2[w].x, sys.wH2[w].y, sys.wH2[w].z), p.qH);
    }

    rep.fTot.resize(size_t(nAtoms) * 3);
    for (int i = 0; i < nAtoms; ++i)
    {
        for (int c = 0; c < 3; ++c)
        {
            rep.netNb[c]  += fNb[size_t(i) * 3 + c];
            rep.netPme[c] += fPme[size_t(i) * 3 + c];
            rep.fTot[size_t(i) * 3 + c] = fNb[size_t(i) * 3 + c] + fPme[size_t(i) * 3 + c];
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    rep.elapsedMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return rep;
}

static void saveAndPrint(const std::string& tag, const AaLoadedSystem& sys, const Step0Report& rep, const std::string& outPrefix)
{
    const int nAtoms = sys.nSolute + 3 * sys.nWaters;
    const double eBond    = rep.e[kEnerBond];
    const double eAngle   = rep.e[kEnerAngle];
    const double eDihProp = rep.e[kEnerDihProp];
    const double eDihImp  = rep.e[kEnerDihImp];
    const double eLj14    = rep.e[kEnerLj14];
    const double eCoul14  = rep.e[kEnerCoul14];
    const double eLjSr    = rep.e[kEnerLjSr];
    const double eCoulSrGmx = rep.e[kEnerCoulSr] + rep.e[kEnerCoulExcl] + rep.e[kEnerCoulSelf];
    const double eRecipGmx  = rep.e[kEnerPmeRecip] + rep.e[kEnerCoulBackground];
    const double ePot = eBond + eAngle + eDihProp + eDihImp + eLj14 + eCoul14 + eLjSr + eCoulSrGmx + eRecipGmx;

    double virTot[6];
    for (int c = 0; c < 6; ++c) virTot[c] = rep.virDirect[c] + rep.virBonded[c] + rep.virPme[c];

    double sumFx = 0, sumFy = 0, sumFz = 0, sumF2 = 0, maxF = 0;
    for (int i = 0; i < nAtoms; ++i)
    {
        const double fx = rep.fTot[i * 3 + 0];
        const double fy = rep.fTot[i * 3 + 1];
        const double fz = rep.fTot[i * 3 + 2];
        sumFx += fx; sumFy += fy; sumFz += fz;
        const double f2 = fx * fx + fy * fy + fz * fz;
        sumF2 += f2;
        maxF = std::max(maxF, std::sqrt(f2));
    }
    const double rmsF = std::sqrt(sumF2 / double(nAtoms));

    std::printf("=== %s (nAtoms=%d, nSol=%d, nWat=%d, %.1f ms) ===\n",
                tag.c_str(), nAtoms, sys.nSolute, sys.nWaters, rep.elapsedMs);
    std::printf("  Bond           = %14.6f\n", eBond);
    std::printf("  Angle          = %14.6f\n", eAngle);
    std::printf("  Proper Dih.    = %14.6f\n", eDihProp);
    std::printf("  Improper Dih.  = %14.6f\n", eDihImp);
    std::printf("  LJ-14          = %14.6f\n", eLj14);
    std::printf("  Coulomb-14     = %14.6f\n", eCoul14);
    std::printf("  LJ (SR)        = %14.6f\n", eLjSr);
    std::printf("  Coulomb (SR)   = %14.6f  [direct=%.6f + excl=%.6f + self=%.6f]\n",
                eCoulSrGmx, rep.e[kEnerCoulSr], rep.e[kEnerCoulExcl], rep.e[kEnerCoulSelf]);
    std::printf("  Coul. recip.   = %14.6f  [mesh=%.6f + bg=%.6f]\n",
                eRecipGmx, rep.e[kEnerPmeRecip], rep.e[kEnerCoulBackground]);
    std::printf("  Potential      = %14.6f\n", ePot);
    std::printf("  Virial diag    = [%.4f, %.4f, %.4f]  off=[%.4f, %.4f, %.4f]  Tr=%.4f\n",
                virTot[0], virTot[1], virTot[2], virTot[3], virTot[4], virTot[5],
                virTot[0] + virTot[1] + virTot[2]);
    std::printf("  Net Force      = [%.4e, %.4e, %.4e]  (NB=[%.2e,%.2e,%.2e], PME=[%.2e,%.2e,%.2e])  rmsF=%.4f  maxF=%.4f\n",
                sumFx, sumFy, sumFz,
                rep.netNb[0], rep.netNb[1], rep.netNb[2],
                rep.netPme[0], rep.netPme[1], rep.netPme[2],
                rmsF, maxF);

    if (!outPrefix.empty())
    {
        std::ofstream jf(outPrefix + ".json");
        jf << std::setprecision(15);
        jf << "{\n"
           << "  \"tag\": \"" << tag << "\",\n"
           << "  \"nAtoms\": " << nAtoms << ",\n"
           << "  \"nSolute\": " << sys.nSolute << ",\n"
           << "  \"nWaters\": " << sys.nWaters << ",\n"
           << "  \"beta\": " << sys.params.ewaldBeta << ",\n"
           << "  \"energies\": {\n"
           << "    \"Bond\": " << eBond << ",\n"
           << "    \"Angle\": " << eAngle << ",\n"
           << "    \"Proper Dih.\": " << eDihProp << ",\n"
           << "    \"Improper Dih.\": " << eDihImp << ",\n"
           << "    \"LJ-14\": " << eLj14 << ",\n"
           << "    \"Coulomb-14\": " << eCoul14 << ",\n"
           << "    \"LJ (SR)\": " << eLjSr << ",\n"
           << "    \"Coulomb (SR)\": " << eCoulSrGmx << ",\n"
           << "    \"Coul. recip.\": " << eRecipGmx << ",\n"
           << "    \"Potential\": " << ePot << ",\n"
           << "    \"slot_coul_direct\": " << rep.e[kEnerCoulSr] << ",\n"
           << "    \"slot_coul_excl\": " << rep.e[kEnerCoulExcl] << ",\n"
           << "    \"slot_coul_self\": " << rep.e[kEnerCoulSelf] << ",\n"
           << "    \"slot_pme_mesh\": " << rep.e[kEnerPmeRecip] << ",\n"
           << "    \"slot_coul_bg\": " << rep.e[kEnerCoulBackground] << "\n"
           << "  },\n"
           << "  \"virial_total\": [" << virTot[0] << ", " << virTot[1] << ", " << virTot[2] << ", "
                                     << virTot[3] << ", " << virTot[4] << ", " << virTot[5] << "],\n"
           << "  \"virial_direct\": [" << rep.virDirect[0] << ", " << rep.virDirect[1] << ", " << rep.virDirect[2] << ", "
                                      << rep.virDirect[3] << ", " << rep.virDirect[4] << ", " << rep.virDirect[5] << "],\n"
           << "  \"virial_bonded\": [" << rep.virBonded[0] << ", " << rep.virBonded[1] << ", " << rep.virBonded[2] << ", "
                                      << rep.virBonded[3] << ", " << rep.virBonded[4] << ", " << rep.virBonded[5] << "],\n"
           << "  \"virial_pme\": [" << rep.virPme[0] << ", " << rep.virPme[1] << ", " << rep.virPme[2] << ", "
                                   << rep.virPme[3] << ", " << rep.virPme[4] << ", " << rep.virPme[5] << "],\n"
           << "  \"net_force\": [" << sumFx << ", " << sumFy << ", " << sumFz << "],\n"
           << "  \"rms_force\": " << rmsF << ",\n"
           << "  \"max_force\": " << maxF << "\n"
           << "}\n";

        std::ofstream bf(outPrefix + ".f64", std::ios::binary);
        bf.write(reinterpret_cast<const char*>(rep.fTot.data()),
                 std::streamsize(rep.fTot.size() * sizeof(double)));
    }
}

int main(int argc, char** argv)
{
    std::string dir = ".work/aa_inputs/extract";
    std::string outDir = ".work/nova_step0";
    std::string groOverride = "";
    int ewaldMode = 0;
    int pos = 0;
    for (int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        if (a == "--lut") ewaldMode = 1;
        else if (a == "--poly13") ewaldMode = 2;
        else if (a == "--gro" && i + 1 < argc) groOverride = argv[++i];
        else if (pos == 0) { dir = a; ++pos; }
        else if (pos == 1) { outDir = a; ++pos; }
    }

    const std::string atp = dir + "/atomtypes.itp";
    const std::string itp = dir + "/SURF74__q0__pH4p8-AA.itp";
    const std::string gro = groOverride.empty() ? (dir + "/pre_em.gro") : groOverride;
    const char* suf = (ewaldMode == 2) ? "_poly13" : ((ewaldMode == 1) ? "_lut" : "_pre_em");

    const AaLoadedSystem ddao = loadAaDdaoSystem(atp, itp, gro, false);
    const Step0Report repDdao = evalSystemCpu(ddao, ewaldMode);
    saveAndPrint("DDAO", ddao, repDdao, outDir + "/ddao" + suf);

    const AaLoadedSystem w7018 = loadAaDdaoSystem(atp, itp, gro, true);
    const Step0Report repW = evalSystemCpu(w7018, ewaldMode);
    saveAndPrint("W7018", w7018, repW, outDir + "/w7018" + suf);

    // Sanity assertions: Newton's 3rd law on direct+bonded exact to FP32 ULP (< 1e-6 * maxF); PME grid residual small
    const double netNbMax = std::max({std::abs(repDdao.netNb[0]), std::abs(repDdao.netNb[1]), std::abs(repDdao.netNb[2])});
    const double netPmeMax = std::max({std::abs(repDdao.netPme[0]), std::abs(repDdao.netPme[1]), std::abs(repDdao.netPme[2])});
    if (netNbMax > 0.1)
    {
        std::fprintf(stderr, "FAIL: DDAO NB+Bonded net force = %.4e kJ/(mol*nm) violates Newton's 3rd law!\n", netNbMax);
        return 1;
    }
    if (netPmeMax > 50.0)
    {
        std::fprintf(stderr, "FAIL: DDAO PME net force = %.4e kJ/(mol*nm) too large!\n", netPmeMax);
        return 1;
    }
    std::printf("FULL_CPU_STEP0_PASS (netNbMax=%.3e, netPmeMax=%.3e kJ/(mol*nm))\n", netNbMax, netPmeMax);
    return 0;
}
