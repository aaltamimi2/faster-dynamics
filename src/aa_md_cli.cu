// Production AA M1/M2 Standalone MD Engine CLI (connects NOVA K1-K4 AaForceEngine + VERA K5-K6 AaMdIntegrator).
// Owned by NOVA (0.5) & VERA (0.3) on branch experimental/aa-gpu-kernel.
//
// Modes:
//   --mode g0      : Step-0 force/energy/virial/list dump + step-0 -> step-1 G0-U update (2-frame TRR + full §10 JSON)
//   --mode g1-nve  : Exact NVE run (default 50,000 steps, 100-step CSV energy series, G0-T spot frames, optional TRR)
//   --mode g1-nvt  : Exact V-rescale NVT run (default 260,000 steps = 520 ps, 100-step CSV, T5 TRR frames, G0-T spots)
//   --mode bench   : Paired wall-time throughput benchmark (identical nstcalcenergy/nstenergy/nstcomm as stock M0!)
//
// Start state inputs:
//   --frame-prefix <p> : Bitwise <f4 _x.f32, _v.f32, _box.f32 from LYRA's aa_gate_score.py frame-dump
//   --trr <s0.trr>     : Bitwise float32 frame-0 x/v/box via VERA's src/aa_trr_io.hpp
//   --gro <file.gro>   : Exact-float32 .gro (fallback when velocities are zero or from .gro)
//
// Build (sm_89 on gmx5x_aa_g2, ZERO -use_fast_math):
//   nvcc -std=c++17 -O3 -arch=sm_89 -Isrc src/aa_md_cli.cu -o aa_md_cli -lcufft
#include "aa_gro_top_loader.hpp"
#include "aa_force_engine.cuh"
#include "aa_list_audit.cuh"
#include "aa_md_gpu.hpp"
#include "aa_energy_terms.hpp"
#include "aa_trr_io.hpp"
#include "aa_xtc_io.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <utility>
#include <vector>

using namespace gmx5x::aa;

static const char* waterModeName(WaterNbMode m)
{
    if (m == WaterNbMode::Half) return "half";
    if (m == WaterNbMode::Cluster4x8) return "cluster4x8";
    if (m == WaterNbMode::Quad4x8) return "quad4x8";
    if (m == WaterNbMode::Tile16) return "tile16";
    if (m == WaterNbMode::CellSlot) return "cellslot";
    return "full";
}

static const char* pmeModeName(PmeMode m)
{
    return (m == PmeMode::Fft52) ? "fft52" : "cufft";
}

static const char* ewaldModeName(EwaldForceMode m)
{
    if (m == EwaldForceMode::Cubic64) return "cubic64";
    if (m == EwaldForceMode::Poly13) return "poly13";
    if (m == EwaldForceMode::Lut1536F2) return "lut1536f2";
    if (m == EwaldForceMode::Lut1536) return "lut1536";
    return "direct";
}

#define CUDA_CHK(call)                                                                           \
    do                                                                                           \
    {                                                                                            \
        const cudaError_t err_ = (call);                                                         \
        if (err_ != cudaSuccess)                                                                 \
        {                                                                                        \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                   \
                         cudaGetErrorString(err_));                                              \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

static void ensureDir(const std::string& path)
{
    if (path.empty()) return;
    std::string cur;
    for (size_t i = 0; i < path.size(); ++i)
    {
        cur.push_back(path[i]);
        if (path[i] == '/' && cur.size() > 1)
        {
            ::mkdir(cur.c_str(), 0755);
        }
    }
    ::mkdir(cur.c_str(), 0755);
}

// Overlay bitwise float32 start state (x, v, box) from frame 0 of a GROMACS .trr file via VERA's aa_trr_io.hpp.
static void overlayTrrFrame0(AaLoadedSystem& sys, const std::string& trrPath)
{
    std::vector<float> x, v;
    float boxDiag[3] = {0.0f, 0.0f, 0.0f};
    readTrrFrame0(trrPath, x, v, boxDiag);
    const int nTot = sys.nSolute + 3 * sys.nWaters;
    if (int(x.size()) != nTot * 3 || int(v.size()) != nTot * 3)
    {
        throw std::runtime_error("TRR natoms mismatch (" + std::to_string(x.size() / 3) +
                                 " != " + std::to_string(nTot) + ")");
    }
    sys.box = makeAaBoxState(boxDiag[0], boxDiag[1], boxDiag[2]);
    for (int i = 0; i < sys.nSolute; ++i)
    {
        sys.solXQ[i].x = x[i*3+0]; sys.solXQ[i].y = x[i*3+1]; sys.solXQ[i].z = x[i*3+2];
        sys.solVM[i].x = v[i*3+0]; sys.solVM[i].y = v[i*3+1]; sys.solVM[i].z = v[i*3+2];
    }
    for (int w = 0; w < sys.nWaters; ++w)
    {
        const int b = sys.nSolute + 3 * w;
        sys.wO[w]  = make_float4(x[(b+0)*3+0], x[(b+0)*3+1], x[(b+0)*3+2], 0.0f);
        sys.wH1[w] = make_float4(x[(b+1)*3+0], x[(b+1)*3+1], x[(b+1)*3+2], 0.0f);
        sys.wH2[w] = make_float4(x[(b+2)*3+0], x[(b+2)*3+1], x[(b+2)*3+2], 0.0f);
        sys.vO[w]  = make_float4(v[(b+0)*3+0], v[(b+0)*3+1], v[(b+0)*3+2], 0.0f);
        sys.vH1[w] = make_float4(v[(b+1)*3+0], v[(b+1)*3+1], v[(b+1)*3+2], 0.0f);
        sys.vH2[w] = make_float4(v[(b+2)*3+0], v[(b+2)*3+1], v[(b+2)*3+2], 0.0f);
    }
}

static double computeTotalMassAmu(const AaLoadedSystem& sys)
{
    double mTot = double(sys.nWaters) * (double(sys.params.mO) + 2.0 * double(sys.params.mH));
    for (int i = 0; i < sys.nSolute; ++i)
    {
        mTot += double(sys.solMass[i]);
    }
    return mTot;
}

static double computeSoluteConstrRmsd(
    const AaLoadedSystem&     sys,
    const std::vector<float>& x,
    const AaBoxState&         b)
{
    if (sys.constraints.empty()) return 0.0;
    double sumSq = 0.0;
    for (const auto& c : sys.constraints)
    {
        double dx = double(x[c.i * 3 + 0]) - double(x[c.j * 3 + 0]);
        double dy = double(x[c.i * 3 + 1]) - double(x[c.j * 3 + 1]);
        double dz = double(x[c.i * 3 + 2]) - double(x[c.j * 3 + 2]);
        dx -= std::rint(dx * double(b.invBox.x)) * double(b.box.x);
        dy -= std::rint(dy * double(b.invBox.y)) * double(b.box.y);
        dz -= std::rint(dz * double(b.invBox.z)) * double(b.box.z);
        const double d   = std::sqrt(dx * dx + dy * dy + dz * dz);
        const double dev = (d - double(c.r0)) / double(c.r0);
        sumSq += dev * dev;
    }
    return std::sqrt(sumSq / double(sys.constraints.size()));
}

// Download canonical-order coordinates, velocities, and/or total forces from GPU arrays.
static void downloadCanonicalState(
    const AaWaterArrays& W,
    const AaSoluteArrays& S,
    std::vector<float>*  xOut,
    std::vector<float>*  vOut,
    std::vector<float>*  fF32Out,
    std::vector<double>* fF64Out)
{
    const int nTot = S.nSolute + 3 * W.nWaters;
    const size_t wBytes = size_t(W.nWaters) * sizeof(float4);
    if (xOut)    xOut->assign(size_t(nTot) * 3, 0.0f);
    if (vOut)    vOut->assign(size_t(nTot) * 3, 0.0f);
    if (fF32Out) fF32Out->assign(size_t(nTot) * 3, 0.0f);
    if (fF64Out) fF64Out->assign(size_t(nTot) * 3, 0.0);

    if (S.nSolute > 0)
    {
        const size_t sBytes = size_t(S.nSolute) * sizeof(float4);
        if (xOut)
        {
            std::vector<float4> hx(S.nSolute);
            CUDA_CHK(cudaMemcpy(hx.data(), S.xq, sBytes, cudaMemcpyDeviceToHost));
            for (int i = 0; i < S.nSolute; ++i)
            {
                (*xOut)[i * 3 + 0] = hx[i].x; (*xOut)[i * 3 + 1] = hx[i].y; (*xOut)[i * 3 + 2] = hx[i].z;
            }
        }
        if (vOut)
        {
            std::vector<float4> hv(S.nSolute);
            CUDA_CHK(cudaMemcpy(hv.data(), S.vm, sBytes, cudaMemcpyDeviceToHost));
            for (int i = 0; i < S.nSolute; ++i)
            {
                (*vOut)[i * 3 + 0] = hv[i].x; (*vOut)[i * 3 + 1] = hv[i].y; (*vOut)[i * 3 + 2] = hv[i].z;
            }
        }
        if (fF32Out || fF64Out)
        {
            std::vector<float4> hNb(S.nSolute), hPm(S.nSolute);
            CUDA_CHK(cudaMemcpy(hNb.data(), S.fNb,  sBytes, cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hPm.data(), S.fPme, sBytes, cudaMemcpyDeviceToHost));
            for (int i = 0; i < S.nSolute; ++i)
            {
                const double fx = double(hNb[i].x) + double(hPm[i].x);
                const double fy = double(hNb[i].y) + double(hPm[i].y);
                const double fz = double(hNb[i].z) + double(hPm[i].z);
                if (fF64Out) { (*fF64Out)[i*3+0]=fx; (*fF64Out)[i*3+1]=fy; (*fF64Out)[i*3+2]=fz; }
                if (fF32Out) { (*fF32Out)[i*3+0]=float(fx); (*fF32Out)[i*3+1]=float(fy); (*fF32Out)[i*3+2]=float(fz); }
            }
        }
    }

    if (W.nWaters > 0)
    {
        std::vector<int> hOrig(W.nWaters);
        CUDA_CHK(cudaMemcpy(hOrig.data(), W.origIdx, size_t(W.nWaters) * sizeof(int), cudaMemcpyDeviceToHost));
        if (xOut)
        {
            std::vector<float4> o(W.nWaters), h1(W.nWaters), h2(W.nWaters);
            CUDA_CHK(cudaMemcpy(o.data(),  W.wO,  wBytes, cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(h1.data(), W.wH1, wBytes, cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(h2.data(), W.wH2, wBytes, cudaMemcpyDeviceToHost));
            for (int w = 0; w < W.nWaters; ++w)
            {
                const int b = S.nSolute + 3 * hOrig[w];
                (*xOut)[(b+0)*3+0]=o[w].x;  (*xOut)[(b+0)*3+1]=o[w].y;  (*xOut)[(b+0)*3+2]=o[w].z;
                (*xOut)[(b+1)*3+0]=h1[w].x; (*xOut)[(b+1)*3+1]=h1[w].y; (*xOut)[(b+1)*3+2]=h1[w].z;
                (*xOut)[(b+2)*3+0]=h2[w].x; (*xOut)[(b+2)*3+1]=h2[w].y; (*xOut)[(b+2)*3+2]=h2[w].z;
            }
        }
        if (vOut)
        {
            std::vector<float4> o(W.nWaters), h1(W.nWaters), h2(W.nWaters);
            CUDA_CHK(cudaMemcpy(o.data(),  W.vO,  wBytes, cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(h1.data(), W.vH1, wBytes, cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(h2.data(), W.vH2, wBytes, cudaMemcpyDeviceToHost));
            for (int w = 0; w < W.nWaters; ++w)
            {
                const int b = S.nSolute + 3 * hOrig[w];
                (*vOut)[(b+0)*3+0]=o[w].x;  (*vOut)[(b+0)*3+1]=o[w].y;  (*vOut)[(b+0)*3+2]=o[w].z;
                (*vOut)[(b+1)*3+0]=h1[w].x; (*vOut)[(b+1)*3+1]=h1[w].y; (*vOut)[(b+1)*3+2]=h1[w].z;
                (*vOut)[(b+2)*3+0]=h2[w].x; (*vOut)[(b+2)*3+1]=h2[w].y; (*vOut)[(b+2)*3+2]=h2[w].z;
            }
        }
        if (fF32Out || fF64Out)
        {
            std::vector<float4> nbO(W.nWaters), nbH1(W.nWaters), nbH2(W.nWaters);
            std::vector<float4> pmO(W.nWaters), pmH1(W.nWaters), pmH2(W.nWaters);
            CUDA_CHK(cudaMemcpy(nbO.data(),  W.fNbO,  wBytes, cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(nbH1.data(), W.fNbH1, wBytes, cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(nbH2.data(), W.fNbH2, wBytes, cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(pmO.data(),  W.fPmeO, wBytes, cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(pmH1.data(), W.fPmeH1, wBytes, cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(pmH2.data(), W.fPmeH2, wBytes, cudaMemcpyDeviceToHost));
            for (int w = 0; w < W.nWaters; ++w)
            {
                const int b = S.nSolute + 3 * hOrig[w];
                const double f0[3] = {double(nbO[w].x)+double(pmO[w].x),  double(nbO[w].y)+double(pmO[w].y),  double(nbO[w].z)+double(pmO[w].z)};
                const double f1[3] = {double(nbH1[w].x)+double(pmH1[w].x), double(nbH1[w].y)+double(pmH1[w].y), double(nbH1[w].z)+double(pmH1[w].z)};
                const double f2[3] = {double(nbH2[w].x)+double(pmH2[w].x), double(nbH2[w].y)+double(pmH2[w].y), double(nbH2[w].z)+double(pmH2[w].z)};
                for (int c = 0; c < 3; ++c)
                {
                    if (fF64Out) { (*fF64Out)[(b+0)*3+c]=f0[c]; (*fF64Out)[(b+1)*3+c]=f1[c]; (*fF64Out)[(b+2)*3+c]=f2[c]; }
                    if (fF32Out) { (*fF32Out)[(b+0)*3+c]=float(f0[c]); (*fF32Out)[(b+1)*3+c]=float(f1[c]); (*fF32Out)[(b+2)*3+c]=float(f2[c]); }
                }
            }
        }
    }
}

// Dump LYRA spec §5.5 G0-L entity map + canonical inner (and optional outer) pair lists (+ L5-9 core dump for Full!).
static void dumpG0Lists(
    const std::string&    prefix,
    const AaWaterArrays&  W,
    const AaSoluteArrays& S,
    const AaForceEngine&  eng,
    const AaBoxState*     d_box,
    bool                  includeOuter = true)
{
    const int nTot = S.nSolute + 3 * W.nWaters;
    std::vector<int32_t> entity(nTot);
    for (int i = 0; i < S.nSolute; ++i) entity[i] = i;
    for (int w = 0; w < W.nWaters; ++w)
    {
        entity[S.nSolute + 3 * w + 0] = S.nSolute + w;
        entity[S.nSolute + 3 * w + 1] = S.nSolute + w;
        entity[S.nSolute + 3 * w + 2] = S.nSolute + w;
    }
    {
        std::ofstream ef(prefix + "_entity.i32", std::ios::binary);
        ef.write(reinterpret_cast<const char*>(entity.data()), std::streamsize(entity.size() * sizeof(int32_t)));
    }
    std::vector<int> hOrig(W.nWaters);
    if (W.nWaters > 0)
        CUDA_CHK(cudaMemcpy(hOrig.data(), W.origIdx, size_t(W.nWaters) * sizeof(int), cudaMemcpyDeviceToHost));

    std::vector<int32_t> innerPairs, outerPairs, corePairs;
    for (int i = 0; i < S.nSolute; ++i)
        for (int j = i + 1; j < S.nSolute; ++j)
        {
            innerPairs.push_back(i); innerPairs.push_back(j);
            outerPairs.push_back(i); outerPairs.push_back(j);
        }
    if (S.nSolute > 0)
    {
        const int maxSW = eng.cfg.listCfg.maxSolWater;
        std::vector<int> hCntSW(S.nSolute);
        std::vector<uint16_t> hNbrSW(size_t(S.nSolute) * maxSW);
        CUDA_CHK(cudaMemcpy(hCntSW.data(), eng.listWs.d_countSW, size_t(S.nSolute) * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHK(cudaMemcpy(hNbrSW.data(), eng.listWs.d_nbrSW, hNbrSW.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        for (int s = 0; s < S.nSolute; ++s)
            for (int k = 0; k < hCntSW[s]; ++k)
            {
                const int ew = S.nSolute + hOrig[hNbrSW[size_t(s) * maxSW + k]];
                innerPairs.push_back(s); innerPairs.push_back(ew);
                outerPairs.push_back(s); outerPairs.push_back(ew);
            }
    }
    if (W.nWaters > 0)
    {
        if (eng.cfg.waterMode == WaterNbMode::CellSlot)
        {
            std::vector<int> hCellStart(kCsCells), hInN(kCsCellPairs), hOutN(kCsCellPairs);
            std::vector<uint32_t> hInP(eng.cellSlotWs.totalInnerCap), hOutP(eng.cellSlotWs.totalOuterCap);
            CUDA_CHK(cudaMemcpy(hCellStart.data(), eng.cellSlotWs.d_cellStart, kCsCells * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hInN.data(), eng.cellSlotWs.d_cpInN, kCsCellPairs * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hInP.data(), eng.cellSlotWs.d_innerPairs, hInP.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (includeOuter)
            {
                CUDA_CHK(cudaMemcpy(hOutN.data(), eng.cellSlotWs.d_cpOutN, kCsCellPairs * sizeof(int), cudaMemcpyDeviceToHost));
                CUDA_CHK(cudaMemcpy(hOutP.data(), eng.cellSlotWs.d_outerPairs, hOutP.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            }
            auto expandCs = [&](const std::vector<int>& cnts, const std::vector<int>& offs,
                                const std::vector<uint32_t>& pairs, std::vector<int32_t>& out) {
                for (int cp = 0; cp < kCsCellPairs; ++cp)
                {
                    const int iSt = hCellStart[eng.cellSlotWs.h_cpCi[cp]];
                    const int jSt = hCellStart[eng.cellSlotWs.h_cpCj[cp]];
                    const int off = offs[cp];
                    const int n   = cnts[cp];
                    for (int k = 0; k < n; ++k)
                    {
                        const uint32_t pk = pairs[size_t(off) + size_t(k)];
                        const int wi = iSt + int(pk >> 16);
                        const int wj = jSt + int(pk & 0xFFFFU);
                        out.push_back(S.nSolute + hOrig[wi]);
                        out.push_back(S.nSolute + hOrig[wj]);
                    }
                }
            };
            expandCs(hInN, eng.cellSlotWs.h_cpInOff, hInP, innerPairs);
            if (includeOuter) expandCs(hOutN, eng.cellSlotWs.h_cpOutOff, hOutP, outerPairs);
        }
        else if (eng.cfg.waterMode == WaterNbMode::Tile16)
        {
            int nT = 0;
            CUDA_CHK(cudaMemcpy(&nT, eng.tile16Ws.d_nTiles, sizeof(int), cudaMemcpyDeviceToHost));
            std::vector<uint32_t> hRng(nT);
            std::vector<int> hInC(nT), hOutC(nT);
            std::vector<uint16_t> hIn(size_t(nT) * kMaxTile16Inner), hOut(size_t(nT) * kMaxTile16Outer);
            CUDA_CHK(cudaMemcpy(hRng.data(), eng.tile16Ws.d_tRange, size_t(nT) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hInC.data(), eng.tile16Ws.d_tInnerN, size_t(nT) * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hOutC.data(), eng.tile16Ws.d_tOuterN, size_t(nT) * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hIn.data(), eng.tile16Ws.d_tInner, hIn.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hOut.data(), eng.tile16Ws.d_tOuter, hOut.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            auto expandT = [&](const std::vector<int>& cnts, const std::vector<uint16_t>& nbrs, int stride, std::vector<int32_t>& out) {
                for (int ti = 0; ti < nT; ++ti)
                {
                    const int iSt = int(hRng[ti] >> 5), iLn = int(hRng[ti] & 31U);
                    // Intra-tile unordered pairs (ii < jj)
                    for (int a = 0; a < iLn; ++a)
                        for (int b = a + 1; b < iLn; ++b)
                        {
                            out.push_back(S.nSolute + hOrig[iSt + a]);
                            out.push_back(S.nSolute + hOrig[iSt + b]);
                        }
                    // Inter-tile owned j-tiles
                    for (int k = 0; k < cnts[ti]; ++k)
                    {
                        const int tj  = int(nbrs[size_t(ti) * stride + k]);
                        const int jSt = int(hRng[tj] >> 5), jLn = int(hRng[tj] & 31U);
                        for (int a = 0; a < iLn; ++a)
                            for (int b = 0; b < jLn; ++b)
                            {
                                out.push_back(S.nSolute + hOrig[iSt + a]);
                                out.push_back(S.nSolute + hOrig[jSt + b]);
                            }
                    }
                }
            };
            expandT(hInC, hIn, kMaxTile16Inner, innerPairs);
            if (includeOuter) expandT(hOutC, hOut, kMaxTile16Outer, outerPairs);
        }
        else if (eng.cfg.waterMode == WaterNbMode::Quad4x8)
        {
            int nQ = 0;
            CUDA_CHK(cudaMemcpy(&nQ, eng.quadWs.cws.d_nClusters, sizeof(int), cudaMemcpyDeviceToHost));
            std::vector<uint32_t> hRng(nQ);
            std::vector<int> hInC(nQ), hOutC(nQ);
            std::vector<uint16_t> hIn(size_t(nQ) * kMaxQuadInner), hOut(size_t(nQ) * kMaxQuadOuter);
            CUDA_CHK(cudaMemcpy(hRng.data(), eng.quadWs.cws.d_cRange, size_t(nQ) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hInC.data(), eng.quadWs.d_qInnerN, size_t(nQ) * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hOutC.data(), eng.quadWs.d_qOuterN, size_t(nQ) * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hIn.data(), eng.quadWs.d_qInner, hIn.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hOut.data(), eng.quadWs.d_qOuter, hOut.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            auto expandQ = [&](const std::vector<int>& cnts, const std::vector<uint16_t>& nbrs, int stride, std::vector<int32_t>& out) {
                for (int qi = 0; qi < nQ; ++qi)
                {
                    const int iSt = int(hRng[qi] >> 3), iLn = int(hRng[qi] & 7U);
                    // Intra-quad pairs (evaluated directly in registers)
                    for (int a = 0; a < iLn; ++a)
                        for (int b = a + 1; b < iLn; ++b)
                        {
                            out.push_back(S.nSolute + hOrig[iSt + a]);
                            out.push_back(S.nSolute + hOrig[iSt + b]);
                        }
                    // Inter-quad owned j-waters
                    for (int k = 0; k < cnts[qi]; ++k)
                    {
                        const int ej = S.nSolute + hOrig[nbrs[size_t(qi) * stride + k]];
                        for (int a = 0; a < iLn; ++a)
                        {
                            out.push_back(S.nSolute + hOrig[iSt + a]);
                            out.push_back(ej);
                        }
                    }
                }
            };
            expandQ(hInC, hIn, kMaxQuadInner, innerPairs);
            if (includeOuter) expandQ(hOutC, hOut, kMaxQuadOuter, outerPairs);
        }
        else if (eng.cfg.waterMode != WaterNbMode::Cluster4x8)
        {
            const int maxIn = eng.cfg.listCfg.maxInnerWW, maxOut = eng.cfg.listCfg.maxOuterWW;
            std::vector<int> hInC(W.nWaters), hOutC(W.nWaters);
            std::vector<uint16_t> hIn(size_t(W.nWaters) * maxIn), hOut(size_t(W.nWaters) * maxOut);
            CUDA_CHK(cudaMemcpy(hInC.data(), eng.listWs.d_innerCountWW, size_t(W.nWaters) * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hOutC.data(), eng.listWs.d_outerCountWW, size_t(W.nWaters) * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hIn.data(), eng.listWs.d_innerWW, hIn.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hOut.data(), eng.listWs.d_outerWW, hOut.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            const bool emitCore = false; // M5-1b retired 3B Core/Shell; every atom pair checks r2 < p.rc2 branchlessly
            AaBoxState hb{};
            std::vector<float4> hWO;
            const float rCore2 = aaCoreExactRadiusSq(eng.params);
            if (emitCore)
            {
                CUDA_CHK(cudaMemcpy(&hb, d_box, sizeof(AaBoxState), cudaMemcpyDeviceToHost));
                hWO.resize(W.nWaters);
                CUDA_CHK(cudaMemcpy(hWO.data(), W.wO, size_t(W.nWaters) * sizeof(float4), cudaMemcpyDeviceToHost));
            }
            for (int wi = 0; wi < W.nWaters; ++wi)
            {
                const int ei = S.nSolute + hOrig[wi];
                for (int k = 0; k < hInC[wi]; ++k)
                {
                    const int wj = int(hIn[size_t(wi) * maxIn + k]);
                    const int ej = S.nSolute + hOrig[wj];
                    innerPairs.push_back(ei); innerPairs.push_back(ej);
                    if (emitCore)
                    {
                        const float4 oi = hWO[wi], oj = hWO[wj];
                        const float sx  = std::rintf((oi.x - oj.x) * hb.invBox.x) * hb.box.x;
                        const float sy  = std::rintf((oi.y - oj.y) * hb.invBox.y) * hb.box.y;
                        const float sz  = std::rintf((oi.z - oj.z) * hb.invBox.z) * hb.box.z;
                        const float dx  = (oi.x - sx) - oj.x, dy = (oi.y - sy) - oj.y, dz = (oi.z - sz) - oj.z;
                        if (dx * dx + dy * dy + dz * dz < rCore2)
                        {
                            corePairs.push_back(ei); corePairs.push_back(ej);
                        }
                    }
                }
                if (!(eng.cfg.waterMode == WaterNbMode::Full && eng.cfg.useTileK1))
                {
                    for (int k = 0; k < hOutC[wi]; ++k) { outerPairs.push_back(ei); outerPairs.push_back(S.nSolute + hOrig[hOut[size_t(wi)*maxOut + k]]); }
                }
            }
            if (includeOuter && eng.cfg.waterMode == WaterNbMode::Full && eng.cfg.useTileK1)
            {
                int nT = 0;
                CUDA_CHK(cudaMemcpy(&nT, eng.tile16Ws.d_nTiles, sizeof(int), cudaMemcpyDeviceToHost));
                std::vector<uint32_t> hTRng(nT);
                std::vector<int> hTOutC(nT);
                std::vector<uint16_t> hTOut(size_t(nT) * kMaxTile16FullOuter);
                CUDA_CHK(cudaMemcpy(hTRng.data(), eng.tile16Ws.d_tRange, size_t(nT) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                CUDA_CHK(cudaMemcpy(hTOutC.data(), eng.tile16Ws.d_tFullOuterN, size_t(nT) * sizeof(int), cudaMemcpyDeviceToHost));
                CUDA_CHK(cudaMemcpy(hTOut.data(), eng.tile16Ws.d_tFullOuter, hTOut.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                for (int ti = 0; ti < nT; ++ti)
                {
                    const int iSt = int(hTRng[ti] >> 5), iLn = int(hTRng[ti] & 31U);
                    for (int k = 0; k < hTOutC[ti]; ++k)
                    {
                        const int tj  = int(hTOut[size_t(ti) * kMaxTile16FullOuter + k]);
                        const int jSt = int(hTRng[tj] >> 5), jLn = int(hTRng[tj] & 31U);
                        for (int a = 0; a < iLn; ++a)
                        {
                            const int wi = iSt + a;
                            const int ei = S.nSolute + hOrig[wi];
                            for (int b = 0; b < jLn; ++b)
                            {
                                const int wj = jSt + b;
                                if (wi == wj) continue;
                                outerPairs.push_back(ei);
                                outerPairs.push_back(S.nSolute + hOrig[wj]);
                            }
                        }
                    }
                }
            }
        }
        else
        {
            int nC = 0;
            CUDA_CHK(cudaMemcpy(&nC, eng.clusterWs.d_nClusters, sizeof(int), cudaMemcpyDeviceToHost));
            std::vector<uint32_t> hRng(nC);
            std::vector<int> hInC(nC), hOutC(nC);
            std::vector<uint16_t> hIn(size_t(nC) * kMaxClusterInner), hOut(size_t(nC) * kMaxClusterOuter);
            CUDA_CHK(cudaMemcpy(hRng.data(), eng.clusterWs.d_cRange, size_t(nC) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hInC.data(), eng.clusterWs.d_cInnerN, size_t(nC) * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hOutC.data(), eng.clusterWs.d_cOuterN, size_t(nC) * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hIn.data(), eng.clusterWs.d_cInner, hIn.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hOut.data(), eng.clusterWs.d_cOuter, hOut.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            auto expand = [&](const std::vector<int>& cnts, const std::vector<uint16_t>& nbrs, int stride, std::vector<int32_t>& out) {
                for (int ci = 0; ci < nC; ++ci)
                {
                    const int iSt = int(hRng[ci] >> 3), iLn = int(hRng[ci] & 7U);
                    for (int k = 0; k < cnts[ci]; ++k)
                    {
                        const int cj = int(nbrs[size_t(ci) * stride + k]);
                        const int jSt = int(hRng[cj] >> 3), jLn = int(hRng[cj] & 7U);
                        for (int ii = 0; ii < iLn; ++ii)
                            for (int jj = 0; jj < jLn; ++jj)
                            {
                                if (cj == ci && ii >= jj) continue;
                                out.push_back(S.nSolute + hOrig[iSt + ii]);
                                out.push_back(S.nSolute + hOrig[jSt + jj]);
                            }
                    }
                }
            };
            expand(hInC, hIn, kMaxClusterInner, innerPairs);
            expand(hOutC, hOut, kMaxClusterOuter, outerPairs);
        }
    }
    auto writeList = [](const std::string& p, const std::vector<int32_t>& pairs) {
        std::ofstream lf(p, std::ios::binary);
        const int32_t cnt = int32_t(pairs.size() / 2);
        lf.write(reinterpret_cast<const char*>(&cnt), sizeof(int32_t));
        lf.write(reinterpret_cast<const char*>(pairs.data()), std::streamsize(pairs.size() * sizeof(int32_t)));
    };
    writeList(prefix + "_inner.i32", innerPairs);
    if (includeOuter) writeList(prefix + "_outer.i32", outerPairs);
    if (!corePairs.empty())
    {
        writeList(prefix + "_core.i32", corePairs);
    }
}

static void writeG0Json(
    const std::string&          path,
    const AaLoadedSystem&       sys,
    const AaForceEngineConfig&  fcfg,
    const AaEnergyRecord&       rec,
    const AaThermoParams&       tp,
    int                         ndof,
    const AaAuditReport&        arep,
    bool                        hasStep0Update,
    double                      step0ConstrRmsd = 0.0)
{
    const AaListConfig& lcfg = fcfg.listCfg;
    const AaThermoRow row = aaThermoRow(rec, tp);
    const double p9[9] = {
        row.pres[0], row.pres[3], row.pres[4],
        row.pres[3], row.pres[1], row.pres[5],
        row.pres[4], row.pres[5], row.pres[2]
    };
    std::ofstream jf(path);
    jf << std::setprecision(17);
    jf << "{\n"
       << "  \"GMX5X_AA_TRACK\": \"A\",\n"
       << "  \"water_mode\": \"" << waterModeName(fcfg.waterMode)
       << "\", \"pme_mode\": \"" << pmeModeName(fcfg.pmeMode)
       << "\", \"ewald_mode\": \"" << ewaldModeName(fcfg.ewaldMode)
       << "\", \"overlap\": " << (fcfg.overlap ? "true" : "false")
       << ", \"overlap_solute\": " << (fcfg.overlapSolute ? "true" : "false") << ",\n"
       << "  \"n_solute\": " << sys.nSolute << ", \"n_waters\": " << sys.nWaters << ", \"ndof\": " << ndof << ",\n"
       << "  \"beta\": " << double(sys.params.ewaldBeta) << ", \"sh_ewald\": " << double(sys.params.ewaldShift) << ",\n"
       << "  \"rlist_outer\": " << double(sys.params.rc + lcfg.bufOuterOO)
       << ", \"rlist_inner\": " << double(sys.params.rc + lcfg.bufInnerOO) << ",\n"
       << "  \"grid\": [" << sys.params.pmeNx << "," << sys.params.pmeNy << "," << sys.params.pmeNz << "],\n"
       << "  \"box\": [" << rec.box[0] << "," << rec.box[1] << "," << rec.box[2] << "],\n"
       << "  \"missed_pairs\": " << arep.missedPairs
       << ", \"dup_pairs\": " << arep.dupPairs
       << ", \"core_violations\": " << arep.coreViolations
       << ", \"constraint_warnings\": " << arep.constraintWarnings
       << ", \"audit_passes\": " << arep.auditPasses
       << ", \"overflow_flags\": " << rec.overflowFlags << ",\n"
       << "  \"energy\": {\n"
       << "    \"lj_sr\": " << rec.energy[0] << ", \"coul_sr\": " << rec.energy[1]
       << ", \"coul_excl\": " << rec.energy[2] << ", \"coul_self\": " << rec.energy[10]
       << ", \"gmx_coulomb_sr\": " << row.coulSr
       << ", \"pme_recip\": " << rec.energy[3] << ", \"coul_bg\": " << rec.energy[11]
       << ", \"gmx_coul_recip\": " << row.coulRecip
       << ", \"lj_14\": " << rec.energy[4] << ", \"coul_14\": " << rec.energy[5]
       << ", \"bond\": " << rec.energy[6] << ", \"angle\": " << rec.energy[7]
       << ", \"dih_prop\": " << rec.energy[8] << ", \"dih_imp\": " << rec.energy[9]
       << ", \"total\": " << row.potential << "\n  },\n"
       << "  \"virial_force\": [" << rec.virialForce[0] << "," << rec.virialForce[1] << "," << rec.virialForce[2]
       << "," << rec.virialForce[3] << "," << rec.virialForce[4] << "," << rec.virialForce[5] << "],\n"
       << "  \"virial_pme\": [" << rec.virialPme[0] << "," << rec.virialPme[1] << "," << rec.virialPme[2]
       << "," << rec.virialPme[3] << "," << rec.virialPme[4] << "," << rec.virialPme[5] << "]";
    if (hasStep0Update)
    {
        jf << ",\n"
           << "  \"step0_temperature\": " << row.temperature << ",\n"
           << "  \"step0_pressure\": " << row.pressure << ",\n"
           << "  \"step0_pressure_tensor\": [";
        for (int i = 0; i < 9; ++i) jf << (i ? "," : "") << p9[i];
        jf << "],\n"
           << "  \"step0_constr_rmsd\": " << step0ConstrRmsd << ",\n"
           << "  \"step0_virial_constraint\": [" << rec.virialConstraint[0] << "," << rec.virialConstraint[1]
           << "," << rec.virialConstraint[2] << "," << rec.virialConstraint[3]
           << "," << rec.virialConstraint[4] << "," << rec.virialConstraint[5] << "]";
    }
    jf << "\n}\n";
}

// Overlay bitwise float32 start state (x, v, box) from LYRA's frame-dump prefix (_x/_v/_box.f32).
static void overlayFrameDump(AaLoadedSystem& sys, const std::string& prefix)
{
    const int nTot = sys.nSolute + 3 * sys.nWaters;
    std::vector<float> x(size_t(nTot) * 3), v(size_t(nTot) * 3), bx(9, 0.0f);
    {
        std::ifstream fx(prefix + "_x.f32", std::ios::binary);
        if (!fx) throw std::runtime_error("Cannot open " + prefix + "_x.f32");
        fx.read(reinterpret_cast<char*>(x.data()), std::streamsize(x.size() * sizeof(float)));
    }
    {
        std::ifstream fv(prefix + "_v.f32", std::ios::binary);
        if (!fv) throw std::runtime_error("Cannot open " + prefix + "_v.f32");
        fv.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * sizeof(float)));
    }
    {
        std::ifstream fb(prefix + "_box.f32", std::ios::binary);
        if (!fb) throw std::runtime_error("Cannot open " + prefix + "_box.f32");
        fb.seekg(0, std::ios::end);
        const size_t bytes = size_t(fb.tellg());
        fb.seekg(0, std::ios::beg);
        if (bytes == 36)
        {
            fb.read(reinterpret_cast<char*>(bx.data()), 36);
            sys.box = makeAaBoxState(bx[0], bx[4], bx[8]);
        }
        else if (bytes == 12)
        {
            fb.read(reinterpret_cast<char*>(bx.data()), 12);
            sys.box = makeAaBoxState(bx[0], bx[1], bx[2]);
        }
        else throw std::runtime_error("Unexpected box.f32 size");
    }
    for (int i = 0; i < sys.nSolute; ++i)
    {
        sys.solXQ[i].x = x[i*3+0]; sys.solXQ[i].y = x[i*3+1]; sys.solXQ[i].z = x[i*3+2];
        sys.solVM[i].x = v[i*3+0]; sys.solVM[i].y = v[i*3+1]; sys.solVM[i].z = v[i*3+2];
    }
    for (int w = 0; w < sys.nWaters; ++w)
    {
        const int b = sys.nSolute + 3 * w;
        sys.wO[w]  = make_float4(x[(b+0)*3+0], x[(b+0)*3+1], x[(b+0)*3+2], 0.0f);
        sys.wH1[w] = make_float4(x[(b+1)*3+0], x[(b+1)*3+1], x[(b+1)*3+2], 0.0f);
        sys.wH2[w] = make_float4(x[(b+2)*3+0], x[(b+2)*3+1], x[(b+2)*3+2], 0.0f);
        sys.vO[w]  = make_float4(v[(b+0)*3+0], v[(b+0)*3+1], v[(b+0)*3+2], 0.0f);
        sys.vH1[w] = make_float4(v[(b+1)*3+0], v[(b+1)*3+1], v[(b+1)*3+2], 0.0f);
        sys.vH2[w] = make_float4(v[(b+2)*3+0], v[(b+2)*3+1], v[(b+2)*3+2], 0.0f);
    }
}

int main(int argc, char** argv)
{
    std::string mode        = "g0";
    std::string inputDir    = ".work/aa_inputs/ddao";
    std::string groFile     = "pre_em.gro";
    std::string framePrefix = "";
    std::string trrIn       = "";
    std::string outDir      = ".work/m1_run";
    std::string spotStepsS  = "";
    bool    waterOnly      = true;
    bool    useNpt         = false;
    int64_t nsteps         = -1;
    int     nstlist        = 100;
    int     pruneStr       = 10;
    int     nstcalcenergy  = 100;
    int     nstenergy      = 100;
    int     nstlog         = -1;
    int     nsttcouple     = 100;
    int     nstpcouple     = 100;
    int     nstcomm        = 100;
    int     trrEvery       = 0;
    int     solTrrEvery    = 0;
    int     solXtcEvery    = 0;
    int64_t ldSeed         = 12345;
    int     warmupEpochs   = 20;
    float   bufOuterArg    = -1.0f;
    float   bufInnerArg    = -1.0f;
    float   bufSwArg       = -1.0f;
    int     plainBlock     = 64;
    int     plainConc      = 1;
    int     overlapSolArg  = -1;
    int     threeZoneArg   = -1;

    for (int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc)              mode = argv[++i];
        else if (a == "--dir" && i + 1 < argc)          inputDir = argv[++i];
        else if (a == "--gro" && i + 1 < argc)          groFile = argv[++i];
        else if (a == "--frame-prefix" && i + 1 < argc) framePrefix = argv[++i];
        else if (a == "--trr" && i + 1 < argc)          trrIn = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc)      outDir = argv[++i];
        else if (a == "--water-only")                   waterOnly = true;
        else if (a == "--full-ddao")                    waterOnly = false;
        else if (a == "--npt")                          useNpt = true;
        else if (a == "--nsteps" && i + 1 < argc)       nsteps = std::atoll(argv[++i]);
        else if (a == "--nstlist" && i + 1 < argc)      nstlist = std::atoi(argv[++i]);
        else if (a == "--prune" && i + 1 < argc)        pruneStr = std::atoi(argv[++i]);
        else if (a == "--buf-outer" && i + 1 < argc)    bufOuterArg = float(std::atof(argv[++i]));
        else if (a == "--buf-inner" && i + 1 < argc)    bufInnerArg = float(std::atof(argv[++i]));
        else if (a == "--buf-sw" && i + 1 < argc)       bufSwArg = float(std::atof(argv[++i]));
        else if (a == "--plain-block" && i + 1 < argc)  plainBlock = std::atoi(argv[++i]);
        else if (a == "--plain-conc" && i + 1 < argc)   plainConc = std::atoi(argv[++i]);
        else if (a == "--overlap-solute" && i + 1 < argc) overlapSolArg = std::atoi(argv[++i]);
        else if (a == "--3zone")                        threeZoneArg = 1;
        else if (a == "--nstcalcenergy" && i + 1 < argc) nstcalcenergy = std::atoi(argv[++i]);
        else if (a == "--nstenergy" && i + 1 < argc)    nstenergy = std::atoi(argv[++i]);
        else if (a == "--nstlog" && i + 1 < argc)       nstlog = std::atoi(argv[++i]);
        else if (a == "--nsttcouple" && i + 1 < argc)   nsttcouple = std::atoi(argv[++i]);
        else if (a == "--nstpcouple" && i + 1 < argc)   nstpcouple = std::atoi(argv[++i]);
        else if (a == "--nstcomm" && i + 1 < argc)      nstcomm = std::atoi(argv[++i]);
        else if (a == "--trr-every" && i + 1 < argc)    trrEvery = std::atoi(argv[++i]);
        else if (a == "--solute-trr-every" && i + 1 < argc) solTrrEvery = std::atoi(argv[++i]);
        else if (a == "--solute-xtc-every" && i + 1 < argc) solXtcEvery = std::atoi(argv[++i]);
        else if (a == "--ld-seed" && i + 1 < argc)      ldSeed = std::atoll(argv[++i]);
        else if (a == "--warmup-epochs" && i + 1 < argc) warmupEpochs = std::atoi(argv[++i]);
        else if (a == "--spot-steps" && i + 1 < argc)   spotStepsS = argv[++i];
    }

    ensureDir(outDir);
    if (mode == "g1-npt" || mode == "g2-npt") useNpt = true;

    if (nsteps < 0)
    {
        if (mode == "g0")                           nsteps = 1;
        else if (mode == "g1-nve")                  nsteps = 50000;
        else if (mode == "g1-nvt" || mode == "g1-npt") nsteps = 260000;
        else if (mode == "g2-nvt" || mode == "g2-npt") nsteps = 500000;
        else                                        nsteps = 1000000;
    }
    if (mode == "bench")
    {
        // Match stock md.mdp production cadence unless overridden
        if (nstcalcenergy == 100) nstcalcenergy = 1000;
        if (nstenergy == 100)     nstenergy = 1000;
    }
    if (nstlog < 0) nstlog = nstenergy;

    std::set<int64_t> spotSteps;
    if (!spotStepsS.empty())
    {
        std::stringstream ss(spotStepsS);
        std::string tok;
        while (std::getline(ss, tok, ','))
            if (!tok.empty()) spotSteps.insert(std::stoll(tok));
    }

    AaLoadedSystem sys = loadAaDdaoSystem(
        inputDir + "/atomtypes.itp",
        inputDir + "/SURF74__q0__pH4p8-AA.itp",
        inputDir + "/" + groFile,
        waterOnly);
    if (!trrIn.empty())       overlayTrrFrame0(sys, trrIn);
    if (!framePrefix.empty()) overlayFrameDump(sys, framePrefix);

    // Save exact bitwise input x0, v0 BEFORE rebuildLists wraps waters into [0, L)
    // (guarantees exact frame_x32_sha256 / frame_v32_sha256 identity in LYRA g0-engine!).
    const int nTot = sys.nSolute + 3 * sys.nWaters;
    std::vector<float> x0Bitwise(size_t(nTot) * 3, 0.0f), v0Bitwise(size_t(nTot) * 3, 0.0f);
    for (int i = 0; i < sys.nSolute; ++i)
    {
        x0Bitwise[i*3+0]=sys.solXQ[i].x; x0Bitwise[i*3+1]=sys.solXQ[i].y; x0Bitwise[i*3+2]=sys.solXQ[i].z;
        v0Bitwise[i*3+0]=sys.solVM[i].x; v0Bitwise[i*3+1]=sys.solVM[i].y; v0Bitwise[i*3+2]=sys.solVM[i].z;
    }
    for (int w = 0; w < sys.nWaters; ++w)
    {
        const int b = sys.nSolute + 3 * w;
        x0Bitwise[(b+0)*3+0]=sys.wO[w].x;  x0Bitwise[(b+0)*3+1]=sys.wO[w].y;  x0Bitwise[(b+0)*3+2]=sys.wO[w].z;
        x0Bitwise[(b+1)*3+0]=sys.wH1[w].x; x0Bitwise[(b+1)*3+1]=sys.wH1[w].y; x0Bitwise[(b+1)*3+2]=sys.wH1[w].z;
        x0Bitwise[(b+2)*3+0]=sys.wH2[w].x; x0Bitwise[(b+2)*3+1]=sys.wH2[w].y; x0Bitwise[(b+2)*3+2]=sys.wH2[w].z;
        v0Bitwise[(b+0)*3+0]=sys.vO[w].x;  v0Bitwise[(b+0)*3+1]=sys.vO[w].y;  v0Bitwise[(b+0)*3+2]=sys.vO[w].z;
        v0Bitwise[(b+1)*3+0]=sys.vH1[w].x; v0Bitwise[(b+1)*3+1]=sys.vH1[w].y; v0Bitwise[(b+1)*3+2]=sys.vH1[w].z;
        v0Bitwise[(b+2)*3+0]=sys.vH2[w].x; v0Bitwise[(b+2)*3+1]=sys.vH2[w].y; v0Bitwise[(b+2)*3+2]=sys.vH2[w].z;
    }
    const int ndof = (sys.nSolute > 0 ? (3 * sys.nSolute - int(sys.constraints.size())) : 0) + 6 * sys.nWaters - 3;

    AaForceEngineConfig fcfg = makeForceEngineConfigFromEnv(sys.params);
    if (bufOuterArg > 0.0f) { fcfg.listCfg.bufOuterOO = bufOuterArg; fcfg.listCfg.rOuterOO = sys.params.rc + 2.0f * sys.params.dOH + bufOuterArg; }
    if (bufInnerArg > 0.0f) { fcfg.listCfg.bufInnerOO = bufInnerArg; fcfg.listCfg.rInnerOO = sys.params.rc + 2.0f * sys.params.dOH + bufInnerArg; }
    if (bufSwArg    > 0.0f) { fcfg.listCfg.bufOuterSW = bufSwArg;    fcfg.listCfg.rOuterSW = sys.params.rc + sys.params.dOH + bufSwArg; }
    if (overlapSolArg >= 0) fcfg.overlapSolute = (overlapSolArg != 0);
    if (threeZoneArg  >= 0) fcfg.use3Zone      = (threeZoneArg  != 0);
    bool usePlainStep = true;
    if (const char* ps = std::getenv("GMX5X_AA_PLAIN_STEP"))
    {
        usePlainStep = (std::strcmp(ps, "0") != 0);
    }
    if (const char* pb = std::getenv("GMX5X_AA_PLAIN_BLOCK")) plainBlock = std::atoi(pb);
    if (const char* pc = std::getenv("GMX5X_AA_PLAIN_CONC"))  plainConc  = std::atoi(pc);
    const bool plainZeroWaterNb = (plainBlock == 0) || (fcfg.waterMode != WaterNbMode::Full && fcfg.waterMode != WaterNbMode::CellSlot);
    cudaDeviceProp prop{};
    CUDA_CHK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GMX5X_AA_TRACK=A | mode=%s | GPU=%s (sm_%d%d, %d SMs, L2=%.1f MB) | nSol=%d nWat=%d ndof=%d | water=%s pme=%s ewald=%s overlap=%d ovSol=%d tileK1=%d twoZone=%d coreShell=%d threeZone=%d fastK1=%d pmeFast=%d solFast=%d plain=%d pBlk=%d pConc=%d | nsteps=%lld nstlist=%d prune=%d nstcalc=%d\n",
                mode.c_str(), prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                double(prop.l2CacheSize) / (1024.0 * 1024.0),
                sys.nSolute, sys.nWaters, ndof,
                waterModeName(fcfg.waterMode), pmeModeName(fcfg.pmeMode), ewaldModeName(fcfg.ewaldMode),
                int(fcfg.overlap), int(fcfg.overlapSolute), int(fcfg.useTileK1), int(fcfg.useTwoZone),
                int(fcfg.useCoreShell), int(fcfg.use3Zone), int(fcfg.useFastK1),
                int(fcfg.useFastPme), int(fcfg.useFastSolute), int(usePlainStep), plainBlock, plainConc,
                (long long)nsteps, nstlist, pruneStr, nstcalcenergy);

    cudaStream_t sMain{}, sPme{};
    CUDA_CHK(cudaStreamCreateWithFlags(&sMain, cudaStreamNonBlocking));
    CUDA_CHK(cudaStreamCreateWithFlags(&sPme, cudaStreamNonBlocking));
    cudaEvent_t evPlainFork{}, evPlainJoin{};
    CUDA_CHK(cudaEventCreateWithFlags(&evPlainFork, cudaEventDisableTiming));
    CUDA_CHK(cudaEventCreateWithFlags(&evPlainJoin, cudaEventDisableTiming));
    cudaStream_t plainAuxStream = (plainBlock != 0 && plainConc && fcfg.overlap) ? sPme : nullptr;

    // Allocate device state
    AaWaterArrays W{};
    W.nWaters = sys.nWaters;
    const size_t wBytes = size_t(W.nWaters > 0 ? W.nWaters : 1) * sizeof(float4);
    CUDA_CHK(cudaMalloc(&W.wO, wBytes));   CUDA_CHK(cudaMalloc(&W.wH1, wBytes));  CUDA_CHK(cudaMalloc(&W.wH2, wBytes));
    CUDA_CHK(cudaMalloc(&W.vO, wBytes));   CUDA_CHK(cudaMalloc(&W.vH1, wBytes));  CUDA_CHK(cudaMalloc(&W.vH2, wBytes));
    CUDA_CHK(cudaMalloc(&W.fNbO, wBytes)); CUDA_CHK(cudaMalloc(&W.fNbH1, wBytes)); CUDA_CHK(cudaMalloc(&W.fNbH2, wBytes));
    CUDA_CHK(cudaMalloc(&W.fPmeO, wBytes)); CUDA_CHK(cudaMalloc(&W.fPmeH1, wBytes)); CUDA_CHK(cudaMalloc(&W.fPmeH2, wBytes));
    CUDA_CHK(cudaMalloc(&W.origIdx, size_t(W.nWaters > 0 ? W.nWaters : 1) * sizeof(int)));
    if (W.nWaters > 0)
    {
        CUDA_CHK(cudaMemcpy(W.wO,  sys.wO.data(),  wBytes, cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(W.wH1, sys.wH1.data(), wBytes, cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(W.wH2, sys.wH2.data(), wBytes, cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(W.vO,  sys.vO.data(),  wBytes, cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(W.vH1, sys.vH1.data(), wBytes, cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(W.vH2, sys.vH2.data(), wBytes, cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(W.origIdx, sys.waterOrigIdx.data(), size_t(W.nWaters) * sizeof(int), cudaMemcpyHostToDevice));
    }
    // Single initial zero of W.fNb* before step 0 (K5 fused-zeros after every step!)
    CUDA_CHK(cudaMemsetAsync(W.fNbO, 0, wBytes, sMain));
    CUDA_CHK(cudaMemsetAsync(W.fNbH1, 0, wBytes, sMain));
    CUDA_CHK(cudaMemsetAsync(W.fNbH2, 0, wBytes, sMain));

    AaSoluteArrays S{};
    S.nSolute = sys.nSolute;
    AaBondedLists B{};
    AaSoluteExclTable excl{};
    if (S.nSolute > 0)
    {
        const size_t sBytes = size_t(S.nSolute) * sizeof(float4);
        CUDA_CHK(cudaMalloc(&S.xq, sBytes));   CUDA_CHK(cudaMalloc(&S.vm, sBytes));
        CUDA_CHK(cudaMalloc(&S.fNb, sBytes));  CUDA_CHK(cudaMalloc(&S.fPme, sBytes));
        CUDA_CHK(cudaMalloc(&S.atomType, size_t(S.nSolute) * sizeof(int)));
        CUDA_CHK(cudaMalloc(&S.c6Table,  sys.c6Table.size() * sizeof(float)));
        CUDA_CHK(cudaMalloc(&S.c12Table, sys.c12Table.size() * sizeof(float)));
        CUDA_CHK(cudaMemcpy(S.xq, sys.solXQ.data(), sBytes, cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(S.vm, sys.solVM.data(), sBytes, cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(S.atomType, sys.solType.data(), size_t(S.nSolute) * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(S.c6Table,  sys.c6Table.data(), sys.c6Table.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(S.c12Table, sys.c12Table.data(), sys.c12Table.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemset(S.fNb, 0, sBytes));

        excl.nSolute     = S.nSolute;
        excl.wordsPerRow = sys.exclWordsPerRow;
        CUDA_CHK(cudaMalloc(&excl.d_mask, sys.solExclMask.size() * sizeof(uint32_t)));
        CUDA_CHK(cudaMemcpy(excl.d_mask, sys.solExclMask.data(), sys.solExclMask.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

        B.nBonds = int(sys.bonds.size()); B.nAngles = int(sys.angles.size());
        B.nDihs  = int(sys.dihedrals.size()); B.nPairs14 = int(sys.pairs14.size());
        if (B.nBonds)   { CUDA_CHK(cudaMalloc(&B.d_bonds,   B.nBonds * sizeof(AaHarmBond)));   CUDA_CHK(cudaMemcpy(B.d_bonds,   sys.bonds.data(),     B.nBonds * sizeof(AaHarmBond), cudaMemcpyHostToDevice)); }
        if (B.nAngles)  { CUDA_CHK(cudaMalloc(&B.d_angles,  B.nAngles * sizeof(AaHarmAngle))); CUDA_CHK(cudaMemcpy(B.d_angles,  sys.angles.data(),    B.nAngles * sizeof(AaHarmAngle), cudaMemcpyHostToDevice)); }
        if (B.nDihs)    { CUDA_CHK(cudaMalloc(&B.d_dihs,    B.nDihs * sizeof(AaPeriodicDih))); CUDA_CHK(cudaMemcpy(B.d_dihs,    sys.dihedrals.data(), B.nDihs * sizeof(AaPeriodicDih), cudaMemcpyHostToDevice)); }
        if (B.nPairs14) { CUDA_CHK(cudaMalloc(&B.d_pairs14, B.nPairs14 * sizeof(AaPair14)));   CUDA_CHK(cudaMemcpy(B.d_pairs14, sys.pairs14.data(),   B.nPairs14 * sizeof(AaPair14), cudaMemcpyHostToDevice)); }
    }
    AaBoxState* d_box = nullptr;
    AaAccumulators* d_acc = nullptr;
    CUDA_CHK(cudaMalloc(&d_box, sizeof(AaBoxState)));
    CUDA_CHK(cudaMalloc(&d_acc, sizeof(AaAccumulators)));
    CUDA_CHK(cudaMemcpy(d_box, &sys.box, sizeof(AaBoxState), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemset(d_acc, 0, sizeof(AaAccumulators)));

    AaForceEngine forceEng{};
    if (!forceEng.init(W.nWaters, S.nSolute, sys.params, fcfg, sMain, sPme))
    {
        std::fprintf(stderr, "AaForceEngine::init failed!\n");
        return 1;
    }

    const bool enableAudit = (mode != "bench");
    AaAuditWorkspace auditWs{};
    if (enableAudit && !allocateAuditWorkspace(auditWs, W.nWaters, S.nSolute))
    {
        std::fprintf(stderr, "allocateAuditWorkspace failed!\n");
        return 1;
    }

    AaMdConfig mcfg{};
    mcfg.dt       = double(sys.params.dt);
    mcfg.initStep = 0;
    mcfg.nsteps   = nsteps;
    mcfg.vrescale = (mode != "g1-nve" && mode != "g0");
    mcfg.refT     = 300.0;
    mcfg.tauT     = 1.0;
    mcfg.nrdf     = double(ndof);
    mcfg.ldSeed   = ldSeed;
    mcfg.crescale = useNpt && (mode != "g0" && mode != "g1-nve");
    mcfg.tauP     = 5.0;
    mcfg.compress = 4.5e-5;
    mcfg.refP     = 1.0;
    mcfg.sched.nstlist       = nstlist;
    mcfg.sched.nstlistPrune  = pruneStr;
    mcfg.sched.nsttcouple    = nsttcouple;
    mcfg.sched.nstpcouple    = nstpcouple;
    mcfg.sched.nstcomm       = nstcomm;
    mcfg.sched.nstcalcenergy = nstcalcenergy;
    mcfg.sched.nstenergy     = nstenergy;
    mcfg.sched.nstlog        = nstlog;
    mcfg.sched.useTCouple    = mcfg.vrescale;
    mcfg.sched.usePCouple    = mcfg.crescale;
    mcfg.sched.useStopCM     = true;
    mcfg.sched.isNewSimulation = true; // matches fresh mdrun -s topol.tpr (without -cpi)

    const double boxInit[3] = {double(sys.box.box.x), double(sys.box.box.y), double(sys.box.box.z)};
    AaThermoParams thermoParams{};
    thermoParams.nrdf          = double(ndof);
    thermoParams.totalMassAmu  = computeTotalMassAmu(sys);
    thermoParams.dt            = mcfg.dt;
    thermoParams.initTime      = 0.0;
    thermoParams.barosIntegral = 0.0;

    // LYRA 20261220_0942 §2: synchronize legacy-stream H2D copies/memsets before launching on non-blocking sMain/sPme
    CUDA_CHK(cudaDeviceSynchronize());

    AaMdIntegrator integ{};
    integ.init(mcfg, sys.params, W, S, boxInit, 4096, sMain);
    if (S.nSolute > 0)
    {
        integ.initSolute(sys.constraints, sys.solMass, 4, 1, 30.0f, sMain);
    }
    integ.initialKinetic(sMain);
    CUDA_CHK(cudaDeviceSynchronize());

    if (mode == "g0")
    {
        // Exact G0 + G0-L + G0-U: step 0 forces/energies/virials/lists + real GPU list audit -> update -> TRR frame 1!
        forceEng.rebuildLists(W, S, d_box, d_acc, 0);
        launchAuditSnapshotOuter(W, S, auditWs, sMain);
        launchAuditBoundaryCheck(forceEng, W, S, d_box, auditWs, d_acc, true, sMain);
        CUDA_CHK(cudaMemsetAsync(d_acc, 0, offsetof(AaAccumulators, overflowFlags), sMain));
        forceEng.computeForces(W, S, B, excl, d_box, true, d_acc, false, false);
        CUDA_CHK(cudaStreamSynchronize(sMain));

        std::vector<float> f0_32;
        std::vector<double> f0_64;
        downloadCanonicalState(W, S, nullptr, nullptr, &f0_32, &f0_64);
        {
            std::ofstream ff(outDir + "/g0_forces.f64", std::ios::binary);
            if (!ff) { std::fprintf(stderr, "Cannot write %s/g0_forces.f64\n", outDir.c_str()); return 1; }
            ff.write(reinterpret_cast<const char*>(f0_64.data()), std::streamsize(f0_64.size() * sizeof(double)));
        }
        dumpG0Lists(outDir + "/g0_list", W, S, forceEng, d_box);

        // Step-0 update (produces x(dt), v(dt/2) after COM removal, and AaEnergyRecord for step 0)
        integ.enqueueStep(sMain, d_box, d_acc);
        auto recs = integ.drainEnergy(sMain);
        if (recs.empty()) { std::fprintf(stderr, "ERROR: no step-0 energy record!\n"); return 1; }

        const AaAuditReport arep = downloadAuditReport(auditWs, d_acc, sMain);
        recs[0].overflowFlags |= arep.overflowFlags;

        std::vector<float> x1, v1;
        downloadCanonicalState(W, S, &x1, &v1, nullptr, nullptr);
        const double step0Rmsd = computeSoluteConstrRmsd(sys, x1, sys.box);

        // Write 2-frame float32 TRR via VERA's atomic TrrWriter (frame 0: EXACT bitwise input x0/v0 + f0; frame 1: x1/v1)
        const float boxF[3] = {sys.box.box.x, sys.box.box.y, sys.box.box.z};
        {
            TrrWriter tw(outDir + "/g0_step01.trr");
            tw.writeFrameRect(0, 0.0, boxF, nTot, x0Bitwise.data(), v0Bitwise.data(), f0_32.data());
            tw.writeFrameRect(1, mcfg.dt, boxF, nTot, x1.data(), v1.data(), nullptr);
            tw.commit();
        }
        writeG0Json(outDir + "/g0_step0.json", sys, forceEng.cfg, recs[0], thermoParams, ndof,
                    arep, true, step0Rmsd);

        const AaThermoRow d0 = aaThermoRow(recs[0], thermoParams);
        std::printf("G0 STEP0 COMPLETE: Potential=%.6f  T=%.6f K  P=%.4f bar  Density=%.4f  rmsd=%.3e  missed=%d  dup=%d  coreV=%d  cwarn=%d  ovf=%d\n",
                    d0.potential, d0.temperature, d0.pressure, d0.density, step0Rmsd,
                    arep.missedPairs, arep.dupPairs, arep.coreViolations, arep.constraintWarnings, recs[0].overflowFlags);
    }
    else
    {
        // Capture M3 plain-masked epoch graphs keyed by (plainMask, calcEvStep0) BEFORE MD loop (<= 8 graphs, 0 runtime stalls!).
        // Warmup once outside capture.
        forceEng.rebuildLists(W, S, d_box, d_acc, 0);
        if (enableAudit) launchAuditSnapshotOuter(W, S, auditWs, sMain);
        CUDA_CHK(cudaStreamSynchronize(sMain));

        auto captureEpoch = [&](uint64_t pMask, bool calcEvStep0) -> cudaGraphExec_t {
            cudaGraph_t g{};
            cudaGraphExec_t ge{};
            CUDA_CHK(cudaStreamBeginCapture(sMain, cudaStreamCaptureModeThreadLocal));
            forceEng.rebuildLists(W, S, d_box, d_acc);
            if (enableAudit) launchAuditSnapshotOuter(W, S, auditWs, sMain);
            for (int st = 0; st < nstlist; ++st)
            {
                if (st > 0 && pruneStr > 0 && (st % pruneStr) == 0)
                {
                    forceEng.pruneLists(W, d_box, d_acc);
                    if (enableAudit) launchAuditSnapshotInner(W, auditWs, sMain);
                }
                // Audit active inner list at maximal inner-list age (step before prune) and maximal outer-list age (last step of epoch)
                if (enableAudit)
                {
                    const bool isLastOfEpoch = (st == nstlist - 1);
                    const bool isBeforePrune = (pruneStr > 0 && ((st + 1) % pruneStr) == 0 && !isLastOfEpoch);
                    if (isLastOfEpoch || isBeforePrune)
                    {
                        launchAuditBoundaryCheck(forceEng, W, S, d_box, auditWs, d_acc, isLastOfEpoch, sMain);
                    }
                }
                const bool cev = (calcEvStep0 && st == 0);
                if (cev)
                {
                    CUDA_CHK(cudaMemsetAsync(d_acc, 0, offsetof(AaAccumulators, overflowFlags), sMain));
                }
                forceEng.computeForces(W, S, B, excl, d_box, cev, d_acc, false, false);
                if (st < 64 && ((pMask >> st) & uint64_t(1)))
                {
                    integ.enqueueStepPlain(sMain, d_box, d_acc, plainZeroWaterNb, plainBlock, plainAuxStream, evPlainFork, evPlainJoin);
                }
                else
                {
                    integ.enqueueStep(sMain, d_box, d_acc);
                }
            }
            CUDA_CHK(cudaStreamEndCapture(sMain, &g));
#if CUDART_VERSION >= 12000
            CUDA_CHK(cudaGraphInstantiate(&ge, g, 0));
#else
            CUDA_CHK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
#endif
            CUDA_CHK(cudaGraphDestroy(g));
            return ge;
        };

        const auto& flags = integ.flags(); // VERA alignment rule: CalcEV == flags[rel].calcVir!
        const int64_t totalEpochs = nsteps / nstlist;
        const bool canUsePlainMask = usePlainStep && (nstlist > 0 && nstlist <= 64);

        // Pre-scan all captured epochs and pre-instantiate every distinct (plainMask, isEnerEp) graph before MD!
        std::map<std::pair<uint64_t, bool>, cudaGraphExec_t> graphCache;
        for (int64_t ep = 0; ep < totalEpochs; ++ep)
        {
            const int64_t epBase = ep * nstlist;
            bool needUncap = false;
            for (int st = 0; st < nstlist; ++st)
            {
                const int64_t s = epBase + st;
                if (spotSteps.count(s) ||
                    (trrEvery > 0 && (s % trrEvery) == 0) ||
                    (solTrrEvery > 0 && S.nSolute > 0 && (s % solTrrEvery) == 0) ||
                    (st > 0 && solXtcEvery > 0 && S.nSolute > 0 && (s % solXtcEvery) == 0) ||
                    (st > 0 && flags[size_t(s)].calcVir))
                {
                    needUncap = true;
                    break;
                }
            }
            if (!needUncap)
            {
                const uint64_t pMask = canUsePlainMask ? integ.plainMask(epBase, nstlist) : uint64_t(0);
                const bool isEnerEp  = (flags[size_t(epBase)].calcVir != 0);
                const auto key       = std::make_pair(pMask, isEnerEp);
                if (graphCache.find(key) == graphCache.end())
                {
                    graphCache.emplace(key, captureEpoch(pMask, isEnerEp));
                }
            }
        }

        std::ofstream csv;
        std::unique_ptr<TrrWriter> trrOut;
        std::unique_ptr<TrrWriter> solTrrOut;
        std::unique_ptr<AaXtcWriter> solXtcOut;
        AaXtcStager solXtcStg{};
        int64_t xtcSlotStep[2] = {-1, -1};
        int     xtcCurSlot     = 0;
        if (mode != "bench")
        {
            csv.open(outDir + "/energies.csv");
            csv << aaThermoCsvHeader() << "\n";
            if (trrEvery > 0) trrOut = std::make_unique<TrrWriter>(outDir + "/traj.trr");
            if (solTrrEvery > 0 && S.nSolute > 0) solTrrOut = std::make_unique<TrrWriter>(outDir + "/solute.trr");
        }
        // K7 async solute-only XTC writer works in BOTH production G1/G2 AND paired bench modes (0 graph stalls!)
        if (solXtcEvery > 0 && S.nSolute > 0)
        {
            solXtcOut = std::make_unique<AaXtcWriter>(outDir + "/solute.xtc", S.nSolute, 1000.0F);
            solXtcStg.init(S.nSolute, 2);
        }

        auto drainXtcSlot = [&](int slot) {
            if (!solXtcOut || xtcSlotStep[slot] < 0) return;
            solXtcStg.wait(slot);
            const auto& bx = solXtcStg.box(slot);
            solXtcOut->writeFrame(
                xtcSlotStep[slot],
                aaXtcTime(0.0, xtcSlotStep[slot], mcfg.dt),
                bx.box.x, bx.box.y, bx.box.z,
                solXtcStg.x(slot));
            xtcSlotStep[slot] = -1;
        };
        auto enqueueXtcAtStep = [&](int64_t stepIdx) {
            if (!solXtcOut) return;
            const int slot = xtcCurSlot;
            drainXtcSlot(slot);
            solXtcStg.enqueue(slot, S.xq, d_box, sMain);
            xtcSlotStep[slot] = stepIdx;
            xtcCurSlot ^= 1;
        };

        auto writeCsvRecs = [&](const std::vector<AaEnergyRecord>& recs) {
            if (!csv.is_open()) return;
            for (const auto& r : recs)
            {
                csv << aaThermoCsvLine(aaThermoRow(r, thermoParams)) << "\n";
            }
        };

        if (mode == "bench" && warmupEpochs >= totalEpochs)
            warmupEpochs = int(std::max<int64_t>(0, totalEpochs / 5));
        int64_t timedStartStep = 0;
        auto wallT0 = std::chrono::steady_clock::now();
        bool timingStarted = false;

        auto dumpStepOutputs = [&](int64_t s, bool isSpot, bool wantTrr, bool wantSolTrr) {
            CUDA_CHK(cudaStreamSynchronize(sMain));
            AaBoxState hBox{};
            CUDA_CHK(cudaMemcpy(&hBox, d_box, sizeof(AaBoxState), cudaMemcpyDeviceToHost));
            const float bF[3] = {hBox.box.x, hBox.box.y, hBox.box.z};
            if (wantSolTrr && solTrrOut && S.nSolute > 0 && !isSpot && !wantTrr)
            {
                std::vector<float4> hx(S.nSolute);
                CUDA_CHK(cudaMemcpy(hx.data(), S.xq, size_t(S.nSolute) * sizeof(float4), cudaMemcpyDeviceToHost));
                std::vector<float> sx(size_t(S.nSolute) * 3);
                for (int i = 0; i < S.nSolute; ++i) { sx[i*3+0]=hx[i].x; sx[i*3+1]=hx[i].y; sx[i*3+2]=hx[i].z; }
                solTrrOut->writeFrameRect(s, double(s) * mcfg.dt, bF, S.nSolute, sx.data(), nullptr, nullptr);
                return;
            }
            std::vector<float> xS, vS, fS32;
            std::vector<double> fS64;
            downloadCanonicalState(W, S, &xS, isSpot ? &vS : nullptr,
                                   isSpot ? &fS32 : nullptr, isSpot ? &fS64 : nullptr);
            if (wantTrr && trrOut)
            {
                trrOut->writeFrameRect(s, double(s) * mcfg.dt, bF, nTot, xS.data(), nullptr, nullptr);
            }
            if (wantSolTrr && solTrrOut && S.nSolute > 0)
            {
                solTrrOut->writeFrameRect(s, double(s) * mcfg.dt, bF, S.nSolute, xS.data(), nullptr, nullptr);
            }
            if (isSpot)
            {
                const std::string sp = outDir + "/spot_" + std::to_string(s);
                {
                    std::ofstream ff(sp + "_forces.f64", std::ios::binary);
                    ff.write(reinterpret_cast<const char*>(fS64.data()), std::streamsize(fS64.size() * sizeof(double)));
                }
                {
                    TrrWriter tw(sp + ".trr");
                    tw.writeFrameRect(s, double(s) * mcfg.dt, bF, nTot, xS.data(), vS.data(), fS32.data());
                    tw.commit();
                }
                dumpG0Lists(sp + "_list", W, S, forceEng, d_box, false); // L3 checks active inner (+core) list only!
                const AaAuditReport srep = enableAudit ? downloadAuditReport(auditWs, d_acc, sMain) : AaAuditReport{};
                AaAccumulators hAcc{};
                CUDA_CHK(cudaMemcpy(&hAcc, d_acc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                AaEnergyRecord fakeRec{};
                fakeRec.step = s;
                for (int k = 0; k < kEnerCount; ++k) fakeRec.energy[k] = hAcc.energy[k];
                for (int c = 0; c < 6; ++c) { fakeRec.virialForce[c] = hAcc.virialForce[c]; fakeRec.virialPme[c] = hAcc.virialPme[c]; }
                fakeRec.box[0] = hBox.box.x; fakeRec.box[1] = hBox.box.y; fakeRec.box[2] = hBox.box.z;
                fakeRec.overflowFlags = hAcc.overflowFlags | srep.overflowFlags;
                writeG0Json(sp + ".json", sys, forceEng.cfg, fakeRec, thermoParams, ndof, srep, false);
            }
        };

        int maxOverflow = 0;
        for (int64_t ep = 0; ep < totalEpochs; ++ep)
        {
            const int64_t epBase = ep * nstlist;
            if (mode == "bench" && !timingStarted && ep == warmupEpochs)
            {
                CUDA_CHK(cudaStreamSynchronize(sMain));
                wallT0 = std::chrono::steady_clock::now();
                timedStartStep = epBase;
                timingStarted = true;
            }

            // Async K7 solute XTC capture at epoch boundary BEFORE step epBase runs (zero GPU sync / zero uncaptured!)
            if (solXtcOut && (epBase % solXtcEvery) == 0)
            {
                enqueueXtcAtStep(epBase);
            }

            // Check if this epoch has any spot-check step, TRR dump step, mid-epoch XTC step, or mid-epoch flags[s].calcVir
            bool needUncaptured = false;
            for (int st = 0; st < nstlist; ++st)
            {
                const int64_t s = epBase + st;
                if (spotSteps.count(s)) { needUncaptured = true; break; }
                if (trrEvery > 0 && (s % trrEvery) == 0) { needUncaptured = true; break; }
                if (solTrrEvery > 0 && S.nSolute > 0 && (s % solTrrEvery) == 0) { needUncaptured = true; break; }
                if (st > 0 && solXtcOut && (s % solXtcEvery) == 0) { needUncaptured = true; break; }
                if (st > 0 && flags[size_t(s)].calcVir) { needUncaptured = true; break; }
            }

            if (!needUncaptured)
            {
                const uint64_t pMask = canUsePlainMask ? integ.plainMask(epBase, nstlist) : uint64_t(0);
                const bool isEnerEp  = (flags[size_t(epBase)].calcVir != 0);
                CUDA_CHK(cudaGraphLaunch(graphCache.at(std::make_pair(pMask, isEnerEp)), sMain));
            }
            else
            {
                forceEng.rebuildLists(W, S, d_box, d_acc);
                if (enableAudit) launchAuditSnapshotOuter(W, S, auditWs, sMain);
                for (int st = 0; st < nstlist; ++st)
                {
                    const int64_t s = epBase + st;
                    if (st > 0 && pruneStr > 0 && (st % pruneStr) == 0)
                    {
                        forceEng.pruneLists(W, d_box, d_acc);
                        if (enableAudit) launchAuditSnapshotInner(W, auditWs, sMain);
                    }
                    const bool isSpot     = spotSteps.count(s) > 0;
                    const bool wantTrr    = (trrEvery > 0 && (s % trrEvery) == 0);
                    const bool wantSolTrr = (solTrrEvery > 0 && S.nSolute > 0 && (s % solTrrEvery) == 0);
                    if (st > 0 && solXtcOut && (s % solXtcEvery) == 0)
                    {
                        enqueueXtcAtStep(s);
                    }
                    if (enableAudit)
                    {
                        const bool isLastOfEpoch = (st == nstlist - 1);
                        const bool isBeforePrune = (pruneStr > 0 && ((st + 1) % pruneStr) == 0 && !isLastOfEpoch);
                        if (isLastOfEpoch || isBeforePrune || isSpot)
                        {
                            launchAuditBoundaryCheck(forceEng, W, S, d_box, auditWs, d_acc, isLastOfEpoch, sMain);
                        }
                    }
                    const bool cev     = (flags[size_t(s)].calcVir != 0) || isSpot;
                    if (cev)
                        CUDA_CHK(cudaMemsetAsync(d_acc, 0, offsetof(AaAccumulators, overflowFlags), sMain));
                    forceEng.computeForces(W, S, B, excl, d_box, cev, d_acc, false, false);
                    if (isSpot || wantTrr || wantSolTrr)
                        dumpStepOutputs(s, isSpot, wantTrr, wantSolTrr);
                    if (usePlainStep)
                        integ.enqueueStepAuto(sMain, d_box, d_acc, s, plainZeroWaterNb, plainBlock, plainAuxStream, evPlainFork, evPlainJoin);
                    else
                        integ.enqueueStep(sMain, d_box, d_acc);
                }
            }

            // Drain energy ring every 200 epochs (well below ringSize=4096) so host stays async
            // Fail-closed (LYRA 1617 §5.6): check finite state + energy records and abort early on any flag!
            if (mode != "bench" && ((ep + 1) % 200 == 0 || ep + 1 == totalEpochs))
            {
                launchCheckFiniteState(W, S, d_box, d_acc, sMain);
                auto recs = integ.drainEnergy(sMain);
                for (const auto& r : recs)
                {
                    maxOverflow |= r.overflowFlags;
                    for (int k = 0; k < kEnerCount; ++k)
                        if (!std::isfinite(r.energy[k])) maxOverflow |= kFlagNonFinite;
                    for (int c = 0; c < 6; ++c)
                        if (!std::isfinite(r.ekinh[c]) || !std::isfinite(r.virialForce[c]) || !std::isfinite(r.virialPme[c]))
                            maxOverflow |= kFlagNonFinite;
                    if (!std::isfinite(r.box[0]) || !std::isfinite(r.box[1]) || !std::isfinite(r.box[2]))
                        maxOverflow |= kFlagNonFinite;
                }
                AaAccumulators hChk{};
                CUDA_CHK(cudaMemcpy(&hChk, d_acc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                maxOverflow |= hChk.overflowFlags;
                writeCsvRecs(recs);
                if (maxOverflow != 0)
                {
                    std::fprintf(stderr, "ABORT (fail-closed) at epoch %lld: overflow_flags=%d\n",
                                 (long long)(ep + 1), maxOverflow);
                    break;
                }
            }
        }

        // Tail steps totalEpochs*nstlist .. nsteps inclusive (matches mdrun -nsteps N running 0..N inclusive)
        if (mode != "bench" && maxOverflow == 0)
        {
            const int64_t tailStart = totalEpochs * nstlist;
            forceEng.rebuildLists(W, S, d_box, d_acc);
            if (enableAudit) launchAuditSnapshotOuter(W, S, auditWs, sMain);
            for (int64_t s = tailStart; s <= nsteps; ++s)
            {
                const int st = int(s - tailStart);
                if (st > 0 && pruneStr > 0 && (st % pruneStr) == 0)
                {
                    forceEng.pruneLists(W, d_box, d_acc);
                    if (enableAudit) launchAuditSnapshotInner(W, auditWs, sMain);
                }
                const bool isSpot     = spotSteps.count(s) > 0;
                const bool wantTrr    = (trrEvery > 0 && (s % trrEvery) == 0);
                const bool wantSolTrr = (solTrrEvery > 0 && S.nSolute > 0 && (s % solTrrEvery) == 0);
                if (solXtcOut && (s % solXtcEvery) == 0)
                {
                    enqueueXtcAtStep(s);
                }
                if (enableAudit && (s == nsteps || isSpot || (pruneStr > 0 && ((st + 1) % pruneStr) == 0)))
                {
                    launchAuditBoundaryCheck(forceEng, W, S, d_box, auditWs, d_acc, (s == nsteps), sMain);
                }
                const bool cev     = (flags[size_t(s)].calcVir != 0) || isSpot;
                if (cev)
                    CUDA_CHK(cudaMemsetAsync(d_acc, 0, offsetof(AaAccumulators, overflowFlags), sMain));
                forceEng.computeForces(W, S, B, excl, d_box, cev, d_acc, false, false);
                if (isSpot || wantTrr || wantSolTrr)
                    dumpStepOutputs(s, isSpot, wantTrr, wantSolTrr);
                if (usePlainStep)
                    integ.enqueueStepAuto(sMain, d_box, d_acc, s, plainZeroWaterNb, plainBlock, plainAuxStream, evPlainFork, evPlainJoin);
                else
                    integ.enqueueStep(sMain, d_box, d_acc);
            }
            auto recs = integ.drainEnergy(sMain);
            for (const auto& r : recs)
            {
                maxOverflow |= r.overflowFlags;
                for (int k = 0; k < kEnerCount; ++k)
                    if (!std::isfinite(r.energy[k])) maxOverflow |= kFlagNonFinite;
                for (int c = 0; c < 6; ++c)
                    if (!std::isfinite(r.ekinh[c]) || !std::isfinite(r.virialForce[c]) || !std::isfinite(r.virialPme[c]))
                        maxOverflow |= kFlagNonFinite;
                if (!std::isfinite(r.box[0]) || !std::isfinite(r.box[1]) || !std::isfinite(r.box[2]))
                    maxOverflow |= kFlagNonFinite;
            }
            writeCsvRecs(recs);
        }
        if (trrOut) trrOut->commit();
        if (solTrrOut) solTrrOut->commit();
        if (solXtcOut)
        {
            // Drain 2-slot ping-pong ring in strict chronological order (xtcCurSlot is oldest!)
            drainXtcSlot(xtcCurSlot);
            drainXtcSlot(xtcCurSlot ^ 1);
            solXtcOut->close();
            solXtcStg.destroy();
        }

        CUDA_CHK(cudaStreamSynchronize(sMain));
        const auto wallT1 = std::chrono::steady_clock::now();
        const double wallSec = std::chrono::duration<double>(wallT1 - wallT0).count();
        const int64_t measSteps = (mode == "bench") ? (totalEpochs * nstlist - timedStartStep) : nsteps;
        const double usPerStep = (wallSec * 1.0e6) / double(measSteps);
        const double nsPerDay  = (double(measSteps) * mcfg.dt * 1.0e-3) / (wallSec / 86400.0);

        // Post-timing fail-closed finite check (outside bench wall clock, zero timing overhead!)
        launchCheckFiniteState(W, S, d_box, d_acc, sMain);
        CUDA_CHK(cudaStreamSynchronize(sMain));

        AaAuditReport finalRep{};
        if (enableAudit)
        {
            finalRep = downloadAuditReport(auditWs, d_acc, sMain);
            maxOverflow |= finalRep.overflowFlags;
        }
        else
        {
            AaAccumulators hAccFinal{};
            CUDA_CHK(cudaMemcpy(&hAccFinal, d_acc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
            maxOverflow |= hAccFinal.overflowFlags;
            finalRep.constraintWarnings = hAccFinal.constraintWarnings;
        }

        const bool runFailed = (maxOverflow != 0) ||
                               (enableAudit && (finalRep.missedPairs != 0 || finalRep.dupPairs != 0 || finalRep.coreViolations != 0));
        if (runFailed)
        {
            std::printf("RUN FAILED (%s, fail-closed VOID): wall=%.3f s | missed=%d dup=%d coreV=%d cwarn=%d ovf=%d audits=%d dMaxOut=%.4f dMaxIn=%.4f nm\n",
                        mode.c_str(), wallSec,
                        finalRep.missedPairs, finalRep.dupPairs, finalRep.coreViolations, finalRep.constraintWarnings, maxOverflow,
                        finalRep.auditPasses, double(finalRep.dMaxOuterNm), double(finalRep.dMaxInnerNm));
        }
        else
        {
            std::printf("RUN COMPLETE (%s): meas_steps=%lld wall=%.3f s | %.2f us/step | %.2f ns/day | missed=%d dup=%d coreV=%d cwarn=%d ovf=%d audits=%d dMaxOut=%.4f dMaxIn=%.4f nm\n",
                        mode.c_str(), (long long)measSteps, wallSec, usPerStep, nsPerDay,
                        finalRep.missedPairs, finalRep.dupPairs, finalRep.coreViolations, finalRep.constraintWarnings, maxOverflow,
                        finalRep.auditPasses, double(finalRep.dMaxOuterNm), double(finalRep.dMaxInnerNm));
        }

        // Emit spec §10 / LYRA aa_dyn_score.py run-summary JSON (ALL hard conditions device-measured!)
        {
            std::ofstream sf(outDir + "/run_summary.json");
            sf << std::setprecision(17);
            sf << "{\n"
               << "  \"GMX5X_AA_TRACK\": \"A\",\n"
               << "  \"status\": \"" << (runFailed ? "VOID" : "OK") << "\",\n"
               << "  \"mode\": \"" << mode << "\",\n"
               << "  \"water_mode\": \"" << waterModeName(forceEng.cfg.waterMode)
               << "\", \"pme_mode\": \"" << pmeModeName(forceEng.cfg.pmeMode)
               << "\", \"ewald_mode\": \"" << ewaldModeName(forceEng.cfg.ewaldMode)
               << "\", \"plain_step\": " << (usePlainStep ? "true" : "false")
               << ", \"plain_block\": " << plainBlock << ", \"plain_conc\": " << (plainAuxStream != nullptr ? "true" : "false")
               << ", \"overlap\": " << (forceEng.cfg.overlap ? "true" : "false")
               << ", \"overlap_solute\": " << (forceEng.cfg.overlapSolute ? "true" : "false")
               << ", \"tile_k1\": " << (forceEng.cfg.useTileK1 ? "true" : "false")
               << ", \"two_zone\": " << (forceEng.cfg.useTwoZone ? "true" : "false")
               << ", \"core_shell\": " << (forceEng.cfg.useCoreShell ? "true" : "false")
               << ", \"three_zone\": " << (forceEng.cfg.use3Zone ? "true" : "false")
               << ", \"fast_k1\": " << (forceEng.cfg.useFastK1 ? "true" : "false")
               << ", \"pme_fast\": " << (forceEng.cfg.useFastPme ? "true" : "false")
               << ", \"solute_fast\": " << (forceEng.cfg.useFastSolute ? "true" : "false")
               << ", \"graph_variants\": " << graphCache.size() << ",\n"
               << "  \"ndof\": " << ndof << ", \"natoms\": " << nTot << ", \"dt\": " << mcfg.dt << ",\n"
               << "  \"nsteps\": " << nsteps << ", \"meas_steps\": " << measSteps << ",\n"
               << "  \"nstlist\": " << nstlist << ", \"prune_stride\": " << pruneStr << ",\n"
               << "  \"rlist_outer\": " << double(sys.params.rc + forceEng.cfg.listCfg.bufOuterOO)
               << ", \"rlist_inner\": " << double(sys.params.rc + forceEng.cfg.listCfg.bufInnerOO)
               << ", \"rlist_outer_sw\": " << double(sys.params.rc + forceEng.cfg.listCfg.bufOuterSW) << ",\n";
            if (runFailed)
            {
                sf << "  \"wall_s\": " << wallSec << ", \"us_per_step\": null, \"ns_per_day\": null,\n";
            }
            else
            {
                sf << "  \"wall_s\": " << wallSec << ", \"us_per_step\": " << usPerStep << ", \"ns_per_day\": " << nsPerDay << ",\n";
            }
            sf << "  \"audit_enabled\": " << (enableAudit ? "true" : "false") << ",\n"
               << "  \"audit_passes\": " << finalRep.auditPasses << ",\n"
               << "  \"d_max_outer_nm\": " << double(finalRep.dMaxOuterNm)
               << ", \"d_max_outer_water_o_nm\": " << double(finalRep.dMaxOuterWaterONm)
               << ", \"d_max_outer_solute_nm\": " << double(finalRep.dMaxOuterSoluteNm)
               << ", \"d_max_inner_nm\": " << double(finalRep.dMaxInnerNm) << ",\n";
            if (enableAudit)
            {
                sf << "  \"missed_pairs\": " << finalRep.missedPairs
                   << ", \"dup_pairs\": " << finalRep.dupPairs
                   << ", \"core_violations\": " << finalRep.coreViolations << ",\n";
            }
            sf << "  \"overflow_flags\": " << maxOverflow << ", \"constraint_warnings\": " << finalRep.constraintWarnings << ",\n"
               << "  \"box\": [" << boxInit[0] << "," << boxInit[1] << "," << boxInit[2] << "]\n"
               << "}\n";
        }

        for (auto& kv : graphCache)
        {
            CUDA_CHK(cudaGraphExecDestroy(kv.second));
        }
        if (runFailed)
        {
            if (enableAudit) freeAuditWorkspace(auditWs);
            integ.destroy();
            forceEng.destroy();
            return 3;
        }
    }

    if (enableAudit) freeAuditWorkspace(auditWs);
    integ.destroy();
    forceEng.destroy();
    if (S.nSolute > 0)
    {
        cudaFree(S.xq); cudaFree(S.vm); cudaFree(S.fNb); cudaFree(S.fPme);
        cudaFree(S.atomType); cudaFree(S.c6Table); cudaFree(S.c12Table);
        cudaFree(excl.d_mask);
        if (B.d_bonds) cudaFree(B.d_bonds);
        if (B.d_angles) cudaFree(B.d_angles);
        if (B.d_dihs) cudaFree(B.d_dihs);
        if (B.d_pairs14) cudaFree(B.d_pairs14);
    }
    cudaFree(d_acc); cudaFree(d_box);
    cudaFree(W.wO); cudaFree(W.wH1); cudaFree(W.wH2);
    cudaFree(W.vO); cudaFree(W.vH1); cudaFree(W.vH2);
    cudaFree(W.fNbO); cudaFree(W.fNbH1); cudaFree(W.fNbH2);
    cudaFree(W.fPmeO); cudaFree(W.fPmeH1); cudaFree(W.fPmeH2);
    cudaFree(W.origIdx);
    cudaEventDestroy(evPlainFork); cudaEventDestroy(evPlainJoin);
    cudaStreamDestroy(sMain); cudaStreamDestroy(sPme);
    return 0;
}
