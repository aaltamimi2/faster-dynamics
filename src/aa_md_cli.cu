// AA-V2 CLI. G0 dumps the complete unscaled force before the first update.
// Dynamics and benchmarks share one absolute-step schedule and one graph planner.
#include "aa_v2_cli.hpp"
#include "aa_v2_graph_plan.hpp"
#include <csignal>
#include <tuple>
#include <type_traits>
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

// The capability comes from the list producer. Older headers keep their
// every-step displacement check and both conditional launches.
#if defined(GMX5X_AA_SHD_SKIN_CADENCE_5_10) && GMX5X_AA_SHD_SKIN_CADENCE_5_10
static constexpr AaShdCadence shdCadence = AaShdCadence::select(true);
#else
static constexpr AaShdCadence shdCadence = AaShdCadence::select(false);
#endif

static int listCheckStride(const AaForceEngineConfig& cfg, const AaOptions& opt)
{
    return cfg.waterMode==WaterNbMode::ShdHalf ? shdCadence.checkStride : opt.prune;
}

static const char* waterModeName(WaterNbMode m)
{
    if (m == WaterNbMode::ShdHalf) return "shd_half";
    if (m == WaterNbMode::Half) return "half";
    if (m == WaterNbMode::Cluster4x8) return "cluster4x8";
    if (m == WaterNbMode::Quad4x8) return "quad4x8";
    if (m == WaterNbMode::Tile16) return "tile16";
    if (m == WaterNbMode::CellSlot) return "cellslot";
    return "full";
}

static const char* pmeModeName(PmeMode m)
{
    if (m == PmeMode::General) return "general";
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


static volatile std::sig_atomic_t aaStop = 0;
static void onSignal(int sig) { aaStop = sig; }

static void checkWaterPermutation(const std::vector<int>& ids)
{
    std::vector<unsigned char> used(ids.size());
    for (int id:ids)
        if (id<0 || size_t(id)>=used.size() || used[size_t(id)]++)
            throw std::runtime_error("invalid canonical water permutation");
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
        checkWaterPermutation(hOrig);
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
    const AaLoadedSystem& sys,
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
    aaToInputOrder(sys,entity,1);
    {
        std::ofstream ef(prefix + "_entity.i32", std::ios::binary);
        ef.exceptions(std::ios::badbit | std::ios::failbit);
        ef.write(reinterpret_cast<const char*>(entity.data()), std::streamsize(entity.size() * sizeof(int32_t)));
    }
    std::vector<int> hOrig(W.nWaters);
    if (W.nWaters > 0)
        CUDA_CHK(cudaMemcpy(hOrig.data(), W.origIdx, size_t(W.nWaters) * sizeof(int), cudaMemcpyDeviceToHost));
    checkWaterPermutation(hOrig);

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
        std::vector<std::remove_pointer_t<decltype(eng.listWs.d_nbrSW)>> hNbrSW(size_t(S.nSolute) * maxSW);
        CUDA_CHK(cudaMemcpy(hCntSW.data(), eng.listWs.d_countSW, size_t(S.nSolute) * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHK(cudaMemcpy(hNbrSW.data(), eng.listWs.d_nbrSW, hNbrSW.size() * sizeof(hNbrSW[0]), cudaMemcpyDeviceToHost));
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
#if GMX5X_AA_HAS_SHD_HALF
        if (eng.cfg.waterMode == WaterNbMode::ShdHalf)
        {
            exportShdWaterPairsHost(eng.shdWs, hOrig, S.nSolute, innerPairs, includeOuter ? &outerPairs : nullptr);
        }
        else
#endif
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
            std::vector<std::remove_pointer_t<decltype(eng.tile16Ws.d_tInner)>> hIn(size_t(nT) * kMaxTile16Inner), hOut(size_t(nT) * kMaxTile16Outer);
            CUDA_CHK(cudaMemcpy(hRng.data(), eng.tile16Ws.d_tRange, size_t(nT) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hInC.data(), eng.tile16Ws.d_tInnerN, size_t(nT) * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hOutC.data(), eng.tile16Ws.d_tOuterN, size_t(nT) * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hIn.data(), eng.tile16Ws.d_tInner, hIn.size() * sizeof(hIn[0]), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hOut.data(), eng.tile16Ws.d_tOuter, hOut.size() * sizeof(hOut[0]), cudaMemcpyDeviceToHost));
            auto expandT = [&](const std::vector<int>& cnts, const auto& nbrs, int stride, std::vector<int32_t>& out) {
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
            std::vector<std::remove_pointer_t<decltype(eng.quadWs.d_qInner)>> hIn(size_t(nQ) * kMaxQuadInner), hOut(size_t(nQ) * kMaxQuadOuter);
            CUDA_CHK(cudaMemcpy(hRng.data(), eng.quadWs.cws.d_cRange, size_t(nQ) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hInC.data(), eng.quadWs.d_qInnerN, size_t(nQ) * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hOutC.data(), eng.quadWs.d_qOuterN, size_t(nQ) * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hIn.data(), eng.quadWs.d_qInner, hIn.size() * sizeof(hIn[0]), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hOut.data(), eng.quadWs.d_qOuter, hOut.size() * sizeof(hOut[0]), cudaMemcpyDeviceToHost));
            auto expandQ = [&](const std::vector<int>& cnts, const auto& nbrs, int stride, std::vector<int32_t>& out) {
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
            std::vector<std::remove_pointer_t<decltype(eng.listWs.d_innerWW)>> hIn(size_t(W.nWaters) * maxIn), hOut(size_t(W.nWaters) * maxOut);
            CUDA_CHK(cudaMemcpy(hInC.data(), eng.listWs.d_innerCountWW, size_t(W.nWaters) * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hOutC.data(), eng.listWs.d_outerCountWW, size_t(W.nWaters) * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hIn.data(), eng.listWs.d_innerWW, hIn.size() * sizeof(hIn[0]), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hOut.data(), eng.listWs.d_outerWW, hOut.size() * sizeof(hOut[0]), cudaMemcpyDeviceToHost));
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
                std::vector<std::remove_pointer_t<decltype(eng.tile16Ws.d_tFullOuter)>> hTOut(size_t(nT) * kMaxTile16FullOuter);
                CUDA_CHK(cudaMemcpy(hTRng.data(), eng.tile16Ws.d_tRange, size_t(nT) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                CUDA_CHK(cudaMemcpy(hTOutC.data(), eng.tile16Ws.d_tFullOuterN, size_t(nT) * sizeof(int), cudaMemcpyDeviceToHost));
                CUDA_CHK(cudaMemcpy(hTOut.data(), eng.tile16Ws.d_tFullOuter, hTOut.size() * sizeof(hTOut[0]), cudaMemcpyDeviceToHost));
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
            std::vector<std::remove_pointer_t<decltype(eng.clusterWs.d_cInner)>> hIn(size_t(nC) * kMaxClusterInner), hOut(size_t(nC) * kMaxClusterOuter);
            CUDA_CHK(cudaMemcpy(hRng.data(), eng.clusterWs.d_cRange, size_t(nC) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hInC.data(), eng.clusterWs.d_cInnerN, size_t(nC) * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hOutC.data(), eng.clusterWs.d_cOuterN, size_t(nC) * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hIn.data(), eng.clusterWs.d_cInner, hIn.size() * sizeof(hIn[0]), cudaMemcpyDeviceToHost));
            CUDA_CHK(cudaMemcpy(hOut.data(), eng.clusterWs.d_cOuter, hOut.size() * sizeof(hOut[0]), cudaMemcpyDeviceToHost));
            auto expand = [&](const std::vector<int>& cnts, const auto& nbrs, int stride, std::vector<int32_t>& out) {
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
        lf.exceptions(std::ios::failbit | std::ios::badbit);
        if (pairs.size()%2 || pairs.size()/2>INT32_MAX) throw std::runtime_error("G0 pair count overflow");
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
    const AaOptions&            opt,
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
    jf.exceptions(std::ios::failbit | std::ios::badbit);
    jf << std::setprecision(17);
    jf << "{\n"
       << "  \"GMX5X_AA_TRACK\": \"A\",\n"
       << "  \"water_mode\": \"" << waterModeName(fcfg.waterMode)
       << "\", \"pme_mode\": \"" << pmeModeName(fcfg.pmeMode)
       << "\", \"ewald_mode\": \"" << ewaldModeName(fcfg.ewaldMode)
       << "\", \"overlap\": " << (fcfg.overlap ? "true" : "false")
       << ", \"overlap_solute\": " << (fcfg.overlapSolute ? "true" : "false") << ",\n"
       << "  \"n_solute\": " << sys.nSolute << ", \"n_waters\": " << sys.nWaters << ", \"ndof\": " << ndof << ",\n"
       << "  \"npme\": " << fcfg.npme << ", \"dt\": " << tp.dt << ", \"hmr\": "
       << ((sys.params.mH >= 2 || sys.hydrogenMass >= 2) ? "true" : "false") << ",\n"
       << "  \"beta\": " << double(sys.params.ewaldBeta) << ", \"sh_ewald\": " << double(sys.params.ewaldShift) << ",\n"
       << "  \"lincs_order\": " << opt.md.lincsOrder << ", \"lincs_iter\": " << opt.md.lincsIter << ",\n"
       << "  \"nstlist\": " << opt.md.nstlist << ", \"prune_stride\": " << listCheckStride(fcfg,opt) << ",\n"
       << "  \"rlist_outer_sw\": " << double(sys.params.rc + lcfg.bufOuterSW) << ",\n"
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


int main(int argc, char** argv) try
{
    using aa_input::require;
    if (argc==1 || std::string(argv[1])=="--help" || std::string(argv[1])=="help" || std::string(argv[1])=="-h")
    {
        std::fputs(aaUsage(),stdout);
        return 0;
    }
    const AaOptions opt = parseAaOptions(argc,argv);
    if (opt.checkpoint)
    {
        struct sigaction sa{};
        sa.sa_handler = onSignal;
        sa.sa_flags = SA_RESTART;
        sigemptyset(&sa.sa_mask);
        for (int sig : {SIGTERM,SIGINT,SIGUSR1})
            require(::sigaction(sig,&sa,nullptr)==0,"cannot install checkpoint signal handler");
    }
    const auto& md = opt.md;
    const auto& mode = opt.mode;
    const auto& outDir = opt.out;
    const auto& spotSteps = opt.spots;
    const int64_t nsteps = md.nsteps;
    const int nstlist = md.nstlist, nstcalcenergy = md.nstcalcenergy;
    const int nsttcouple = md.nsttcouple, nstpcouple = md.nstpcouple, nstcomm = md.nstcomm;
    const int nstlog = md.nstlog, nstenergy = md.nstenergy;
    const int trrEvery = opt.trrEvery, solTrrEvery = opt.solTrrEvery, solXtcEvery = opt.solXtcEvery;
    const int plainBlock = opt.plainBlock, plainConc = opt.plainConc;
    const int overlapSolArg = opt.overlapSolute, threeZoneArg = opt.threeZone ? 1 : -1;
    const float bufOuterArg=opt.outer, bufInnerArg=opt.inner, bufSwArg=opt.sw;
    int warmupEpochs=opt.warmup;
    AaLoadedSystem sys = aaReadInputs(opt);
#if !defined(GMX5X_AA_HAS_SPARSE_EXCLUSIONS) || !GMX5X_AA_HAS_SPARSE_EXCLUSIONS
    require(!sys.nSolute || sys.exclWordsPerRow,"this build lacks the sparse solute exclusion backend");
#endif
    const int nTot = sys.nSolute + 3 * sys.nWaters;
    const int ndof = 3*sys.nSolute - int(sys.constraints.size()) + 6*sys.nWaters - (md.stopCM ? 3 : 0);
    require(ndof>0,"invalid degrees of freedom");
    aaPrepareStart(sys,opt,ndof);
    const double initialBox[3]={sys.box.box.x,sys.box.box.y,sys.box.box.z};
    const auto grid=aaSelectPmeGrid(initialBox,md.fourierSpacing,md.mesh,
                                    opt.smooth ? AaPmeGridRule::Smooth : AaPmeGridRule::Stock);
    sys.params.pmeNx=grid.nx;
    sys.params.pmeNy=grid.ny;
    sys.params.pmeNz=grid.nz;
    if (opt.checkOnly)
    {
        std::printf("{\"status\":\"OK\",\"mode\":\"%s\",\"natoms\":%d,\"n_solute\":%d,\"n_waters\":%d,"
                    "\"ndof\":%d,\"constraints\":%zu,\"nsteps\":%lld,\"dt\":%.9g,\"npme\":%d,"
                    "\"lincs_order\":%d,\"lincs_iter\":%d,\"rcoulomb\":%.9g,\"rvdw\":%.9g,\"nstlist\":%d,\"grid\":[%d,%d,%d],"
                    "\"nsttcouple\":%d,\"nstpcouple\":%d,\"nstenergy\":%d,\"nstcalcenergy\":%d,\"nstlog\":%d,\"nstcomm\":%d,"
                    "\"hmr\":%s,\"mO\":%.9g,\"mH\":%.9g,\"mH_solute\":%.9g,\"vrescale\":%s,\"crescale\":%s}\n",
                    mode.c_str(),nTot,sys.nSolute,sys.nWaters,ndof,sys.constraints.size(),(long long)nsteps,
                    md.dt,opt.npme,md.lincsOrder,md.lincsIter,md.rcoulomb,md.rvdw,nstlist,grid.nx,grid.ny,grid.nz,
                    nsttcouple,nstpcouple,nstenergy,nstcalcenergy,nstlog,nstcomm,
                    (sys.params.mH>=2 || sys.hydrogenMass>=2)?"true":"false",
                    double(sys.params.mO),double(sys.params.mH),double(sys.hydrogenMass),
                    md.vrescale?"true":"false",md.crescale?"true":"false");
        return 0;
    }

    require(!outDir.empty(),"empty output directory");
    std::filesystem::create_directories(outDir);
    checkpoint::WriterLock outLock(outDir+"/.aa.lock");
    std::vector<float> x0Bitwise,v0Bitwise;
    if (mode=="g0")
    {
        aaFrameVectors(sys,x0Bitwise,v0Bitwise);
        aaToInputOrder(sys,x0Bitwise);
        aaToInputOrder(sys,v0Bitwise);
    }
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
    fcfg.npme = opt.npme;
    const int pruneStr=listCheckStride(fcfg,opt);
    const int shdRebuildStr=fcfg.waterMode==WaterNbMode::ShdHalf ? shdCadence.rebuildStride : 0;
    require(fcfg.listCfg.rInnerOO<=fcfg.listCfg.rOuterOO,"inner list is larger than outer list");
    require(GMX5X_AA_HAS_SHD_HALF || fcfg.waterMode!=WaterNbMode::ShdHalf,"SHD half-list was not built");
    require(GMX5X_AA_HAS_PME_GENERAL || fcfg.pmeMode!=PmeMode::General,"general PME was not built");
    CUDA_CHK(cudaSetDevice(0));
    aaResolveOneChain(fcfg,0);
    if (opt.single || !fcfg.overlapExplicit) fcfg.overlap=false;
    if (!fcfg.overlap || opt.npme>1) fcfg.overlapSolute=false;
    const bool plainZeroWaterNb = (plainBlock == 0) || (fcfg.waterMode != WaterNbMode::Full && fcfg.waterMode != WaterNbMode::CellSlot);
    cudaDeviceProp prop{};
    CUDA_CHK(cudaGetDeviceProperties(&prop, 0));
    const int sm = prop.major*10+prop.minor;
    const bool resuming = !opt.cpi.empty();
    auto spec = aaCheckpointSpec(sys,opt,sm);
    checkpoint::Snapshot saved;
    checkpoint::Outputs outputs;
    auto& paths=outputs.files;
    if (mode!="bench" && mode!="g0")
    {
        paths[0].path=outDir+"/energies.csv";
        if (trrEvery || md.nstvout || md.nstfout) paths[1].path=outDir+"/traj.trr";
        if (sys.nSolute && solTrrEvery) paths[2].path=outDir+"/solute.trr";
        if (opt.allXtcEvery) paths[4].path=outDir+"/traj.xtc";
    }
    if (sys.nSolute && solXtcEvery && mode!="g0") paths[3].path=outDir+"/solute.xtc";
    std::unique_ptr<checkpoint::WriterLock> stateLock;
    if (opt.checkpoint)
    {
        const auto statePath = std::filesystem::weakly_canonical(opt.cpo);
        for (const auto& file:paths)
            require(file.path.empty() || std::filesystem::weakly_canonical(file.path)!=statePath,
                    "checkpoint and trajectory paths must be distinct");
        stateLock=std::make_unique<checkpoint::WriterLock>(opt.cpo+".lock");
        checkpoint::checkDestination(opt.cpi,opt.cpo);
        if (resuming)
        {
            saved=checkpoint::read(opt.cpi,spec);
            const bool alreadyDone=saved.header.complete && saved.header.step==nsteps;
            outputs.verify(saved.header.outputs,alreadyDone);
            if (alreadyDone)
            {
                checkpoint::verifySummary(saved,outDir+"/run_summary.json",mode);
                std::printf("AA-V2 already complete at step %lld, checkpoint and outputs verified\n",(long long)nsteps);
                return 0;
            }
            aaSetFrame(sys,saved.x,saved.v,saved.header.box,false);
        }
        else
        {
            for (const auto& file:paths)
                require(file.path.empty() || !std::filesystem::exists(file.path),
                        "refusing to overwrite existing output without checkpoint: "+file.path);
        }
    }
    const int64_t startStep=resuming?saved.header.step:0;
    const bool extend=resuming && saved.header.complete;
    std::printf("AA-V2 start=%lld npme=%d dt=%g grid=%dx%dx%d HMR=%d mH=%.9g mO=%.9g graph=%d auto_one_chain=%d\n",
                (long long)startStep,opt.npme,md.dt,grid.nx,grid.ny,grid.nz,spec.hmr,
                double(sys.params.mH),double(sys.params.mO),int(!opt.noGraph),int(fcfg.oneChainAuto));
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
    cudaEvent_t evPlainFork{}, evPlainJoin{};
    if (fcfg.overlap)
    {
        CUDA_CHK(cudaStreamCreateWithFlags(&sPme, cudaStreamNonBlocking));
        CUDA_CHK(cudaEventCreateWithFlags(&evPlainFork, cudaEventDisableTiming));
        CUDA_CHK(cudaEventCreateWithFlags(&evPlainJoin, cudaEventDisableTiming));
    }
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
    // The finite-state check reads these rows before the first PME step.
    CUDA_CHK(cudaMemsetAsync(W.fPmeO, 0, wBytes, sMain));
    CUDA_CHK(cudaMemsetAsync(W.fPmeH1, 0, wBytes, sMain));
    CUDA_CHK(cudaMemsetAsync(W.fPmeH2, 0, wBytes, sMain));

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
        CUDA_CHK(cudaMemset(S.fPme, 0, sBytes));

        excl.nSolute     = S.nSolute;
        excl.wordsPerRow = sys.exclWordsPerRow;
        CUDA_CHK(cudaMalloc(&excl.d_mask, sys.solExclMask.size() * sizeof(uint32_t)));
        CUDA_CHK(cudaMemcpy(excl.d_mask, sys.solExclMask.data(), sys.solExclMask.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

#if GMX5X_AA_HAS_HARM_IMPROPER
        B.nHarmImps = int(sys.harmImps.size());
        if (B.nHarmImps)
        {
            const size_t bytes = sys.harmImps.size()*sizeof(AaHarmImproper);
            CUDA_CHK(cudaMalloc(&B.d_harmImps,bytes));
            CUDA_CHK(cudaMemcpy(B.d_harmImps,sys.harmImps.data(),bytes,cudaMemcpyHostToDevice));
        }
#endif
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
    if (!forceEng.init(W.nWaters, S.nSolute, sys.params, fcfg, sMain, sPme, 0, &sys.box))
    {
        std::fprintf(stderr, "AaForceEngine::init failed!\n");
        return 1;
    }

    const bool enableAudit = (mode != "bench" && mode != "md");
    AaAuditWorkspace auditWs{};
    if (enableAudit && !allocateAuditWorkspace(auditWs, W.nWaters, S.nSolute))
    {
        std::fprintf(stderr, "allocateAuditWorkspace failed!\n");
        return 1;
    }

    // A conditional SHD rebuild can permute water slots between scheduled
    // rebuilds. Read the actual device-maintained list references for the
    // displacement audit. Only auditWs owns its allocations and counters.
    auto auditRefs=auditWs;
#if GMX5X_AA_HAS_SHD_HALF
    if (enableAudit && fcfg.waterMode==WaterNbMode::ShdHalf)
    {
        auditRefs.d_refWO_outer=forceEng.shdWs.d_refWO_outer;
        auditRefs.d_refWO_inner=forceEng.shdWs.d_refWO_inner;
        auditRefs.d_refSol_outer=forceEng.shdWs.d_refSol_outer;
        require(auditRefs.d_refWO_outer && auditRefs.d_refWO_inner && (!S.nSolute || auditRefs.d_refSol_outer),
                "missing SHD displacement audit references");
    }
#endif

    AaMdConfig mcfg{};
    mcfg.dt       = md.dt;
    mcfg.nPme     = opt.npme;
    mcfg.initStep = 0;
    mcfg.nsteps   = nsteps;
    mcfg.vrescale = md.vrescale;
    mcfg.refT     = md.refT;
    mcfg.tauT     = md.tauT;
    mcfg.nrdf     = double(ndof);
    mcfg.ldSeed   = md.ldSeed;
    mcfg.crescale = md.crescale;
    mcfg.tauP     = md.tauP;
    mcfg.compress = md.compressibility;
    mcfg.refP     = md.refP;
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
    mcfg.sched.useStopCM     = md.stopCM;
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
        integ.initSolute(sys.constraints, sys.solMass, md.lincsOrder, md.lincsIter, float(md.lincsWarnAngle), sMain);
    }
    if (resuming)
        CUDA_CHK(cudaMemcpyAsync(integ.state(),&saved.state,sizeof(saved.state),cudaMemcpyHostToDevice,sMain));
    else
        integ.initialKinetic(sMain);
    CUDA_CHK(cudaDeviceSynchronize());

    if (mode == "g0")
    {
        // Exact G0 + G0-L + G0-U: step 0 forces/energies/virials/lists + real GPU list audit -> update -> TRR frame 1!
        forceEng.rebuildLists(W, S, d_box, d_acc, 0);
        launchAuditSnapshotOuter(W, S, auditWs, sMain);
        launchAuditBoundaryCheck(forceEng, W, S, d_box, auditRefs, d_acc, true, sMain);
        CUDA_CHK(cudaMemsetAsync(d_acc, 0, offsetof(AaAccumulators, overflowFlags), sMain));
        forceEng.computeForces(W, S, B, excl, d_box, true, d_acc, false, false);
        CUDA_CHK(cudaGetLastError());
        CUDA_CHK(cudaStreamSynchronize(sMain));

        AaAccumulators initialAcc{};
        CUDA_CHK(cudaMemcpy(&initialAcc,d_acc,sizeof(initialAcc),cudaMemcpyDeviceToHost));
        require(!initialAcc.overflowFlags,"invalid G0 force or list overflow before host export");
        std::vector<float> f0_32;
        std::vector<double> f0_64;
        downloadCanonicalState(W, S, nullptr, nullptr, &f0_32, &f0_64);
        aaToInputOrder(sys,f0_32);
        aaToInputOrder(sys,f0_64);
        {
            std::ofstream ff(outDir + "/g0_forces.f64", std::ios::binary);
            if (!ff) { std::fprintf(stderr, "Cannot write %s/g0_forces.f64\n", outDir.c_str()); return 1; }
            ff.write(reinterpret_cast<const char*>(f0_64.data()), std::streamsize(f0_64.size() * sizeof(double)));
        }
        dumpG0Lists(sys, outDir + "/g0_list", W, S, forceEng, d_box);

        // Step-0 update (produces x(dt), v(dt/2) after COM removal, and AaEnergyRecord for step 0)
        integ.enqueueStep(sMain, d_box, d_acc, integ.pmeWeight(0));
        auto recs = integ.drainEnergy(sMain);
        if (recs.empty()) { std::fprintf(stderr, "ERROR: no step-0 energy record!\n"); return 1; }

        const AaAuditReport arep = downloadAuditReport(auditWs, d_acc, sMain);
        recs[0].overflowFlags |= arep.overflowFlags;

        std::vector<float> x1, v1;
        downloadCanonicalState(W, S, &x1, &v1, nullptr, nullptr);
        const double step0Rmsd = computeSoluteConstrRmsd(sys, x1, sys.box);

        aaToInputOrder(sys,x1);
        aaToInputOrder(sys,v1);
        // Write 2-frame float32 TRR via VERA's atomic TrrWriter (frame 0: EXACT bitwise input x0/v0 + f0; frame 1: x1/v1)
        const float boxF[3] = {sys.box.box.x, sys.box.box.y, sys.box.box.z};
        {
            TrrWriter tw(outDir + "/g0_step01.trr");
            tw.writeFrameRect(0, 0.0, boxF, nTot, x0Bitwise.data(), v0Bitwise.data(), f0_32.data());
            tw.writeFrameRect(1, mcfg.dt, boxF, nTot, x1.data(), v1.data(), nullptr);
            tw.commit();
        }
        writeG0Json(outDir + "/g0_step0.json", sys, forceEng.cfg, recs[0], thermoParams, ndof,
                    arep, true, opt, step0Rmsd);

        const AaThermoRow d0 = aaThermoRow(recs[0], thermoParams);
        std::printf("G0 STEP0 COMPLETE: Potential=%.6f  T=%.6f K  P=%.4f bar  Density=%.4f  rmsd=%.3e  missed=%d  dup=%d  coreV=%d  cwarn=%d  ovf=%d\n",
                    d0.potential, d0.temperature, d0.pressure, d0.density, step0Rmsd,
                    arep.missedPairs, arep.dupPairs, arep.coreViolations, arep.constraintWarnings, recs[0].overflowFlags);
        if (recs[0].overflowFlags || arep.constraintWarnings || arep.dupPairs || arep.missedPairs
            || arep.coreViolations || !std::isfinite(d0.potential) || !std::isfinite(step0Rmsd)) return 3;
    }
    else
    {
        // Warm the sort/scan kernels outside capture. All device storage has
        // a stable address for the lifetime of all graph executions.
        forceEng.rebuildLists(W,S,d_box,d_acc,startStep);
        CUDA_CHK(cudaStreamSynchronize(sMain));

        std::ofstream csv;
        std::unique_ptr<TrrWriter> trrOut, solTrrOut;
        std::unique_ptr<AaXtcWriter> solXtcOut, allXtcOut;
        AaXtcStager solXtcStg{};
        int64_t xtcSlotStep[2] = {-1, -1};
        int xtcCurSlot = 0;
        if (resuming) outputs.rollback(saved.header.outputs);
        if (!paths[0].path.empty())
        {
            csv.exceptions(std::ios::failbit | std::ios::badbit);
            csv.open(paths[0].path,resuming?std::ios::app:std::ios::trunc);
            if (!resuming) csv << aaThermoCsvHeader() << "\n";
        }
        if (!paths[1].path.empty()) trrOut=std::make_unique<TrrWriter>(paths[1].path,resuming,opt.checkpoint);
        if (!paths[2].path.empty()) solTrrOut=std::make_unique<TrrWriter>(paths[2].path,resuming,opt.checkpoint);
        if (!paths[3].path.empty())
        {
            solXtcOut=std::make_unique<AaXtcWriter>(paths[3].path,S.nSolute,float(md.xtcPrecision),resuming);
            solXtcStg.init(S.nSolute,2);
        }
        if (!paths[4].path.empty())
            allXtcOut=std::make_unique<AaXtcWriter>(paths[4].path,nTot,float(md.xtcPrecision),resuming);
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

        // A complete checkpoint already owns the endpoint frame. Repeating
        // the kick for a longer run must not append that frame a second time.
        auto priorFrame = [&](int64_t s) { return extend && s==startStep; };
        auto hostOutput = [&](int64_t s) {
            if (priorFrame(s)) return false;
            return (trrOut && (aaDue(s,trrEvery) || aaDue(s,md.nstvout) || aaDue(s,md.nstfout))) ||
                   (allXtcOut && aaDue(s,opt.allXtcEvery)) || (solTrrOut && aaDue(s,solTrrEvery)) ||
                   (!spotSteps.empty() && spotSteps.count(s));
        };
        auto dumpStepOutputs = [&](int64_t s,bool isSpot) {
            CUDA_CHK(cudaStreamSynchronize(sMain));
            AaBoxState hBox{};
            CUDA_CHK(cudaMemcpy(&hBox,d_box,sizeof(hBox),cudaMemcpyDeviceToHost));
            const float bF[3]={hBox.box.x,hBox.box.y,hBox.box.z};
            const bool tx=trrOut && aaDue(s,trrEvery), tv=trrOut && aaDue(s,md.nstvout);
            const bool tf=trrOut && aaDue(s,md.nstfout);
            std::vector<float> xS,vS,fS32;
            std::vector<double> fS64;
            downloadCanonicalState(W,S,&xS,(isSpot || tv)?&vS:nullptr,(isSpot || tf)?&fS32:nullptr,
                                   isSpot?&fS64:nullptr);
            if (solTrrOut && aaDue(s,solTrrEvery))
                solTrrOut->writeFrameRect(s,double(s)*md.dt,bF,S.nSolute,xS.data());
            aaToInputOrder(sys,xS);
            aaToInputOrder(sys,vS);
            aaToInputOrder(sys,fS32);
            aaToInputOrder(sys,fS64);
            if (tx || tv || tf) trrOut->writeFrameRect(s,double(s)*md.dt,bF,nTot,tx?xS.data():nullptr,
                                                       tv?vS.data():nullptr,tf?fS32.data():nullptr);
            if (allXtcOut && aaDue(s,opt.allXtcEvery))
                allXtcOut->writeFrame(s,aaXtcTime(0.0,s,md.dt),bF[0],bF[1],bF[2],xS.data());
            if (isSpot)
            {
                AaAccumulators spotAcc{};
                CUDA_CHK(cudaMemcpy(&spotAcc,d_acc,sizeof(spotAcc),cudaMemcpyDeviceToHost));
                require(!spotAcc.overflowFlags,"invalid spot force or list overflow before host export");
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
                dumpG0Lists(sys, sp + "_list", W, S, forceEng, d_box, false); // L3 checks active inner (+core) list only!
                const AaAuditReport srep = enableAudit ? downloadAuditReport(auditWs, d_acc, sMain) : AaAuditReport{};
                AaAccumulators hAcc{};
                CUDA_CHK(cudaMemcpy(&hAcc, d_acc, sizeof(AaAccumulators), cudaMemcpyDeviceToHost));
                AaEnergyRecord fakeRec{};
                fakeRec.step = s;
                for (int k = 0; k < kEnerCount; ++k) fakeRec.energy[k] = hAcc.energy[k];
                for (int c = 0; c < 6; ++c) { fakeRec.virialForce[c] = hAcc.virialForce[c]; fakeRec.virialPme[c] = hAcc.virialPme[c]; }
                fakeRec.box[0] = hBox.box.x; fakeRec.box[1] = hBox.box.y; fakeRec.box[2] = hBox.box.z;
                fakeRec.overflowFlags = hAcc.overflowFlags | srep.overflowFlags;
                writeG0Json(sp + ".json", sys, forceEng.cfg, fakeRec, thermoParams, ndof, srep, false, opt);
            }
        };

        int maxOverflow=0;
        AaAuditReport finalRep{};
        auto drain = [&]() {
            for (const auto& rec:integ.drainEnergy(sMain))
            {
                maxOverflow|=rec.overflowFlags;
                auto valid = [&](double x) { if (!std::isfinite(x)) maxOverflow|=kFlagNonFinite; };
                for (int k=0;k<kEnerCount;++k) valid(rec.energy[k]);
                for (int k=0;k<6;++k)
                {
                    valid(rec.ekinh[k]);valid(rec.ekinhOld[k]);valid(rec.virialForce[k]);
                    valid(rec.virialPme[k]);valid(rec.virialConstraint[k]);
                }
                for (int k=0;k<3;++k) valid(rec.box[k]);
                valid(rec.thermIntegral);valid(rec.barosIntegral);
                if (csv.is_open() && !priorFrame(rec.step))
                    csv << aaThermoCsvLine(aaThermoRow(rec,thermoParams)) << "\n";
            }
        };
        auto verifyState = [&]() {
            launchCheckFiniteState(W,S,d_box,d_acc,sMain);
            CUDA_CHK(cudaStreamSynchronize(sMain));
            if (enableAudit)
                finalRep=downloadAuditReport(auditWs,d_acc,sMain);
            else
            {
                AaAccumulators h{};
                CUDA_CHK(cudaMemcpy(&h,d_acc,sizeof(h),cudaMemcpyDeviceToHost));
                finalRep.overflowFlags=h.overflowFlags;
                finalRep.constraintWarnings=h.constraintWarnings;
            }
            maxOverflow|=finalRep.overflowFlags;
            return maxOverflow==0 && finalRep.constraintWarnings==0 && finalRep.missedPairs==0 &&
                   finalRep.dupPairs==0 && finalRep.coreViolations==0;
        };
        auto flushOutputs = [&]() {
            if (csv.is_open()) csv.flush();
            if (trrOut) trrOut->flush();
            if (solTrrOut) solTrrOut->flush();
            if (solXtcOut)
            {
                drainXtcSlot(xtcCurSlot);
                drainXtcSlot(xtcCurSlot^1);
                solXtcOut->flush();
            }
            if (allXtcOut) allXtcOut->flush();
        };
        auto captureState = [&](int64_t s) {
            saved.header=spec;
            saved.summaryDigest={};
            saved.header.step=s;
            AaBoxState box{};
            CUDA_CHK(cudaMemcpy(&box,d_box,sizeof(box),cudaMemcpyDeviceToHost));
            saved.header.box[0]=box.box.x;
            saved.header.box[1]=box.box.y;
            saved.header.box[2]=box.box.z;
            CUDA_CHK(cudaMemcpy(&saved.state,integ.state(),sizeof(saved.state),cudaMemcpyDeviceToHost));
            downloadCanonicalState(W,S,&saved.x,&saved.v,nullptr,nullptr);
            checkpoint::validate(saved);
        };
        auto publishState = [&](const std::string* summary=nullptr) {
            if (summary) checkpoint::bindSummary(saved,*summary);
            else flushOutputs();
            saved.header.outputs=outputs.save();
            checkpoint::syncParent(paths[0].path);
            checkpoint::write(opt.cpo,saved);
            std::fprintf(stderr,"AA-V2 checkpoint step=%lld complete=%d sm=%d signal=%d\n",
                         (long long)saved.header.step,saved.header.complete,sm,int(aaStop));
        };

        const auto& flags=integ.flags();
        auto enqueueOne = [&](int64_t s,bool output) {
            const int pos=int(s%nstlist);
            const bool isSpot=output && spotSteps.count(s)>0;
            if (pos==0 || s==startStep)
            {
                // Check the previous step against the old references before
                // the mandatory sort. Its prune propagates kFlagListStale.
                // A fresh or resumed first step has no preceding interval.
                if (shdRebuildStr && s!=startStep) forceEng.checkSkin(W,S,d_box);
                forceEng.rebuildLists(W,S,d_box,d_acc);
                if (enableAudit && !shdRebuildStr) launchAuditSnapshotOuter(W,S,auditWs,sMain);
            }
#if GMX5X_AA_HAS_SHD_HALF
            else if (fcfg.waterMode==WaterNbMode::ShdHalf)
            {
                // The conditional branches read the check results on-device.
                // A full rebuild clears the prune flag before prune examines it.
                if (shdCadence.check(pos))
                {
                    forceEng.checkSkin(W,S,d_box);
                    if (shdCadence.rebuild(pos))
                        forceEng.rebuildLists(W,S,d_box,d_acc,-1,true);
                    forceEng.pruneLists(W,d_box,d_acc,-1,true);
                }
            }
#endif
            else if (aaDue(pos,pruneStr))
            {
                forceEng.pruneLists(W,d_box,d_acc);
                if (enableAudit) launchAuditSnapshotInner(W,auditWs,sMain);
            }
            const bool last=pos==nstlist-1 || s==nsteps;
            // The exhaustive reference scan is quadratic. Above 100k atoms
            // only sample the terminal configuration in audit modes.
            if (enableAudit && (s==nsteps || isSpot || (nTot<=100000 && (last || aaDue(pos+1,pruneStr)))))
                launchAuditBoundaryCheck(forceEng,W,S,d_box,auditRefs,d_acc,last || aaDue(pos+1,shdRebuildStr),sMain);
            const bool cev=flags[size_t(s)].calcVir!=0 || isSpot;
            const bool doPme=integ.pmeNeeded(s) || isSpot || (output && aaDue(s,md.nstfout));
            if (cev) CUDA_CHK(cudaMemsetAsync(d_acc,0,offsetof(AaAccumulators,overflowFlags),sMain));
            // A plain step without output ends in one launch, which gathers the mesh forces itself.
            const AaMeshView mesh=forceEng.finishMesh();
            const bool joint=mesh.d_pot && usePlainStep && plainBlock!=0 && !output && !cev && integ.plainStepTogetherOk(s);
            forceEng.computeForces(W,S,B,excl,d_box,cev,d_acc,false,false,doPme,!joint);
            if (output) dumpStepOutputs(s,isSpot);
            if (joint)
                integ.enqueueStepPlainTogether(sMain,d_box,d_acc,mesh,plainZeroWaterNb,integ.pmeWeight(s));
            else if (usePlainStep)
                integ.enqueueStepAuto(sMain,d_box,d_acc,s,plainZeroWaterNb,plainBlock,plainAuxStream,evPlainFork,evPlainJoin);
            else
                integ.enqueueStep(sMain,d_box,d_acc,integ.pmeWeight(s));
            // A refused launch only sets this error. In a graph, its kernel
            // would be missing from every replay.
            CUDA_CHK(cudaGetLastError());
        };

        const int64_t totalEpochs=nsteps/nstlist;
        if (mode=="bench" && warmupEpochs>=totalEpochs) warmupEpochs=int(totalEpochs/5);
        const int64_t timedStartStep=mode=="bench"?int64_t(warmupEpochs)*nstlist:startStep;
        const AaGraphPlan plan{startStep,nsteps,timedStartStep,opt.checkpoint?opt.checkpointEvery:0,
                               nstlist,solXtcOut?solXtcEvery:0,usePlainStep};
        std::map<AaGraphKey,cudaGraphExec_t> graphCache;
        auto captureGraph = [&](int64_t s,int len) {
            cudaGraph_t graph{};
            cudaGraphExec_t exec{};
            CUDA_CHK(cudaStreamBeginCapture(sMain,cudaStreamCaptureModeThreadLocal));
            for (int i=0;i<len;++i) enqueueOne(s+i,false);
            CUDA_CHK(cudaStreamEndCapture(sMain,&graph));
            // One chain has one root and one edge less than nodes. This also
            // covers streams that cuFFT may use internally.
            size_t nodes=0,edges=0,roots=0;
            CUDA_CHK(cudaGraphGetNodes(graph,nullptr,&nodes));
#if CUDART_VERSION >= 13000
            CUDA_CHK(cudaGraphGetEdges(graph,nullptr,nullptr,nullptr,&edges));
#else
            CUDA_CHK(cudaGraphGetEdges(graph,nullptr,nullptr,&edges));
#endif
            CUDA_CHK(cudaGraphGetRootNodes(graph,nullptr,&roots));
            const bool chain=roots==1 && edges+1==nodes;
            if (graphCache.empty())
                std::printf("AA-V2 graph nodes=%zu edges=%zu roots=%zu one_chain=%d\n",nodes,edges,roots,int(chain));
            require(chain || fcfg.overlap,"captured graph is not one chain");
#if CUDART_VERSION >= 12000
            CUDA_CHK(cudaGraphInstantiate(&exec,graph,0));
#else
            CUDA_CHK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
#endif
            CUDA_CHK(cudaGraphDestroy(graph));
            return exec;
        };
        auto getGraph = [&](int64_t s,int len) {
            return aaCachedGraph(graphCache,plan.key(integ,s,len,shdRebuildStr!=0),
                                 [&]{return captureGraph(s,len);});
        };
        // Bench arms use an explicit timing reset. Instantiate before either
        // leg starts and charge all subsequent launches, output and syncs.
        if (!opt.noGraph && mode=="bench")
        {
            for (int64_t s=startStep;s<nsteps && graphCache.size()<kAaGraphLimit;)
            {
                const int n=plan.length(s,hostOutput);
                if (n>0) getGraph(s,n);
                s+=std::max(1,n);
            }
        }
        if (opt.checkpoint && !resuming)
        {
            require(verifyState(),"invalid state before first checkpoint");
            captureState(0);
            publishState();
        }
        auto wallT0=std::chrono::steady_clock::now();
        int64_t s=startStep,lastDrain=startStep,replays=0,graphSteps=0,capacitySteps=0;
        bool runFailed=false, preempted=false;
        while (s<nsteps)
        {
            if (aaStop && opt.checkpoint)
            {
                drain();
                if (!verifyState()) {runFailed=true;break;}
                if (!(extend && s==startStep)) { captureState(s);publishState(); }
                preempted=true;
                break;
            }
            if (s==timedStartStep)
            {
                CUDA_CHK(cudaStreamSynchronize(sMain));
                wallT0=std::chrono::steady_clock::now();
            }
            if (solXtcOut && aaDue(s,solXtcEvery) && !priorFrame(s)) enqueueXtcAtStep(s);
            const int len=opt.noGraph ? 0 : plan.length(s,hostOutput);
            if (len>0)
            {
                if (const auto exec=getGraph(s,len))
                {
                    CUDA_CHK(cudaGraphLaunch(exec,sMain));
                    graphSteps+=len;
                    ++replays;
                }
                else
                {
                    // Same calls and chunk boundaries as capture, without
                    // allocating another executable or evicting one in use.
                    for (int i=0;i<len;++i) enqueueOne(s+i,false);
                    capacitySteps+=len;
                }
                s+=len;
            }
            else
            {
                enqueueOne(s,hostOutput(s));
                ++s;
            }
            const bool periodic=opt.checkpoint && aaDue(s,opt.checkpointEvery) && s<nsteps;
            if (periodic || s-lastDrain>=2048)
            {
                drain();
                lastDrain=s;
                if (!verifyState()) { runFailed=true;break; }
                if (periodic) {captureState(s);publishState();}
            }
        }
        if (!preempted)
        {
            drain();
            if (!runFailed && mode!="bench" && verifyState())
            {
                // The endpoint energy record needs the step-N forces and the
                // new half-step kinetic energy. Save the restart state BEFORE
                // this look-ahead kick to resume at precisely N, never N+1.
                if (opt.checkpoint) captureState(s);
                if (solXtcOut && aaDue(s,solXtcEvery) && !priorFrame(s)) enqueueXtcAtStep(s);
                enqueueOne(s,hostOutput(s));
                drain();
            }
            runFailed=!verifyState() || runFailed;
        }
        flushOutputs();
        if (csv.is_open()) csv.close();
        if (trrOut) trrOut->commit();
        if (solTrrOut) solTrrOut->commit();
        if (solXtcOut) {solXtcOut->close();solXtcStg.destroy();}
        if (allXtcOut) allXtcOut->close();
        CUDA_CHK(cudaStreamSynchronize(sMain));
        const double wallSec=std::chrono::duration<double>(std::chrono::steady_clock::now()-wallT0).count();
        const int64_t measSteps=s-timedStartStep;
        const double usPerStep=measSteps>0?wallSec*1.e6/double(measSteps):0;
        const double nsPerDay=wallSec>0?double(measSteps)*md.dt*86.4/wallSec:0;
        if (preempted)
        {
            std::fprintf(stderr,"AA-V2 safe boundary at %lld, exiting 99\n",(long long)s);
            return 99;
        }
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
            std::ostringstream sf;
            sf.exceptions(std::ios::failbit | std::ios::badbit);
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
               << "  \"lincs_order\": " << md.lincsOrder << ", \"lincs_iter\": " << md.lincsIter << ",\n"
               << "  \"grid\": [" << grid.nx << "," << grid.ny << "," << grid.nz << "],\n"
               << "  \"npme\": " << opt.npme << ", \"hmr\": " << (spec.hmr?"true":"false")
               << ", \"mO\": " << sys.params.mO << ", \"mH\": " << sys.params.mH << ", \"sm\": " << sm << ",\n"
               << "  \"resume_step\": " << startStep << ", \"checkpoint\": " << (opt.checkpoint?"true":"false")
               << ", \"graph_steps\": " << graphSteps << ", \"graph_replays\": " << replays << ",\n"
               << "  \"auto_one_chain\": " << (fcfg.oneChainAuto?"true":"false") << ",\n"
               << "  \"ndof\": " << ndof << ", \"natoms\": " << nTot << ", \"dt\": " << mcfg.dt << ",\n"
               << "  \"nsteps\": " << nsteps << ", \"meas_steps\": " << measSteps << ",\n"
               << "  \"nstlist\": " << nstlist << ", \"prune_stride\": " << pruneStr << ",\n"
               << "  \"shd_conditional_rebuild_stride\": " << shdRebuildStr << ",\n"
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
            if (capacitySteps)
                sf << "  \"graph_capacity_fallback_steps\": " << capacitySteps << ",\n";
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
            const auto summary=sf.str();
            checkpoint::atomicReplace(outDir+"/run_summary.json",[&](auto put) {
                put(summary.data(),summary.size());
            });
            if (!runFailed && opt.checkpoint) publishState(&summary);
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
#if GMX5X_AA_HAS_HARM_IMPROPER
        if (B.d_harmImps) cudaFree(B.d_harmImps);
#endif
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
    if (evPlainFork) cudaEventDestroy(evPlainFork);
    if (evPlainJoin) cudaEventDestroy(evPlainJoin);
    cudaStreamDestroy(sMain);
    if (sPme) cudaStreamDestroy(sPme);
    return 0;
}
catch (const std::exception& e)
{
    std::fprintf(stderr,"AA-V2 refused: %s\n",e.what());
    return 2;
}
