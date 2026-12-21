// Clean C++17 loader for AA DDAO (SURF74__q0__pH4p8) atomtypes.itp, solute .itp, and solvated .gro.
// Owned by NOVA (0.5). Used by aa_standalone_bench.cu and $0 offline host parity tests.
#ifndef GMX5X_AA_GRO_TOP_LOADER_HPP
#define GMX5X_AA_GRO_TOP_LOADER_HPP

#include "aa_types.cuh"
#include "aa_bonded.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gmx5x
{
namespace aa
{

struct AaAtomTypeDef
{
    std::string name;
    double      sigma;
    double      epsilon;
};

struct AaHBondConstraint
{
    int   i, j;
    float r0;
};

struct AaLoadedSystem
{
    AaPhysicsParams           params{};
    AaBoxState                box{};
    int                       nSolute = 0;
    int                       nWaters = 0;
    // Solute host arrays
    std::vector<float4>       solXQ;
    std::vector<float4>       solVM;
    std::vector<float>        solMass; // Exact float32 solute masses (TPR order 0..nSolute-1)
    std::vector<int>          solType;
    std::vector<float>        c6Table;
    std::vector<float>        c12Table;
    std::vector<uint32_t>     solExclMask;
    int                       exclWordsPerRow = 0;
    // Bonded & constraints
    std::vector<AaHarmBond>        bonds;       // Heavy-atom harmonic bonds (12 in DDAO)
    std::vector<AaHBondConstraint> constraints; // X-H constraints for LINCS (22 in DDAO)
    std::vector<AaHarmAngle>       angles;      // 64 in DDAO
    std::vector<AaPeriodicDih>     dihedrals;   // 96 propers + 1 improper in DDAO
    std::vector<AaPair14>          pairs14;     // 89 in DDAO
    // Water host arrays
    std::vector<float4>       wO, wH1, wH2;
    std::vector<float4>       vO, vH1, vH2;
    std::vector<int>          waterOrigIdx;
    // Metadata
    std::vector<std::string>  typeNames;
    double                    totalCharge = 0.0;
    double                    sumSoluteQ2 = 0.0;
};

inline std::string stripItpComment(const std::string& line)
{
    const auto pos = line.find(';');
    std::string s = (pos == std::string::npos) ? line : line.substr(0, pos);
    const auto b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    const auto e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

inline AaLoadedSystem loadAaDdaoSystem(
    const std::string& atomtypesPath,
    const std::string& soluteItpPath,
    const std::string& groPath,
    bool               waterOnly = false,
    double             fudgeLJ   = 0.5,
    double             fudgeQQ   = 0.833333)
{
    AaLoadedSystem sys{};

    // 1. Parse atomtypes.itp
    std::vector<AaAtomTypeDef> types;
    std::map<std::string, int> typeIdx;
    {
        std::ifstream fh(atomtypesPath);
        if (!fh) throw std::runtime_error("Cannot open atomtypes.itp: " + atomtypesPath);
        std::string line, sec;
        while (std::getline(fh, line))
        {
            const std::string s = stripItpComment(line);
            if (s.empty()) continue;
            if (s.front() == '[')
            {
                const auto r = s.find(']');
                sec = stripItpComment(s.substr(1, r - 1));
                continue;
            }
            if (sec == "atomtypes")
            {
                std::istringstream iss(s);
                std::string name, btype, ptype;
                double mass = 0, q = 0, sig = 0, eps = 0;
                if (iss >> name >> btype >> mass >> q >> ptype >> sig >> eps)
                {
                    typeIdx[name] = int(types.size());
                    types.push_back(AaAtomTypeDef{name, sig, eps});
                    sys.typeNames.push_back(name);
                }
            }
        }
    }
    const int nTypes = int(types.size());
    if (nTypes == 0 || !typeIdx.count("OW"))
    {
        throw std::runtime_error("atomtypes.itp missing OW or empty");
    }
    const int owIdx = typeIdx.at("OW");

    // Lorentz-Berthelot comb-rule 2: sigma_ij = 0.5*(sig_i + sig_j), eps_ij = sqrt(eps_i * eps_j)
    sys.c6Table.assign(size_t(nTypes * nTypes), 0.0f);
    sys.c12Table.assign(size_t(nTypes * nTypes), 0.0f);
    for (int i = 0; i < nTypes; ++i)
    {
        for (int j = 0; j < nTypes; ++j)
        {
            const double sig  = 0.5 * (types[i].sigma + types[j].sigma);
            const double eps  = std::sqrt(types[i].epsilon * types[j].epsilon);
            const double sig6 = std::pow(sig, 6);
            sys.c6Table[i * nTypes + j]  = float(4.0 * eps * sig6);
            sys.c12Table[i * nTypes + j] = float(4.0 * eps * sig6 * sig6);
        }
    }

    // 2. Parse solute .itp
    struct RawAtom { int type; double q, mass; std::string atomName; };
    std::vector<RawAtom> solAtoms;
    std::vector<std::pair<int, int>> allBonds;
    int nrexcl = 3;
    if (!waterOnly)
    {
        std::ifstream fh(soluteItpPath);
        if (!fh) throw std::runtime_error("Cannot open solute itp: " + soluteItpPath);
        std::string line, sec;
        int dihSectionCount = 0;
        while (std::getline(fh, line))
        {
            const std::string s = stripItpComment(line);
            if (s.empty()) continue;
            if (s.front() == '[')
            {
                const auto r = s.find(']');
                sec = stripItpComment(s.substr(1, r - 1));
                if (sec == "dihedrals") ++dihSectionCount;
                continue;
            }
            std::istringstream iss(s);
            if (sec == "moleculetype")
            {
                std::string mname;
                int nr = 3;
                if (iss >> mname >> nr) nrexcl = nr;
            }
            else if (sec == "atoms")
            {
                int nr = 0, resi = 0, cgnr = 0;
                std::string tname, res, aname;
                double q = 0.0, mass = 0.0;
                if (iss >> nr >> tname >> resi >> res >> aname >> cgnr >> q >> mass)
                {
                    if (!typeIdx.count(tname))
                        throw std::runtime_error("Unknown solute atomtype: " + tname);
                    solAtoms.push_back(RawAtom{typeIdx.at(tname), q, mass, aname});
                }
            }
            else if (sec == "bonds")
            {
                int ai = 0, aj = 0, fn = 0;
                double r0 = 0.0, kb = 0.0;
                if (iss >> ai >> aj >> fn >> r0 >> kb)
                {
                    --ai; --aj;
                    allBonds.push_back({ai, aj});
                    const bool isH = (solAtoms[ai].mass < 2.0 || solAtoms[aj].mass < 2.0);
                    if (isH)
                        sys.constraints.push_back(AaHBondConstraint{ai, aj, float(r0)});
                    else
                        sys.bonds.push_back(AaHarmBond{ai, aj, float(r0), float(kb)});
                }
            }
            else if (sec == "pairs")
            {
                int ai = 0, aj = 0, fn = 0;
                if (iss >> ai >> aj >> fn)
                {
                    --ai; --aj;
                    const int ti = solAtoms[ai].type;
                    const int tj = solAtoms[aj].type;
                    const double c6  = double(sys.c6Table[ti * nTypes + tj]);
                    const double c12 = double(sys.c12Table[ti * nTypes + tj]);
                    const double qq  = fudgeQQ * kOne4PiEps0 * solAtoms[ai].q * solAtoms[aj].q;
                    sys.pairs14.push_back(AaPair14{ai, aj, float(fudgeLJ * c6), float(fudgeLJ * c12), float(qq)});
                }
            }
            else if (sec == "angles")
            {
                int ai = 0, aj = 0, ak = 0, fn = 0;
                double thDeg = 0.0, kt = 0.0;
                if (iss >> ai >> aj >> ak >> fn >> thDeg >> kt)
                {
                    sys.angles.push_back(AaHarmAngle{ai - 1, aj - 1, ak - 1, float(thDeg * kPi / 180.0), float(kt)});
                }
            }
            else if (sec == "dihedrals")
            {
                int ai = 0, aj = 0, ak = 0, al = 0, fn = 0, mult = 0;
                double phaseDeg = 0.0, kd = 0.0;
                if (iss >> ai >> aj >> ak >> al >> fn >> phaseDeg >> kd >> mult)
                {
                    const int isImp = (fn == 4) ? 1 : 0;
                    sys.dihedrals.push_back(AaPeriodicDih{
                        ai - 1, aj - 1, ak - 1, al - 1,
                        float(phaseDeg * kPi / 180.0), float(kd), mult, isImp});
                }
            }
        }
    }

    sys.nSolute = int(solAtoms.size());
    sys.solType.resize(sys.nSolute);
    sys.solXQ.resize(sys.nSolute);
    sys.solVM.resize(sys.nSolute);
    sys.solMass.resize(sys.nSolute);
    for (int i = 0; i < sys.nSolute; ++i)
    {
        sys.solType[i]  = solAtoms[i].type;
        sys.solMass[i]  = float(solAtoms[i].mass);
        sys.totalCharge += solAtoms[i].q;
        sys.sumSoluteQ2 += solAtoms[i].q * solAtoms[i].q;
    }

    // Build solute nrexcl=3 exclusion bitmask via BFS over bonded graph
    sys.exclWordsPerRow = (sys.nSolute + 31) / 32;
    sys.solExclMask.assign(size_t(sys.nSolute * sys.exclWordsPerRow), 0U);
    if (sys.nSolute > 0)
    {
        std::vector<std::vector<int>> adj(sys.nSolute);
        for (const auto& e : allBonds)
        {
            adj[e.first].push_back(e.second);
            adj[e.second].push_back(e.first);
        }
        for (int src = 0; src < sys.nSolute; ++src)
        {
            std::vector<int> dist(sys.nSolute, -1);
            std::queue<int> q;
            dist[src] = 0;
            q.push(src);
            while (!q.empty())
            {
                const int u = q.front();
                q.pop();
                if (dist[u] >= nrexcl) continue;
                for (int v : adj[u])
                {
                    if (dist[v] < 0)
                    {
                        dist[v] = dist[u] + 1;
                        q.push(v);
                    }
                }
            }
            for (int j = 0; j < sys.nSolute; ++j)
            {
                if (dist[j] >= 0 && dist[j] <= nrexcl)
                {
                    sys.solExclMask[src * sys.exclWordsPerRow + (j >> 5)] |= (1U << (j & 31));
                }
            }
        }
    }

    // 3. Parse .gro coordinates & velocities (handles glued atomname+atomnr at cols 10..20!)
    {
        std::ifstream fh(groPath);
        if (!fh) throw std::runtime_error("Cannot open .gro: " + groPath);
        std::string title, nLine;
        std::getline(fh, title);
        std::getline(fh, nLine);
        const int nTot = std::stoi(nLine);

        std::vector<float3> pos(nTot), vel(nTot, make_float3(0.0f, 0.0f, 0.0f));
        int nReadSoluteFromGro = 0;
        for (int i = 0; i < nTot; ++i)
        {
            std::string line;
            if (!std::getline(fh, line) || line.size() < 44)
                throw std::runtime_error("Malformed .gro line at atom " + std::to_string(i));
            const std::string resName = line.substr(5, 5);
            if (resName.find("SOL") == std::string::npos && resName.find("WAT") == std::string::npos)
                ++nReadSoluteFromGro;
            // Fixed-column slice after col 20 safely parses coordinates + optional velocities
            std::istringstream iss(line.substr(20));
            float x = 0, y = 0, z = 0, vx = 0, vy = 0, vz = 0;
            if (!(iss >> x >> y >> z))
                throw std::runtime_error("Failed to parse xyz at atom " + std::to_string(i));
            pos[i] = make_float3(x, y, z);
            if (iss >> vx >> vy >> vz) vel[i] = make_float3(vx, vy, vz);
        }
        std::string boxLine;
        std::getline(fh, boxLine);
        std::istringstream bss(boxLine);
        float lx = 0, ly = 0, lz = 0;
        if (!(bss >> lx >> ly >> lz)) throw std::runtime_error("Failed to parse box line in .gro");
        sys.box = makeAaBoxState(lx, ly, lz);

        if (!waterOnly && nReadSoluteFromGro != sys.nSolute)
        {
            throw std::runtime_error("Solute count mismatch between .gro (" +
                                     std::to_string(nReadSoluteFromGro) + ") and .itp (" +
                                     std::to_string(sys.nSolute) + ")");
        }
        const int waterStartAtom = nReadSoluteFromGro;
        const int waterAtoms = nTot - waterStartAtom;
        if (waterAtoms < 0 || (waterAtoms % 3) != 0)
            throw std::runtime_error("Water atom count not divisible by 3");
        sys.nWaters = waterAtoms / 3;

        if (!waterOnly)
        {
            for (int i = 0; i < sys.nSolute; ++i)
            {
                const float mF = float(solAtoms[i].mass);
                sys.solXQ[i] = make_float4(pos[i].x, pos[i].y, pos[i].z, float(solAtoms[i].q));
                sys.solVM[i] = make_float4(vel[i].x, vel[i].y, vel[i].z, float(1.0 / double(mF)));
            }
        }
        sys.wO.resize(sys.nWaters);  sys.wH1.resize(sys.nWaters); sys.wH2.resize(sys.nWaters);
        sys.vO.resize(sys.nWaters);  sys.vH1.resize(sys.nWaters); sys.vH2.resize(sys.nWaters);
        sys.waterOrigIdx.resize(sys.nWaters);
        for (int w = 0; w < sys.nWaters; ++w)
        {
            const int b = waterStartAtom + 3 * w;
            float3 o  = pos[b + 0];
            float3 h1 = pos[b + 1];
            float3 h2 = pos[b + 2];
            // Heal any PBC-split water molecule relative to Oxygen on load
            h1.x -= std::rint((h1.x - o.x) * sys.box.invBox.x) * sys.box.box.x;
            h1.y -= std::rint((h1.y - o.y) * sys.box.invBox.y) * sys.box.box.y;
            h1.z -= std::rint((h1.z - o.z) * sys.box.invBox.z) * sys.box.box.z;
            h2.x -= std::rint((h2.x - o.x) * sys.box.invBox.x) * sys.box.box.x;
            h2.y -= std::rint((h2.y - o.y) * sys.box.invBox.y) * sys.box.box.y;
            h2.z -= std::rint((h2.z - o.z) * sys.box.invBox.z) * sys.box.box.z;
            sys.wO[w]  = make_float4(o.x,  o.y,  o.z,  0.0f);
            sys.wH1[w] = make_float4(h1.x, h1.y, h1.z, 0.0f);
            sys.wH2[w] = make_float4(h2.x, h2.y, h2.z, 0.0f);
            sys.vO[w]  = make_float4(vel[b + 0].x, vel[b + 0].y, vel[b + 0].z, 0.0f);
            sys.vH1[w] = make_float4(vel[b + 1].x, vel[b + 1].y, vel[b + 1].z, 0.0f);
            sys.vH2[w] = make_float4(vel[b + 2].x, vel[b + 2].y, vel[b + 2].z, 0.0f);
            sys.waterOrigIdx[w] = w;
        }
    }

    // 4. Populate AaPhysicsParams matching GROMACS fourierspacing=0.12 (52^3 for 6.0 nm box)
    sys.params = makeDefaultDdaoParams(
        sys.nWaters,
        sys.sumSoluteQ2,
        sys.totalCharge,
        52, 52, 52,
        0.002, 1.20, 1.00, 1.0e-5, 1.0,
        types[owIdx].sigma, types[owIdx].epsilon);
    sys.params.nAtomTypes = nTypes;
    sys.params.owTypeIdx  = owIdx;
    sys.params.fudgeLJ    = float(fudgeLJ);
    sys.params.fudgeQQ    = float(fudgeQQ);

    return sys;
}

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_GRO_TOP_LOADER_HPP
