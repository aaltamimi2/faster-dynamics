// Host interchange between the GROMACS topology adapter, CUDA kernels and
// standalone correctness/performance tests. Never a replacement for a TPR.
#ifndef GMX5X_ASTRA_SYSTEM_HPP
#define GMX5X_ASTRA_SYSTEM_HPP
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gmx5x
{
struct alignas(16) PositionType
{
    float x, y, z;
    int type;
};
struct alignas(16) VelocityInvMass
{
    float x, y, z, invMass;
};
struct alignas(8) LjCoefficients
{
    float c6x6, c12x12; // GROMACS nbfp format, row-major, type_i * nTypes + type_j
};
static_assert(sizeof(PositionType)==16 && sizeof(VelocityInvMass)==16 && sizeof(LjCoefficients)==8);
static_assert(sizeof(int)==4 && sizeof(double)==8);

struct CgInteraction
{
    int   ftype, typeIndex, nAtoms, nParams;
    char  name[24]; // interaction_function[ftype].name
    int   atoms[4]; // zero-based original indices
    float p[8];     // native A-state order, angle units as in TPR, mult converted to float
};
static_assert(sizeof(CgInteraction)==88);

struct HostSystem
{
    int nTypes = 0;
    int waterType = -1;
    bool qAllZero = false;
    int lincsOrder = 0, lincsIter = 0;
    float lincsWarnAngle = 0;
    float rvdw = 0, dispShift = 0, repShift = 0;
    std::vector<CgInteraction> bonded;
    std::array<double, 3> box{};
    std::vector<PositionType> x;
    std::vector<VelocityInvMass> v;
    std::vector<LjCoefficients> lj;
    std::vector<int> exclStart, exclAtoms; // symmetric original order, sorted, no self entries
    std::vector<unsigned char> tcGroup;
    std::vector<float> mass;
    // Charged fixtures carry the unmodified topology charges and the exact
    // constants used by the stock PME initialization. Neutral CGL4 fixtures
    // keep their original layout and have an empty charge vector.
    std::vector<float> charge;
    double epsfac=0, betaStock=0, rcStock=0, shiftStock=0;
    int size() const { return static_cast<int>(x.size()); }

    struct ChargeTable
    {
        std::vector<int> orig, start, excluded;
        std::vector<float> q;
        double sumQ2=0;
    };

    ChargeTable compactCharges() const
    {
        if(qAllZero || charge.size()!=x.size() || !(epsfac>0 && betaStock>0 && rcStock>0)
           || !std::isfinite(epsfac+betaStock+rcStock+shiftStock) || shiftStock<0
           || exclStart.size()!=x.size()+1 || exclStart.front()!=0
           || exclStart.back()!=static_cast<int>(exclAtoms.size()))
            throw std::invalid_argument("Incomplete electrostatic parameters");
        ChargeTable result;
        double net=0;
        std::vector<int> compressed(size(),-1);
        for(int i=0;i<size();++i)
        {
            if(exclStart[i]>exclStart[i+1] || !std::isfinite(charge[i]))
                throw std::invalid_argument("Corrupt charge or exclusion offset");
            const double q=charge[i];
            if(q==0) continue;
            compressed[i]=static_cast<int>(result.orig.size());
            result.orig.push_back(i);
            result.q.push_back(charge[i]);
            net+=q;
            result.sumQ2+=q*q;
        }
        if(result.orig.empty() || std::abs(net)>=1.e-5)
            throw std::invalid_argument("Sparse Ewald needs a neutral set of nonzero point charges");
        result.start.push_back(0);
        for(const int i:result.orig)
        {
            int prev=-1;
            for(int j=exclStart[i];j<exclStart[i+1];++j)
            {
                const int atom=exclAtoms[j];
                if(atom==i || atom<=prev || atom>=size())
                    throw std::invalid_argument("Invalid charged exclusion row");
                prev=atom;
                if(compressed[atom]>=0) result.excluded.push_back(compressed[atom]);
            }
            result.start.push_back(static_cast<int>(result.excluded.size()));
        }
        for(int i=0;i<static_cast<int>(result.orig.size());++i)
            for(int k=result.start[i];k<result.start[i+1];++k)
            {
                const int j=result.excluded[k];
                if(!std::binary_search(result.excluded.begin()+result.start[j],
                                       result.excluded.begin()+result.start[j+1],i))
                    throw std::invalid_argument("Asymmetric charged exclusion");
            }
        return result;
    }

    // Compact native-endian test fixture. Fail closed on mismatched layouts.
    void save(const std::string& name) const
    {
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(name, std::ios::binary | std::ios::trunc);
        if(qAllZero && !charge.empty()) throw std::invalid_argument("Unexpected charges in CGL4");
        if(!qAllZero) (void)compactCharges();
        int header[9] = { qAllZero ? 0x43474c34 : 0x43474c35, size(), nTypes, waterType, static_cast<int>(exclAtoms.size()),
                          int(qAllZero), static_cast<int>(bonded.size()), lincsOrder, lincsIter };
        const std::array<float,4> ljOptions{rvdw,dispShift,repShift,lincsWarnAngle};
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
        auto write = [&out](const auto& data) {
            if (!data.empty())
                out.write(reinterpret_cast<const char*>(data.data()), sizeof(*data.data()) * data.size());
        };
        write(ljOptions); write(bonded); write(box); write(x); write(v); write(lj); write(exclStart); write(exclAtoms); write(tcGroup); write(mass);
        if(!qAllZero)
        {
            write(std::array<double,4>{epsfac,betaStock,rcStock,shiftStock});
            write(charge);
        }
        out.close();
    }
    static HostSystem load(const std::string& name)
    {
        std::ifstream in;
        in.exceptions(std::ios::badbit | std::ios::failbit);
        in.open(name, std::ios::binary);
        int h[9];
        in.read(reinterpret_cast<char*>(h), sizeof(h));
        const bool ionic=h[0]==0x43474c35 && h[5]==0;
        if ((!ionic && (h[0]!=0x43474c34 || h[5]!=1)) || h[1]<1 || h[1]>1000000 || h[2]<1 || h[2]>4096
            || h[3]<-1 || h[3]>=h[2] || h[4]<0 || h[4]>64*h[1] || h[6]<0 || h[6]>64*h[1])
            throw std::runtime_error("Invalid CG list fixture header");
        HostSystem s;
        s.nTypes = h[2];
        s.waterType = h[3];
        s.x.resize(h[1]); s.v.resize(h[1]); s.lj.resize(h[2]*h[2]);
        s.exclStart.resize(h[1]+1); s.exclAtoms.resize(h[4]); s.tcGroup.resize(h[1]); s.mass.resize(h[1]);
        auto read = [&in](auto& v) {
            if (!v.empty())
                in.read(reinterpret_cast<char*>(v.data()), sizeof(*v.data()) * v.size());
        };
        std::array<float,4> ljOptions{};
        read(ljOptions);
        s.qAllZero=!ionic;
        s.lincsOrder=h[7]; s.lincsIter=h[8]; s.lincsWarnAngle=ljOptions[3];
        s.rvdw=ljOptions[0]; s.dispShift=ljOptions[1]; s.repShift=ljOptions[2];
        s.bonded.resize(h[6]); read(s.bonded);
        for (auto& b : s.bonded)
        {
            if (b.nAtoms<=0 || b.nAtoms>4 || b.nParams<0 || b.nParams>8 || b.name[23]!=0)
                throw std::runtime_error("Invalid bonded fixture metadata");
            for (int j=0; j<b.nAtoms; ++j)
                if (b.atoms[j]<0 || b.atoms[j]>=s.size())
                    throw std::runtime_error("Invalid bonded fixture index");
        }
        read(s.box); read(s.x); read(s.v); read(s.lj); read(s.exclStart); read(s.exclAtoms); read(s.tcGroup); read(s.mass);
        if(ionic)
        {
            std::array<double,4> c{};
            read(c);
            s.epsfac=c[0]; s.betaStock=c[1]; s.rcStock=c[2]; s.shiftStock=c[3];
            s.charge.resize(s.size());
            read(s.charge);
            (void)s.compactCharges();
        }
        if (in.peek()!=std::char_traits<char>::eof() || s.exclStart[0]!=0 || s.exclStart.back()!=h[4])
            throw std::runtime_error("Invalid CG list fixture length");
        for (int i=0; i<s.size(); ++i)
            if (s.exclStart[i] > s.exclStart[i+1] || s.x[i].type < 0 || s.x[i].type >= s.nTypes)
                throw std::runtime_error("Invalid CG fixture offset or type");
        for (int j : s.exclAtoms)
            if (j<0 || j>=s.size())
                throw std::runtime_error("Invalid CG fixture exclusion");
        return s;
    }
};
} // namespace gmx5x
#endif
