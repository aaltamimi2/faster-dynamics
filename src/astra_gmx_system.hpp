// GROMACS main 05a553da8a, single PP rank, real=float, orthorhombic PBC.
#ifndef GMX5X_ASTRA_GMX_SYSTEM_HPP
#define GMX5X_ASTRA_GMX_SYSTEM_HPP
#include "astra_system.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include "gromacs/mdtypes/interaction_const.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/md_enums.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/topology/topology.h"

namespace gmx5x
{
inline HostSystem importSystem(const gmx_mtop_t& top, const t_state& state,
                               const interaction_const_t& ic, const t_inputrec& ir)
{
    auto require = [](bool ok, const char* msg) { if (!ok) throw std::invalid_argument(msg); };
    const int n = top.natoms;
    require(sizeof(real)==4 && n>0 && static_cast<int>(state.x.size())==n
            && static_cast<int>(state.v.size())==n, "Expected a complete single-precision state");
    require(!top.bIntermolecularInteractions && top.intermolecularExclusionGroup.empty(),
            "Intermolecular exclusions or bonds unsupported");
    HostSystem s;
    const bool pme=ic.coulomb.type==CoulombInteractionType::Pme;
    require(ic.vdw.modifier==InteractionModifiers::PotShift && ic.vdw.cutoff==ic.coulomb.cutoff
            && (pme || ic.coulomb.type==CoulombInteractionType::RF),
            "Unexpected electrostatics or modifier");
    if(pme)
    {
#ifdef GMX5X_EWALD
        require(ir.coulombtype==ic.coulomb.type && ir.ewald_geometry==EwaldGeometry::ThreeD
                && ir.epsilon_surface==0 && ir.pme_order==4 && ir.ewald_rtol==1.e-5F
                && ir.rcoulomb==ic.coulomb.cutoff && ic.coulomb.modifier==InteractionModifiers::PotShift,
                "Unsupported PME convention");
        s.epsfac=ic.coulomb.epsfac;
        s.rcStock=ic.coulomb.cutoff;
        s.betaStock=ic.coulomb.ewaldCoeff;
        s.shiftStock=ic.coulomb.ewaldShift;
        s.charge.reserve(n);
#else
        throw std::invalid_argument("PME support not compiled");
#endif
    }
    s.lincsOrder=ir.nProjOrder; s.lincsIter=ir.nLincsIter; s.lincsWarnAngle=ir.LincsWarnAngle;
    s.rvdw=ic.vdw.cutoff;
    s.dispShift=ic.vdw.dispersionShift.cpot;
    s.repShift=ic.vdw.repulsionShift.cpot;
    for (int d=0; d<3; ++d)
    {
        require(state.box[d][d]>0 && std::isfinite(state.box[d][d])
                && state.box[d][(d+1)%3]==0 && state.box[d][(d+2)%3]==0,
                "Need a finite, orthorhombic periodic box");
        s.box[d] = state.box[d][d];
    }
    const auto& ff = top.ffparams;
    s.nTypes = ff.atnr;
    require(ff.reppow==12 && s.nTypes>0 && s.nTypes<=4096
            && static_cast<int>(ff.iparams.size())>=s.nTypes*s.nTypes, "Unexpected LJ table size");
    for (int k=0; k<s.nTypes*s.nTypes; ++k)
    {
        require(ff.functype[k]==InteractionFunction::LennardJonesShortRange, "Expected LJ short range");
        const auto& param = ff.iparams[k].lj;
        require(std::isfinite(param.c6) && std::isfinite(param.c12), "Nonfinite LJ parameter");
        s.lj.push_back({6.0f*param.c6, 12.0f*param.c12});
    }
    s.x.reserve(n); s.v.reserve(n); s.exclStart.reserve(n+1); s.tcGroup.reserve(n); s.mass.reserve(n);
    const auto& tc = top.groups.groupNumbers[SimulationAtomGroupType::TemperatureCoupling];
    require(tc.empty() || static_cast<int>(tc.size())==n, "Invalid temperature coupling groups");
    s.exclStart.push_back(0);
    for (const auto& block : top.molblock)
    {
        const auto& type = top.moltype.at(block.type);
        const int count = type.atoms.nr;
        require(count>0 && type.excls.ssize()==count, "Inconsistent exclusions in molecule type");
        if (count==1 && block.nmol > n/3)
            s.waterType = type.atoms.atom[0].type;
        for (int m=0; m<block.nmol; ++m)
        {
            const int base = s.size();
            for (int j=0; j<count; ++j)
            {
                const auto& atom = type.atoms.atom[j];
                const int i = base+j;
                require(i<n && atom.type<s.nTypes && atom.typeB==atom.type && atom.qB==atom.q
                        && std::isfinite(atom.q) && (pme || atom.q==0),
                        "Expected invariant charges and LJ types, with zero charge for RF");
                if(pme) s.charge.push_back(atom.q);
                require(atom.m>=0 && atom.m==atom.mB && std::isfinite(atom.m), "Invalid atom mass");
                const auto& x = state.x[i];
                const auto& v = state.v[i];
                s.x.push_back({x[0], x[1], x[2], atom.type});
                s.v.push_back({v[0], v[1], v[2], atom.m>0 ? 1.0f/atom.m : 0.0f});
                s.tcGroup.push_back(tc.empty() ? 0 : tc[i]);
                s.mass.push_back(atom.m);
                for (int k : type.excls[j])
                {
                    require(k>=0 && k<count, "Invalid exclusion index");
                    if (k!=j)
                        s.exclAtoms.push_back(base+k);
                }
                auto begin = s.exclAtoms.begin()+s.exclStart.back();
                std::sort(begin, s.exclAtoms.end());
                s.exclAtoms.erase(std::unique(begin, s.exclAtoms.end()), s.exclAtoms.end());
                s.exclStart.push_back(static_cast<int>(s.exclAtoms.size()));
            }
        }
    }
    require(s.size()==n, "Missing molecule block");
    s.qAllZero=!pme;
    for (int f=0; f<static_cast<int>(InteractionFunction::Count); ++f)
    {
        const auto ft=static_cast<InteractionFunction>(f);
        const auto& info=interaction_function[ft];
        int base=0;
        for (const auto& block : top.molblock)
        {
            const auto& type=top.moltype.at(block.type);
            const auto& list=type.ilist[ft].iatoms;
            if (list.empty()) { base+=block.nmol*type.atoms.nr; continue; }
            const int width=info.nratoms+1;
            require(width>=2 && width<=5 && list.size()%width==0 && info.nrfpA>=0 && info.nrfpA<=8,
                    "Unsupported interaction record");
            for (int m=0;m<block.nmol;++m)
            {
                for (std::size_t off=0;off<list.size();off+=width)
                {
                    CgInteraction b{};
                    b.ftype=f; b.typeIndex=list[off]; b.nAtoms=info.nratoms; b.nParams=info.nrfpA;
                    require(std::strlen(info.name)<sizeof(b.name), "Invalid function name");
                    std::strcpy(b.name,info.name);
                    for (int k=0;k<b.nAtoms;++k)
                    {
                        require(list[off+k+1]>=0 && list[off+k+1]<type.atoms.nr, "Bad interaction atom");
                        b.atoms[k]=base+list[off+k+1];
                    }
                    require(ff.functype.at(b.typeIndex)==ft, "Interaction type mismatch");
                    const auto& p=ff.iparams.at(b.typeIndex);
                    std::memcpy(b.p,&p,sizeof(float)*b.nParams);
                    if (ft==InteractionFunction::ProperDihedrals ||
                        ft==InteractionFunction::PeriodicImproperDihedrals)
                    {
                        b.nParams=3;
                        b.p[0]=p.pdihs.phiA; b.p[1]=p.pdihs.cpA; b.p[2]=float(p.pdihs.mult);
                    }
                    s.bonded.push_back(b);
                }
                base+=type.atoms.nr;
            }
        }
        require(base==n, "Bonded expansion omitted atoms");
    }
    for (int i=0; i<n; ++i)
        for (int k=s.exclStart[i]; k<s.exclStart[i+1]; ++k)
        {
            const int j=s.exclAtoms[k];
            require(std::binary_search(s.exclAtoms.begin()+s.exclStart[j],
                                       s.exclAtoms.begin()+s.exclStart[j+1], i),
                    "Asymmetric exclusion graph");
        }
    if(pme) (void)s.compactCharges();
    return s;
}
} // namespace gmx5x
#endif
