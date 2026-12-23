// AA-V2 GROMACS input, topology expansion and GRO-to-engine permutation.
// Host C++17, also included by NVCC. An unrepresentable force is always an error.
#ifndef GMX5X_AA_GRO_TOP_LOADER_HPP
#define GMX5X_AA_GRO_TOP_LOADER_HPP

#include "aa_types.cuh"
#include "aa_bonded.cuh"
#include "aa_v2_inputs.hpp"
#include <array>
#include <queue>

namespace gmx5x { namespace aa {

static_assert(sizeof(int) == sizeof(int32_t), "AA GPU ABI needs 32-bit int");

struct AaHBondConstraint { int32_t i, j; float r0; };
struct AaLoadedSystem
{
    AaPhysicsParams params{};
    AaBoxState box{};
    int32_t nSolute = 0, nWaters = 0, exclWordsPerRow = 0;
    std::vector<float4> solXQ, solVM;
    std::vector<float> solMass, c6Table, c12Table;
    std::vector<int32_t> solType, waterOrigIdx;
    // Positive pitch means dense bit rows. With zero pitch and nonzero
    // solute count the first nSolute+1 words are absolute CSR offsets into
    // this same vector. Columns are sorted, unique global solute indices.
    std::vector<uint32_t> solExclMask;
    bool excludes(int32_t i,int32_t j) const
    {
        if (i<0 || j<0 || i>=nSolute || j>=nSolute) throw std::out_of_range("solute exclusion index");
        if (exclWordsPerRow)
            return (solExclMask[size_t(i)*size_t(exclWordsPerRow)+(size_t(j)>>5)]>>(j&31)) & 1U;
        return std::binary_search(solExclMask.begin()+solExclMask[i],
                                  solExclMask.begin()+solExclMask[i+1],uint32_t(j));
    }
    std::vector<AaHarmBond> bonds;
    std::vector<AaHBondConstraint> constraints;
    std::vector<AaHarmAngle> angles;
    std::vector<AaPeriodicDih> dihedrals;
#if defined(GMX5X_AA_HAS_HARM_IMPROPER) && GMX5X_AA_HAS_HARM_IMPROPER
    std::vector<AaHarmImproper> harmImps;
#endif
    std::vector<AaPair14> pairs14;
    std::vector<float4> wO, wH1, wH2, vO, vH1, vH2;
    std::vector<std::string> typeNames;
    double totalCharge = 0, sumSoluteQ2 = 0;
    // Coordinates/checkpoints use [solute; waters] internally. GRO/TRR/G0 use
    // the exact input molecule order, also when ions follow the solvent.
    std::vector<int32_t> inputAtom;
    std::vector<int32_t> soluteMoleculeStarts;
    std::vector<uint8_t> solHydrogen;
    bool hasVelocities = false;
    bool inputOrdered = true;
    double hydrogenMass = 0;
    float appliedHmrMass = 0; // host metadata, zero for masses supplied by the topology
};

namespace aa_input {
struct AtomType
{
    std::string name, bonded;
    int32_t atomicNumber;
    double mass, charge, sigma, epsilon;
};
struct Atom
{
    std::string name;
    int32_t type;
    double q, mass;
    bool hydrogen;
};
struct Interaction { std::string section, where; Words row; };
struct Molecule
{
    std::string name;
    int32_t depth = 0;
    std::vector<Atom> atoms;
    std::vector<Interaction> terms;
    bool rigidWater = false;
    double dOH = 0, dHH = 0;
};
using Pair = std::pair<int32_t,int32_t>;
using LJ = std::pair<double,double>;
inline Pair ordered(int32_t i, int32_t j) { return {std::min(i,j),std::max(i,j)}; }
inline LJ ljCoefficients(double sigma, double epsilon)
{
    require(sigma >= 0 && epsilon >= 0, "negative sigma/epsilon unsupported");
    const double s6 = std::pow(sigma,6);
    const double c6 = 4*epsilon*s6, c12 = c6*s6;
    require(std::isfinite(float(c6)) && std::isfinite(float(c12)), "LJ coefficient overflow");
    return {c6,c12};
}

// GROMACS toppush.cpp stores functions 1 and 9 together. A wildcard
// match chooses one block. Only its adjacent function-9 lines add terms.
inline int dihedralTableId(int fn) { return fn==9 ? 1 : fn; }
struct DihedralTable
{
    using Pattern=std::array<std::string,4>;
    struct Block { Pattern pattern; std::vector<Words> terms; };
    std::vector<Block> blocks;
    std::map<Pattern,size_t> index;

    void add(const Pattern& p,int fn,Words args)
    {
        const Pattern reverse={p[3],p[2],p[1],p[0]};
        const auto [it,inserted]=index.emplace(std::min(p,reverse),blocks.size());
        if (inserted) blocks.push_back({p,{}});
        auto& block=blocks[it->second];
        if (!inserted)
        {
            const auto same=[&](const Words& term) {
                return std::equal(term.begin(),term.end(),args.begin(),args.end(),
                    [](const auto& x,const auto& y) { return float(real(x))==float(real(y)); });
            };
            if (fn==9 && it->second+1==blocks.size() && block.pattern==p)
            {
                // Stock warns that an identical line doubles the potential.
                require(std::none_of(block.terms.begin(),block.terms.end(),same),
                        "duplicate term in dihedraltypes block");
            }
            else
            {
                // A single definition can recur across force-field files.
                require(block.terms.size()==1 && same(block.terms.front()),
                        "conflicting or noncontiguous dihedraltypes block");
                return;
            }
        }
        block.terms.push_back(std::move(args));
    }

    const std::vector<Words>& resolve(const Words& names,const std::string& molecule) const
    {
        const Block* selected=nullptr;
        int best=-1;
        for (const auto& block:blocks)
        {
            bool fwd=true,back=true;
            int score=0;
            for (size_t i=0;i<4;++i)
            {
                const auto& type=block.pattern[i];
                if (type=="X") continue;
                ++score;
                fwd=fwd && type==names[i];
                back=back && type==names[3-i];
            }
            if (score>best && (fwd || back))
            {
                selected=&block;
                best=score;
                if (score==4) break;
            }
        }
        require(selected!=nullptr,"no matching dihedraltypes for "+molecule);
        return selected->terms;
    }
};

struct Topology
{
    bool defaults = false, genPairs = true;
    double fudgeLJ = 1, fudgeQQ = 1;
    std::map<std::string,int32_t> typeIndex;
    std::vector<AtomType> types;
    std::map<std::string,Molecule> molecules;
    std::vector<std::pair<std::string,int32_t>> blocks;
    std::map<Pair,LJ> nonbond, pairtypes;
    std::map<std::string,std::vector<Words>> parameters;
    std::map<int,DihedralTable> dihedralTypes;

    int32_t type(const std::string& name) const
    {
        const auto it = typeIndex.find(name);
        require(it != typeIndex.end(),"undefined atomtype " + name);
        return it->second;
    }
    void addType(const Words& v)
    {
        const auto n = v.size();
        require(n >= 6 && n <= 8 && v[n-3]=="A", "expected particle type A in atomtypes");
        int32_t z = 0;
        std::string b = v[0];
        if (n == 8) {b=v[1]; z=integer(v[2]);}
        if (n == 7)
        {
            if (std::isdigit(static_cast<unsigned char>(v[1][0]))) z=integer(v[1]);
            else b=v[1];
        }
        require(z>=0 && z<=118,"invalid atomic number");
        const double m=real(v[n-5]), q=real(v[n-4]), s=real(v[n-2]), e=real(v[n-1]);
        require(m>=0 && s>=0 && e>=0,"negative atomtype mass or LJ parameter");
        require(typeIndex.emplace(v[0],count32(types.size())).second,"repeated atomtype " + v[0]);
        types.push_back({v[0],b,z,m,q,s,e});
    }
    void addAtom(Molecule& mol, const Words& v)
    {
        require(v.size()>=6 && v.size()<=8, "invalid atom record or perturbed atom");
        require(integer(v[0])==count32(mol.atoms.size()+1),"atom numbers must be contiguous, starting at 1");
        (void)integer(v[2]); (void)integer(v[5]);
        const auto idx = type(v[1]);
        const auto& at=types[size_t(idx)];
        const double q=v.size()>6 ? real(v[6]) : at.charge;
        const double m=v.size()>7 ? real(v[7]) : at.mass;
        require(m>0 && std::isfinite(float(1/m)), "mass must be positive");
        const auto letter=v[4].find_first_not_of("0123456789");
        const bool h=at.atomicNumber ? at.atomicNumber == 1 :
                     (letter!=std::string::npos && std::toupper(static_cast<unsigned char>(v[4][letter]))=='H');
        mol.atoms.push_back({v[4],idx,q,m,h});
    }
    void add(const std::vector<SourceLine>& lines)
    {
        std::string sec;
        Molecule* mol = nullptr;
        for (const auto& line : lines)
        {
            const auto& v=line.fields;
            try
            {
                if (v[0]=="[")
                {
                    sec=v.at(1);
                    static const std::set<std::string> valid = {
                        "defaults","atomtypes","nonbond-params","pairtypes","bondtypes","angletypes",
                        "constrainttypes","dihedraltypes","moleculetype","atoms","bonds","constraints","pairs",
                        "angles","dihedrals","exclusions","settles","system","molecules"};
                    require(valid.count(sec)!=0, "unsupported topology section [" + sec + "]");
                    if (sec=="moleculetype" || sec=="system" || sec=="molecules") mol=nullptr;
                    continue;
                }
                if (sec=="defaults")
                {
                    require(!defaults && (v.size()==5 || v.size()==3) && v[0]=="1" && v[1]=="2",
                            "expected single LJ defaults with combination rule 2");
                    require(key(v[2])=="yes" || key(v[2])=="no", "invalid gen-pairs");
                    genPairs=key(v[2])=="yes";
                    if (v.size()==5) {fudgeLJ=real(v[3]); fudgeQQ=real(v[4]);}
                    require(fudgeLJ>=0 && fudgeQQ>=0, "negative 1-4 scale");
                    defaults=true;
                }
                else if (sec=="atomtypes") addType(v);
                else if (sec=="nonbond-params" || sec=="pairtypes")
                {
                    require(v.size()==5 && v[2]=="1", "only type-1 LJ overrides are supported");
                    auto& tab=sec=="pairtypes" ? pairtypes : nonbond;
                    const auto id=ordered(type(v[0]),type(v[1]));
                    const LJ value=ljCoefficients(real(v[3]),real(v[4]));
                    const auto inserted=tab.emplace(id,value);
                    require(inserted.second || inserted.first->second == value, "ambiguous pair override");
                }
                else if (sec=="dihedraltypes")
                {
                    require(v.size()>=3,"incomplete dihedraltypes row");
                    const bool shortForm=v[2].size()==1 && std::isdigit(static_cast<unsigned char>(v[2][0]));
                    const int n=shortForm ? 2 : 4;
                    require(v.size()>size_t(n+1),"incomplete dihedraltypes parameters");
                    const int fn=integer(v[n],"dihedral function");
                    // Only harmonic impropers (2) use the two outer types.
                    // Periodic impropers (4) use the middle types like propers.
                    DihedralTable::Pattern p;
                    if (!shortForm) p={v[0],v[1],v[2],v[3]};
                    else if (fn==2) p={v[0],"X","X",v[1]};
                    else p={"X",v[0],v[1],"X"};
                    dihedralTypes[dihedralTableId(fn)].add(p,fn,Words(v.begin()+n+1,v.end()));
                }
                else if (sec=="bondtypes" || sec=="constrainttypes" || sec=="angletypes")
                    parameters[sec].push_back(v);
                else if (sec=="moleculetype")
                {
                    require(!mol && v.size()==2,"invalid moleculetype");
                    auto r=molecules.emplace(v[0],Molecule{});
                    require(r.second,"duplicate molecule " + v[0]);
                    mol=&r.first->second;
                    mol->name=v[0];
                    mol->depth=integer(v[1],"nrexcl");
                    require(mol->depth>=0 && mol->depth<=32,"invalid nrexcl");
                }
                else if (sec=="system") continue;
                else if (sec=="molecules")
                {
                    require(v.size()==2 && molecules.count(v[0]), "undefined or malformed molecule " + v[0]);
                    const auto n=integer(v[1],"molecule count");
                    require(n>=0, "negative molecule count");
                    if (n) blocks.emplace_back(v[0],n);
                }
                else
                {
                    require(mol!=nullptr,"term outside molecule");
                    if (sec=="atoms") addAtom(*mol,v);
                    else if (sec=="settles")
                    {
                        require(!mol->rigidWater && v.size()==4 && v[0]=="1" && v[1]=="1", "unsupported SETTLE");
                        mol->rigidWater=true;
                        mol->dOH=real(v[2]); mol->dHH=real(v[3]);
                    }
                    else mol->terms.push_back({sec,line.where,v});
                }
            }
            catch (const std::exception& e) {throw std::runtime_error(line.where + ": " + e.what());}
        }
    }
    std::vector<Words> resolve(const Molecule& mol,const Interaction& t,int n) const
    {
        const auto& row=t.row;
        if (row.size()>size_t(n+1)) return {Words(row.begin()+n+1,row.end())};
        const auto section=t.section.substr(0,t.section.size()-1)+"types";
        Words names;
        for (int a=0;a<n;++a)
        {
            const auto& atom=mol.atoms[size_t(integer(row[a])-1)];
            names.push_back(types[size_t(atom.type)].bonded);
        }
        if (n==4)
        {
            const auto table=dihedralTypes.find(dihedralTableId(integer(row[n],"dihedral function")));
            require(table!=dihedralTypes.end(),"no dihedraltypes for "+mol.name);
            return table->second.resolve(names,mol.name);
        }
        auto pos=parameters.find(section);
        require(pos!=parameters.end(),"no "+section+" for "+mol.name);
        std::vector<Words> found;
        for (const auto& p:pos->second)
        {
            require(p.size()>size_t(n), "invalid "+section);
            if (p[n]!=row[n]) continue;
            if (!std::equal(names.begin(),names.end(),p.begin()) &&
                !std::equal(names.rbegin(),names.rend(),p.begin())) continue;
            Words args(p.begin()+n+1,p.end());
            if (!found.empty())
            {
                require(found.front()==args, "ambiguous " + section);
                continue;
            }
            found.push_back(std::move(args));
        }
        require(!found.empty(), "no matching "+section+" for "+mol.name);
        return found;
    }
};

struct Gro
{
    std::vector<float4> x,v;
    std::vector<std::string> names;
    AaBoxState box{};
    bool velocities = false;
};
inline Gro readGro(const std::string& path)
{
    std::ifstream file(path);
    require(bool(file),"cannot read GRO " + path);
    Gro g;
    std::string s;
    require(bool(std::getline(file,s)) && bool(std::getline(file,s)), "truncated GRO header");
    const auto n=integer(trim(s),"GRO atom count");
    require(n>0 && n<=INT32_MAX/3,"invalid GRO atom count");
    size_t width=0;
    for (int32_t i=0;i<n;++i)
    {
        const std::string where=path+":"+std::to_string(i+3);
        require(bool(std::getline(file,s)) && s.size()>=20,where+" missing GRO row");
        const size_t a=s.find('.',20), b=a==std::string::npos ? a : s.find('.',a+1);
        require(a!=std::string::npos && b!=std::string::npos,where+" missing fixed precision fields");
        if (!width) width=b-a;
        require(width>=6 && width<=32 && width==b-a,where+" invalid GRO width");
        const size_t end=s.find_last_not_of(" \t\r")+1;
        require(end==20+3*width || end==20+6*width,where+" malformed GRO coordinates or partial velocity");
        const bool hasV=end==20+6*width;
        if (!i) g.velocities=hasV;
        require(g.velocities==hasV,where+" inconsistent velocity fields");
        const auto triple=[&](size_t off) {
            const auto coord=[&](size_t c) {return float(real(trim(s.substr(20+(off+c)*width,width)),where));};
            return make_float4(coord(0),coord(1),coord(2),0);
        };
        // GRO atom/residue indexes wrap at 100000. Only file order is authoritative.
        g.names.push_back(trim(s.substr(10,5)));
        g.x.push_back(triple(0)); g.v.push_back(hasV ? triple(3) : make_float4(0,0,0,0));
    }
    require(bool(std::getline(file,s)),path+" missing GRO box");
    Words b=words(s);
    require(b.size()==3 || b.size()==9, path+" invalid GRO box");
    for (size_t i=3;i<b.size();++i) require(real(b[i])==0, "triclinic GRO box unsupported");
    const float x=float(real(b[0])),y=float(real(b[1])),z=float(real(b[2]));
    require(x>0 && y>0 && z>0 && std::isfinite(x*y*z) && x*y*z>0, "invalid box volume");
    g.box=makeAaBoxState(x,y,z);
    while (std::getline(file,s)) require(trim(s).empty(),"multiple GRO frames unsupported");
    require(!file.bad(), "error reading " + path);
    return g;
}

inline int32_t index(const Molecule& m,const std::string& text)
{
    const int32_t i=integer(text);
    require(i>0 && size_t(i)<=m.atoms.size(), m.name + " atom index " + text + " out of range");
    return i-1;
}
inline void waterCheck(const Topology& top,const Molecule& m)
{
    require(m.atoms.size()==3 && m.rigidWater && std::abs(m.dOH-.09572)<1.e-6 &&
            std::abs(m.dHH-.15139)<1.e-6, m.name+" unsupported SETTLE model");
    const auto& o=m.atoms[0]; const auto& h=m.atoms[1]; const auto& j=m.atoms[2];
    require(std::abs(o.mass+2*h.mass-18.015)<.015 && o.mass>9.9 && h.mass>=.99 && h.mass<=4.04 &&
            std::abs(o.q+.834)<1.e-7 && std::abs(h.q-.417)<1.e-7 &&
            j.type==h.type && j.mass==h.mass && j.q==h.q, m.name+" expected TIP3P O,H,H masses and charges");
    const auto& oh=top.types.at(size_t(o.type));
    const auto& hh=top.types.at(size_t(h.type));
    require(oh.epsilon>0 && oh.sigma>0 && hh.epsilon==0,
            "this TIP3P force path requires O LJ and zero H-site LJ");
    for (const auto& x:top.nonbond)
        require((x.first.first!=h.type && x.first.second!=h.type) || (x.second.first==0 && x.second.second==0),
                "water H LJ override is not supported");
    std::set<Pair> excluded;
    for (const auto& t : m.terms)
    {
        require(t.section=="exclusions" && t.row.size()>=2, t.where+" extra TIP3P term");
        const int i=index(m,t.row[0]);
        for (size_t k=1;k<t.row.size();++k) excluded.insert(ordered(i,index(m,t.row[k])));
    }
    for (const Pair& p : {Pair{0,1}, Pair{0,2}, Pair{1,2}})
        require(excluded.count(p)!=0, m.name+" requires explicit TIP3P exclusions");
}
inline void makeLJ(AaLoadedSystem& sys,const Topology& top)
{
    const auto n=top.types.size();
    require(n>0 && n<=8192, "invalid LJ type table size");
    const size_t len=product(n,n);
    sys.c6Table.resize(len); sys.c12Table.resize(len);
    for (size_t i=0;i<n;++i)
    {
        const auto& a=top.types[i];
        sys.typeNames.push_back(a.name);
        for (size_t j=0;j<=i;++j)
        {
            const auto& b=top.types[j];
            const auto it=top.nonbond.find({int32_t(j),int32_t(i)});
            const LJ c=it==top.nonbond.end() ? ljCoefficients(.5*(a.sigma+b.sigma),std::sqrt(a.epsilon*b.epsilon)) : it->second;
            sys.c6Table[i*n+j]=sys.c6Table[j*n+i]=float(c.first);
            sys.c12Table[i*n+j]=sys.c12Table[j*n+i]=float(c.second);
        }
    }
}
inline void initExclusions(AaLoadedSystem& sys)
{
    const size_t n=size_t(sys.nSolute);
    if (n<=8192)
    {
        sys.exclWordsPerRow=count32((n+31)/32);
        sys.solExclMask.assign(product(n,size_t(sys.exclWordsPerRow)),0);
    }
    else
    {
        sys.exclWordsPerRow=0;
        sys.solExclMask.assign(n+1,0);
        sys.solExclMask[0]=uint32_t(n+1);
    }
}

// For constraints=h-bonds, grompp's topshake.cpp uses pdbio.cpp's
// is_hydrogen name rule. Chemical identity remains separate for HMR.
inline bool constraintHydrogen(const std::string& name)
{
    return !name.empty() && (name[0]=='H' ||
            (name.size()>1 && name[0]>='0' && name[0]<='9' && name[1]=='H'));
}

inline void addMoleculeTerms(AaLoadedSystem& sys,const Topology& top,const Molecule& m,int32_t base,const AaMdp& md)
{
    const size_t n=m.atoms.size();
    std::vector<std::vector<int32_t>> adj(n);
    const size_t pitch=size_t(sys.exclWordsPerRow);
    // Only buffer the current molecule. Every copy is emitted once, even
    // when solvent and ion blocks are interleaved in [ molecules ].
    std::vector<std::vector<uint32_t>> columns(pitch ? 0 : n);
    auto exclude=[&](int i,int j) {
        const uint32_t col=uint32_t(base+j);
        if (pitch)
            sys.solExclMask[size_t(base+i)*pitch+(size_t(col)>>5)] |= uint32_t(1) << (col&31);
        else
            columns[size_t(i)].push_back(col);
    };
    std::set<Pair> bonded,paired;
    for (const auto& t : m.terms)
    {
        try
        {
            const auto& r=t.row;
            if (t.section=="exclusions")
            {
                require(r.size()>=2,"empty exclusion");
                const int i=index(m,r[0]);
                for (size_t k=1;k<r.size();++k)
                {
                    const int j=index(m,r[k]);
                    exclude(i,j);exclude(j,i);
                }
                continue;
            }
            const int na=t.section=="dihedrals" ? 4 : (t.section=="angles" ? 3 : 2);
            require(r.size()>=size_t(na+1),"incomplete "+t.section);
            int local[4]={};
            for (int a=0;a<na;++a)
            {
                local[a]=index(m,r[a]);
                for (int b=0;b<a;++b) require(local[a]!=local[b],"duplicate interaction atom");
            }
            const int ai=local[0],aj=local[1];
            const int i=base+ai, j=base+aj, k=base+local[2], l=base+local[3];
            const auto& u=m.atoms[ai]; const auto& v=m.atoms[aj];
            const int fn=integer(r[na],"function");
            if (t.section=="pairs")
            {
                require(fn==1 && (r.size()==3 || r.size()==5),"unsupported pair function");
                require(paired.emplace(ordered(ai,aj)).second,"repeated pair");
                LJ c;
                auto it=top.pairtypes.find(ordered(u.type,v.type));
                if (r.size()==5) c=ljCoefficients(real(r[3]),real(r[4]));
                else if (it!=top.pairtypes.end()) c=it->second;
                else
                {
                    require(top.genPairs, "missing pairtypes with gen-pairs=no");
                    const size_t p=size_t(u.type)*top.types.size()+size_t(v.type);
                    c={top.fudgeLJ*sys.c6Table[p], top.fudgeLJ*sys.c12Table[p]};
                }
                const double qq=top.fudgeQQ*kOne4PiEps0*u.q*v.q;
                require(std::isfinite(float(qq)) && std::isfinite(float(c.first)) && std::isfinite(float(c.second)),
                        "non-finite 1-4 coefficient");
                sys.pairs14.push_back({i,j,float(c.first),float(c.second),float(qq)});
                continue;
            }
            for (const auto& a:top.resolve(m,t,na))
            {
                if (t.section=="bonds" || t.section=="constraints")
                {
                    const bool cons=t.section=="constraints";
                    require((cons ? (fn==1 || fn==2) : fn==1) && a.size()==size_t(cons ? 1 : 2),
                            "unsupported bond or constraint function");
                    require(bonded.emplace(ordered(ai,aj)).second,"repeated bond or constraint");
                    if (fn==1) {adj[ai].push_back(aj);adj[aj].push_back(ai);}
                    const double d=real(a[0]), force=cons ? 0 : real(a[1]);
                    require(d>0 && force>=0,"invalid bond length or force");
                    if (cons || md.constraints=="all-bonds" ||
                        (md.constraints=="h-bonds" && (constraintHydrogen(u.name) || constraintHydrogen(v.name))))
                        sys.constraints.push_back({i,j,float(d)});
                    else sys.bonds.push_back({i,j,float(d),float(force)});
                }
                else if (t.section=="angles")
                {
                    require((fn==1 && a.size()==2) || (fn==5 && a.size()==4), "unsupported angle function");
                    const double th=real(a[0]), force=real(a[1]);
                    require(th>=0 && th<=180 && force>=0,"invalid angle");
                    sys.angles.push_back({i,j,k,float(th*kPi/180),float(force)});
                    if (fn==5) // Urey-Bradley 1-3 term is harmonic, never part of the nrexcl graph.
                    {
                        const double d=real(a[2]), k13=real(a[3]);
                        require(k13>=0 && (!k13 || d>0), "invalid Urey-Bradley term");
                        if (k13) sys.bonds.push_back({i,k,float(d),float(k13)});
                    }
                }
                else if (t.section=="dihedrals")
                {
#if defined(GMX5X_AA_HAS_HARM_IMPROPER) && GMX5X_AA_HAS_HARM_IMPROPER
                    if (fn==2 && a.size()==2)
                    {
                        sys.harmImps.push_back({i,j,k,l,float(real(a[0])*kPi/180),float(real(a[1]))});
                        continue;
                    }
#endif
                    require((fn==1 || fn==4 || fn==9) && a.size()==3, "unsupported dihedral function");
                    const int mult=integer(a[2],"dihedral multiplicity");
                    require(mult>=0 && mult<=64, "invalid dihedral multiplicity");
                    sys.dihedrals.push_back({i,j,k,l,float(real(a[0])*kPi/180),float(real(a[1])),mult,int(fn==4)});
                }
                else throw std::runtime_error("unsupported term " + t.section);
            }
        }
        catch (const std::exception& e) {throw std::runtime_error(t.where+": "+e.what());}
    }
    // Local bounded BFS. Per-root visited generation avoids O(N^2) clearing,
    // and never leaks an exclusion into the next copy of a molecule.
    std::vector<int32_t> seen(n,-1), depth(n), todo(n);
    for (int32_t i=0;i<int32_t(n);++i)
    {
        size_t last=1;
        todo[0]=i;seen[i]=i;depth[i]=0;
        for (size_t p=0;p<last;++p)
        {
            const auto u=todo[p];
            exclude(i,u);
            if (depth[u]==m.depth) continue;
            for (auto v:adj[u]) if (seen[v]!=i)
            {
                seen[v]=i;depth[v]=depth[u]+1;todo[last++]=v;
            }
        }
        if (!pitch)
        {
            auto& dst=sys.solExclMask;
            auto& row=columns[size_t(i)];
            std::sort(row.begin(),row.end());
            row.erase(std::unique(row.begin(),row.end()),row.end());
            require(dst.at(size_t(base+i))==dst.size(),"out-of-order exclusion row");
            require(row.size()<=size_t(UINT32_MAX)-dst.size(),"CSR exclusion offset overflow");
            dst.insert(dst.end(),row.begin(),row.end());
            dst[size_t(base+i)+1]=uint32_t(dst.size());
        }
    }
}
inline void heal(float4& h,const float4& o,const AaBoxState& box)
{
    h.x -= std::rint((h.x-o.x)*box.invBox.x)*box.box.x;
    h.y -= std::rint((h.y-o.y)*box.invBox.y)*box.box.y;
    h.z -= std::rint((h.z-o.z)*box.invBox.z)*box.box.z;
}
// Follow the mixed-precision grompp transfer order. SETTLE hydrogens
// each donate their increment from the oxygen, even in a water-only box.
inline float repartition(Topology& top,const AaMdp& md)
{
    if (md.massRepartitionFactor==1 && !md.requestHmr) return 0;
    std::set<std::string> used;
    float light=std::numeric_limits<float>::max();
    bool already=false;
    for (const auto& block:top.blocks)
    {
        used.insert(block.first);
        for (const auto& a:top.molecules.at(block.first).atoms)
        {
            light=std::min(light,float(a.mass));
            if (a.hydrogen && a.mass>=2) already=true;
        }
    }
    if (already)
    {
        require(md.massRepartitionFactor==1,"cannot repartition an already modified topology");
        return 0; // explicit HMR, preserve the exact input masses
    }
    const float target=light*(md.massRepartitionFactor>1 ? float(md.massRepartitionFactor) : 3.f);
    for (const auto& name:used)
    {
        auto& m=top.molecules.at(name);
        if (m.rigidWater) waterCheck(top,m);
        std::vector<int32_t> partner(m.atoms.size(),-1);
        if (m.rigidWater) {partner[1]=0;partner[2]=0;}
        for (const auto& t:m.terms)
        {
            if (t.section!="bonds" && t.section!="constraints") continue;
            require(t.row.size()>=3,"invalid HMR bond");
            if (t.row[2]!="1") continue;
            int i=index(m,t.row[0]), j=index(m,t.row[1]);
            partner[i]=partner[i]==-1 ? j : -2;
            partner[j]=partner[j]==-1 ? i : -2;
        }
        for (size_t i=0;i<m.atoms.size();++i)
        {
            auto& a=m.atoms[i];
            if (float(a.mass)>=target) continue;
            require(a.hydrogen && partner[i]>=0, name+" requires one parent per light hydrogen");
            auto& heavy=m.atoms[size_t(partner[i])];
            const float delta=target-float(a.mass);
            const float after=float(heavy.mass)-delta;
            require(!heavy.hydrogen && after>=target,name+" HMR would overdraw parent mass");
            a.mass=target;heavy.mass=after;
        }
    }
    return target;
}

inline AaLoadedSystem expandSystem(Topology& top,const Gro& gro,const AaMdp& md, size_t skip=0)
{
    AaLoadedSystem sys;
    sys.appliedHmrMass=repartition(top,md);
    sys.box=gro.box;
    sys.hasVelocities=gro.velocities;
    require(top.defaults && !top.blocks.empty(),"missing [ defaults ] or [ molecules ]");
    require(skip<=gro.x.size(),"invalid solute prefix");
    const size_t n=gro.x.size()-skip;
    size_t nSol=0, nWater=0;
    const Molecule* water=nullptr;
    for (const auto& b:top.blocks)
    {
        const Molecule& mol=top.molecules.at(b.first);
        require(!mol.atoms.empty(),"molecule has no atoms: "+b.first);
        const auto count=product(size_t(b.second),mol.atoms.size());
        require(count<=n && nSol+3*nWater<=n-count,"topology atom count exceeds GRO");
        if (mol.rigidWater)
        {
            waterCheck(top,mol);
            if (water)
            {
                for (size_t j=0;j<3;++j)
                {
                    const auto& a=water->atoms[j]; const auto& v=mol.atoms[j];
                    require(a.mass==v.mass && a.q==v.q && a.type==v.type && water->dOH==mol.dOH && water->dHH==mol.dHH,
                            "incompatible SETTLE water types");
                }
            }
            water=&mol;
            nWater+=size_t(b.second);
        }
        else nSol+=count;
    }
    require(nSol+3*nWater==n,"topology/GRO atom count mismatch");
    require(water && nWater,"the AA engine requires rigid TIP3P water");
    sys.nSolute=count32(nSol); sys.nWaters=count32(nWater);
    makeLJ(sys,top);
    sys.inputAtom.resize(n);
    initExclusions(sys);
    size_t pos=0;
    for (const auto& block:top.blocks)
    {
        const Molecule& mol=top.molecules.at(block.first);
        for (int32_t rep=0;rep<block.second;++rep)
        {
            const size_t p=skip+pos;
            const size_t off=mol.rigidWater ? nSol+3*sys.wO.size() : sys.solXQ.size();
            for (size_t j=0;j<mol.atoms.size();++j)
            {
                require(gro.names[p+j]==mol.atoms[j].name.substr(0,5),
                        "GRO atom "+std::to_string(p+j+1)+" name "+gro.names[p+j]+" differs from "+mol.atoms[j].name);
                sys.inputAtom[off+j]=count32(pos+j);
            }
            sys.inputOrdered=sys.inputOrdered && (off==pos);
            pos+=mol.atoms.size();
            if (mol.rigidWater)
            {
                const auto& o=gro.x[p];
                float4 h1=gro.x[p+1],h2=gro.x[p+2];
                heal(h1,o,sys.box);heal(h2,o,sys.box);
                sys.waterOrigIdx.push_back(count32(sys.wO.size()));
                sys.wO.push_back(o);sys.wH1.push_back(h1);sys.wH2.push_back(h2);
                sys.vO.push_back(gro.v[p]);sys.vH1.push_back(gro.v[p+1]);sys.vH2.push_back(gro.v[p+2]);
                continue;
            }
            sys.soluteMoleculeStarts.push_back(count32(off));
            for (size_t j=0;j<mol.atoms.size();++j)
            {
                const auto& a=mol.atoms[j];
                auto x=gro.x[p+j]; auto v=gro.v[p+j];
                x.w=float(a.q);v.w=float(1.0/double(float(a.mass)));
                sys.solType.push_back(a.type);sys.solMass.push_back(float(a.mass));
                sys.solXQ.push_back(x);sys.solVM.push_back(v);
                sys.solHydrogen.push_back(uint8_t(a.hydrogen));
                sys.totalCharge+=a.q;sys.sumSoluteQ2+=a.q*a.q;
            }
            addMoleculeTerms(sys,top,mol,count32(off),md);
        }
    }
    sys.soluteMoleculeStarts.push_back(sys.nSolute);
    for (size_t j=0;j<nSol;++j)
        if (sys.solHydrogen[j]) sys.hydrogenMass=std::max(sys.hydrogenMass,double(sys.solMass[j]));
    for (auto len:{sys.constraints.size(),sys.bonds.size(),sys.angles.size(),sys.dihedrals.size(),sys.pairs14.size()})
        (void)count32(len);
#if defined(GMX5X_AA_HAS_HARM_IMPROPER) && GMX5X_AA_HAS_HARM_IMPROPER
    (void)count32(sys.harmImps.size());
#endif
    const auto& o=water->atoms[0]; const auto& h=water->atoms[1];
    const auto& ot=top.types[o.type];
    // Legacy grid fields are replaced by the CLI after the last frame overlay.
    sys.params=makeDefaultDdaoParams(sys.nWaters,sys.sumSoluteQ2,sys.totalCharge,
                      md.mesh[0]?md.mesh[0]:52,md.mesh[1]?md.mesh[1]:52,md.mesh[2]?md.mesh[2]:52,
                      md.dt,md.rcoulomb,md.rvdwSwitch,md.ewaldRtol,1,ot.sigma,ot.epsilon,
                      o.q,h.q,water->dOH,water->dHH,o.mass,h.mass);
    const size_t oo=size_t(o.type)*top.types.size()+size_t(o.type);
    sys.params.c6OO=sys.c6Table[oo];sys.params.c12OO=sys.c12Table[oo];
    sys.params.nAtomTypes=count32(top.types.size());sys.params.owTypeIdx=o.type;
    sys.params.fudgeLJ=float(top.fudgeLJ);sys.params.fudgeQQ=float(top.fudgeQQ);
    require(std::isfinite(sys.params.ewaldSelfEnergy) && std::isfinite(sys.params.totalCharge) &&
            std::isfinite(sys.params.fsA12) && std::isfinite(sys.params.fsB12) &&
            std::isfinite(sys.params.fsC12) && std::isfinite(sys.params.ewaldBeta3), "non-finite topology parameters");
    return sys;
}
} // namespace aa_input

inline AaLoadedSystem loadAaSystem(const std::string& topPath, const std::string& groPath, const AaMdp& md)
{
    aa_input::Topology top;
    top.add(aa_input::Reader(md).load(topPath));
    return aa_input::expandSystem(top,aa_input::readGro(groPath),md);
}

// Compatibility adapter for the M4 no-.top ABI. Only this explicitly requested
// water-only extraction may drop the original fixture's leading solute.
inline AaLoadedSystem loadAaDdaoSystem(const std::string& typesPath,const std::string& solutePath,
                                       const std::string& groPath,bool waterOnly=false,
                                       double fudgeLJ=.5,double fudgeQQ=.833333,const AaMdp& md=AaMdp{})
{
    using namespace aa_input;
    Topology top;
    top.defaults=true;top.fudgeLJ=fudgeLJ;top.fudgeQQ=fudgeQQ;
    top.add(Reader(md).load(typesPath));
    const Gro gro=readGro(groPath);
    size_t prefix=0;
    if (!waterOnly)
    {
        top.add(Reader(md).load(solutePath));
        require(top.molecules.size()==1 && !top.molecules.begin()->second.rigidWater,
                "legacy loader expects exactly one solute type, use --top for mixtures");
        prefix=top.molecules.begin()->second.atoms.size();
        top.blocks.emplace_back(top.molecules.begin()->first,1);
    }
    else
    {
        while (prefix<gro.names.size() && gro.names[prefix]!="OW") ++prefix;
    }
    require(prefix<=gro.x.size() && (gro.x.size()-prefix)%3==0,"legacy water count mismatch");
    const fs::path waterItp=fs::path(typesPath).parent_path()/"tip3p-AA.itp";
    if (fs::is_regular_file(waterItp)) top.add(Reader(md).load(waterItp.string()));
    else
    {
        Molecule m;
        m.name="SOL";m.rigidWater=true;m.dOH=.09572;m.dHH=.15139;
        m.atoms={{"OW",top.type("OW"),-.834,16,false},{"HW1",top.type("HW"),.417,1.008,true},
                 {"HW2",top.type("HW"),.417,1.008,true}};
        m.terms={{"exclusions","TIP3P",{"1","2","3"}},{"exclusions","TIP3P",{"2","3"}}};
        top.molecules.emplace("SOL",std::move(m));
    }
    require(top.molecules.count("SOL")==1,"legacy TIP3P SOL missing");
    top.blocks.emplace_back("SOL",count32((gro.x.size()-prefix)/3));
    return expandSystem(top,gro,md,waterOnly?prefix:0);
}

}} // namespace gmx5x::aa
#endif
