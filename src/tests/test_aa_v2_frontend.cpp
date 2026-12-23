// CPU-only. g++ -std=c++17 -O2 -Wall -Wextra -Werror -Isrc src/tests/test_aa_v2_frontend.cpp -o /tmp/aa-front
#include "aa_v2_cli.hpp"
#include "aa_v2_graph_plan.hpp"
#include "aa_v2_pme_general.cuh"
#include "aa_xtc_io.hpp"
#include "aa_integrator.cuh"
#include "aa_solute_nb.cuh"
#include <iostream>
#include <map>
#include <vector>

using namespace gmx5x::aa;
namespace fs=std::filesystem;
namespace cp=gmx5x::aa::checkpoint;
static int tested=0;
static void check(bool ok,const std::string& msg)
{
    ++tested;
    if (!ok) throw std::runtime_error(msg);
}
template<class F> static void rejects(F f,const std::string& reason)
{
    try { f(); }
    catch (const std::runtime_error& e)
    {
        check(std::string(e.what()).find(reason)!=std::string::npos,
              "expected rejection containing "+reason+", got "+e.what());
        return;
    }
    throw std::runtime_error("accepted invalid case "+reason);
}
static void put(const fs::path& path,const std::string& data,bool append=false)
{
    std::ofstream f(path,std::ios::binary|(append?std::ios::app:std::ios::trunc));
    f.exceptions(std::ios::failbit | std::ios::badbit);
    f << data;
}
static std::string get(const fs::path& path)
{
    std::ifstream f(path,std::ios::binary);
    if (!f) throw std::runtime_error("missing file "+path.string());
    return std::string(std::istreambuf_iterator<char>(f),{});
}
static AaOptions options(std::vector<std::string> args)
{
    std::vector<char*> v;
    for (auto& a:args) v.push_back(a.data());
    return parseAaOptions(int(v.size()),v.data());
}

static void includeCases(const fs::path& dir)
{
    const auto root=dir/"tree", nested=root/"sub"/"ff", mdp=dir/"config";
    for (const auto& base:{root,nested,mdp}) fs::create_directories(base/"inc");
    const auto name="aa_v2_probe.itp";
    put(root/name,"ROOT\n");
    put(root/"inc"/name,"TOP_I\n");
    put(mdp/"inc"/name,"MDP_I\n");
    put(nested/"inc"/name,"NESTED_I\n");
    put(root/"run.top","#include \"sub/ff/group.itp\"\n");
    put(nested/"group.itp","#include <aa_v2_probe.itp>\n");
    const auto options=mdp/"options.mdp";
    const auto fetch=[&](const std::string& paths) {
        put(options,"dt=.002\ncoulombtype=PME\ninclude="+paths+"\n");
        const auto rows=aa_input::Reader(readAaMdp(options.string())).load((root/"run.top").string());
        return rows.at(0).fields.at(0);
    };
    check(fetch("-Iinc")=="NESTED_I","nested -I is relative to current file");
    check(fetch("-I../../inc")=="TOP_I","nested relative parent traversal");
    check(fetch("-I"+(mdp/"inc").string()+" -Iinc")=="MDP_I","absolute -I precedence");
    check(fetch("-Iinc -I"+(mdp/"inc").string())=="NESTED_I","relative -I precedence");
    check(fetch("-Inot-present -Iinc")=="NESTED_I","missing earlier -I");
    const auto* env=std::getenv("GMXLIB");
    const bool hadEnv=env!=nullptr;
    const std::string previous=env ? env : "";
    const auto library="unavailable:"+(mdp/"inc").string();
    check(::setenv("GMXLIB",library.c_str(),1)==0,"set test library path");
    check(fetch("")=="MDP_I","ordered GMXLIB directories");
    check(fetch("-Iinc")=="NESTED_I","explicit include before GMXLIB");
    check(::setenv("GMXLIB","inc",1)==0,"set relative library path");
    check(fetch("")=="NESTED_I","relative GMXLIB at nested include");
    check(::unsetenv("GMXLIB")==0,"isolate missing include check");
    rejects([&]{fetch("");},"missing include");
    check(!hadEnv || ::setenv("GMXLIB",previous.c_str(),1)==0,"restore library path");
    put(nested/name,"LOCAL\n");
    check(fetch("-Iinc")=="LOCAL","current directory precedes -I");
    put(root/"run.top","#include \"aa_v2_probe.itp\"\n");
    check(fetch("-Iinc")=="ROOT","local include in top file");
    fs::create_directory_symlink(mdp/"inc",root/"jump");
    put(mdp/name,"PARENT");
    put(root/"run.top","#include <jump/../aa_v2_probe.itp>");
    check(fetch("")=="PARENT","follow directory symlink before parent traversal");
}

static void macroCases(const fs::path& dir)
{
    const auto path=dir/"macro.itp", mdp=dir/"macro.mdp";
    const auto resolve=[&](const std::string& text,const std::string& flags="") {
        put(mdp,"dt=.002\ncoulombtype=PME\ndefine="+flags+"\n");
        put(path,text);
        const auto lines=aa_input::Reader(readAaMdp(mdp.string())).load(path.string());
        check(lines.size()==1,"expected one active macro test row");
        return lines.front().fields;
    };
    using aa_input::Words;
    check(resolve("#define A B\n#define B C\nA B C")==Words{"C","C","C"},"forward definition");
    check(resolve("#define B C\n#define A B\nA B C")==Words{"B","C","C"},"earlier macro stays unexpanded");
    check(resolve("Z A","-DZ=A -DA=1")==Words{"1","1"},"MDP definition order");
    check(resolve("Z A","-DA=1 -DZ=A")==Words{"A","1"},"reverse MDP definition order");
    check(resolve("#define A B\nA","-DB=5")==Words{"B"},"MDP definitions precede topology");
    check(resolve("#ifdef ON\nON\n#endif","-DON")==Words{"ON"},"empty conditional leaves token");
    check(resolve("#define B C\n#define A B\n#define B D\nA B")==Words{"B","D"},"replacement keeps order");
    check(resolve("#define B C\n#define A B\n#undef B\n#define B D\nA B")==Words{"D","D"},"undef resets order");
    check(resolve("#define A B\n#define B A\nA B")==Words{"A","A"},"one pass per definition");
    check(resolve("#define A B\n2A A2 A_A A+ -A A-A")==Words{"2A","A2","A_A","B+","-B","B-B"},
          "macro word boundaries");
    check(resolve("#define L 0.123 45.6\n1 2 1 L")==Words{"1","2","1","0.123","45.6"},"multiple values");
    check(resolve("#define VARIABLES atoms\n[ VARIABLES ]")==Words{"[","atoms"},"expand before section parsing");
    std::string chain;
    for (int i=0;i<21;++i)
    {
        const auto next="F"+std::to_string(i+1);
        chain+="#define F"+std::to_string(i)+" "+next+" "+next+"\n";
    }
    rejects([&]{resolve(chain+"F0");},"macro expansion limit");
}

static void inputCases(const fs::path& dir)
{
    fs::create_directories(dir/"inc");
    put(dir/"inc/atoms.itp",R"ITP(
[ atomtypes ]
CT  CT 6  12.011 0    A 0.336 0.40
HC  1      1.008 0    A 0.100 0.03
OW  8    15.9994 0    A 0.315 0.63
HW  1      1.008 0    A 0.0   0.0
NA 11     22.989 1    A 0.240 0.10
CL 17     35.450 -1   A 0.400 0.20
[ nonbond_params ]
NA CL 1 0.3 0.5
[ bondtypes ]
CT HC 1 0.108 200000
CT CT 1 0.151 210000
[ angletypes ]
HC CT CT 5 111.0 240 0.25 1200
[ dihedraltypes ]
X CT CT X 9   0 1.0 1
X CT CT X 9 180 2.0 2
HC CT CT HC 2 0 80
)ITP");
    put(dir/"inc/ff.itp",R"ITP(
#ifndef FF_LOADED
#define FF_LOADED
[ defaults ]
1 2 yes 1 1
#include "atoms.itp"
#ifdef BAD
#include "does_not_exist"
#endif
#endif
)ITP");
    put(dir/"main.top",R"ITP(
#include <ff.itp>
#include <ff.itp>
[ moleculetype ]
A 3
[ atoms ]
1 HC 1 A 1H 1 +0.1
2 CT 1 A CA 2 -0.1
3 CT 1 A CB 3 -0.1
4 HC 1 A H2 4 +0.1
[ bonds ]
1 2 1
2 3 1
3 4 1
[ angles ]
1 2 3 5
[ dihedrals ]
1 2 3 4 9
1 2 3 4 2
[ pairs ]
1 4 1
[ moleculetype ]
B 1
[ atoms ]
1 CT 1 B Z1 1 0.1
2 HC 1 B 2H 1 -0.1
[ bonds ]
1 2 1
[ moleculetype ]
SOL 2
[ atoms ]
1 OW 1 SOL O 1 -0.834
2 HW 1 SOL H1 2 0.417
3 HW 1 SOL H2 3 0.417
[ settles ]
1 1 0.09572 0.15139
[ exclusions ]
1 2 3
2 3
[ moleculetype ]
NA 1
[ atoms ]
1 NA 1 NA NA 1
[ moleculetype ]
CL 1
[ atoms ]
1 CL 1 CL CL 1
[ system ]
host test
[ molecules ]
A 2
SOL 1
B 1
#ifdef WITH_SALT
NA COUNT
CL COUNT
#else
#error expected salt
#endif
)ITP");
    const std::string mdp=R"MDP(
define = -DWITH_SALT -DCOUNT=1
include = -Iinc
integrator = md
dt = .002
nsteps = 1357
coulombtype = PME
VDW_modifier = Force-Switch
rvdw = 1.19
rcoulomb = 1.19
rvdw_switch = 1.01
fourierspacing = .12
tcoupl = V-rescale
tc-grps = SYSTEM
tau-t = 1.5
ref_t = 290
pcoupl = C-rescale
ref-p = 1.2
tau-p = 5
compressibility = 4.5e-5
constraints = h-bonds
nstlist = 25
nstenergy = 17
nstcomm = 7
continuation = yes
)MDP";
    put(dir/"a.mdp",mdp);
    auto mkGro=[](const char* hName="2H") {
        std::string gro="synthetic 2 solute types, 2 ions and one water\n15\n";
        int i=0;
        for (const char* a:{"1H","CA","CB","H2","1H","CA","CB","H2","O","H1","H2","Z1",hName,"NA","CL"})
        {
            char line[140];
            ++i;
            std::snprintf(line,sizeof(line),"%5d%-5s%5s%5d%8.3f%8.3f%8.3f%8.4f%8.4f%8.4f\n",
                          1,"Test",a,i,i*.2,1.+i*.01,2.,.001*i,0.,-.001*i);
            gro+=line;
        }
        return gro+"   6.00000   6.10000   6.20000\n";
    };
    put(dir/"a.gro",mkGro());
    AaOptions o=options({"aa","mdrun","--dir",dir.string(),"--gro","a.gro","--top","main.top","--mdp","a.mdp",
                         "--npme","2","--single-stream","--same-sm","--check-inputs"});
    auto a=aaReadInputs(o);
    check(a.nSolute==12 && a.nWaters==1 && a.hasVelocities,"mixture atom counts");
    check(a.soluteMoleculeStarts==std::vector<int32_t>({0,4,8,10,11,12}),"solute boundaries");
    check(a.constraints.size()==5 && a.constraints[4].j==9,"H name rule, multiple copies");
    // grompp on the same mixed fixture gives nrdf=35 for Z2, h2 and 12H,
    // and 34 for H2 and 1H. All five have the same hydrogen atom type.
    for (const auto* name:{"Z2","h2","12H","H2","1H"})
    {
        auto top=get(dir/"main.top");
        top.replace(top.find("B 2H 1")+2,2,name);
        put(dir/"name.top",top);
        put(dir/"name.gro",mkGro(name));
        auto variant=o;
        variant.top=(dir/"name.top").string();
        variant.gro=(dir/"name.gro").string();
        const auto loaded=aaReadInputs(variant);
        const bool h=std::string(name)=="H2" || std::string(name)=="1H";
        check(loaded.solHydrogen.at(9) && loaded.constraints.size()==(h ? 5u : 4u),
              "h-bonds use the name independently of atomic number");
        variant.md.requestHmr=true;variant.md.dt=.004;variant.md.lincsOrder=6;variant.md.lincsIter=2;
        if (h) check(aaReadInputs(variant).constraints.size()==5,"HMR keeps named constraints");
        else rejects([&]{aaReadInputs(variant);},"one constraint");
    }
    check(a.bonds.size()==4 && a.angles.size()==2,"Urey-Bradley harmonic conversion");
    check(a.harmImps.size()==2 && a.dihedrals.size()==4 && a.pairs14.size()==2,"proper and improper functions");
    check(a.solExclMask[0]&(1U<<3),"local nrexcl");
    check(!(a.solExclMask[0]&(1U<<4)),"repeated copies may not share exclusions");
    check(a.totalCharge==0 && a.solXQ[10].w==1 && a.solXQ[11].w==-1,"ions");
    check(o.md.vrescale && o.md.crescale && o.md.tauT==1.5 && o.md.refT==290 && o.md.refP==1.2 &&
          o.npme==2 && o.md.nstlist==25 && o.md.nsteps==1357 && o.md.nstcomm==7 && o.mode=="md","mdp");
    check(a.params.rc==1.19f && a.params.rvdwSwitch==1.01f,"nonbonded parameters");
    check(!a.inputOrdered && a.inputAtom[10]==13 && a.inputAtom[12]==8,"solvent permutation");
    std::vector<float> x,v;
    aaFrameVectors(a,x,v);
    aaToInputOrder(a,x);aaToInputOrder(a,v);
    check(x[8*3]==1.8f && v[11*3]==.012f && x[14*3]==3.f,"GRO order");
    auto b=a;
    const float box[3]={6.,6.1f,6.2f};
    x[14*3]=4.25f;
    aaSetFrame(b,x,v,box,true);
    check(b.solXQ.back().x==4.25f && b.solXQ.back().w==-1 && b.solVM.back().w==a.solVM.back().w,
          "frame overlay preserves charge and inverse mass");
    o.md.requestHmr=true;o.md.dt=.004;
    rejects([&] { aaReadInputs(o); },"lincs-order");
    o.md.lincsOrder=6;
    rejects([&] { aaReadInputs(o); },"lincs-iter");
    o.md.lincsIter=2;
    auto heavy=aaReadInputs(o);
    const auto implicit=options({"aa","--dt","4","--hmr"});
    check(implicit.md.lincsOrder==6 && implicit.md.lincsIter==2,"4fs safe defaults");
    check(heavy.constraints.size()==5 && heavy.solMass[9]==float(1.008f*3.f) && heavy.params.mH==heavy.solMass[9],
          "HMR all H sites including SETTLE");
    check(std::abs(heavy.params.mO-11.9674f)<3.e-6 && std::abs(heavy.solMass[8]-9.995f)<3.e-6,"HMR conserves masses");
    {
        auto h3=o;
        for (const char* token:{"3","3.0","3e0"})
        {
            h3.requestedMass=options({"aa","--hmr",token}).requestedMass;
            check(h3.requestedMass==3 && aaReadInputs(h3).params.mH==heavy.params.mH,
                  "stock HMR spellings agree");
        }
        auto asserted=h3;
        asserted.requestedMass=3.024;
        aaValidateMasses(heavy,asserted);
        auto waterOnly=heavy;
        waterOnly.nSolute=0;waterOnly.solMass.clear();waterOnly.solHydrogen.clear();
        waterOnly.constraints.clear();waterOnly.bonds.clear();waterOnly.hydrogenMass=0;
        asserted.requestedMass=4;
        rejects([&]{aaValidateMasses(waterOnly,asserted);},"HMR mass on TIP3P");
        waterOnly.appliedHmrMass=0;waterOnly.params.mH=4;waterOnly.params.mO=10.0154f;
        aaValidateMasses(waterOnly,asserted);
        aaValidateMasses(waterOnly,o); // bare flag keeps explicit masses
        rejects([&]{aaValidateMasses(waterOnly,h3);},"HMR mass on TIP3P");
        auto pre=heavy;
        pre.appliedHmrMass=0;pre.params.mH=3.024f;
        aaValidateMasses(pre,h3);
        auto mixed=pre;
        mixed.params.mH=1.008f;mixed.params.mO=15.9994f;
        auto mixedOpt=o;
        for (bool flag:{false,true})
        {
            mixedOpt.md.requestHmr=flag;
            mixedOpt.md.dt=.004;
            rejects([&]{aaValidateMasses(mixed,mixedOpt);},"4 fs requires HMR on TIP3P");
            mixedOpt.md.dt=.002;
            aaValidateMasses(mixed,mixedOpt);
        }
        mixedOpt.md.dt=.004;
        mixed.params.mH=2.016f;mixed.params.mO=13.9834f;
        rejects([&]{aaValidateMasses(mixed,mixedOpt);},"4 fs requires HMR on TIP3P");
        pre.solMass[9]=4.f;
        rejects([&]{aaValidateMasses(pre,h3);},"HMR mass on solute");
        // The raw factor scales the lightest input even if it is not 1.008.
        auto top=get(dir/"main.top");
        const std::string atom="2 HC 1 B 2H 1 -0.1";
        top.insert(top.find(atom)+atom.size()," 1.00794");
        put(dir/"lighter.top",top);
        auto light=h3;
        light.top=(dir/"lighter.top").string();
        check(aaReadInputs(light).params.mH==3.f*1.00794f,"nonstandard raw H mass");
        put(dir/"conflict.mdp",mdp+"mass-repartition-factor=2.5\n");
        rejects([&]{options({"aa","--mdp",(dir/"conflict.mdp").string(),"--hmr","3.0"});},
                "conflicts with mass-repartition-factor");
    }
    // Threshold from T = 2*pi*sqrt(mu/k). Bracket k at five steps by one
    // representable float on each side. The second case uses the HMR masses.
    for (const double dt:{.002,.004})
    {
        auto probe=dt==.002 ? a : heavy;
        auto flags=o;
        flags.md.dt=dt;
        flags.md.requestHmr=dt==.004;
        auto& bond=probe.bonds.at(0);
        check(bond.i==1 && bond.j==2,"period probe must use flexible CA-CB");
        const double m1=probe.solMass.at(bond.i),m2=probe.solMass.at(bond.j);
        const double omega=2*std::acos(-1.)/(5*dt);
        const float k=float(omega*omega/(1/m1+1/m2));
        bond.kb=std::nextafter(k,0.f);
        aaValidateMasses(probe,flags);
        bond.kb=std::nextafter(k,std::numeric_limits<float>::max());
        rejects([&] {aaValidateMasses(probe,flags);},"fewer than 5 time steps");
        if (dt==.004)
        {
            flags.md.dt=.002;
            aaValidateMasses(probe,flags);
        }
        bond.kb=0;
        aaValidateMasses(probe,flags);
    }
    // All-bonds removes a stiff stretch from the flexible-bond table.
    {
        auto topology=get(dir/"main.top");
        topology.replace(topology.find("\n2 3 1\n")+1,5,"2 3 1 0.151 900000");
        put(dir/"fast.top",topology);
        auto stiff=o;
        stiff.top=(dir/"fast.top").string();
        rejects([&] {aaReadInputs(stiff);},"solute bond 2-3");
        stiff.md.constraints="all-bonds";
        check(aaReadInputs(stiff).constraints.size()==7,"stiff constrained stretch is safe");
    }
    auto changed=o;
    changed.md.requestHmr=false;
    rejects([&] { aaReadInputs(changed); },"4 fs");
    changed=o; changed.md.constraints="none";
    rejects([&] { aaReadInputs(changed); },"one constraint");
    // Effective values from CPU grompp for omitted, automatic and explicit
    // MDP controls. Resolve a CLI dt override before automatic coupling.
    {
        const std::string path=(dir/"implicit.mdp").string();
        const std::string base="dt=.002\ncoulombtype=PME\ntcoupl=V-rescale\ntc-grps=System\n"
            "tau-t=1\nref-t=300\npcoupl=C-rescale\ntau-p=5\nref-p=1\ncompressibility=4.5e-5\n";
        for (const std::string field : {"tc-grps","tau-t","ref-t","ref-p","compressibility","tau-p"})
        {
            auto missing=base;
            const auto pos=missing.find(field+"=");
            missing.erase(pos,missing.find('\n',pos)-pos+1);
            put(path,missing);
            if (field=="tau-p") check(readAaMdp(path).tauP==5,"stock tau-p default");
            else rejects([&] {readAaMdp(path);},"requires "+field);
        }
        const std::string explicitMts="mts=yes\nmts-level2-factor=2\nmts-level2-forces=longrange-nonbonded\n";
        for (const std::string field : {"nstpcouple","nstcalcenergy","nstenergy","nstlog","nstfout"})
        {
            put(path,base+explicitMts+field+"=33\n");
            rejects([&] {readAaMdp(path);},"even "+field);
            put(path,base+field+"=33\n");
            check(options({"aa","--mdp",path,"--npme","2"}).npme==2,"independent PME stride "+field);
            put(path,base+explicitMts+field+"=32\n");
            check(options({"aa","--mdp",path}).npme==2,"even explicit MTS "+field);
            if (field!="nstfout")
                rejects([&] {options({"aa","--mdp",path,"--"+field,"33"});},"even "+field);
        }
        put(path,base+explicitMts+"nstenergy=100\nnstcalcenergy=101\n");
        rejects([&] {readAaMdp(path);},"even nstcalcenergy");
        put(path,base+explicitMts+"nstcomm=79\nnstlist=25\nnsttcouple=33\nnstxout=5\nnstvout=5\n"
                 "nstfout=0\nnstenergy=0\nnstcalcenergy=0\nnstlog=0\n");
        check(readAaMdp(path).nsttcouple==33,"MTS with odd TC and disabled output");
        put(path,base.substr(0,base.find("pcoupl="))+explicitMts+"pcoupl=no\nnstpcouple=33\n");
        check(!readAaMdp(path).crescale,"MTS inactive pressure");
        rejects([&] {options({"aa","--mdp",path,"--npt"});},"even nstpcouple");
        put(path,base+"nstcalcenergy=-1\nnstenergy=17\n");
        const auto raw=readAaMdp(path);
        check(raw.rcoulomb==1 && raw.rvdw==1 && raw.nstlist==10 && raw.nstcalcenergy==17 &&
              raw.nsttcouple==100 && raw.nstpcouple==100, "automatic MDP defaults at 2 fs");
        const auto fast=options({"aa","--mdp",path,"--dt","4"});
        check(fast.md.nsttcouple==50 && fast.md.nstpcouple==50,"4 fs automatic T and P coupling");
        const auto override=options({"aa","--dt","4","--mdp",path,"--nsttcouple","20","--nstpcouple","10"});
        check(override.md.nsttcouple==20 && override.md.nstpcouple==10,"explicit coupling override");
        put(path,base+"nsttcouple=20\nnstpcouple=25\n");
        const auto fixed=options({"aa","--mdp",path,"--dt","4"});
        check(fixed.md.nsttcouple==20 && fixed.md.nstpcouple==25,"MDP coupling overrides auto");
        put(path,"dt=.004\ncoulombtype=PME\nnstenergy=0\nnsttcouple=-1\nnstpcouple=-1\n"
            "tcoupl=V-rescale\ntc-grps=System\ntau-t=.2\nref-t=300\npcoupl=C-rescale\n"
            "tau-p=2.33\nref-p=1\ncompressibility=4.5e-5\nmts=yes\nmts-levels=2\n"
            "mts-level2-factor=2\nmts-level2-forces=longrange-nonbonded\n");
        const auto mts=readAaMdp(path);
        check(mts.nsttcouple==10 && mts.nstpcouple==22 && mts.nstcalcenergy==100,"MTS pressure alignment");
        put(path,"coulombtype=PME\n");
        rejects([&] { readAaMdp(path); },"0.002");
        check(options({"aa","--mdp",path,"--dt","2"}).md.dt==.002,"explicit dt with omitted MDP dt");
        put(path,"dt=.002\n");
        rejects([&] { readAaMdp(path); },"Cut-off default unsupported");
        put(path,base+"vdw-modifier=Force-switch\n");
        rejects([&] { readAaMdp(path); },"switching");
        check(implicit.md.nsttcouple==100 && implicit.md.nstlist==100 && implicit.md.rcoulomb==1.2,
              "no-MDP preset independent of stock file defaults");
    }
    auto bad=[&](const std::string& x,const std::string& why) {
        put(dir/"bad.mdp",mdp+x);
        rejects([&] {readAaMdp((dir/"bad.mdp").string());},why);
    };
    auto mtsMdp=mdp;
    mtsMdp.replace(mtsMdp.find("nstenergy = 17"),std::string("nstenergy = 17").size(),"nstenergy = 18");
    put(dir/"mts.mdp",mtsMdp+"mts=yes\nmts-levels=2\nmts-level2-forces=longrange-nonbonded\nmts-level2-factor=2\n");
    check(options({"aa","--mdp",(dir/"mts.mdp").string()}).npme==2,"MTS reciprocal stride");
    check(options({"aa","--mdp",(dir/"mts.mdp").string(),"--npme","1"}).npme==1,"explicit MTS override");
    bad("mts=yes\nmts-level2-forces=bond\n","unsupported");
    bad("mts=yes\nmts-level2-factor=4\n","unsupported");
    bad("mts=yes\n","mts=yes requires");
    bad("mts-levels=2\n","require mts=yes");
    bad("pull=yes\n","unsupported");bad("DT=.001\n","duplicate");bad("nstlog=22oops\n","integer");
    bad("fourier-nx=32\n","specify");bad("pme-order=6\n","unsupported");bad("refcoord-scaling=all\n","unsupported");
    bad("lincs-warnangle=NaN\n","number");bad("nstcalcenergy=-2\n","negative");
    rejects([] {options({"aa","--npme","3"});},"--npme");rejects([] {options({"aa","--xyz"});},"unknown");
    rejects([] {options({"aa","--npme","1","--npme","2"});},"duplicate");
    rejects([] {options({"aa","--nsteps","-3"});},"step count");
    rejects([] {options({"aa","--dt","0.003"});},"--dt");
    rejects([] {options({"aa","--pme-grid","8,9"});},"expected");
    rejects([] {options({"aa","--mode","bench","--auto-resume"});},"benchmark");
    put(dir/"bad.top","#include \"bad.top\"\n");
    rejects([&] { loadAaSystem((dir/"bad.top").string(),o.gro,o.md); },"cyclic");
    put(dir/"bad.top",get(dir/"main.top")+"\n[ cmap ]\n1 2 3 4 5 1\n");
    rejects([&] { loadAaSystem((dir/"bad.top").string(),o.gro,o.md); },"unsupported topology section");
    auto ff=get(dir/"inc/atoms.itp");
    const auto pos=ff.find("0.0   0.0");
    check(pos!=std::string::npos,"locate H LJ values");
    ff.replace(pos,9,"0.1   0.1");
    put(dir/"inc/atoms.itp",ff);
    rejects([&] { aaReadInputs(o); },"zero H-site LJ");
    put(dir/"bad.gro",mkGro().substr(0,86));
    rejects([&] { loadAaSystem(o.top,(dir/"bad.gro").string(),o.md); },"GRO");
}

// Reference selections from CPU grompp/dump on DDAO torsions 1-2-3-19
// and 10-12-11-13. Resolve the declarations through the real topology parser.
static void dihedralCases()
{
    auto terms=[](int fn,const std::string& defs) {
        using namespace aa_input;
        Topology top;
        for (const auto* name:{"c3","hc","o","c","oh"})
            top.addType({name,"12","0","A","0.31","0.2"});
        std::vector<SourceLine> lines={{"types",{"[","dihedraltypes"}}};
        std::istringstream in(defs);
        for (std::string line;std::getline(in,line);)
            if (!line.empty()) lines.push_back({"types",words(line)});
        top.add(lines);
        Molecule m;
        m.name="SUR";
        for (const auto& name:words(fn==1 || fn==9 ? "c3 c3 c3 hc" : "c3 o c oh"))
            m.atoms.push_back({name,top.type(name),0,12,false});
        Interaction t{"dihedrals","SUR",{"1","2","3","4",std::to_string(fn)}};
        return top.resolve(m,t,4);
    };
    using Terms=std::vector<aa_input::Words>;
    const std::string a="X c3 c3 hc 9 0 7 1\n",b="c3 c3 c3 X 9 180 9 3\n";
    const std::string a2="X c3 c3 hc 9 180 8 2\n",p="o c 4 180 21 2\n";
    const Terms first={{"0","7","1"}},second={{"180","9","3"}},multi={{"0","7","1"},{"180","8","2"}};
    check(terms(9,a+b)==first && terms(9,b+a+a2)==second,"first tied wildcard block");
    check(terms(9,a+a2+b)==multi && terms(1,a+p+a2+b)==multi,"one proper table for 1 and 9");
    check(terms(9,"X c3 c3 hc 1 0 7 1\n")==first,"proper function 1 parameters with function 9");
    check(terms(1,a+b+"hc c3 c3 c3 9 0 11 5\n")==Terms{{"0","11","5"}},"reversed exact match");
    check(terms(9,"c3 c3 9 0 7 1\n")==first,"two middle proper types");
    check(terms(4,p+"c3 oh 4 0 23 3\n")==Terms{{"180","21","2"}},"two middle periodic improper types");
    check(terms(2,"c3 oh 2 -20 100\no c 2 -17 110\n")==Terms{{"-20","100"}},"two outer harmonic improper types");
    check(terms(9,a+b+"hc c3 c3 X 9 0.0 7.0 1\n")==first,"single repeated definition across blocks");
    rejects([&] { terms(9,a+b+a2); },"noncontiguous");
    rejects([&] { terms(9,a+"hc c3 c3 X 9 180 8 2\n"); },"noncontiguous");
    rejects([&] { terms(9,a+a); },"duplicate term");
    rejects([&] { terms(4,"c3 oh 4 0 23 3\n"); },"no matching");
}

// Static host data structure checks only. No large coordinates or MD run.
static void sparseCases()
{
    aa_input::Topology top;
    aa_input::Molecule m;
    m.depth=1;
    m.atoms.resize(4);
    m.terms={{"bonds","bond",{"1","2","1","0.1","2"}},
             {"bonds","bond",{"2","3","1","0.1","2"}},
             {"exclusions","excl",{"1","4","2","4"}}};
    AaLoadedSystem a;
    a.nSolute=8192;
    aa_input::initExclusions(a);
    check(a.exclWordsPerRow==256 && a.solExclMask.size()==size_t(8192)*256,"dense threshold");
    aa_input::addMoleculeTerms(a,top,m,0,AaMdp{});
    AaLoadedSystem b;
    b.nSolute=8193;
    aa_input::initExclusions(b);
    check(!b.exclWordsPerRow && b.solExclMask.size()==8194 && b.solExclMask[0]==8194,"CSR threshold");
    aa_input::addMoleculeTerms(b,top,m,0,AaMdp{});
    aa_input::addMoleculeTerms(b,top,m,4,AaMdp{});
    check(b.solExclMask[4]==8204 && b.solExclMask[8]==8214,"unique sparse entries");
    AaSoluteExclTable dense{a.nSolute,a.exclWordsPerRow,a.solExclMask.data()};
    AaSoluteExclTable sparse{b.nSolute,b.exclWordsPerRow,b.solExclMask.data()};
    for (int i=0;i<4;++i) for (int j=0;j<4;++j)
    {
        check(a.excludes(i,j)==b.excludes(i,j) && b.excludes(i,j)==b.excludes(i+4,j+4),"dense/CSR parity");
        check(aaSoluteExcluded(dense,i,j)==aaSoluteExcluded(sparse,i,j) &&
              aaSoluteExcluded(sparse,i+4,j+4)==b.excludes(i,j),"actual shared lookup parity");
        check(!b.excludes(i,j+4) && !b.excludes(j+4,i),"no intermolecular exclusions");
    }
    // A high global id verifies the layout across the 16-bit boundary
    // using an otherwise empty offset array, without building a large system.
    b.nSolute=65541;
    aa_input::initExclusions(b);
    b.solExclMask[65536]=uint32_t(b.solExclMask.size());
    aa_input::addMoleculeTerms(b,top,m,65536,AaMdp{});
    AaSoluteExclTable high{b.nSolute,b.exclWordsPerRow,b.solExclMask.data()};
    check(aaSoluteExcluded(high,65536,65539) && !aaSoluteExcluded(high,65536,3),"device ABI above 65535");
    check(b.excludes(65536,65539) && !b.excludes(65536,3),"32-bit CSR indices");
    rejects([&] {aa_input::product(SIZE_MAX,2);},"overflow");
    check(aa_input::product(size_t(1000000),8192)==8192000000ULL,"64-bit byte offsets");
}
static int fakeErrno=0, interrupts=0;
static int fakeFlock(int fd,int flags)
{
    check(fd>=0 && flags==(LOCK_EX|LOCK_NB),"nonblocking exclusive lock");
    if (interrupts>0) {--interrupts;errno=EINTR;return -1;}
    if (fakeErrno) {errno=fakeErrno;return -1;}
    return ::flock(fd,flags);
}
static void writerCases(const fs::path& d)
{
    for (const auto* name:{".aa.lock","state.cpt.lock"})
    {
        const auto path=(d/name).string(),mark=path+".exclusive";
        for (auto err:{EAGAIN,EWOULDBLOCK,EIO,EACCES,ENOLCK,EBADF,EINVAL,EPERM})
        {
            fakeErrno=err;
            rejects([&]{cp::WriterLock bad(path,fakeFlock);},
                    err==EAGAIN || err==EWOULDBLOCK?"already in use":"errno "+std::to_string(err)+" ");
            check(!fs::exists(mark),"operational error created an alternate lock");
        }
        {
            interrupts=2;fakeErrno=0;
            cp::WriterLock held(path,fakeFlock);
            check(!interrupts && fs::is_directory(mark),"flock after EINTR");
            rejects([&]{cp::WriterLock busy(path);},"already in use");
            fakeErrno=ENOSYS;
            rejects([&]{cp::WriterLock other(path,fakeFlock);},"in use");
        }
        check(!fs::exists(mark),"native release");
        for (auto err:{ENOSYS,EOPNOTSUPP})
        {
            fakeErrno=err;interrupts=2;
            rejects([&]{
                cp::WriterLock held(path,fakeFlock);
                check(!interrupts && fs::is_regular_file(mark),"unsupported flock uses O_EXCL");
                rejects([&]{cp::WriterLock other(path,fakeFlock);},"in use");
                rejects([&]{cp::WriterLock other(path);},"in use");
                throw std::runtime_error("injected unwinding");
            },"injected unwinding");
            check(!fs::exists(mark),"exception leaked fallback");
        }
        {
            cp::WriterLock held(path,fakeFlock);
            fs::remove(mark);
            put(mark,"replacement");
        }
        check(get(mark)=="replacement","replacement marker ownership");
        rejects([&]{cp::WriterLock busy(path,fakeFlock);},"stale");
        rejects([&]{cp::WriterLock busy(path);},"stale");
        fs::remove(mark);
        fs::create_directory(mark); // stale native fence from a killed client
        {cp::WriterLock resumed(path);}
        rejects([&]{cp::WriterLock other(path,fakeFlock);},"stale");
        fs::remove(mark);
        fs::create_symlink("missing",mark);
        rejects([&]{cp::WriterLock busy(path,fakeFlock);},"in use");
        rejects([&]{cp::WriterLock busy(path);},"in use");
        check(fs::is_symlink(mark) && !fs::exists(d/"missing"),"lock followed dangling symlink");
        fs::remove(mark);
    }
}

static void checkpointCases(const fs::path& d)
{
    cp::Sha256 hash;
    hash.update("abc",3);
    check(cp::hex(hash.digest())=="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad","SHA-256 abc");
    const std::string thousand(1000,'a');
    cp::Sha256 million;
    for (int i=0;i<1000;++i) million.update(thousand.data(),thousand.size());
    check(cp::hex(million.digest())=="cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0","SHA-256 streaming");
    cp::Snapshot saved;
    auto& h=saved.header;
    h.sm=89;h.nWaters=1;h.nSolute=1;h.dt=.004;h.hmr=1;h.npme=2;
    h.step=25;h.target=1024;h.ldSeed=3996085;h.signature=hash.digest();
    h.grid[0]=52;h.grid[1]=56;h.grid[2]=60;
    h.box[0]=6.;h.box[1]=6.25;h.box[2]=7.;
    gmx5x::initCouplingState(saved.state,h.box[0],h.box[1],h.box[2],1);
    saved.state.currentStep=h.step;
    saved.state.thermIntegral[0]=9.375;
    saved.state.barosIntegral=-.0078125;
    saved.state.ekinh[0][5]=512.25;
    saved.x.resize(12);saved.v.resize(12);
    for (size_t i=0;i<12;++i) {saved.x[i]=float(i)*.475f;saved.v[i]=-float(i*3);}
    const std::string state=(d/"state.cpt").string();
    cp::write(state,saved);
    auto next=cp::read(state,h);
    check(next.x==saved.x && next.v==saved.v && next.header.step==25 && next.header.ldSeed==h.ldSeed &&
          std::memcmp(&next.state,&saved.state,sizeof(saved.state))==0,"restart state preservation");
    {
        auto done=saved;
        done.header.complete=1;done.header.target=done.header.step;
        const auto final=(d/"complete.cpt").string(),summary=(d/"run_summary.json").string();
        const std::string text="{\n  \"GMX5X_AA_TRACK\": \"A\",\n  \"status\": \"OK\",\n  \"mode\": \"md\",\n"
                               "  \"sm\": 89, \"checkpoint\": true, \"nsteps\": 25,\n"
                               "  \"overflow_flags\": 0, \"constraint_warnings\": 0,\n  \"wall_s\": 9\n}\n";
        put(summary,text);
        cp::write(final,done);
        const auto legacy=cp::read(final,h);
        check(legacy.header.version==1,"read v1 final checkpoint");
        cp::verifySummary(legacy,summary,"md");
        rejects([&]{cp::verifySummary(legacy,summary,"g1-nve");},"legacy");
        cp::bindSummary(done,text);
        cp::write(final,done);
        const auto done2=cp::read(final,h);
        check(done2.header.version==2 && done2.header.complete &&
              get(final).size()==get(state).size()+32,"v2 appends exactly one digest");
        check(done2.x==saved.x && done2.v==saved.v,"coordinated v2 state");
        cp::verifySummary(done2,summary,"md");
        for (const std::string& corrupted:{std::string("!"),std::string("{\"status\":\"VOID\"}\n"),
                                          std::string(text).replace(text.find("25,"),2,"26")})
        {
            put(summary,corrupted);
            rejects([&]{cp::verifySummary(legacy,summary,"md");},"legacy");
            rejects([&]{cp::verifySummary(done2,summary,"md");},"checksum");
        }
        put(summary,std::string(text).replace(text.find("9\n"),1,"8"));
        rejects([&]{cp::verifySummary(done2,summary,"md");},"checksum");
        // A later extension could replace the summary and crash before publishing.
        check(cp::read(final,h).header.step==25,"extension reads state without the newer summary");
        auto altered=get(final);altered[altered.size()-64]^=1;
        put(d/"bad.cpt",altered);
        rejects([&]{cp::read((d/"bad.cpt").string(),h);},"checksum");
        altered.resize(altered.size()-1);
        put(d/"bad.cpt",altered);
        rejects([&]{cp::read((d/"bad.cpt").string(),h);},"length");
        auto bad=done2;
        bad.header.complete=0;
        rejects([&]{cp::write(final,bad);},"summary");
        bad=done2;bad.summaryDigest={};
        rejects([&]{cp::write(final,bad);},"summary");
        rejects([&]{cp::bindSummary(saved,text);},"final summary");
        rejects([&]{cp::verifySummary(saved,summary,"md");},"complete checkpoint");
        put(summary,"");
        rejects([&]{cp::verifySummary(done2,summary,"md");},"empty");
        fs::remove(summary);
        put(d/"other.json",text);
        fs::create_symlink("other.json",summary);
        rejects([&]{cp::verifySummary(done2,summary,"md");},"checkpoint I/O");
        rejects([&]{cp::verifySummary(legacy,summary,"md");},"legacy");
        fs::remove(summary);
    }
    auto wrong=h;
    wrong.sm=86;
    rejects([&]{cp::read(state,wrong);},"SM mismatch");
    wrong=h;wrong.npme=1;rejects([&]{cp::read(state,wrong);},"physics");
    wrong=h;++wrong.ldSeed;rejects([&]{cp::read(state,wrong);},"physics");
    wrong=h;wrong.hmr=0;rejects([&]{cp::read(state,wrong);},"physics");
    wrong=h;wrong.grid[1]=52;rejects([&]{cp::read(state,wrong);},"physics");
    wrong=h;wrong.signature[31]^=1;rejects([&]{cp::read(state,wrong);},"physics");
    wrong=h;wrong.target=24;rejects([&]{cp::read(state,wrong);},"precedes");
    wrong=h;wrong.target=2056;check(cp::read(state,wrong).header.step==25,"extension");
    auto bytes=get(state);
    for (size_t i:{size_t(0),sizeof(cp::Header),bytes.size()/2,bytes.size()-1})
    {
        auto bad=bytes;bad[i]^=1;
        put(d/"bad.cpt",bad);
        rejects([&]{cp::read((d/"bad.cpt").string(),h);},"checksum");
    }
    put(d/"bad.cpt",bytes.substr(1));
    rejects([&]{cp::read((d/"bad.cpt").string(),h);},"length");
    auto invalid=saved;
    invalid.x.back()=NAN;
    rejects([&]{cp::write(state,invalid);},"nonfinite");
    check(get(state)==bytes,"failed write retained previous checkpoint");
    invalid=saved;invalid.header.box[2]=6.9f;
    rejects([&]{cp::write(state,invalid);},"box and coupling");
    invalid=saved;invalid.state.currentStep++;
    rejects([&]{cp::write(state,invalid);},"step");
    invalid=saved;invalid.state.ekinhOld[0][5]=INFINITY;
    rejects([&]{cp::write(state,invalid);},"nonfinite");
    // Publication can fail after writing bytes. The old state must survive.
    rejects([&] {
        cp::atomicReplace(state,[](auto emit) {
            emit("new",3);
            throw std::runtime_error("fault at publication");
        });
    },"fault at publication");
    check(get(state)==bytes,"partial publication preserves prior checkpoint");
    for (const auto& f:fs::directory_iterator(d))
        check(f.path().filename().string().find("state.cpt.tmp.")==std::string::npos,"no aborted temporary");
    for (const auto* name:{"run_summary.json","energies.csv","solute.xtc","traj.trr",".aa.lock",".aa.lock.exclusive"})
        rejects([&]{options({"aa","--mode","md","--out-dir",d.string(),"--checkpoint",(d/"."/name).string()});},
                "conflicts with engine output");
    rejects([&]{options({"aa","--mode","g2-npt","--spot-steps","51","--out-dir",d.string(),
                        "--checkpoint",(d/"spot_51_forces.f64").string()});},"conflicts with spot");
    auto allowed=options({"aa","--mode","g2-npt","--spot-steps","51","--out-dir",d.string(),
                          "--checkpoint",(d/"spot_51.cpt").string()});
    check(allowed.cpo==(d/"spot_51.cpt").string(),"noncolliding state");
    {
        const auto fresh=d/"new.cpt", other=d/"other.cpt", alias=d/"alias";
        const auto link=d/"linked.cpt", sym=d/"sym.cpt", dangling=d/"dangling.cpt";
        put(other,"preserve");
        fs::create_directory_symlink(d,alias);
        fs::create_hard_link(state,link);
        fs::create_symlink(state,sym);
        fs::create_symlink(fresh,dangling);
        cp::checkDestination("",fresh.string());
        cp::checkDestination(state,fresh.string());
        cp::checkDestination(state,state);
        cp::checkDestination(state,(d/"."/"state.cpt").string());
        cp::checkDestination(state,(alias/"state.cpt").string());
        rejects([&]{cp::checkDestination("",state);},"checkpoint exists");
        rejects([&]{cp::checkDestination("",dangling.string());},"checkpoint exists");
        for (const auto& path:{other,link,sym,dangling,d})
            rejects([&]{cp::checkDestination(state,path.string());},"existing checkpoint destination");
        check(!fs::exists(fresh) && get(state)==bytes && get(other)=="preserve" &&
              fs::is_symlink(sym) && fs::is_symlink(dangling),"destination validation preserves files");
        for (const auto& path:{other,link,sym,dangling,alias}) fs::remove(path);
    }
    cp::Outputs out;
    out.files[0].path=(d/"energies.csv").string();
    out.files[1].path=(d/"x.trr").string();
    out.files[3].path=(d/"s.xtc").string();
    const auto csv=out.files[0].path;
    const auto trr=out.files[1].path;
    const auto xtc=out.files[3].path;
    put(csv,"step,t\n0,0\n");
    {
        TrrWriter a(trr,false,true);
        a.writeFrameRect(0,0,h.box,4,saved.x.data(),saved.v.data());
        a.flush();a.commit();
        AaXtcWriter b(xtc,4);
        b.writeFrame(0,0,6.,6.25,7.,saved.x.data());b.close();
    }
    const auto initial=out.save();
    put(csv,"25,.1\n",true);
    {
        TrrWriter a(trr,true,true);
        a.writeFrameRect(25,.1,h.box,4,saved.x.data(),saved.v.data());
        a.commit();
        AaXtcWriter b(xtc,4,1000,true);
        b.writeFrame(25,.1,6.,6.25,7.,saved.x.data());b.close();
    }
    const auto bound=out.save();
    check(bound[1].size==2*initial[1].size && bound[3].size==2*initial[3].size,"trajectory append");
    const auto original=get(xtc);
    put(trr,"uncommitted",true);put(csv,"uncommitted",true);
    auto corrupt=original;corrupt.front()^=1;put(xtc,corrupt);
    auto recovery=out;
    for (auto& f:recovery.files) f.sha=cp::Sha256{};
    rejects([&]{recovery.verify(bound);},"output prefix mismatch");
    check(fs::file_size(trr)==bound[1].size+11 && fs::file_size(csv)==bound[0].size+11,
          "no truncation when another output failed verification");
    put(xtc,original);
    for (auto& f:recovery.files) f.sha=cp::Sha256{};
    rejects([&]{recovery.verify(bound,true);},"uncommitted");
    check(fs::file_size(trr)==bound[1].size+11,"reject extra bytes on a completed run without mutation");
    recovery.verify(bound);
    recovery.rollback(bound);
    recovery.verify(bound,true);
    check(fs::file_size(trr)==bound[1].size && get(csv)=="step,t\n0,0\n25,.1\n","verified prefix rollback");
    put(trr,"new");
    for (auto& f:recovery.files) f.sha=cp::Sha256{};
    rejects([&]{recovery.verify(bound);},"truncated");
}

static void shdCadenceCases()
{
    constexpr auto guarded=AaShdCadence::select(true);
    constexpr auto legacy=AaShdCadence::select(false);
    static_assert(!guarded.check(0) && !guarded.rebuild(0),"list boundary must rebuild unconditionally");
    static_assert(guarded.check(5) && !guarded.rebuild(5) && guarded.check(10) && guarded.rebuild(10),
                  "check and prune at 5, also rebuild at 10");
    static_assert(legacy.check(1) && legacy.rebuild(1),"no coarsening without the margins");
    for (const int epoch:{1,2,4,5,6,7,9,10,11,19,20,21,25,40,60,61,64,65,100,257})
        for (const auto cadence:{legacy,guarded})
            for (int restart=0;restart<epoch;++restart)
            {
                int lastCheck=restart,lastRebuild=restart;
                int checked=0,rebuilt=0;
                for (int s=restart;s<epoch*3;++s)
                {
                    const int pos=s%epoch;
                    const bool full=s==restart || !pos;
                    if (s-lastCheck>cadence.checkStride || s-lastRebuild>cadence.rebuildStride)
                        throw std::runtime_error("SHD probe gap exceeds the guaranteed look-ahead");
                    if (full) {lastRebuild=lastCheck=s;continue;}
                    if (cadence.check(pos)) {lastCheck=s;++checked;}
                    if (cadence.rebuild(pos))
                    {
                        if (lastCheck!=s) throw std::runtime_error("rebuild must follow a current check");
                        lastRebuild=s;++rebuilt;
                    }
                }
                check(checked==3*((epoch-1)/cadence.checkStride)-restart/cadence.checkStride,"skin count");
                check(rebuilt==3*((epoch-1)/cadence.rebuildStride)-restart/cadence.rebuildStride,"rebuild count");
            }
}

static void graphCacheCases()
{
    std::map<AaGraphKey,int> cache;
    int captures=0;
    const auto key=[](uint64_t mask){return AaGraphKey{0,64,false,0,~uint64_t(0),mask};};
    auto capture=[&]{return ++captures;};
    rejects([&]{aaCachedGraph(cache,key(0),[]()->int{throw std::runtime_error("capture error");});},
            "capture error");
    rejects([&]{aaCachedGraph(cache,key(0),[]{return 0;});},"empty CUDA graph");
    check(cache.empty(),"failed captures remain uncached");
    for (int i=0;i<int(kAaGraphLimit);++i)
        check(aaCachedGraph(cache,key(i),capture)==i+1,"first capture");
    for (int i=0;i<4096;++i)
    {
        check(!aaCachedGraph(cache,key(kAaGraphLimit+i),capture),"unseen key at capacity");
        const int slot=i%int(kAaGraphLimit);
        check(aaCachedGraph(cache,key(slot),capture)==slot+1,"cached graph retained at capacity");
    }
    check(cache.size()==kAaGraphLimit && captures==int(kAaGraphLimit),"bounded CUDA graph count");
}

static void graphCases()
{
    struct HostIntegrator
    {
        std::vector<AaStepFlags> steps;
        const auto& flags() const {return steps;}
        uint64_t pmeMask(int64_t s,int n) const
        {
            uint64_t result=0;
            for (int i=0;i<n;++i) if (steps[s+i].wPme) result|=uint64_t(1)<<i;
            return result;
        }
        uint64_t plainMask(int64_t s,int n) const
        {
            uint64_t result=0;
            for (int i=0;i<n;++i) if (!steps[s+i].calcVir && !steps[s+i].needKE) result|=uint64_t(1)<<i;
            return result;
        }
    };
    gmx5x::ScheduleConfig sched{};
    sched.nsteps=20003;
    sched.nstlist=25;sched.nstlistPrune=7;sched.nsttcouple=40;sched.nstpcouple=50;
    sched.nstcomm=37;sched.nstenergy=91;sched.nstcalcenergy=13;sched.nstlog=117;
    sched.usePCouple=true;sched.useTCouple=true;sched.useStopCM=true;
    const HostIntegrator integ{aaBuildFlagsTable(sched,2)};
    const auto host=[](int64_t s){return aaDue(s,197)||aaDue(s,1127)||s==6325;};
    for (int epoch:{1,7,25,40,60,64,100,257})
    {
        for (int64_t resume:{0,1,7,25,99,321})
        {
            AaGraphPlan plan{resume,sched.nsteps,351,1009,epoch,137,true};
            int64_t s=resume;
            while (s<sched.nsteps)
            {
                const int len=plan.length(s,host);
                if (!len) {check(host(s),"one-shot dispatch"); ++s;continue;}
                check(len<=64 && len<=epoch-s%epoch && s+len<=sched.nsteps,"graph boundaries");
                const auto key=plan.key(integ,s,len,true);
                check(std::get<2>(key)==(s==resume),"first SHD chunk");
                for (int i=0;i<len;++i)
                {
                    const auto u=s+i;
                    // A cached graph must carry exactly the same SHD actions as
                    // a direct host step, even for odd list and checkpoint periods.
                    const int pos=std::get<0>(key)+i;
                    const bool full=!pos || (!i && std::get<2>(key));
                    const bool expectFull=u==resume || u%epoch==0;
                    constexpr auto cadence=AaShdCadence::select(true);
                    const bool priorCheck=full && !std::get<2>(key);
                    if (full!=expectFull || priorCheck!=(u!=resume && u%epoch==0) ||
                        (!full && (cadence.check(pos)!=(u%epoch%5==0) ||
                                   cadence.rebuild(pos)!=(u%epoch%10==0))))
                        throw std::runtime_error("graph aliases an SHD probe or forced rebuild");
                    const bool calcVir=integ.flags()[size_t(u)].calcVir!=0;
                    if (((std::get<4>(key)>>i)&1)!=uint64_t(u%2==0) ||
                        ((std::get<5>(key)>>i)&1)!=uint64_t(calcVir) ||
                        host(u) || (i && (u==351 || aaDue(u,137) || aaDue(u,1009))))
                        throw std::runtime_error("phase alias or crossed output boundary");
                }
                s+=len;
            }
            check(s==sched.nsteps,"no lost tail");
        }
    }
    // With identical masks, only the initial skip distinguishes the SHD
    // graph at launch or aligned restart from a recurring epoch boundary.
    const HostIntegrator flat{std::vector<AaStepFlags>(1000)};
    for (int epoch:{1,25,40,60,100})
        for (int first:{0,epoch,2*epoch})
        {
            const AaGraphPlan p{first,999,0,0,epoch,0,false};
            const int len=std::min(64,epoch);
            const auto later=p.key(flat,first+epoch,len,true);
            check(p.key(flat,first,len,true)!=later,"skip only initial SHD retrospective check");
            check(p.key(flat,first+2*epoch,len,true)==later,"reuse recurring checked epoch");
            check(p.key(flat,first,len)==p.key(flat,first+epoch,len),"other list graphs unchanged");
        }
    AaGraphPlan odd{0,100,0,0,25,0,false};
    check(std::get<4>(odd.key(integ,0,25))!=std::get<4>(odd.key(integ,25,25)),"odd epoch PME phase alternates");
    check(std::get<4>(odd.key(integ,0,25))==std::get<4>(odd.key(integ,50,25)),"two epoch repeat");
}
int main() try
{
    std::string tmp=(fs::temp_directory_path()/"aa-frontend-XXXXXX").string();
    if (!::mkdtemp(tmp.data())) throw std::runtime_error("mkdtemp failed");
    struct Cleanup {fs::path path; ~Cleanup(){std::error_code ec;fs::remove_all(path,ec);}} cleanup{tmp};
    includeCases(tmp);
    macroCases(tmp);
    inputCases(tmp);
    dihedralCases();
    sparseCases();
    writerCases(tmp);
    checkpointCases(tmp);
    shdCadenceCases();
    graphCases();
    graphCacheCases();
    std::cout<<"AA-V2 host frontend PASS ("<<tested<<" assertions, 48 graph walks)\n";
    return 0;
}
catch(const std::exception& e)
{
    std::cerr<<"AA-V2 host frontend FAIL at assertion "<<tested<<": "<<e.what()<<"\n";
    return 1;
}
