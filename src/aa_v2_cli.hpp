// Shared CPU command-line frontend, also used by the CUDA entry point.
#ifndef GMX5X_AA_V2_CLI_HPP
#define GMX5X_AA_V2_CLI_HPP
#include "aa_v2_checkpoint.hpp"
#include "aa_trr_io.hpp"
#include "aa_lincs.cuh"
#include <random>

namespace gmx5x { namespace aa {
struct AaOptions
{
    AaMdp md;
    std::string mode, dir, gro, top, mdp, trr, frame, out, cpo, cpi;
    std::set<int64_t> spots;
    int npme=1, warmup=20, prune=10, plainBlock=64, plainConc=1, overlapSolute=-1;
    int trrEvery=0, solTrrEvery=0, solXtcEvery=0, allXtcEvery=0;
    double requestedMass=0;
    int64_t checkpointEvery=50000;
    float outer=-1, inner=-1, sw=-1;
    bool waterOnly=true, waterRequested=false, fullRequested=false;
    bool checkOnly=false, threeZone=false, single=false, smooth=false, noGraph=false;
    bool autoResume=false, checkpoint=false;
    std::string source(const std::string& name) const
    {
        namespace fs=std::filesystem;
        if (name.empty() || fs::path(name).is_absolute()) return name;
        if (!dir.empty() && fs::is_regular_file(fs::path(dir)/name)) return (fs::path(dir)/name).string();
        return name;
    }
};
inline const char* aaUsage()
{
    return R"HELP(gmx5x_aa_v2 [mdrun] --top FILE --gro FILE --mdp FILE --out-dir DIR
  --mode md|g0|g1-nve|g1-nvt|g1-npt|g2-nvt|g2-npt|bench
  --check-inputs     validate input and print settings before initializing CUDA
  --dir DIR          input directory (also accepts legacy --water-only or --full-ddao)
  --trr FILE | --frame-prefix PATH       overlay a full-precision start frame
  --npme 1|2         reciprocal-force stride (r-RESPA, not MPI ranks)
  --dt 0.002|0.004   timestep in ps (also 2|4 fs)
  --hmr [3|MASS]     factor 3 on raw inputs, preserve repartitioned masses
                     numeric 3 asserts factor 3, 3<MASS<=4 checks all H in u
  --lincs-order N --lincs-iter N   4 fs constrained solutes require at least 6 and 2
  --pme-grid stock|smooth|NX,NY,NZ      mesh from input box and fourierspacing
  --nsteps N         absolute target step, also on restart
  --nstlist N --prune N --ld-seed S --nstenergy N --nstcalcenergy N --nstlog N
  --nsttcouple N --nstpcouple N --nstcomm N --trr-every N --solute-xtc-every N
  --single-stream    one-chain graph (default), --no-graph disables graph replay
  --checkpoint FILE  write binary AA-V2 state (--cpo)
  --resume FILE      require existing checkpoint (--cpi)
  --auto-resume      use checkpoint if present, default DIR/state.cpt
  --checkpoint-every N    periodic checkpoint interval in steps (0 disables periodic)
  --same-sm          required on every resume, no cross-architecture bypass
SIGTERM/INT/USR1 requests a durable boundary checkpoint and exit 99.
)HELP";
}
inline AaOptions parseAaOptions(int argc,char** argv)
{
    using namespace aa_input;
    AaOptions o;
    std::map<std::string,std::string> args;
    const std::set<std::string> flags={"--water-only","--full-ddao","--npt","--3zone","--single-stream",
        "--auto-resume","--same-sm","--check-inputs","--no-graph"};
    const std::set<std::string> vals={"--mode","--dir","--gro","--top","--mdp","--frame-prefix","--trr","--out-dir",
        "--nsteps","--nstlist","--lincs-order","--lincs-iter","--prune","--npme","--dt","--pme-grid","--buf-outer","--buf-inner","--buf-sw",
        "--plain-block","--plain-conc","--overlap-solute","--nstcalcenergy","--nstenergy","--nstlog",
        "--nsttcouple","--nstpcouple","--nstcomm","--trr-every","--solute-trr-every","--solute-xtc-every",
        "--ld-seed","--warmup-epochs","--spot-steps","--checkpoint","--resume","--checkpoint-every"};
    for (int i=1;i<argc;++i)
    {
        std::string k=argv[i], value;
        if (i==1 && k=="mdrun") continue;
        if (k=="--cpi" || k=="-cpi") k="--resume";
        if (k=="--cpo" || k=="-cpo") k="--checkpoint";
        if (k=="-nsteps") k="--nsteps";
        if (k=="--hmr")
        {
            if (i+1<argc && argv[i+1][0]!='-') value=argv[++i];
        }
        else if (vals.count(k))
        {
            require(i+1<argc && *argv[i+1] && std::string(argv[i+1]).rfind("--",0)!=0,"missing value for "+k);
            value=argv[++i];
        }
        else require(flags.count(k)!=0,"unknown option "+k);
        require(args.emplace(k,value).second,"duplicate option "+k);
    }
    auto get=[&](const std::string& k,const std::string& fallback="") {return args.count(k)?args.at(k):fallback;};
    auto num=[&](const std::string& k,int f) {return args.count(k)?integer(args.at(k),k):f;};
    auto count=[&](const std::string& k,int64_t f) {return args.count(k)?integer64(args.at(k),k):f;};
    auto env=[&](const char* name,int f) {const char* p=std::getenv(name);return p?integer(p,name):f;};
    auto buffer=[&](const std::string& k){
        if (!args.count(k)) return -1.f;
        float x=float(real(args.at(k),k));
        require(x>0 && x<=10,"invalid "+k);
        return x;
    };
    o.dir=get("--dir",args.count("--top")?".":".work/aa_inputs/ddao");
    o.top=o.source(get("--top"));
    o.mdp=o.source(get("--mdp"));
    o.gro=o.source(get("--gro","pre_em.gro"));
    o.out=get("--out-dir",".work/m1_run");
    o.trr=get("--trr");o.frame=get("--frame-prefix");
    require(o.frame.empty() || o.trr.empty(),"choose only one frame source");
    o.mode=get("--mode",o.mdp.empty()?"g0":"md");
    const std::set<std::string> modes={"md","bench","g0","g1-nve","g1-nvt","g1-npt","g2-nvt","g2-npt"};
    require(modes.count(o.mode)!=0, "unknown mode "+o.mode);
    o.fullRequested=args.count("--full-ddao");o.waterRequested=args.count("--water-only");
    require(!(o.waterRequested && o.fullRequested),"conflicting legacy selections");
    o.waterOnly=!o.fullRequested;
    o.checkOnly=args.count("--check-inputs");o.threeZone=args.count("--3zone");
    o.single=args.count("--single-stream");o.noGraph=args.count("--no-graph");
    o.warmup=num("--warmup-epochs",20);
    o.npme=num("--npme",env("GMX5X_AA_NPME",1));
    o.plainBlock=num("--plain-block",env("GMX5X_AA_PLAIN_BLOCK",64));
    o.plainConc=num("--plain-conc",env("GMX5X_AA_PLAIN_CONC",1));
    o.overlapSolute=num("--overlap-solute",-1);
    o.outer=buffer("--buf-outer");o.inner=buffer("--buf-inner");o.sw=buffer("--buf-sw");
    require(o.npme==1 || o.npme==2,"--npme must be 1 or 2");
    require(o.warmup>=0 && (o.plainConc==0 || o.plainConc==1) && o.overlapSolute>=-1 && o.overlapSolute<=1 &&
            (o.plainBlock==0 || o.plainBlock==32 || o.plainBlock==64 || o.plainBlock==128),"invalid launch option");
    auto& m=o.md;
    double overrideDt=0;
    if (args.count("--dt"))
    {
        overrideDt=real(get("--dt"),"--dt");
        if (overrideDt==2 || overrideDt==4) overrideDt/=1000;
        require(overrideDt==.002 || overrideDt==.004,"supported --dt values are 0.002 and 0.004 ps");
    }
    if (!o.mdp.empty()) m=readAaMdp(o.mdp,overrideDt);
    else
    {
        m.vrescale=true;
        if (overrideDt!=0) m.dt=overrideDt;
        m.nstlist=100;
        m.nstenergy=m.nstcalcenergy=o.mode=="bench"?1000:100;
        m.nsteps=(o.mode=="g1-nve" ? 50000 : o.mode.rfind("g1-",0)==0 ? 260000 : o.mode.rfind("g2-",0)==0 ? 500000 : 1000000);
    }
    if (m.mts && !args.count("--npme") && !std::getenv("GMX5X_AA_NPME")) o.npme=2;
    if (o.mode=="g0" || o.mode=="g1-nve") m.vrescale=m.crescale=false;
    if (o.mode=="g1-npt" || o.mode=="g2-npt" || args.count("--npt"))
    {
        require(o.mode!="g1-nve" && o.mode!="g0","incompatible --npt");
        m.vrescale=m.crescale=true;
    }
    if (o.mode=="g1-nvt" || o.mode=="g2-nvt") {m.vrescale=true;m.crescale=false;}
    m.nsteps=count("--nsteps",o.mode=="g0"?1:m.nsteps);
    // An explicit MDP is authoritative. Only the no-MDP compatibility
    // preset selects stronger LINCS automatically at 4 fs.
    m.lincsOrder=num("--lincs-order",o.mdp.empty() && m.dt>.003 ? 6 : m.lincsOrder);
    m.lincsIter=num("--lincs-iter",o.mdp.empty() && m.dt>.003 ? 2 : m.lincsIter);
    require(m.lincsOrder>=1 && m.lincsOrder<=64 && m.lincsIter>=0 && m.lincsIter<=32,
            "invalid --lincs-order or --lincs-iter");
    m.requestHmr=args.count("--hmr")!=0;
    if (!get("--hmr").empty())
    {
        o.requestedMass=real(get("--hmr"),"--hmr");
        require(o.requestedMass>=3 && o.requestedMass<=4,"invalid --hmr target");
        require(o.requestedMass!=3 || m.massRepartitionFactor==1 || m.massRepartitionFactor==3,
                "--hmr 3 conflicts with mass-repartition-factor");
    }
    const auto grid=get("--pme-grid","stock");
    if (grid=="smooth") o.smooth=true;
    else if (grid!="stock")
    {
        std::istringstream s(grid);
        for (int i=0;i<3;++i)
        {
            std::string v;
            require(bool(std::getline(s,v,',')),"expected --pme-grid NX,NY,NZ");
            m.mesh[i]=integer(v,"--pme-grid");
            require(m.mesh[i]>=4 && m.mesh[i]<=256,"mesh dimension outside 4..256");
        }
        require(s.eof(),"extraneous PME grid values");
    }
    m.nstlist=num("--nstlist",m.nstlist);
    o.prune=num("--prune",std::min(10,m.nstlist));
    m.nstcalcenergy=num("--nstcalcenergy",m.nstcalcenergy);
    m.nstenergy=num("--nstenergy",m.nstenergy);
    m.nstlog=num("--nstlog",o.mdp.empty()?m.nstenergy:m.nstlog);
    m.nsttcouple=num("--nsttcouple",m.nsttcouple);
    m.nstpcouple=num("--nstpcouple",m.nstpcouple);
    m.nstcomm=num("--nstcomm",m.nstcomm);
    m.stopCM=m.nstcomm>0;
    m.ldSeed=count("--ld-seed",m.ldSeed);
    o.trrEvery=num("--trr-every",m.nstxout);
    o.solTrrEvery=num("--solute-trr-every",0);
    o.solXtcEvery=num("--solute-xtc-every",m.soluteOnlyXtc?m.nstxoutCompressed:0);
    o.allXtcEvery=m.soluteOnlyXtc?0:m.nstxoutCompressed;
    require(m.nsteps>=0 && m.nsteps<INT32_MAX && m.nstlist>0 && m.nstlist<=1000000 && o.prune>=0 &&
            m.nstcalcenergy>=0 && m.nstenergy>=0 && m.nstlog>=0 && m.nstcomm>=0 &&
            o.trrEvery>=0 && o.solTrrEvery>=0 && o.solXtcEvery>=0 && (!m.vrescale || m.nsttcouple>0) &&
            (!m.crescale || m.nstpcouple>0),"invalid step count or interval");
    if (o.npme==2) aaCheckMtsIntervals(m); // Recheck effective CLI overrides.
    require(o.mode!="bench" || m.nsteps>0,"empty benchmark");
    for (std::istringstream ss(get("--spot-steps"));ss.good();)
    {
        std::string v;
        if (!std::getline(ss,v,',')) break;
        const auto s=integer64(v,"--spot-steps");
        require(s>=0 && s<=m.nsteps && o.spots.insert(s).second,"invalid or duplicate spot step");
    }
    o.cpo=get("--checkpoint");o.cpi=get("--resume");o.autoResume=args.count("--auto-resume");
    o.checkpointEvery=count("--checkpoint-every",o.checkpointEvery);
    require(o.checkpointEvery>=0,"invalid checkpoint interval");
    o.checkpoint=!o.cpo.empty() || !o.cpi.empty() || o.autoResume || args.count("--checkpoint-every") || o.mode=="md";
    require(!o.checkpoint || (o.mode!="g0" && o.mode!="bench"),"G0 and benchmark do not accept checkpoint options");
    if (o.checkpoint && o.cpo.empty()) o.cpo=o.cpi.empty()?o.out+"/state.cpt":o.cpi;
    if (o.checkpoint)
    {
        const auto path=fs::weakly_canonical(fs::absolute(o.cpo));
        const auto root=fs::weakly_canonical(fs::absolute(o.out));
        if (path.parent_path()==root)
        {
            const auto name=path.filename().string();
            const std::set<std::string> managed={".aa.lock",".aa.lock.exclusive","run_summary.json","energies.csv",
                    "traj.trr","solute.trr","traj.xtc","solute.xtc"};
            require(!managed.count(name),"checkpoint conflicts with engine output: "+name);
            if (name.rfind("spot_",0)==0)
                for (auto s:o.spots)
                {
                    const auto prefix="spot_"+std::to_string(s);
                    for (const auto suffix:{".json",".trr",".trr.part","_forces.f64","_list_inner.i32","_list_core.i32"})
                        require(name!=prefix+suffix,"checkpoint conflicts with spot output: "+name);
                }
        }
    }
    if (o.autoResume && o.cpi.empty() && fs::exists(o.cpo)) o.cpi=o.cpo;
    return o;
}

inline void aaValidateMasses(const AaLoadedSystem& s,const AaOptions& opt)
{
    using aa_input::require;
    const bool hasHmr=s.hydrogenMass>=2 || s.params.mH>=2;
    require((!opt.md.requestHmr && opt.md.massRepartitionFactor==1) || hasHmr,"HMR was requested but no masses changed");
    // A bare flag preserves already modified masses. Numeric 3 means the
    // stock factor, including for spellings such as 3.0. Pre-repartitioned
    // inputs have no original mass, so accept only the standard 1.008 u
    // reference for that assertion. Other numbers assert the final mass.
    double target=opt.requestedMass;
    if (target==3) target=s.appliedHmrMass>0 ? s.appliedHmrMass : 3.f*1.008f;
    if (target>0 && s.nWaters)
        require(std::abs(s.params.mH-target)<.0001,"unexpected HMR mass on TIP3P water");
    if (opt.md.dt>.002) require(hasHmr,"4 fs requires an HMR topology or --hmr");
    if (opt.md.dt>.002 && s.nWaters)
        require(s.params.mH>=2.9f && s.params.mH<=4.04f,
                "4 fs requires HMR on TIP3P water as well as the solute");
    if (opt.md.dt>.003 && !s.constraints.empty())
        require(opt.md.lincsOrder>=6 && opt.md.lincsIter>=2,
                "4 fs constrained solutes require lincs-order >= 6 and lincs-iter >= 2");
    // As grompp (check_bonds_timestep): fewer than 5 steps per vibration of a flexible bond is an error.
    for (const auto& b:s.bonds)
    {
        const double m1=s.solMass[b.i],m2=s.solMass[b.j];
        if (!(b.kb>0 && m1>0 && m2>0)) continue;
        const double fs=2000*M_PI*std::sqrt(m1*m2/((m1+m2)*b.kb));
        require(fs>=5000*opt.md.dt,"solute bond "+std::to_string(b.i+1)+"-"+std::to_string(b.j+1)+" vibrates in "+
                std::to_string(fs)+" fs, fewer than 5 time steps. Use a smaller --dt or constrain it");
    }
    std::vector<unsigned> bonds(s.solMass.size());
    for (const auto& c:s.constraints) {++bonds[c.i];++bonds[c.j];}
    for (size_t i=0;i<s.solHydrogen.size();++i)
    {
        if (!s.solHydrogen[i]) continue;
        const auto m=s.solMass[i];
        if (hasHmr) require(m>=2.9f && m<=4.04f,"incomplete solute HMR");
        if (opt.md.dt>.002) require(bonds[i]==1,"4 fs requires one constraint per solute H");
        if (target>0) require(std::abs(m-target)<.0001,"unexpected HMR mass on solute");
    }
}
inline size_t aaInputOffset(const AaLoadedSystem& s,size_t i)
{
    return size_t(s.inputAtom.at(i))*3;
}
template<class T> inline void aaToInputOrder(const AaLoadedSystem& s,std::vector<T>& values,size_t stride=3)
{
    if (s.inputOrdered || values.empty()) return;
    aa_input::require(values.size()==stride*s.inputAtom.size(),"invalid reordered array length");
    std::vector<T> out(values.size());
    for (size_t i=0;i<s.inputAtom.size();++i)
        std::copy_n(values.data()+i*stride,stride,out.data()+size_t(s.inputAtom[i])*stride);
    values.swap(out);
}
inline void aaSetFrame(AaLoadedSystem& s,const std::vector<float>& x,const std::vector<float>& v,
                       const float box[3],bool fromInput)
{
    using aa_input::require;
    const size_t n=s.inputAtom.size();
    require(x.size()==n*3 && v.size()==n*3, "start frame atom count mismatch");
    require(box[0]>0 && box[1]>0 && box[2]>0 && std::isfinite(box[0]*box[1]*box[2]),"invalid frame box");
    s.box=makeAaBoxState(box[0],box[1],box[2]);
    const auto set=[&](size_t atom,float4& p,float4& vel) {
        const size_t b=fromInput?aaInputOffset(s,atom):atom*3;
        p.x=x[b];p.y=x[b+1];p.z=x[b+2];
        vel.x=v[b];vel.y=v[b+1];vel.z=v[b+2];
        if (!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.z)||
            !std::isfinite(vel.x)||!std::isfinite(vel.y)||!std::isfinite(vel.z))
            throw std::runtime_error("non-finite frame at atom "+std::to_string(atom));
    };
    for (size_t i=0;i<s.solXQ.size();++i) set(i,s.solXQ[i],s.solVM[i]);
    for (size_t i=0;i<s.wO.size();++i)
    {
        const size_t a=s.solXQ.size()+3*i;
        set(a,s.wO[i],s.vO[i]);set(a+1,s.wH1[i],s.vH1[i]);set(a+2,s.wH2[i],s.vH2[i]);
    }
    s.hasVelocities=true;
}
inline void aaOverlay(AaLoadedSystem& s,const AaOptions& opt)
{
    if (opt.frame.empty() && opt.trr.empty()) return;
    std::vector<float> x,v;
    float b[3]{};
    if (!opt.trr.empty()) readTrrFrame0(opt.trr,x,v,b);
    else
    {
        auto read=[&](const std::string& suffix,size_t n) {
            const auto path=opt.frame+suffix;
            std::ifstream in(path,std::ios::binary);
            std::vector<float> a(n);
            aa_input::require(in.read(reinterpret_cast<char*>(a.data()),std::streamsize(n*sizeof(float))) &&
                              in.peek()==std::ifstream::traits_type::eof(), "missing, short or overlong frame: "+path);
            return a;
        };
        x=read("_x.f32",3*s.inputAtom.size());v=read("_v.f32",3*s.inputAtom.size());
        const auto n=std::filesystem::file_size(opt.frame+"_box.f32")==36?9:3;
        const auto box=read("_box.f32",n);
        if (n==9)
        {
            for (int i:{1,2,3,5,6,7}) aa_input::require(box[i]==0,"triclinic frame unsupported");
            b[0]=box[0];b[1]=box[4];b[2]=box[8];
        }
        else std::copy_n(box.data(),3,b);
    }
    aaSetFrame(s,x,v,b,true);
}

// Canonical host-side ordering. Only used by G0, explicit state overlays,
// fresh velocity generation and checkpoint recovery, never in the MD loop.
inline void aaFrameVectors(const AaLoadedSystem& s,std::vector<float>& x,std::vector<float>& v)
{
    const size_t n=s.inputAtom.size();
    x.resize(3*n);v.resize(3*n);
    auto put=[&](size_t i,const float4& p,const float4& u) {
        x[i*3]=p.x;x[i*3+1]=p.y;x[i*3+2]=p.z;
        v[i*3]=u.x;v[i*3+1]=u.y;v[i*3+2]=u.z;
    };
    for (size_t i=0;i<s.solXQ.size();++i) put(i,s.solXQ[i],s.solVM[i]);
    for (size_t w=0;w<s.wO.size();++w)
    {
        const size_t i=s.solXQ.size()+3*w;
        put(i,s.wO[w],s.vO[w]);put(i+1,s.wH1[w],s.vH1[w]);put(i+2,s.wH2[w],s.vH2[w]);
    }
}
inline void aaPrepareStart(AaLoadedSystem& sys,const AaOptions& o,int ndof)
{
    using aa_input::require;
    const auto& m=o.md;
    if (!o.cpi.empty() || !o.frame.empty() || !o.trr.empty() || o.mode=="g0" || (m.continuation && !m.genVel)) return;
    std::vector<float> x,v;
    aaFrameVectors(sys,x,v);
    const size_t n=sys.inputAtom.size(), ns=sys.solXQ.size();
    const double box[]={sys.box.box.x,sys.box.box.y,sys.box.box.z};
    auto mass=[&](size_t i){return double(i<ns?sys.solMass[i]:(i-ns)%3?sys.params.mH:sys.params.mO);};
    if (m.genVel)
    {
        const uint64_t seed=m.genSeed==-1 ? uint64_t(std::random_device{}()) : uint64_t(m.genSeed);
        std::fprintf(stderr,"AA_INIT gen_seed=%llu source=maxwell-projected\n",static_cast<unsigned long long>(seed));
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> normal(0,1);
        double mom[3]={},total=0;
        for (size_t i=0;i<n;++i)
        {
            total+=mass(i);
            for (size_t d=0;d<3;++d)
            {
                v[3*i+d]=float(normal(rng)*std::sqrt(gmx5x::c_boltz*m.genTemp/mass(i)));
                mom[d]+=mass(i)*v[3*i+d];
            }
        }
        if (m.stopCM) for (size_t i=0;i<v.size();++i) v[i]-=float(mom[i%3]/total);
    }
    // Project positions and velocities onto the active distance constraints
    // in double precision before rounding them to the device state.
    std::vector<double> r(x.begin(),x.end()), u(v.begin(),v.end());
    for (int pass=0;pass<2;++pass)
    {
        for (int it=0;;++it)
        {
            double maxDelta=0;
            auto project=[&](size_t i,size_t j,double d) {
                double dx[3],rr=0,dv=0;
                for (size_t k=0;k<3;++k)
                {
                    dx[k]=r[3*i+k]-r[3*j+k];
                    dx[k]-=std::nearbyint(dx[k]/box[k])*box[k];
                    rr+=dx[k]*dx[k];dv+=dx[k]*(u[3*i+k]-u[3*j+k]);
                }
                if (!(rr>1.e-12)) throw std::runtime_error("degenerate initial constraint");
                const double diff=pass==0 ? 1-d/std::sqrt(rr) : dv/rr;
                maxDelta=std::max(std::abs(diff),maxDelta);
                const double factor=diff/(1/mass(i)+1/mass(j));
                auto& a=pass==0?r:u;
                for (size_t k=0;k<3;++k)
                {
                    a[3*i+k]-=dx[k]*factor/mass(i);
                    a[3*j+k]+=dx[k]*factor/mass(j);
                }
            };
            for (const auto& c:sys.constraints) project(size_t(c.i),size_t(c.j),c.r0);
            for (size_t i=ns;i<n;i+=3)
            {
                project(i,i+1,sys.params.dOH);project(i,i+2,sys.params.dOH);project(i+1,i+2,sys.params.dHH);
            }
            if (maxDelta<1.e-8) break;
            require(it<250, "initial constraint projection did not converge");
        }
    }
    double factor=1;
    if (m.genVel)
    {
        double twiceKe=0;
        for (size_t i=0;i<u.size();++i) twiceKe+=mass(i/3)*u[i]*u[i];
        require(twiceKe>0,"zero kinetic energy in generated frame");
        factor=std::sqrt(ndof*gmx5x::c_boltz*m.genTemp/twiceKe);
    }
    for (size_t i=0;i<u.size();++i) {x[i]=float(r[i]);v[i]=float(u[i]*factor);}
    const float diag[3]={sys.box.box.x,sys.box.box.y,sys.box.box.z};
    aaSetFrame(sys,x,v,diag,false);
}

inline AaLoadedSystem aaReadInputs(const AaOptions& o)
{
    auto s=o.top.empty()
       ? loadAaDdaoSystem(o.dir+"/atomtypes.itp",o.dir+"/SURF74__q0__pH4p8-AA.itp",o.gro,o.waterOnly,.5,.833333,o.md)
       : loadAaSystem(o.top,o.gro,o.md);
    aa_input::require(!(o.waterRequested && s.nSolute) && !(o.fullRequested && !s.nSolute),
                      "explicit topology conflicts with solute selection");
    aaValidateMasses(s,o);
    if ((o.mode=="g0" || !o.spots.empty()) && !o.checkOnly)
        aa_input::require(s.inputAtom.size()<=100000 && size_t(s.nSolute)*size_t(s.nSolute)<=size_t(1)<<26,
                          "G0 pair export exceeds host limit, use production md mode");
    aa_input::require((!o.solXtcEvery && !o.solTrrEvery) || s.nSolute>0, "solute-only output on a water-only box");
    if (!s.constraints.empty())
    {
        // Even --check-inputs must refuse a topology unsupported by the
        // production LINCS backend before any device allocation.
        std::vector<int> ci,cj;
        std::vector<float> lengths,invMass;
        for (const auto& c:s.constraints)
        {
            ci.push_back(c.i); cj.push_back(c.j); lengths.push_back(c.r0);
        }
        for (const auto& velocity:s.solVM) invMass.push_back(velocity.w);
        (void)aaBuildLincsTopology(s.nSolute,ci,cj,lengths,invMass);
    }
    aaOverlay(s,o);
    aa_input::require(std::min({s.box.box.x,s.box.box.y,s.box.box.z})>2*o.md.rcoulomb,"box smaller than twice cutoff");
    return s;
}
inline checkpoint::Header aaCheckpointSpec(const AaLoadedSystem& s,const AaOptions& o,int sm)
{
    const auto& m=o.md;
    checkpoint::Header h;
    h.nSolute=s.nSolute;h.nWaters=s.nWaters;h.sm=sm;h.dt=m.dt;h.target=m.nsteps;h.ldSeed=m.ldSeed;
    h.npme=o.npme;h.hmr=(s.hydrogenMass>=2 || s.params.mH>=2);
    h.grid[0]=s.params.pmeNx;h.grid[1]=s.params.pmeNy;h.grid[2]=s.params.pmeNz;
    h.box[0]=s.box.box.x;h.box[1]=s.box.box.y;h.box[2]=s.box.box.z;
    checkpoint::Sha256 sig;
    checkpoint::bindTopology(sig,s);
    sig.string(o.mode);
    for (const auto x:{m.dt,m.tauT,m.tauP,m.refT,m.refP,m.compressibility,m.lincsWarnAngle,m.xtcPrecision,
                       m.ewaldRtol,m.rvdw,m.rvdwSwitch}) sig.value(x);
    for (const auto x:{m.nstlist,m.nsttcouple,m.nstpcouple,m.nstcomm,m.nstcalcenergy,m.nstenergy,m.nstlog,
                       m.nstvout,m.nstfout,m.lincsOrder,m.lincsIter,o.trrEvery,o.solTrrEvery,o.solXtcEvery,
                       o.allXtcEvery,o.prune,o.npme}) sig.value(x);
    sig.value(o.inner);sig.value(o.outer);sig.value(o.sw);
    sig.value(m.vrescale);sig.value(m.crescale);sig.value(m.stopCM);sig.value(m.ldSeed);
    h.signature=sig.digest();
    return h;
}
}} // namespace gmx5x::aa
#endif
