// Host-side AA-V2 input policy. No shell preprocessing or CUDA runtime needed.
#ifndef GMX5X_AA_V2_INPUTS_HPP
#define GMX5X_AA_V2_INPUTS_HPP
#include <algorithm>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gmx5x { namespace aa {
namespace aa_input {
using Words = std::vector<std::string>;
namespace fs = std::filesystem;
inline void require(bool ok, const std::string& what)
{
    if (!ok) throw std::runtime_error(what);
}
inline std::string trim(const std::string& s)
{
    const auto b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return {};
    return s.substr(b, s.find_last_not_of(" \t\r\n") - b + 1);
}
inline std::string clean(const std::string& s) { return trim(s.substr(0, s.find(';'))); }
inline std::string key(std::string s)
{
    for (char& c : s) c = c == '_' ? '-' : char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
inline Words words(const std::string& line)
{
    Words out;
    std::istringstream in(line);
    for (std::string w; in >> w;) out.push_back(std::move(w));
    return out;
}
inline int64_t integer64(const std::string& s, const std::string& field)
{
    char* e = nullptr;
    errno = 0;
    const auto v = std::strtoll(s.c_str(), &e, 10);
    if (errno || e == s.c_str() || e != s.c_str() + s.size())
        throw std::runtime_error(field + " expects an integer, got " + s);
    return static_cast<int64_t>(v);
}
inline int32_t integer(const std::string& s, const std::string& field = "index")
{
    const auto v = integer64(s, field);
    if (v < INT32_MIN || v > INT32_MAX) throw std::runtime_error(field + " outside int32");
    return int32_t(v);
}
inline double real(const std::string& s, const std::string& field = "parameter")
{
    char* e = nullptr;
    errno = 0;
    const double v = std::strtod(s.c_str(), &e);
    if (errno || e == s.c_str() || e != s.c_str() + s.size() || !std::isfinite(v) ||
        std::abs(v) > std::numeric_limits<float>::max() || (v != 0 && float(v) == 0))
        throw std::runtime_error(field + " expects a finite number representable in FP32, got " + s);
    return v;
}
inline size_t product(size_t a, size_t b)
{
    if (b && a > SIZE_MAX / b) throw std::overflow_error("AA array size overflow");
    return a*b;
}
inline int32_t count32(size_t x)
{
    if (x > size_t(INT32_MAX)) throw std::overflow_error("AA index exceeds INT32_MAX");
    return int32_t(x);
}
inline bool macroName(const std::string& s)
{
    if (s.empty() || std::isdigit(static_cast<unsigned char>(s.front()))) return false;
    return std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isalnum(c) || c == '_'; });
}
} // namespace aa_input

struct AaMdp
{
    double dt = .002, rcoulomb = 1.2, rvdw = 1.2, rvdwSwitch = 1.0, rlist = 0.0;
    double fourierSpacing = .12, ewaldRtol = 1.e-5;
    int32_t mesh[3] = {};
    double massRepartitionFactor = 1;
    bool requestHmr = false;
    double refT = 300, tauT = 1, refP = 1, tauP = 5, compressibility = 4.5e-5;
    double genTemp = 300, lincsWarnAngle = 30;
    int64_t nsteps = 0, ldSeed = 12345, genSeed = -1;
    int32_t nstlist = 20, nstenergy = 1000, nstcalcenergy = 100, nstlog = 1000;
    int32_t nsttcouple = 100, nstpcouple = 100, nstcomm = 100, nstxoutCompressed = 0;
    int32_t nstxout = 0, nstvout = 0, nstfout = 0, lincsOrder = 4, lincsIter = 1;
    double xtcPrecision = 1000;
    bool mts = false;
    bool genVel = false, continuation = true, vrescale = false, crescale = false;
    bool stopCM = true, soluteOnlyXtc = false, forceSwitch = true;
    std::string constraints = "h-bonds";
    std::vector<std::pair<std::string,std::string>> defines; // preserve -D declaration order
    std::vector<std::string> includeDirs;
};

// GROMACS inputrec.cpp, ir_optimal_nst{t,p}couple for one V-rescale
// group and isotropic C-rescale. Only pressure is aligned to the MTS stride.
inline int aaAutoCoupling(double tau, double dt, bool pressure, bool mts)
{
    constexpr int target=100;
    const int resolution=pressure ? 25 : 5;
    const int stride=(pressure && mts) ? 2 : 1;
    const float tauReal=float(tau);
    if (target*dt<=tauReal/resolution) return target;
    // Validate before integer conversion, including on inactive groups.
    if (!(tauReal>0)) return target;
    int n=std::max(stride,int(tauReal/(dt*resolution)+.001));
    if (stride==2) return n-n%2;
    while (target%n!=0) --n;
    return n;
}

// GROMACS checkMtsRequirements for reciprocal-only level 2, factor 2.
// The independent --npme preset does not opt an MDP into stock MTS.
inline void aaCheckMtsIntervals(const AaMdp& m)
{
    if (!m.mts) return;
    const auto even=[](int32_t n,const char* field) {
        if (n%2!=0) throw std::runtime_error(std::string("mts=yes requires even ")+field);
    };
    even(m.nstcalcenergy,"nstcalcenergy");
    even(m.nstenergy,"nstenergy");
    even(m.nstlog,"nstlog");
    even(m.nstfout,"nstfout");
    if (m.crescale) even(m.nstpcouple,"nstpcouple");
}

inline AaMdp readAaMdp(const std::string& path, double overrideDt=0)
{
    using namespace aa_input;
    std::ifstream f(path);
    require(bool(f), "cannot read MDP " + path);
    AaMdp m;
    // The supplied md.mdp and npt.mdp spell out force-switch. Plain GROMACS
    // Cut-off defaults to potential-shift when vdw-modifier is absent.
    // Legacy no-MDP presets are separate. For file inputs do not infer
    // the benchmark's timestep, cutoff, switch distance or list cadence.
    m.dt=.001;
    m.rcoulomb=m.rvdw=1.;
    m.rvdwSwitch=0;
    m.nstlist=10;
    m.nstpcouple=m.nsttcouple=-1;
    m.forceSwitch = false;
    m.continuation = false;
    m.constraints = "none";
    std::map<std::string,std::string> opts;
    size_t lineno = 0;
    for (std::string line; std::getline(f,line);)
    {
        ++lineno;
        const auto s = clean(line);
        if (s.empty()) continue;
        const auto eq = s.find('=');
        const std::string k = key(trim(s.substr(0,eq)));
        const std::string where = path + ":" + std::to_string(lineno);
        require(!k.empty() && eq != std::string::npos, where + " expected key = value");
        require(opts.emplace(k,trim(s.substr(eq+1))).second, where + " duplicate MDP option " + k);
    }
    require(!f.bad(), "error reading MDP " + path);
    const std::map<std::string, double*> reals = {
        {"mass-repartition-factor",&m.massRepartitionFactor},{"dt",&m.dt},{"rcoulomb",&m.rcoulomb},{"rvdw",&m.rvdw},{"rvdw-switch",&m.rvdwSwitch},
        {"rlist",&m.rlist},{"fourierspacing",&m.fourierSpacing},{"ewald-rtol",&m.ewaldRtol},
        {"ref-t",&m.refT},{"ref-p",&m.refP},{"tau-t",&m.tauT},{"tau-p",&m.tauP},
        {"compressibility",&m.compressibility},{"gen-temp",&m.genTemp},{"lincs-warnangle",&m.lincsWarnAngle},
        {"compressed-x-precision",&m.xtcPrecision}};
    const std::map<std::string,int32_t*> ints = {
        {"nstlist",&m.nstlist},{"nstenergy",&m.nstenergy},{"nstcalcenergy",&m.nstcalcenergy},
        {"nstlog",&m.nstlog},{"nsttcouple",&m.nsttcouple},{"nstpcouple",&m.nstpcouple},
        {"nstcomm",&m.nstcomm},{"nstxout-compressed",&m.nstxoutCompressed},{"nstxout",&m.nstxout},
        {"nstvout",&m.nstvout},{"nstfout",&m.nstfout},{"lincs-order",&m.lincsOrder},
        {"lincs-iter",&m.lincsIter},{"fourier-nx",&m.mesh[0]},{"fourier-ny",&m.mesh[1]},{"fourier-nz",&m.mesh[2]}};
    const std::map<std::string,std::string> only = {
        {"integrator","md"},{"pbc","xyz"},{"cutoff-scheme","verlet"},{"vdwtype","cut-off"},
        {"coulombtype","pme"},{"coulomb-modifier","potential-shift"},{"ewald-geometry","3d"},
        {"dispcorr","no"},{"tc-grps","system"},{"pcoupltype","isotropic"},{"constraint-algorithm","lincs"},
        {"comm-grps","system"},{"energygrps","system"},{"refcoord-scaling","no"},{"free-energy","no"},
        {"pull","no"},{"annealing","no"},{"periodic-molecules","no"}};
    for (const auto& kv : opts)
    {
        const auto& k = kv.first;
        const auto& v = kv.second;
        const std::string t = key(v);
        const auto accept = [&](bool b) {require(b, path + ": unsupported " + k + " = " + v);};
        if (reals.count(k)) {*reals.at(k) = real(v,k); continue;}
        if (ints.count(k)) {*ints.at(k) = integer(v,k); continue;}
        if (only.count(k)) {accept(t == only.at(k) || (t.empty() && (k == "comm-grps" || k == "energygrps"))); continue;}
        if (k == "nsteps") m.nsteps = integer64(v,k);
        else if (k == "mts") {accept(t=="yes" || t=="no");m.mts=t=="yes";}
        else if (k == "mts-levels" || k == "mts-level2-factor") accept(integer(v,k)==2);
        else if (k == "mts-level2-forces") accept(t=="longrange-nonbonded");
        else if (k == "ld-seed") m.ldSeed = integer64(v,k);
        else if (k == "gen-seed") m.genSeed = integer64(v,k);
        else if (k == "tcoupl") {accept(t == "v-rescale" || t == "no"); m.vrescale = (t != "no");}
        else if (k == "pcoupl") {accept(t == "c-rescale" || t == "no"); m.crescale = (t != "no");}
        else if (k == "vdw-modifier") {accept(t == "force-switch" || t == "potential-shift"); m.forceSwitch = (t == "force-switch");}
        else if (k == "constraints") {accept(t == "h-bonds" || t == "none" || t == "all-bonds"); m.constraints = t;}
        else if (k == "comm-mode") {accept(t == "linear" || t == "none"); m.stopCM = t == "linear";}
        else if (k == "gen-vel") {accept(t == "yes" || t == "no"); m.genVel = t == "yes";}
        else if (k == "continuation") {accept(t == "yes" || t == "no"); m.continuation = t == "yes";}
        else if (k == "compressed-x-grps") {accept(t == "dt2-solute" || t == "system" || t.empty()); m.soluteOnlyXtc = t == "dt2-solute";}
        else if (k == "epsilon-r") accept(real(v,k) == 1);
        else if (k == "epsilon-surface" || k == "init-step" || k == "tinit") accept(real(v,k) == 0);
        else if (k == "pme-order") accept(integer(v,k) == 4);
        else if (k == "define" || k == "include")
        {
            for (const auto& token : words(v))
            {
                accept(token.size() > 2 && token.compare(0,2,k=="define" ? "-D" : "-I")==0);
                const auto arg = token.substr(2);
                if (k == "include") m.includeDirs.push_back(arg);
                else
                {
                    const auto eq = arg.find('=');
                    const auto name = arg.substr(0,eq);
                    accept(macroName(name));
                    m.defines.emplace_back(name,eq == std::string::npos ? "" : arg.substr(eq+1));
                }
            }
        }
        else accept(false);
    }
    if (m.mts)
        require(opts.count("mts-level2-forces") && opts.count("mts-level2-factor"),
                "mts=yes requires longrange-nonbonded and level2 factor 2");
    else
        require(!opts.count("mts-level2-forces") && !opts.count("mts-level2-factor") && !opts.count("mts-levels"),
                "MTS levels require mts=yes");
    require(opts.count("coulombtype"),path+": explicit coulombtype = PME required (Cut-off default unsupported)");
    // The no-MDP defaults are not substitutes for required coupling input.
    if (m.vrescale)
        for (const char* k : {"tc-grps","tau-t","ref-t"})
            require(opts.count(k),path+": V-rescale requires "+k);
    if (m.crescale)
        for (const char* k : {"ref-p","compressibility"})
            require(opts.count(k),path+": C-rescale requires "+k);
    if (overrideDt!=0) m.dt=overrideDt;
    if (!m.forceSwitch) m.rvdwSwitch = 0;
    if (m.nstcalcenergy==-1) m.nstcalcenergy=100;
    require(m.massRepartitionFactor>=1 && m.massRepartitionFactor<=4,"invalid mass-repartition-factor");
    require(m.dt == .002 || m.dt == .004, "AA-V2 supports only 0.002 or 0.004 ps");
    require(m.nsteps >= 0 && m.nstlist > 0 && m.nstenergy >= 0 && m.nstlog >= 0 && m.nstcalcenergy >= 0 &&
            m.nstcomm >= 0 && m.nstxout >= 0 && m.nstvout >= 0 && m.nstfout >= 0 && m.nstxoutCompressed >= 0,
            "negative cadence or invalid nsteps/nstlist");
    if (!m.stopCM || m.nstcomm == 0) {m.nstcomm = 0; m.stopCM = false;}
    if (m.nsttcouple == -1) m.nsttcouple=aaAutoCoupling(m.tauT,m.dt,false,m.mts);
    if (m.nstpcouple == -1) m.nstpcouple=aaAutoCoupling(m.tauP,m.dt,true,m.mts);
    require(!m.vrescale || (m.tauT > 0 && m.refT > 0 && m.nsttcouple > 0), "invalid V-rescale options");
    require(!m.crescale || (m.vrescale && m.tauP > 0 && m.compressibility > 0 && m.nstpcouple > 0),
            "C-rescale requires V-rescale and positive tau-p, compressibility and nstpcouple");
    // Check the requested interval before a smaller nstenergy can hide it.
    aaCheckMtsIntervals(m);
    if (m.nstenergy>0) m.nstcalcenergy=std::min(m.nstcalcenergy,m.nstenergy);
    require(!m.genVel || (m.genTemp > 0 && !m.continuation), "gen-vel requires positive temperature and continuation=no");
    require(m.lincsOrder >= 1 && m.lincsOrder <= 64 && m.lincsIter >= 0 && m.lincsIter <= 32 &&
            m.lincsWarnAngle > 0 && m.lincsWarnAngle <= 90 && m.xtcPrecision > 0, "invalid LINCS or XTC parameter");
    require(m.rcoulomb == m.rvdw && m.rcoulomb > 0 && (m.rlist == 0 || m.rlist >= m.rcoulomb) &&
            (!m.forceSwitch || (m.rvdwSwitch > 0 && m.rvdwSwitch < m.rvdw)), "require rcoulomb == rvdw, valid switching and rlist");
    require(m.ewaldRtol >= 1.e-7 && m.ewaldRtol <= 1.e-3 && m.fourierSpacing > 0, "unsupported PME tolerance or spacing");
    require((m.mesh[0] == 0 && m.mesh[1] == 0 && m.mesh[2] == 0) ||
            (m.mesh[0]>=4 && m.mesh[1]>=4 && m.mesh[2]>=4), "specify all three PME dimensions or none");
    return m;
}

namespace aa_input {
struct SourceLine
{
    std::string where;
    Words fields;
};

// Subset of grompp's object-like preprocessor. Relative includes are resolved
// at their point of use. No evaluation of shell expressions or arithmetic.
class Reader
{
    std::vector<std::pair<std::string,std::string>> definitions_;
    std::vector<fs::path> search_;
    std::vector<SourceLine> out_;
    size_t total_ = 0;
    auto findDefinition(const std::string& name)
    {
        return std::find_if(definitions_.begin(),definitions_.end(),
                            [&](const auto& item){return item.first==name;});
    }
    void define(const std::string& name,const std::string& value)
    {
        require(macroName(name),"invalid macro name");
        const auto it=findDefinition(name);
        if (it==definitions_.end()) definitions_.emplace_back(name,value);
        else it->second=value; // Redefinition keeps its position. #undef removes it.
    }
    // As in gmxcpp, each definition gets one pass, in declaration order.
    // Empty definitions participate only in conditional directives.
    void expand(std::string& line,const std::string& where) const
    {
        const auto inWord=[](unsigned char c){return std::isalnum(c) || c=='_';};
        for (const auto& [name,value] : definitions_)
        {
            if (value.empty()) continue;
            std::string out;
            size_t copied=0;
            for (size_t pos=line.find(name); pos!=std::string::npos; pos=line.find(name,pos+name.size()))
            {
                const auto end=pos+name.size();
                if ((pos!=0 && inWord(line[pos-1])) || (end<line.size() && inWord(line[end]))) continue;
                if (out.size()+(pos-copied)+value.size()>=(1u<<20))
                    throw std::runtime_error(where+" macro expansion limit");
                out.append(line,copied,pos-copied);
                out+=value;
                copied=end;
            }
            if (copied)
            {
                require(out.size()+line.size()-copied<(1u<<20),where+" macro expansion limit");
                out.append(line,copied);
                line.swap(out);
            }
        }
    }
    void read(const fs::path& path, unsigned depth)
    {
        require(depth <= 48, "cyclic or too deeply nested topology includes at " + path.string());
        std::ifstream f(path);
        require(bool(f), "cannot open topology " + path.string());
        struct Branch { bool parent, taken, hasElse; };
        std::vector<Branch> branches;
        bool enabled = true;
        size_t line = 0;
        for (std::string raw; std::getline(f,raw);)
        {
            const std::string where = path.string() + ":" + std::to_string(++line);
            std::string s = clean(raw);
            while (!s.empty() && s.back() == '\\')
            {
                s.pop_back();
                require(bool(std::getline(f,raw)), where + " unterminated continuation");
                ++line;
                s += ' ' + clean(raw);
                require(s.size() < (1u<<20), where + " overlong continuation");
            }
            require(s.find('\0') == std::string::npos, where + " embedded NUL");
            total_ += s.size();
            require(total_ <= (size_t(256)<<20), "expanded topology too large");
            if (s.empty()) continue;
            if (s[0] == '#')
            {
                const auto directive = trim(s.substr(1));
                const auto end = directive.find_first_of(" \t");
                const auto cmd = directive.substr(0,end);
                const auto arg = end == std::string::npos ? std::string() : trim(directive.substr(end));
                if (cmd == "ifdef" || cmd == "ifndef")
                {
                    require(macroName(arg), where + " invalid conditional");
                    const bool use = (findDefinition(arg)!=definitions_.end()) == (cmd == "ifdef");
                    branches.push_back({enabled,use,false});
                    enabled = enabled && use;
                }
                else if (cmd == "else")
                {
                    require(arg.empty() && !branches.empty() && !branches.back().hasElse, where + " invalid #else");
                    branches.back().hasElse = true;
                    enabled = branches.back().parent && !branches.back().taken;
                }
                else if (cmd == "endif")
                {
                    require(arg.empty() && !branches.empty(), where + " invalid #endif");
                    enabled = branches.back().parent;
                    branches.pop_back();
                }
                else if (cmd == "include" && enabled)
                {
                    require(arg.size() >= 3 && ((arg.front()=='"' && arg.back()=='"') ||
                                                (arg.front()=='<' && arg.back()=='>')), where + " malformed #include");
                    const fs::path name = arg.substr(1,arg.size()-2);
                    // gmxcpp changes directory for each file. Model that
                    // without changing process-wide state. Relative -I and
                    // GMXLIB paths start at the file containing this directive.
                    const auto dir = path.parent_path();
                    fs::path resolved = dir/name;
                    for (const auto& base : search_)
                    {
                        if (fs::is_regular_file(resolved)) break;
                        resolved = dir/base/name;
                    }
                    require(fs::is_regular_file(resolved), where + " missing include " + arg);
                    // Preserve symlink/.. traversal as the filesystem sees it.
                    read(resolved,depth+1);
                }
                else if (cmd == "define" && enabled)
                {
                    const auto e = arg.find_first_of(" \t");
                    const auto name = arg.substr(0,e);
                    require(macroName(name),where + " invalid macro name");
                    const std::string value = e == std::string::npos ? "" : trim(arg.substr(e));
                    define(name,value);
                }
                else if (cmd == "undef" && enabled)
                {
                    require(macroName(arg),where + " invalid macro name");
                    const auto it=findDefinition(arg);
                    if (it!=definitions_.end()) definitions_.erase(it);
                }
                else if (enabled || (cmd != "include" && cmd != "define" && cmd != "undef" && cmd != "error"))
                    throw std::runtime_error(where + " unsupported preprocessor directive " + s);
                continue;
            }
            if (!enabled) continue;
            const auto initial=s.size();
            expand(s,where);
            if (s.size()>initial) total_+=s.size()-initial;
            require(total_ <= (size_t(256)<<20), "expanded topology too large");
            Words fields;
            if (s.front() == '[')
            {
                require(s.back() == ']' && s.find(']') == s.size()-1, where + " malformed section");
                fields = {"[", key(trim(s.substr(1,s.size()-2)))};
            }
            else
            {
                std::istringstream stream(s);
                for (std::string field; stream >> field;)
                {
                    if (fields.size()>=8192) throw std::runtime_error(where+" macro expansion limit");
                    fields.push_back(std::move(field));
                }
            }
            if (!fields.empty()) out_.push_back({where,std::move(fields)});
        }
        require(branches.empty(),path.string() + ": missing #endif");
        require(!f.bad(),"cannot read topology " + path.string());
    }
public:
    explicit Reader(const AaMdp& m)
    {
        for (const auto& item : m.defines) define(item.first,item.second);
        for (const auto& p : m.includeDirs) search_.emplace_back(p);
        if (const char* lib = std::getenv("GMXLIB"))
        {
            std::istringstream paths(lib);
            for (std::string p; std::getline(paths,p,':');)
                if (!p.empty()) search_.emplace_back(p);
        }
    }
    std::vector<SourceLine> load(const std::string& path)
    {
        read(path,0);
        return std::move(out_);
    }
};
} // namespace aa_input
}} // namespace gmx5x::aa
#endif
