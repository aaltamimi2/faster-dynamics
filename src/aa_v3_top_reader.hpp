// AA-v3: reads a system from .top/.itp, .gro and .mdp (optionally .ndx), without GROMACS (KIRA). Host only.
//
//   std::vector<std::string> notes;
//   RawSystem raw = top::read({ "topol.top", "conf.gro", "md.mdp" }, notes);     aaLoadTop() does this and makes the AaSystem
//
// The rules are those of grompp 2026, so the result is what a .tpr of the same files gives: preprocessor, search for bonded parameters, 1-4 pairs,
// exclusions, constraints, hydrogen masses, groups, degrees of freedom, intervals and mesh. What only gives a warning there is refused here (a typing
// error in the .mdp, other atom names in the .gro, parameters defined twice with different values), and so is a word where a number belongs.
// Decisions that a user may want to know about end up in the notes.
#ifndef GMX5X_AA_V3_TOP_READER_HPP
#define GMX5X_AA_V3_TOP_READER_HPP

#include "aa_gro_top_loader.hpp" // sealed: words and numbers
#include "aa_v3_raw_topology.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <unordered_map>

namespace gmx5x
{
namespace aa
{
namespace v3
{

struct TopInput
{
    std::string              top, gro, mdp;
    std::string              ndx;       // index groups; without it the default groups of GROMACS
    std::string              restraint; // .gro with the reference positions of position restraints (grompp -r)
    std::vector<std::string> library;   // folders with the force fields; $GMXLIB and $GMXDATA/top are searched after them
    int64_t                  ldSeed = -1; // takes the place of ld-seed = -1 in the .mdp (a restart keeps its seed); -1: a random one
};

namespace top
{

using aa_input::integer;
using aa_input::integer64;
using aa_input::real;
using aa_input::trim;
using aa_input::words;
using aa_input::Words;
namespace fs = std::filesystem;

[[noreturn]] inline void stop(const std::string& where, const std::string& what) { throw std::runtime_error(where + ": " + what); }
inline void              need(bool ok, const std::string& where, const std::string& what) { if (!ok) stop(where, what); }

// How GROMACS compares names of options, their values and names of sections: without case, - and _
inline std::string plain(const std::string& s)
{
    std::string r;
    for (const unsigned char c : s)
        if (c != '-' && c != '_') r += char(std::tolower(c));
    return r;
}
inline std::string lower(std::string s)
{
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
inline bool isFile(const fs::path& p) { std::error_code e; return fs::is_regular_file(p, e); }

inline std::vector<std::string> libraryFolders(const TopInput& in)
{
    std::vector<std::string> folders = in.library;
    if (const char* e = std::getenv("GMXLIB"))
    {
        std::istringstream list(e);
        for (std::string f; std::getline(list, f, ':');)
            if (!f.empty()) folders.push_back(f);
    }
    if (const char* e = std::getenv("GMXDATA")) folders.push_back(std::string(e) + "/top");
    return folders;
}

// ------------------------------------------------------------------------------------------------------------------- .mdp
class Mdp
{
public:
    explicit Mdp(const std::string& path) : path_(path)
    {
        static const std::map<std::string, std::string> renamed = { { "unconstrainedstart", "continuation" }, { "nstxtcout", "nstxoutcompressed" },
            { "xtcprecision", "compressedxprecision" }, { "xtcgrps", "compressedxgrps" }, { "verletbufferdrift", "verletbuffertolerance" } };
        std::ifstream in(path);
        need(bool(in), path, "can't open the file");
        std::string line;
        for (int n = 1; std::getline(in, line); ++n)
        {
            line = aa_input::clean(line);
            if (line.empty()) continue;
            const std::string where = path + ":" + std::to_string(n);
            const size_t      equal = line.find('=');
            need(equal != std::string::npos && equal > 0, where, "an option has the form name = value");
            Option      o{ trim(line.substr(0, equal)), trim(line.substr(equal + 1)), where, false };
            std::string key = plain(o.name);
            if (const auto it = renamed.find(key); it != renamed.end()) key = it->second;
            const std::string name = o.name;
            need(options_.emplace(key, std::move(o)).second, where, name + " is given twice");
        }
    }

    // An empty value means the default, as in GROMACS.
    std::string text(const std::string& name, const std::string& without = "")
    {
        const auto it = options_.find(plain(name));
        if (it == options_.end()) return without;
        it->second.known = true;
        return it->second.value.empty() ? without : it->second.value;
    }
    double number(const std::string& name, double without)
    {
        const std::string s = text(name);
        return s.empty() ? without : real(s, at(name));
    }
    int64_t integer(const std::string& name, int64_t without)
    {
        const std::string s = text(name);
        return s.empty() ? without : integer64(s, at(name));
    }
    int interval(const std::string& name, int64_t without)
    {
        const int64_t n = integer(name, without);
        need(n >= -1 && n <= std::numeric_limits<int32_t>::max(), at(name), "not a possible number of steps");
        return int(n);
    }
    // One of several words, the first one is the default. Returns its place, or -1 for another word.
    int choice(const std::string& name, const std::vector<std::string>& options)
    {
        const std::string s = plain(text(name, options[0]));
        for (size_t k = 0; k < options.size(); ++k)
            if (s == plain(options[k])) return int(k);
        return -1;
    }
    bool yes(const std::string& name, bool without = false)
    {
        const int k = choice(name, without ? std::vector<std::string>{ "yes", "no" } : std::vector<std::string>{ "no", "yes" });
        need(k >= 0, at(name), "yes or no is possible, not " + text(name));
        return (k == 1) != without;
    }
    std::vector<double> numbers(const std::string& name)
    {
        std::vector<double> v;
        for (const std::string& w : words(text(name))) v.push_back(real(w, at(name)));
        return v;
    }
    std::string at(const std::string& name) const
    {
        const auto it = options_.find(plain(name));
        return it == options_.end() ? path_ + ": " + name : it->second.where + ": " + it->second.name;
    }

    // Options that ask for something this engine doesn't have. The first word of the value decides.
    void refuseTheRest()
    {
        struct Off { const char* name; std::vector<std::string> fine; };
        static const std::vector<Off> off = {
            { "implicit-solvent", { "no" } }, { "morse", { "no" } }, { "nwall", { "0" } }, { "pull", { "no" } }, { "awh", { "no" } }, { "rotation", { "no" } },
            { "QMMM", { "no" } }, { "free-energy", { "no" } }, { "acc-grps", {} }, { "accelerate", {} }, { "freezegrps", {} }, { "freezedim", {} },
            { "energygrp-excl", {} }, { "energygrp-table", {} }, { "simulated-tempering", { "no" } }, { "swapcoords", { "no" } }, { "adress", { "no" } },
            { "orire", { "no" } }, { "disre", { "no" } }, { "IMD-group", {} }, { "density-guided-simulation-active", { "no", "false" } },
            { "qmmm-cp2k-active", { "no", "false" } }, { "colvars-active", { "no", "false" } }, { "nnpot-active", { "no", "false" } },
            { "plumed-active", { "no", "false" } } };
        for (const Off& o : off)
        {
            const std::string v = plain(text(o.name));
            aaNeed(v.empty() || std::any_of(o.fine.begin(), o.fine.end(), [&](const std::string& f) { return v == f; }), at(o.name) + " = " + text(o.name));
        }
        for (const char* zero : { "cos-acceleration", "deform", "electric-field-x", "electric-field-y", "electric-field-z", "epsilon-surface" })
            for (const double v : numbers(zero)) aaNeed(v == 0.0, at(zero) + " = " + text(zero));
        for (const std::string& v : words(text("annealing"))) aaNeed(lower(v)[0] == 'n', at("annealing") + " = " + text("annealing"));

        // Without effect here: old names, settings of what is switched off, of other integrators, and output that only GROMACS writes
        static const std::set<std::string> ignored = { "title", "cpp", "domaindecomposition", "andersenseed", "dihre", "dihrefc", "dihretau", "nstdihreout",
            "nstcheckpoint", "optimizefft", "rlistlong", "nstcalclr", "nstype", "gbalgorithm", "nstgbradii", "rgbradii", "gbepsilonsolvent", "gbsaltconc",
            "gbobcalpha", "gbobcbeta", "gbobcgamma", "gbdielectricoffset", "saalgorithm", "sasurfacetension", "bdfric", "emtol", "emstep", "niter", "fcstep",
            "nstcgsteep", "nbfgscorr", "rtpi", "rcoulombswitch", "epsilonrf", "tableextension", "ewaldrtollj", "ljpmecombrule", "nhchainlength",
            "printnosehooverchainvariables", "verletbufferpressuretolerance", "ensembletemperaturesetting", "ensembletemperature", "qmmmgrps", "gentemp",
            "genseed", "shakesor", "shaketol", "simulationpart", "nstdhdl", "dhdlprintenergy", "separatedhdlfile", "dhdlderivatives", "dhhistsize",
            "dhhistspacing", "calclambdaneighbors", "initlambda", "initlambdastate", "deltalambda", "deforminitflow", "swapfrequency", "iontypes",
            "massrepartitionfactor", "rlist", "nstcalcenergy", "energygrps", "mtslevels", "mtslevel2forces", "mtslevel2factor", "fouriernx", "fourierny",
            "fouriernz", "fourierspacing" };
        static const std::vector<std::string> families = { "adress", "annealing", "awh", "colvars", "couple", "cyl", "densityguidedsimulation", "disre",
            "nnpot", "nstdisre", "nstorire", "orire", "plumed", "pull", "qmmm", "rot", "sc", "simtemp", "simulatedtempering", "splitgroup", "massw", "user", "wall" };
        static const std::vector<std::string> endings = { "lambdas", "lambdaweights", "lambdacounts", "histogramcounts" };
        for (const auto& [key, o] : options_)
        {
            const std::string& k = key;
            const bool fine = o.known || ignored.count(k)
                              || std::any_of(families.begin(), families.end(), [&](const std::string& f) { return k.compare(0, f.size(), f) == 0; })
                              || std::any_of(endings.begin(), endings.end(), [&](const std::string& e) { return k.size() > e.size() && k.compare(k.size() - e.size(), e.size(), e) == 0; });
            need(fine, o.where, "unknown option " + o.name);
        }
    }

private:
    struct Option { std::string name, value, where; bool known; };
    std::string                   path_;
    std::map<std::string, Option> options_;
};

// ----------------------------------------------------------------------------------------------------------- preprocessor
// What grompp's own preprocessor does, not a full cpp: #include, #define NAME text, #undef, #ifdef, #ifndef, #else, #endif. Comments are not cut in
// front of it. A macro is replaced where it stands alone (between characters that aren't letters, digits or _), each one once, in their order.
class Preprocessor
{
public:
    Preprocessor(const std::string& path, std::vector<std::string> folders, const std::vector<std::pair<std::string, std::string>>& defines) : folders_(std::move(folders))
    {
        for (const auto& d : defines) define(d.first, d.second), unused_.insert(d.first);
        open(path);
    }

    bool next(std::string& line) // the next line outside of inactive branches; false at the end
    {
        while (!files_.empty())
        {
            File& f = *files_.back();
            if (!std::getline(f.in, line))
            {
                need(!f.in.bad(), where(), "can't read on");
                need(f.branch.empty(), where(), "an #ifdef without #endif");
                last_ = where();
                files_.pop_back();
                continue;
            }
            ++f.line;
            const size_t a = line.find_first_not_of(" \t\r\v\f");
            if (a != std::string::npos && line[a] == '#') directive(line.substr(a + 1));
            else if (active())
            {
                replaceMacros(line);
                return true;
            }
        }
        return false;
    }
    std::string                  where() const { return files_.empty() ? last_ : files_.back()->path.string() + ":" + std::to_string(files_.back()->line); }
    bool                         defined(const std::string& name) const { return index_.count(name) != 0; }
    const std::set<std::string>& unused() const { return unused_; } // of the names given to the constructor

private:
    enum class Branch { Active, Inactive, Ignored };
    struct File
    {
        explicit File(const fs::path& p) : path(p), in(p) {}
        fs::path            path;
        std::ifstream       in;
        int                 line = 0;
        std::vector<Branch> branch;
    };
    struct Macro { std::string name, value; };

    static bool isWord(char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; }
    bool        active() const { return files_.back()->branch.empty() || files_.back()->branch.back() == Branch::Active; }

    void open(const std::string& name)
    {
        need(files_.size() < 100, where(), "files include each other without end");
        const auto attempt = [&](const fs::path& p) {
            if (!isFile(p)) return false;
            files_.push_back(std::make_unique<File>(p));
            need(bool(files_.back()->in), p.string(), "can't open the file");
            return true;
        };
        if (attempt(files_.empty() ? fs::path(name) : files_.back()->path.parent_path() / name)) return;
        std::string searched;
        for (const std::string& f : folders_)
        {
            if (attempt(fs::path(f) / name)) return;
            searched += " " + f;
        }
        stop(files_.empty() ? name : where(), "can't find " + name + (searched.empty() ? ". Force fields are searched in $GMXLIB and $GMXDATA/top" : ". Searched beside the including file and in" + searched));
    }
    void define(const std::string& name, const std::string& value)
    {
        const auto [it, isNew] = index_.emplace(name, macros_.size());
        if (isNew) macros_.push_back({ name, value });
        else macros_[it->second].value = value;
        odd_ = odd_ || !std::all_of(name.begin(), name.end(), isWord);
    }
    void directive(const std::string& text)
    {
        std::istringstream in(text);
        std::string        name, value;
        in >> name;
        std::getline(in, value);
        value              = trim(value);
        auto&      branch  = files_.back()->branch;
        const auto oneWord = [&]() { need(words(value).size() == 1, where(), "#" + name + " needs one name and nothing behind it, not '" + value + "'"); };
        if (name == "ifdef" || name == "ifndef")
        {
            if (!active()) return branch.push_back(Branch::Ignored);
            oneWord();
            const bool known = defined(value);
            if (known) unused_.erase(value);
            branch.push_back(known == (name == "ifdef") ? Branch::Active : Branch::Inactive);
        }
        else if (name == "else")
        {
            need(!branch.empty(), where(), "#else without #ifdef");
            if (branch.back() != Branch::Ignored) branch.back() = branch.back() == Branch::Active ? Branch::Inactive : Branch::Active;
        }
        else if (name == "endif")
        {
            need(!branch.empty(), where(), "#endif without #ifdef");
            branch.pop_back();
        }
        else if (!active()) return;
        else if (name == "include")
        {
            const size_t a = value.find_first_of("\"<"), b = a == std::string::npos ? a : value.find_first_of("\">", a + 1);
            need(a == 0 && b != std::string::npos && b > 1, where(), "#include needs a file name in \"\" or <>");
            open(value.substr(1, b - 1));
        }
        else if (name == "define")
        {
            need(!value.empty(), where(), "#define without a name");
            const size_t end = value.find_first_of(" \t");
            define(value.substr(0, end), end == std::string::npos ? "" : trim(value.substr(end)));
        }
        else if (name == "undef")
        {
            oneWord();
            if (const auto it = index_.find(value); it != index_.end())
            {
                macros_.erase(macros_.begin() + std::ptrdiff_t(it->second));
                index_.clear();
                for (size_t k = 0; k < macros_.size(); ++k) index_[macros_[k].name] = k;
            }
        }
        else stop(where(), "unknown directive #" + name);
    }
    void replaceMacros(std::string& line)
    {
        // most lines hold no macro: look their words up first
        bool hit = odd_;
        for (size_t a = 0, b; !hit && a < line.size(); a = b)
        {
            for (b = a; b < line.size() && isWord(line[b]);) ++b;
            if (b == a) { ++b; continue; }
            const auto it = index_.find(line.substr(a, b - a));
            hit           = it != index_.end() && !macros_[it->second].value.empty();
        }
        if (!hit) return;
        for (const Macro& m : macros_)
        {
            if (m.value.empty()) continue;
            std::string out;
            size_t      from = 0;
            for (size_t p = line.find(m.name); p != std::string::npos; p = line.find(m.name, p + m.name.size()))
            {
                const size_t end = p + m.name.size();
                if ((p > 0 && isWord(line[p - 1])) || (end < line.size() && isWord(line[end]))) continue;
                out += line.substr(from, p - from) + m.value;
                from = end;
            }
            if (from == 0) continue;
            line = out + line.substr(from);
            unused_.erase(m.name);
        }
    }

    std::vector<std::string>                folders_;
    std::vector<std::unique_ptr<File>>      files_;
    std::vector<Macro>                      macros_;
    std::unordered_map<std::string, size_t> index_;
    std::set<std::string>                   unused_;
    std::string                             last_;
    bool                                    odd_ = false; // a macro has other characters in its name
};

// --------------------------------------------------------------------------------------------------------- the functions
struct Function
{
    const char* section;
    int         number;
    Term        term;
    int         atoms, a, b; // atoms, parameters of state A, parameters of state B
    bool        bond;        // a chemical bond, for the exclusions and hydrogen masses
    bool        wild;        // its types may contain X, and the best match counts
};
constexpr Function kFunctions[] = {
    { "bonds", 1, Term::Bond, 2, 2, 2, true, false },
    { "bonds", 5, Term::Count, 2, 0, 0, true, false }, // a connection without a potential
    { "angles", 1, Term::Angle, 3, 2, 2, false, false },
    { "angles", 5, Term::UreyBradley, 3, 4, 4, false, false },
    { "dihedrals", 1, Term::Proper, 4, 3, 3, false, true },
    { "dihedrals", 2, Term::HarmImproper, 4, 2, 2, false, true },
    { "dihedrals", 3, Term::Ryckaert, 4, 6, 6, false, true },
    { "dihedrals", 4, Term::PerImproper, 4, 3, 3, false, true },
    { "dihedrals", 5, Term::Fourier, 4, 4, 4, false, false },  // turned into Ryckaert-Bellemans
    { "dihedrals", 9, Term::Proper, 4, 3, 3, false, true },    // like 1, with several terms from consecutive lines
    { "pairs", 1, Term::Pair14, 2, 2, 2, false, false },
    { "pairs", 2, Term::Pair14Q, 2, 5, 0, false, false },
    { "constraints", 1, Term::Constraint, 2, 1, 1, true, false },
    { "constraints", 2, Term::ConstraintNc, 2, 1, 1, false, false },
    { "settles", 1, Term::Settle, 1, 2, 0, false, false },
    { "virtualsites3", 1, Term::VSite3, 4, 2, 0, false, false },
    { "positionrestraints", 1, Term::PosRes, 1, 3, 3, false, false },
    { "dihedralrestraints", 1, Term::DihRes, 4, 3, 3, false, false },
};
constexpr int kNoFunction = -1;
inline int    functionOf(const std::string& section, int number)
{
    for (int k = 0; k < int(std::size(kFunctions)); ++k)
        if (section == kFunctions[k].section && number == kFunctions[k].number) return k;
    return kNoFunction;
}

// --------------------------------------------------------------------------------------------------------- the .top file
using Four = std::array<int, 4>; // types of up to four atoms; -1 any, -2 unused

struct AtomType
{
    std::string name;
    int         bonded = 0, element = 0; // number of its type in the bonded lists, atomic number (0 unknown)
    double      mass = 0.0, charge = 0.0;
    bool        site = false;
    double      v = 0.0, w = 0.0; // sigma and epsilon, with combination rule 1 C6 and C12
};
struct BondedType { Four type{}; std::array<double, 6> p{}; };
struct BondedTypes
{
    std::vector<BondedType>          list;  // each one forwards and then backwards
    std::map<Four, std::vector<int>> same;  // places in the list, by the types in the direction that sorts first
    std::map<Four, int>              found; // earlier searches
    std::set<std::array<std::string, 4>> leapNames;
    std::set<Four>                       leapAtoms;
};
struct Molecule
{
    RawMolecule                     raw;
    std::vector<int>                type;     // [atoms] place in TopFile::types
    int                             nrexcl = 0;
    std::vector<std::array<int, 2>> bonds;    // chemical bonds
    std::vector<std::array<int, 2>> excluded; // [ exclusions ]
    std::string                     refused;  // the first term that this engine can't compute; matters only if the molecule is used
};

class TopFile
{
public:
    std::string                              title;
    std::vector<AtomType>                    types;
    std::vector<Molecule>                    molecules;
    std::vector<std::pair<int, int>>         blocks; // molecule and count, as written
    std::vector<std::vector<AaCmapPoint>>    cmapTables;
    double                                   fudgeQQ = 1.0;

    TopFile(Preprocessor& source, std::vector<std::string>& notes) : source_(source), notes_(notes)
    {
        std::string line, section;
        while (nextLine(line))
        {
            if (line[0] == '[')
            {
                name_   = trim(line.substr(1, line.find(']') == std::string::npos ? std::string::npos : line.find(']') - 1));
                section = plain(name_);
                if (section.compare(0, 7, "dummies") == 0) section = "virtualsites" + section.substr(7);
                open(section);
            }
            else if (!section.empty()) read(section, line); // text in front of the first section doesn't count
        }
        need(!blocks.empty(), source_.where(), "there is no [ molecules ] section");
    }

    // C6 and C12 of a pair of types. A negative sigma means: no attraction.
    std::pair<double, double> coefficients(const std::pair<double, double>& p) const
    {
        if (rule_ == 1) return p;
        const double s6 = std::pow(p.first, 6), c6 = 4.0 * p.second * s6;
        return { p.first < 0.0 ? 0.0 : c6, c6 * s6 };
    }
    std::pair<double, double> pairOf(int i, int j) const { return nb_[size_t(i) * types.size() + size_t(j)]; }

private:
    using Numbers = std::pair<double, double>;

    [[noreturn]] void fail(const std::string& what) const { stop(source_.where(), what); }
    void              check(bool ok, const char* what) const { if (!ok) fail(std::string("[ ") + name_ + " ] " + what); }
    double            value(const std::string& s) const { return real(s, source_.where()); }
    int               whole(const std::string& s) const { return integer(s, source_.where()); }

    // A line that ends in a backslash goes on in the next one. The comment is cut only after that.
    bool nextLine(std::string& line)
    {
        const auto goesOn = [](std::string& s) {
            const size_t e = s.find_last_not_of(" \t\r");
            if (e == std::string::npos || s[e] != '\\') return false;
            s[e] = ' ';
            return true;
        };
        while (source_.next(line))
        {
            std::string more;
            for (bool on = goesOn(line); on && source_.next(more);) on = goesOn(more), line += more;
            line = aa_input::clean(line);
            if (!line.empty()) return true;
        }
        return false;
    }

    void open(const std::string& s)
    {
        static const std::set<std::string> forceField = { "defaults", "atomtypes", "bondtypes", "constrainttypes", "pairtypes", "angletypes", "dihedraltypes",
            "nonbondparams", "cmaptypes", "implicitgenbornparams", "implicitsurfaceparams" };
        static const std::set<std::string> inMolecule = { "atoms", "bonds", "angles", "dihedrals", "pairs", "constraints", "settles", "virtualsites3",
            "positionrestraints", "exclusions", "cmap", "distancerestraints", "pairsnb", "virtualsites1", "virtualsites2", "virtualsites4", "virtualsitesn",
            "dihedralrestraints", "orientationrestraints", "anglerestraints", "anglerestraintsz", "polarization", "waterpolarization", "tholepolarization" };
        if (forceField.count(s))
        {
            check(molecules.empty(), "has to stand before the first [ moleculetype ]");
            check(s == "defaults" || rule_ != 0, "has to stand after [ defaults ]");
        }
        else if (inMolecule.count(s))
        {
            check(!molecules.empty(), "has to stand after a [ moleculetype ]");
            check(s == "atoms" || !molecules.back().raw.atoms.empty(), "has to stand after [ atoms ]");
        }
        else if (s == "moleculetype") check(!types.empty(), "has to stand after [ atomtypes ]");
        else if (s == "system") check(!molecules.empty(), "has to stand after a [ moleculetype ]");
        else if (s == "molecules") check(!molecules.empty() && !title.empty(), "has to stand after [ system ]");
        else if (s == "intermolecularinteractions") aaRefuse("[ intermolecular_interactions ] in " + source_.where());
        else fail("unknown section [ " + name_ + " ]");
    }

    void read(const std::string& s, const std::string& line)
    {
        const Words w = words(line);
        if (s == "defaults") defaults(w);
        else if (s == "atomtypes") atomType(w);
        else if (s == "bondtypes" || s == "constrainttypes" || s == "angletypes") bondedType(s.substr(0, s.size() - 5) + "s", w, s == "angletypes" ? 3 : 2);
        else if (s == "dihedraltypes") dihedralType(w);
        else if (s == "pairtypes") pairType(w);
        else if (s == "nonbondparams") nonbonded(w, overrides_);
        else if (s == "cmaptypes") cmapType(w);
        else if (s == "implicitgenbornparams" || s == "implicitsurfaceparams") return;
        else if (s == "moleculetype") moleculeType(w);
        else if (s == "atoms") atom(w);
        else if (s == "exclusions") exclusions(w);
        else if (s == "cmap") cmap(w);
        else if (s == "system") title = line;
        else if (s == "molecules") block(w);
        else interaction(s, w);
    }

    // ----------------------------------------------------------------------------------------------- force field sections
    void defaults(const Words& w)
    {
        check(rule_ == 0, "occurs twice");
        check(w.size() >= 2, "needs a function and a combination rule");
        aaNeed(whole(w[0]) == 1, "the force field uses the Buckingham potential");
        rule_ = whole(w[1]);
        check(rule_ >= 1 && rule_ <= 3, "has an unknown combination rule");
        genPairs_ = w.size() > 2 && lower(w[2])[0] == 'y';
        if (w.size() > 3) fudgeLJ_ = value(w[3]);
        if (w.size() > 4) fudgeQQ = value(w[4]);
        aaNeed(w.size() < 6 || value(w[5]) == 12.0, "the repulsion isn't r^-12");
    }
    int bondedNumber(const std::string& name, bool add = false)
    {
        const auto it = bondedNames_.find(name);
        if (it != bondedNames_.end()) return it->second;
        if (!add) fail("unknown atom type " + name);
        const int n = int(bondedNames_.size());
        bondedNames_.emplace(name, n);
        return n;
    }
    int typeOf(const std::string& name) const
    {
        const auto it = typeNames_.find(name);
        if (it == typeNames_.end()) fail("unknown atom type " + name);
        return it->second;
    }
    void atomType(const Words& w)
    {
        // name [bonded type] [atomic number] mass charge particle V W: which of the two are there follows from the place of the single letter
        check(w.size() >= 6, "has too few columns");
        const auto letter = [](const std::string& s) { return s.size() == 1 && std::isalpha(static_cast<unsigned char>(s[0])); };
        bool       hasBonded = true, hasElement = true;
        if (!letter(w[5]))
        {
            char* end = nullptr;
            std::strtol(w[1].c_str(), &end, 10);
            hasElement = !letter(w[3]) && *end == 0;
            hasBonded  = !letter(w[3]) && !hasElement;
        }
        size_t   k = 1;
        AtomType t;
        t.name                   = w[0];
        const std::string bonded = hasBonded ? w[k++] : w[0];
        if (hasElement) t.element = std::max(0, whole(w[k++]));
        check(w.size() >= k + 5, "has too few columns");
        t.mass = value(w[k]), t.charge = value(w[k + 1]), t.v = value(w[k + 3]), t.w = value(w[k + 4]);
        const std::string particle = lower(w[k + 2]);
        check(particle == "a" || particle == "v" || particle == "d" || particle == "s" || particle == "n" || particle == "b", "has an unknown kind of particle");
        t.site = particle == "v" || particle == "d";
        for (const std::string& name : { t.name, bonded }) check(name.size() != 1 || !std::isdigit(static_cast<unsigned char>(name[0])), "a name can't be a single digit");
        t.bonded = bondedNumber(bonded, true);

        const auto [it, isNew] = typeNames_.emplace(t.name, int(types.size()));
        if (isNew) return types.push_back(t);
        const AtomType& old = types[size_t(it->second)];
        check(old.bonded == t.bonded && old.element == t.element && old.mass == t.mass && old.charge == t.charge && old.site == t.site && old.v == t.v && old.w == t.w,
              ("defines " + t.name + " a second time with other values").c_str());
    }
    void addBondedType(BondedTypes& list, int atoms, Four t, const std::vector<double>& given, bool severalTerms)
    {
        Four back = t;
        std::reverse(back.begin(), back.begin() + atoms);
        BondedType b;
        b.type = t;
        std::copy(given.begin(), given.end(), b.p.begin());
        std::vector<int>& same = list.same[std::min(t, back)];
        const auto equal = [&](int k) { return list.list[size_t(k)].p == b.p; };
        if (severalTerms && list.list.size() > 1 && list.list[list.list.size() - 2].type == t)
            check(std::none_of(same.begin(), same.end(), equal), "has the same term twice in a row");
        else if (!same.empty())
        {
            check(std::all_of(same.begin(), same.end(), equal), "defines the same types a second time with other values");
            return;
        }
        for (const Four& direction : { t, back })
        {
            same.push_back(int(list.list.size()));
            b.type = direction;
            list.list.push_back(b);
        }
    }
    // Parameters behind the function number: those of state A, or of both states. Without free energies the second state doesn't matter.
    std::vector<double> parameters(const Words& w, size_t from, const Function& f) const
    {
        std::vector<double> p;
        for (size_t k = from; k < w.size(); ++k) p.push_back(value(w[k]));
        check(p.empty() || int(p.size()) == f.a || int(p.size()) == f.a + f.b, "has a wrong number of parameters");
        if (int(p.size()) > f.a) p.resize(size_t(f.a));
        return p;
    }
    void bondedType(const std::string& section, const Words& w, int atoms)
    {
        check(int(w.size()) > atoms, "has too few columns");
        const int k = functionOf(section, whole(w[size_t(atoms)]));
        if (k == kNoFunction) return; // refused later if a molecule uses it
        Four t = { -2, -2, -2, -2 };
        for (int a = 0; a < atoms; ++a) t[size_t(a)] = bondedNumber(w[size_t(a)]);
        const auto p = parameters(w, size_t(atoms) + 1, kFunctions[k]);
        check(!p.empty(), "has too few parameters");
        addBondedType(bonded_[k], atoms, t, p, false);
    }
    void dihedralType(const Words& w)
    {
        const auto digit = [&](size_t k) { return w.size() > k && w[k].size() == 1 && std::isdigit(static_cast<unsigned char>(w[k][0])); };
        check(digit(2) || digit(4), "needs two or four types and a function");
        const size_t atoms  = digit(2) ? 2 : 4;
        const int    number = whole(w[atoms]);
        Words        names(w.begin(), w.begin() + std::ptrdiff_t(atoms));
        if (atoms == 2) names = number == 2 ? Words{ w[0], "X", "X", w[1] } : Words{ "X", w[0], w[1], "X" };
        const int k = functionOf("dihedrals", number);
        if (k == kNoFunction) return;
        Four t;
        for (size_t a = 0; a < 4; ++a) t[a] = names[a] == "X" ? -1 : bondedNumber(names[a]);
        const auto p = parameters(w, atoms + 1, kFunctions[k]);
        check(int(p.size()) == kFunctions[k].a, "has too few parameters");
        addBondedType(bonded_[typesOf(k)], 4, t, p, number == 9);
    }
    // functions 1 and 9 of [ dihedrals ] share their list
    static int typesOf(int k) { return kFunctions[k].term == Term::Proper ? functionOf("dihedrals", 1) : k; }

    void nonbonded(const Words& w, std::map<std::pair<int, int>, Numbers>& list)
    {
        check(w.size() >= 5, "has too few columns");
        const int number = whole(w[2]);
        check(number == 1 || (number == 2 && &list == &pairs_), "has another function than [ defaults ]");
        const int     i = typeOf(w[0]), j = typeOf(w[1]);
        const Numbers p = { value(w[3]), value(w[4]) };
        const auto [it, isNew] = list.emplace(std::minmax(i, j), p);
        check(isNew || it->second == p, "defines the same pair a second time with other values");
    }
    void pairType(const Words& w) { nonbonded(w, pairs_); }
    void cmapType(const Words& w)
    {
        check(w.size() >= 8, "has too few columns");
        CmapType t;
        int      withResidue = 0;
        for (size_t a = 0; a < 5; ++a)
        {
            const size_t dash = w[a].find('-');
            t.type[a]         = bondedNumber(w[a].substr(0, dash));
            if (dash == std::string::npos) continue;
            t.residue[a] = w[a].substr(dash + 1);
            check(!t.residue[a].empty() && t.residue[a].find('-') == std::string::npos, "needs type or type-residue");
            ++withResidue;
        }
        check(withResidue == 0 || withResidue == 5, "needs residue names for all five types or for none");
        check(whole(w[5]) == 1, "knows only function 1");
        aaNeed(whole(w[6]) == kCmapGrid && whole(w[7]) == kCmapGrid, "CMAP tables have to have 24 x 24 points");
        size_t k   = 8;
        char*  end = nullptr;
        if (w.size() > k && (std::strtod(w[k].c_str(), &end), *end != 0)) t.name = w[k++];
        check(w.size() - k == size_t(kCmapGrid * kCmapGrid), "needs 576 values");
        std::vector<float> v;
        for (; k < w.size(); ++k) v.push_back(float(value(w[k])));
        cmapTypes_.push_back(t);
        cmapTables.push_back(aaCmapPoints(v));
    }

    // Lennard-Jones parameters of all pairs of types, normal and 1-4. Needed when the first molecule comes.
    void combine()
    {
        const size_t n = types.size();
        nb_.assign(n * n, {}), nb14_.assign(genPairs_ ? n * n : 0, {});
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j)
            {
                const AtomType &a = types[i], &b = types[j];
                Numbers         p = { std::sqrt(a.v * b.v), std::sqrt(a.w * b.w) };
                if (rule_ == 2) p.first = 0.5 * (std::fabs(a.v) + std::fabs(b.v));
                if (rule_ == 3) p.first = std::sqrt(std::fabs(a.v * b.v));
                if (rule_ != 1 && (a.v < 0.0 || b.v < 0.0)) p.first = -p.first;
                if (const auto it = overrides_.find(std::minmax(int(i), int(j))); it != overrides_.end()) p = it->second;
                nb_[i * n + j] = p;
                if (!genPairs_) continue;
                if (const auto it = pairs_.find(std::minmax(int(i), int(j))); it != pairs_.end()) p = it->second;
                else p = { rule_ == 1 ? p.first * fudgeLJ_ : p.first, p.second * fudgeLJ_ };
                nb14_[i * n + j] = p;
            }
    }

    // -------------------------------------------------------------------------------------------------- molecule sections
    void moleculeType(const Words& w)
    {
        check(w.size() == 2, "needs a name and nrexcl");
        if (molecules.empty()) combine();
        for (const Molecule& m : molecules) check(m.raw.name != w[0], ("defines " + w[0] + " a second time").c_str());
        molecules.emplace_back();
        molecules.back().raw.name = w[0];
        molecules.back().nrexcl   = whole(w[1]);
        check(molecules.back().nrexcl >= 0, "needs nrexcl >= 0");
    }
    void atom(const Words& w)
    {
        Molecule& m = molecules.back();
        check(w.size() >= 6, "has too few columns");
        check(whole(w[0]) == int(m.raw.atoms.size()) + 1, "has to number the atoms from 1 without gaps");
        const int       t    = typeOf(w[1]);
        const AtomType& type = types[size_t(t)];
        RawAtom         a;
        a.charge = w.size() > 6 ? value(w[6]) : type.charge;
        a.mass   = w.size() > 7 ? value(w[7]) : type.mass;
        a.type = t, a.element = type.element, a.site = type.site, a.name = w[4], a.residue = w[3];
        const bool letter = std::isalpha(static_cast<unsigned char>(w[2].back())); // insertion code
        a.residueNumber   = whole(letter ? w[2].substr(0, w[2].size() - 1) : w[2]);
        if (w.size() > 8 && m.refused.empty()
            && (typeOf(w[8]) != t || (w.size() > 9 ? value(w[9]) : types[size_t(typeOf(w[8]))].charge) != a.charge || (w.size() > 10 ? value(w[10]) : types[size_t(typeOf(w[8]))].mass) != a.mass))
            m.refused = "perturbed atoms (state B)";
        m.raw.atoms.push_back(std::move(a));
        m.type.push_back(t);
    }
    int atomOf(const std::string& s) const
    {
        const int k = whole(s) - 1;
        if (k < 0 || k >= int(molecules.back().raw.atoms.size())) fail("[ " + name_ + " ] atom " + s + " doesn't exist in molecule " + molecules.back().raw.name);
        return k;
    }
    void exclusions(const Words& w)
    {
        Molecule& m = molecules.back();
        const int i = whole(w[0]) - 1;
        if (i < 0 || i >= int(m.raw.atoms.size())) return; // GROMACS ignores such a line
        for (size_t k = 1; k < w.size(); ++k) m.excluded.push_back({ i, atomOf(w[k]) });
    }
    void cmap(const Words& w)
    {
        Molecule& m = molecules.back();
        check(w.size() >= 6, "has too few columns");
        check(whole(w[5]) == 1, "knows only function 1");
        RawTerm t;
        for (size_t a = 0; a < 5; ++a) t.atom[a] = atomOf(w[a]);
        distinct(t, 5);
        size_t k = 0;
        if (w.size() > 6)
        {
            char*      end    = nullptr;
            const long number = std::strtol(w[6].c_str(), &end, 10);
            if (*end == 0 && number > 0) k = size_t(number - 1);
            else while (k < cmapTypes_.size() && cmapTypes_[k].name != w[6]) ++k;
            check(k < cmapTypes_.size(), ("table " + w[6] + " doesn't exist").c_str());
        }
        else
        {
            const auto fits = [&](const CmapType& c) {
                for (size_t a = 0; a < 5; ++a)
                {
                    const size_t atom = size_t(t.atom[a]);
                    if (c.type[a] != types[size_t(m.type[atom])].bonded) return false;
                    if (!c.residue[a].empty() && c.residue[a] != "*" && c.residue[a] != m.raw.atoms[atom].residue) return false;
                }
                return true;
            };
            k = size_t(std::find_if(cmapTypes_.begin(), cmapTypes_.end(), fits) - cmapTypes_.begin());
            check(k < cmapTypes_.size(), "there is no table for these atoms");
        }
        t.p[0] = double(k);
        m.raw[Term::Cmap].push_back(t);
    }
    void distinct(const RawTerm& t, int atoms) const
    {
        for (int a = 0; a < atoms; ++a)
            for (int b = a + 1; b < atoms; ++b) check(t.atom[size_t(a)] != t.atom[size_t(b)], "names an atom twice");
    }

    // Place of the parameters for these types, -1 if there are none: the first exact match, or the best one if X may occur.
    static int search(BondedTypes& list, const Four& t, bool wild)
    {
        const auto [it, isNew] = list.found.emplace(t, -1);
        if (!isNew) return it->second;
        int best = -1;
        for (size_t k = 0; k < list.list.size(); ++k)
        {
            int  hits = 0;
            bool fits = true;
            for (size_t a = 0; a < 4 && fits; ++a)
            {
                const int have = list.list[k].type[a];
                if (have == t[a]) ++hits;
                else fits = wild && have == -1;
            }
            if (fits && hits > best) best = hits, it->second = int(k);
            if (best == 4) break;
        }
        return it->second;
    }
    // AMBER's LEaP writes the atoms of a dihedral in another order than the force field, and the energy of an improper depends on it. grompp copies
    // that order, including the quirk that it takes the name of the ATOM type with the number of the bonded type.
    void orderLikeLeap(BondedTypes& list, const BondedType& type, Term term, std::array<int, 5>& atom)
    {
        std::array<std::pair<std::string, int>, 4> a;
        for (size_t k = 0; k < 4; ++k) a[k] = { type.type[k] >= 0 && type.type[k] < int(types.size()) ? types[size_t(type.type[k])].name : " ", atom[k] };
        if (type.p[1] != 0.0 && (a[0].first > a[3].first || (a[0].first == a[3].first && a[1].first > a[2].first))) std::reverse(a.begin(), a.end());
        if (term == Term::HarmImproper || term == Term::PerImproper)
        {
            const std::array<std::string, 4> names = { a[0].first, a[1].first, a[2].first, a[3].first };
            const Four                       atoms = { a[0].second, a[1].second, a[2].second, a[3].second };
            if (list.leapNames.count(names) || list.leapAtoms.count(atoms))
            {
                std::array<std::pair<std::string, int>, 3> outer = { a[0], a[1], a[3] };
                std::sort(outer.begin(), outer.end());
                a[0] = outer[0], a[1] = outer[1], a[3] = outer[2];
            }
            else list.leapNames.insert(names), list.leapAtoms.insert(atoms);
        }
        for (size_t k = 0; k < 4; ++k) atom[k] = a[k].second;
    }

    void interaction(const std::string& section, const Words& w)
    {
        Molecule& m = molecules.back();
        if (section == "distancerestraints") // disre has to be no, and then GROMACS drops them too
        {
            if (!saidRestraints_) notes_.push_back("[ distance_restraints ] are ignored, because disre = no");
            saidRestraints_ = true;
            return;
        }
        const auto refuse = [&](const std::string& what) { if (m.refused.empty()) m.refused = what + " (" + source_.where() + ")"; };
        size_t     atoms  = 0;
        for (const Function& f : kFunctions)
            if (section == f.section) atoms = size_t(f.atoms);
        if (atoms == 0) return refuse("[ " + name_ + " ]");
        check(w.size() >= atoms, "has too few columns");
        const int k = functionOf(section, w.size() > atoms ? whole(w[atoms]) : 1);
        if (k == kNoFunction) return refuse("function " + w[atoms] + " of [ " + name_ + " ]");

        const Function& f = kFunctions[k];
        RawTerm         t;
        for (size_t a = 0; a < atoms; ++a) t.atom[a] = atomOf(w[a]);
        distinct(t, f.atoms);
        auto p = parameters(w, atoms + 1, f);
        if (f.bond) m.bonds.push_back({ t.atom[0], t.atom[1] });
        if (f.term == Term::Count) return;

        std::vector<RawTerm>& out = m.raw[f.term];
        const auto            put = [&](const double* q) {
            if (section == "dihedrals" && f.number == 5)
            {
                const double c[6] = { q[1] + 0.5 * (q[0] + q[2]), 0.5 * (3.0 * q[2] - q[0]), 4.0 * q[3] - q[1], -2.0 * q[2], -4.0 * q[3], 0.0 };
                std::copy(c, c + 6, t.p.begin());
            }
            else std::copy(q, q + f.a, t.p.begin());
            const bool periodic = f.term == Term::Proper || f.term == Term::PerImproper;
            check(!periodic || t.p[2] == std::rint(t.p[2]), "needs a whole number as multiplicity");
            out.push_back(t);
        };

        if (f.term == Term::Pair14 || f.term == Term::Pair14Q)
        {
            Numbers lj;
            if (!p.empty()) lj = coefficients({ p[p.size() - 2], p.back() });
            else
            {
                const int i = m.type[size_t(t.atom[0])], j = m.type[size_t(t.atom[1])];
                if (genPairs_) lj = coefficients(nb14_[size_t(i) * types.size() + size_t(j)]);
                else
                {
                    const auto it = pairs_.find(std::minmax(i, j));
                    check(it != pairs_.end(), "there are no parameters for these atoms in [ pairtypes ]");
                    lj = coefficients(it->second);
                }
            }
            if (f.term == Term::Pair14) p = { lj.first, lj.second };
            else if (p.empty()) p = { fudgeQQ, m.raw.atoms[size_t(t.atom[0])].charge, m.raw.atoms[size_t(t.atom[1])].charge, lj.first, lj.second };
            else p[3] = lj.first, p[4] = lj.second;
            return put(p.data());
        }
        if (f.term == Term::Settle)
        {
            check(!p.empty(), "needs the distances O-H and H-H");
            check(t.atom[0] + 2 < int(m.raw.atoms.size()), "needs two atoms behind the oxygen");
            t.atom[1] = t.atom[0] + 1, t.atom[2] = t.atom[0] + 2;
            return put(p.data());
        }
        if (f.term == Term::VSite3 || f.term == Term::PosRes || f.term == Term::DihRes)
        {
            check(!p.empty(), "needs parameters");
            return put(p.data());
        }

        Four type = { -2, -2, -2, -2 };
        for (size_t a = 0; a < atoms; ++a) type[a] = types[size_t(m.type[size_t(t.atom[a])])].bonded;
        BondedTypes& list  = bonded_[typesOf(k)];
        const int    found = search(list, type, f.wild);
        if (found >= 0 && f.wild && source_.defined("_FF_AMBER_LEAP_ATOM_REORDERING")) orderLikeLeap(list, list.list[size_t(found)], f.term, t.atom);
        if (!p.empty()) return put(p.data());
        if (found < 0)
        {
            std::string names;
            for (size_t a = 0; a < atoms; ++a) names += " " + types[size_t(m.type[size_t(t.atom[a])])].name;
            fail("[ " + name_ + " ] there are no parameters for the types" + names);
        }
        put(list.list[size_t(found)].p.data());
        if (f.term != Term::Proper) return;
        for (size_t next = size_t(found) + 2; next < list.list.size() && list.list[next].type == list.list[size_t(found)].type; next += 2) put(list.list[next].p.data());
    }

    void block(const Words& w)
    {
        check(w.size() == 2, "needs a name and a number");
        int found = -1, similar = 0;
        for (size_t k = 0; k < molecules.size(); ++k)
            if (molecules[k].raw.name == w[0]) found = int(k);
        for (size_t k = 0; k < molecules.size() && found < 0; ++k)
            if (lower(molecules[k].raw.name) == lower(w[0])) found = -2 - int(k), ++similar;
        if (found < -1)
        {
            check(similar == 1, ("several molecules are called " + w[0] + " if the case is ignored").c_str());
            found = -2 - found;
        }
        check(found >= 0, ("there is no molecule " + w[0]).c_str());
        const int n = whole(w[1]);
        check(n >= 0, "needs a number >= 0");
        if (n == 0) return;
        if (!blocks.empty() && blocks.back().first == found) blocks.back().second += n;
        else blocks.push_back({ found, n });
    }

    struct CmapType { std::string name; std::array<int, 5> type{}; std::array<std::string, 5> residue; };

    Preprocessor&                          source_;
    std::vector<std::string>&              notes_;
    std::string                            name_; // of the section
    int                                    rule_ = 0;
    bool                                   genPairs_ = false, saidRestraints_ = false;
    double                                 fudgeLJ_ = 1.0;
    std::unordered_map<std::string, int>   typeNames_, bondedNames_;
    std::map<int, BondedTypes>             bonded_;           // by place in kFunctions
    std::map<std::pair<int, int>, Numbers> overrides_, pairs_; // [ nonbond_params ], [ pairtypes ]
    std::vector<Numbers>                   nb_, nb14_;
    std::vector<CmapType>                  cmapTypes_;
};

// ----------------------------------------------------------------------------------------------- from the file to molecules
enum class Constrain { None, HBonds, AllBonds };

inline bool isHydrogen(const std::string& name) // as grompp decides it for constraints = h-bonds
{
    return !name.empty() && (name[0] == 'H' || (std::isdigit(static_cast<unsigned char>(name[0])) && name.size() > 1 && name[1] == 'H'));
}

inline void finishMolecule(Molecule& m, Constrain constrain)
{
    aaNeed(m.refused.empty(), "molecule " + m.raw.name + " has " + m.refused);
    const size_t n = m.raw.atoms.size();
    aaNeed(n > 0, "molecule " + m.raw.name + " has no atoms");

    // exclusions: everything within nrexcl bonds, and what the file names. Of a SETTLE water only the first bond counts, as in GROMACS.
    std::vector<std::vector<int>> partner(n);
    const auto                    connect = [&](int a, int b) { partner[size_t(a)].push_back(b), partner[size_t(b)].push_back(a); };
    for (const auto& b : m.bonds) connect(b[0], b[1]);
    for (const RawTerm& t : m.raw[Term::Settle]) connect(t.atom[0], t.atom[1]);
    m.raw.excluded.assign(n, {});
    std::vector<int> distance(n, -1), reached;
    for (size_t a = 0; a < n; ++a)
    {
        reached.assign(1, int(a)), distance[a] = 0;
        for (size_t k = 0; k < reached.size(); ++k)
        {
            const int from = reached[k];
            if (distance[size_t(from)] == m.nrexcl) break;
            for (const int b : partner[size_t(from)])
                if (distance[size_t(b)] < 0) distance[size_t(b)] = distance[size_t(from)] + 1, reached.push_back(b);
        }
        for (const int b : reached) distance[size_t(b)] = -1;
        m.raw.excluded[a].assign(reached.begin() + 1, reached.end());
    }
    for (const auto& e : m.excluded)
        if (e[0] != e[1]) m.raw.excluded[size_t(e[0])].push_back(e[1]), m.raw.excluded[size_t(e[1])].push_back(e[0]);
    for (auto& list : m.raw.excluded)
    {
        std::sort(list.begin(), list.end());
        list.erase(std::unique(list.begin(), list.end()), list.end());
    }

    // bonds that become constraints
    if (constrain != Constrain::None)
    {
        std::vector<RawTerm> bonds;
        for (RawTerm t : m.raw[Term::Bond])
        {
            const auto light = [&](int a) { return isHydrogen(m.raw.atoms[size_t(a)].name); };
            if (constrain != Constrain::AllBonds && !light(t.atom[0]) && !light(t.atom[1])) { bonds.push_back(t); continue; }
            t.p = { t.p[0] };
            m.raw[Term::Constraint].push_back(t);
        }
        m.raw[Term::Bond] = std::move(bonds);
    }

    // what a virtual site section builds is one, also if its type says something else (AMBER's force fields of 2026 do that)
    for (const RawTerm& t : m.raw[Term::VSite3]) m.raw.atoms[size_t(t.atom[0])].site = true;

    // terms without any effect
    for (const Term k : { Term::Angle, Term::UreyBradley, Term::Proper, Term::PerImproper, Term::Ryckaert, Term::Fourier, Term::HarmImproper, Term::PosRes, Term::DihRes })
    {
        auto&      list     = m.raw[k];
        const bool periodic = k == Term::Proper || k == Term::PerImproper;
        list.erase(std::remove_if(list.begin(), list.end(), [&](const RawTerm& t) {
            return (periodic && t.p[1] == 0.0) || std::all_of(t.p.begin(), t.p.end(), [](double v) { return v == 0.0; }); }), list.end());
    }
}

// mass-repartition-factor: atoms lighter than factor times the smallest mass get that mass from the atom they are bound to
inline void repartitionMasses(std::vector<Molecule*>& used, double factor)
{
    double smallest = std::numeric_limits<double>::max();
    for (const Molecule* m : used)
        for (const RawAtom& a : m->raw.atoms)
            if (a.mass > 0.0) smallest = std::min(smallest, a.mass);
    const double least = factor * smallest;
    for (Molecule* m : used)
    {
        std::vector<int> partner(m->raw.atoms.size(), -1);
        const auto       bind = [&](int a, int b) { partner[size_t(a)] = partner[size_t(a)] == -1 ? b : -2; };
        for (const auto& b : m->bonds) bind(b[0], b[1]), bind(b[1], b[0]);
        for (const RawTerm& t : m->raw[Term::Settle]) bind(t.atom[1], t.atom[0]), bind(t.atom[2], t.atom[0]);
        std::vector<double> before;
        for (const RawAtom& a : m->raw.atoms) before.push_back(a.mass);
        for (size_t a = 0; a < before.size(); ++a)
        {
            if (before[a] <= 0.0 || before[a] >= least) continue;
            const std::string what = "mass-repartition-factor: atom " + m->raw.atoms[a].name + " of molecule " + m->raw.name;
            aaNeed(partner[a] != -1, what + " is light and not bound to another one");
            aaNeed(partner[a] >= 0, what + " is light and has several bonds");
            RawAtom& heavy = m->raw.atoms[size_t(partner[a])];
            aaNeed(before[size_t(partner[a])] - (least - before[a]) >= least && heavy.mass - (least - before[a]) >= least, what + " is bound to an atom that is too light to give mass");
            m->raw.atoms[a].mass = least;
            heavy.mass -= least - before[a];
        }
    }
}

// Molecules in the order of their first use, atom types reduced to those that differ, as grompp writes them
inline RawSystem assemble(TopFile& file, Constrain constrain, double massFactor)
{
    RawSystem              s;
    std::vector<Molecule*> used;
    std::map<int, int>     place;
    for (const auto& [molecule, count] : file.blocks)
    {
        const auto [it, isNew] = place.emplace(molecule, int(used.size()));
        if (isNew) used.push_back(&file.molecules[size_t(molecule)]);
        RawBlock b;
        b.molecule = it->second, b.count = count;
        s.blocks.push_back(std::move(b));
    }
    for (Molecule* m : used) finishMolecule(*m, constrain);
    if (massFactor != 1.0) repartitionMasses(used, massFactor);

    const size_t     all = file.types.size();
    std::vector<int> newNumber(all, -1), kept;
    const auto       lj  = [&](int i, int j) { const auto p = file.coefficients(file.pairOf(i, j)); return std::make_pair(float(p.first), float(p.second)); };
    for (Molecule* m : used)
        for (RawAtom& a : m->raw.atoms)
        {
            int& number = newNumber[size_t(a.type)];
            for (size_t k = 0; k < kept.size() && number < 0; ++k)
            {
                bool same = file.types[size_t(kept[k])].element == file.types[size_t(a.type)].element;
                for (size_t j = 0; j < all && same; ++j) same = lj(kept[k], int(j)) == lj(a.type, int(j));
                if (same) number = int(k);
            }
            if (number < 0) number = int(kept.size()), kept.push_back(a.type);
            a.type = number;
        }
    s.nTypes = int(kept.size());
    for (const int i : kept)
    {
        s.typeNames.push_back(file.types[size_t(i)].name);
        for (const int j : kept)
        {
            const auto p = file.coefficients(file.pairOf(i, j));
            s.c6.push_back(p.first), s.c12.push_back(p.second);
        }
    }
    s.title = file.title, s.fudgeQQ = file.fudgeQQ, s.cmapTables = std::move(file.cmapTables);
    for (Molecule* m : used) s.molecules.push_back(std::move(m->raw));
    return s;
}

// ---------------------------------------------------------------------------------------------------------------- groups
// Index groups by name: those of the .ndx file, or without one GROMACS's default groups, of which only the ones asked for are made.
class IndexGroups
{
public:
    IndexGroups(const RawSystem& s, const std::string& ndx, const std::vector<std::string>& library) : s_(s)
    {
        if (!ndx.empty()) readFile(ndx);
        else makeDefaults(library);
    }
    struct Group { std::string name; std::vector<int> atoms; };
    Group find(const std::string& name, const std::string& where) const
    {
        for (const Group& g : file_)
            if (lower(g.name) == lower(name)) return g;
        for (const Rule& r : rules_)
            if (lower(r.name) == lower(name)) return { r.name, select(r) };
        stop(where, "there is no index group " + name + (file_.empty() ? ". Other groups than the default ones of GROMACS need an .ndx file" : " in the .ndx file"));
    }

private:
    struct Rule
    {
        std::string                         name;
        std::function<bool(const RawAtom&)> has;
    };
    std::vector<int> select(const Rule& r) const
    {
        std::vector<int> out;
        int              first = 0;
        for (const RawBlock& b : s_.blocks)
        {
            const auto&      atoms = s_.molecules[size_t(b.molecule)].atoms;
            std::vector<int> in;
            for (size_t a = 0; a < atoms.size(); ++a)
                if (r.has(atoms[a])) in.push_back(int(a));
            for (int c = 0; c < b.count; ++c, first += int(atoms.size()))
                for (const int a : in) out.push_back(first + a);
        }
        return out;
    }
    void readFile(const std::string& path)
    {
        std::ifstream in(path);
        need(bool(in), path, "can't open the file");
        const int64_t n = s_.atoms();
        std::string   line;
        for (int number = 1; std::getline(in, line); ++number)
        {
            const std::string where = path + ":" + std::to_string(number);
            line                    = aa_input::clean(line);
            if (line.empty()) continue;
            if (line[0] == '[')
            {
                const size_t end = line.find(']');
                need(end != std::string::npos, where, "a group starts with [ name ]");
                file_.push_back({ trim(line.substr(1, end - 1)), {} });
                continue;
            }
            need(!file_.empty(), where, "a number in front of the first group");
            for (const std::string& w : words(line))
            {
                const int64_t a = integer64(w, where);
                need(a >= 1 && a <= n, where, "atom " + w + " doesn't exist");
                file_.back().atoms.push_back(int(a - 1));
            }
        }
        need(!file_.empty(), path, "there are no groups in the file");
    }
    void makeDefaults(const std::vector<std::string>& library)
    {
        // residuetypes.dat: the category of each residue name
        auto category = std::make_shared<std::map<std::string, std::string>>();
        std::string path;
        if (isFile("residuetypes.dat")) path = "residuetypes.dat";
        for (const std::string& f : library)
            if (path.empty() && isFile(fs::path(f) / "residuetypes.dat")) path = (fs::path(f) / "residuetypes.dat").string();
        rules_.push_back({ "System", [](const RawAtom&) { return true; } });
        if (path.empty()) return; // the other groups can't be told apart
        std::ifstream in(path);
        for (std::string line; std::getline(in, line);)
        {
            const Words w = words(aa_input::clean(line));
            if (w.size() == 2) category->emplace(w[0], w[1]);
        }
        const auto kindOf = [category](const RawAtom& a) {
            const auto it = category->find(a.residue);
            return it == category->end() ? std::string("Other") : it->second;
        };
        const auto is = [kindOf](const char* kind) { return [kindOf, kind](const RawAtom& a) { return lower(kindOf(a)) == lower(kind); }; };

        std::vector<std::string> kinds, names; // categories and names of the other residues, in the order of their appearance
        bool                     mixed = false;
        for (const RawBlock& b : s_.blocks)
            for (const RawAtom& a : s_.molecules[size_t(b.molecule)].atoms)
            {
                const std::string kind = kindOf(a), k = lower(kind);
                if (std::find(kinds.begin(), kinds.end(), kind) == kinds.end()) kinds.push_back(kind);
                if (k != "protein" && k != "dna" && k != "rna" && k != "water" && std::find(names.begin(), names.end(), a.residue) == names.end()) names.push_back(a.residue);
            }
        mixed            = kinds.size() > 1;
        bool otherIsDone = false;
        for (const std::string& kind : kinds)
        {
            const std::string k = lower(kind);
            if (k == "protein")
            {
                const auto protein = is("protein");
                // atom names that define a subgroup; the last ones (from "whole" on) only have to begin like this
                const auto part = [&](const char* name, std::vector<std::string> atoms, size_t whole, bool others) {
                    rules_.push_back({ name, [=](const RawAtom& a) {
                        if (!protein(a)) return false;
                        const std::string n = lower(a.name.substr(std::min(a.name.size(), a.name.find_first_not_of("0123456789"))));
                        bool              match = false;
                        for (size_t k = 0; k < atoms.size(); ++k) match = match || (k < whole ? n == lower(atoms[k]) : n.compare(0, atoms[k].size(), lower(atoms[k])) == 0);
                        return match != others; } });
                };
                const std::vector<std::string> chain = { "N", "CA", "C", "O", "O1", "O2", "OC1", "OC2", "OT", "OXT" };
                std::vector<std::string>       chainCb = chain, chainH = chain;
                chainCb.push_back("CB");
                for (const char* h : { "H1", "H2", "H3", "H", "HN" }) chainH.push_back(h);
                part("Protein", {}, 0, true);
                part("Protein-H", { "H", "HN" }, 0, true);
                part("C-alpha", { "CA" }, 99, false);
                part("Backbone", { "N", "CA", "C" }, 99, false);
                part("MainChain", chain, 99, false);
                part("MainChain+Cb", chainCb, 99, false);
                part("MainChain+H", chainH, 99, false);
                part("SideChain", chainH, 99, true);
                part("SideChain-H", chainH, 11, true);
                if (mixed) rules_.push_back({ "non-Protein", [=](const RawAtom& a) { return !protein(a); } });
            }
            else if (k == "water")
            {
                const auto water = is("water");
                rules_.push_back({ kind, water });
                rules_.push_back({ "SOL", water });
                if (mixed) rules_.push_back({ "non-Water", [=](const RawAtom& a) { return !water(a); } });
            }
            else if (k == "ion") rules_.push_back({ kind, is("ion") });
            else if (!otherIsDone)
            {
                rules_.push_back({ kind, [=](const RawAtom& a) { return lower(kindOf(a)) == k; } });
                for (const std::string& name : names) rules_.push_back({ name, [=](const RawAtom& a) { return a.residue == name; } });
                otherIsDone = true;
            }
        }
        const auto has = [&](const char* k) { return std::any_of(kinds.begin(), kinds.end(), [&](const std::string& x) { return lower(x) == k; }); };
        if (has("water") && has("ion")) rules_.push_back({ "Water_and_ions", [=](const RawAtom& a) { const std::string k = lower(kindOf(a)); return k == "water" || k == "ion"; } });
    }

    const RawSystem&   s_;
    std::vector<Group> file_;
    std::vector<Rule>  rules_;
};

// The number of its group for each atom; atoms in none get the number after the last one. Empty if all are in group 0.
struct Numbering
{
    std::vector<uint8_t>     number;
    std::vector<std::string> names;
    int64_t                  outside = 0;
};
inline Numbering numberGroups(const IndexGroups& groups, const std::string& list, const std::string& where, int64_t atoms, size_t most)
{
    Numbering   r;
    const Words w = words(list);
    aaNeed(w.size() <= most, where + " has " + std::to_string(w.size()) + " groups, at most " + std::to_string(most) + " are possible");
    r.number.assign(size_t(atoms), 255);
    r.outside = atoms;
    for (size_t k = 0; k < w.size(); ++k)
    {
        const IndexGroups::Group g = groups.find(w[k], where);
        r.names.push_back(g.name);
        for (const int a : g.atoms)
        {
            need(r.number[size_t(a)] == 255, where, "atom " + std::to_string(a + 1) + " is in two groups");
            r.number[size_t(a)] = uint8_t(k), --r.outside;
        }
    }
    return r;
}

// ------------------------------------------------------------------------------------------------------ degrees of freedom
// As calc_nrdf in grompp: a constraint takes half a degree of freedom from both of its atoms, or a whole one from the atom that still has some;
// the three of the centre of mass are taken in proportion to the number of atoms.
inline void countFreedom(RawSystem& s)
{
    RawRun&             r    = s.run;
    const int           nTc  = r.groups.nTc, nCom = r.groups.nCom;
    std::vector<double> perTc(size_t(nTc), 0.0), perCom(size_t(nCom) + 1, 0.0);
    std::vector<double> atomsTc(size_t(nTc), 0.0), both(size_t(nTc) * (size_t(nCom) + 1), 0.0);
    const auto          tc   = [&](size_t a) { return r.tc.empty() ? size_t(0) : size_t(r.tc[a]); };
    const auto          com  = [&](size_t a) { return r.com.empty() ? size_t(0) : std::min(size_t(r.com[a]), size_t(nCom)); };
    size_t              first = 0;
    std::vector<int>    half; // per atom of a molecule: twice its degrees of freedom
    for (const RawBlock& b : s.blocks)
    {
        const RawMolecule& m = s.molecules[size_t(b.molecule)];
        for (int c = 0; c < b.count; ++c, first += m.atoms.size())
        {
            half.assign(m.atoms.size(), 0);
            const auto take = [&](int a, int n) { half[size_t(a)] -= n, perTc[tc(first + size_t(a))] -= 0.5 * n, perCom[com(first + size_t(a))] -= 0.5 * n; };
            for (size_t a = 0; a < m.atoms.size(); ++a)
            {
                atomsTc[tc(first + a)] += 1.0, both[tc(first + a) * (size_t(nCom) + 1) + com(first + a)] += 1.0;
                if (!m.atoms[a].site) take(int(a), -6); // three to start with
            }
            for (const Term k : { Term::Constraint, Term::ConstraintNc })
                for (const RawTerm& t : m[k])
                {
                    const int i = t.atom[0], j = t.atom[1];
                    if (m.atoms[size_t(i)].site || m.atoms[size_t(j)].site) continue;
                    const int fromI = std::min(half[size_t(j)] > 0 ? 1 : 2, half[size_t(i)]), fromJ = std::min(half[size_t(i)] > 0 ? 1 : 2, half[size_t(j)]);
                    take(i, fromI), take(j, fromJ);
                }
            for (const RawTerm& t : m[Term::Settle])
                for (int k = 0; k < 3; ++k) take(t.atom[size_t(k)], std::min(2, half[size_t(t.atom[size_t(k)])]));
        }
    }
    for (size_t g = 0; g < size_t(nTc); ++g)
    {
        double n = nCom > 0 ? 0.0 : perTc[g];
        for (size_t c = 0; c <= size_t(nCom) && nCom > 0; ++c)
        {
            const double sub = c < size_t(nCom) ? 3.0 : 0.0, here = both[g * (size_t(nCom) + 1) + c];
            if (here > 0.0 && perCom[c] > sub) n += perTc[g] * here / atomsTc[g] * (perCom[c] - sub) / perCom[c];
        }
        r.groups.nrdf[g] = std::max(0.0, n);
    }
}

// ------------------------------------------------------------------------------------------------------------ run settings
inline int meshPoints(double length, double spacing) // fft/calcgrid.cpp
{
    const int n = int(length / spacing + 0.999);
    for (const int k : { 6, 8, 10, 12, 14, 16, 20, 24, 25, 28, 32, 36, 40, 42, 44 })
        if (k >= n) return k;
    constexpr int base[] = { 48, 50, 52, 54, 56, 60, 64, 70, 72, 75, 80, 81, 84 };
    int           factor = 1;
    while (factor * 84 < n) factor *= 2;
    for (const int b : base)
        if (const int k = factor * b; k >= n && ((k % 4 == 0 && k != 140) || k == 90)) return k;
    return factor * 84;
}
// nsttcouple and nstpcouple = -1: 100 steps, or fewer so that tau spans at least "perTau" intervals
inline int couplingInterval(double tau, double dt, int perTau, int atLeast, bool divide100)
{
    if (100.0 * dt <= tau / perTau) return 100 - 100 % atLeast;
    int n = std::max(atLeast, int(tau / (dt * perTau) + 0.001));
    while (divide100 && 100 % n != 0) --n;
    return n - n % atLeast;
}

inline void readRun(Mdp& mdp, RawSystem& s, const TopInput& in, const std::vector<std::string>& library, std::vector<std::string>& notes)
{
    RawRun& r   = s.run;
    AaRun&  run = r.run;
    const auto has = [&](int k, const char* name, const std::string& what) { aaNeed(k >= 0, mdp.at(name) + " has to be " + what + ", it is " + mdp.text(name, "not given")); };
    has(mdp.choice("integrator", { "md" }), "integrator", "md");
    has(mdp.choice("pbc", { "xyz" }), "pbc", "xyz");
    aaNeed(!mdp.yes("periodic-molecules"), "periodic molecules");
    has(mdp.choice("cutoff-scheme", { "Verlet" }), "cutoff-scheme", "Verlet");

    run.dt       = mdp.number("dt", 0.001);
    run.initTime = mdp.number("tinit", 0.0);
    run.nsteps   = mdp.integer("nsteps", 0);
    run.initStep = mdp.integer("init-step", 0);
    run.nstlist  = mdp.interval("nstlist", 10);
    run.nPme     = 1;
    if (mdp.yes("mts"))
    {
        aaNeed(mdp.integer("mts-levels", 2) == 2 && plain(mdp.text("mts-level2-forces", "longrange-nonbonded")) == "longrangenonbonded" && mdp.integer("mts-level2-factor", 2) == 2,
               "mts with other settings than mts-level2-forces = longrange-nonbonded and mts-level2-factor = 2");
        run.nPme = 2;
    }

    // non-bonded forces
    has(mdp.choice("coulombtype", { "Cut-off", "PME" }) == 1 ? 1 : -1, "coulombtype", "PME");
    const int coulombModifier = mdp.choice("coulomb-modifier", { "Potential-shift", "None", "Potential-shift-Verlet" });
    has(coulombModifier, "coulomb-modifier", "potential-shift or none");
    r.coulombShift = coulombModifier != 1;
    has(mdp.choice("vdwtype", { "Cut-off" }), "vdwtype", "cut-off");
    const int ljModifier = mdp.choice("vdw-modifier", { "Potential-shift", "None", "Force-switch", "Potential-shift-Verlet" });
    has(ljModifier, "vdw-modifier", "potential-shift, force-switch or none");
    r.lj         = ljModifier == 1 ? LjCutoff::None : ljModifier == 2 ? LjCutoff::ForceSwitch : LjCutoff::Shift;
    r.rc         = mdp.number("rvdw", 1.0);
    r.rvdwSwitch = mdp.number("rvdw-switch", 0.0);
    aaNeed(mdp.number("rcoulomb", 1.0) == r.rc, "rcoulomb and rvdw differ");
    const int correction = mdp.choice("DispCorr", { "No", "EnerPres", "Ener" });
    has(correction, "DispCorr", "no, Ener or EnerPres");
    r.dispCorr = correction == 1 ? DispCorr::EnerPres : correction == 2 ? DispCorr::Ener : DispCorr::No;
    r.epsilonR = mdp.number("epsilon-r", 1.0);
    aaNeed(r.epsilonR > 0.0, "epsilon-r has to be positive");
    r.ewaldRtol = mdp.number("ewald-rtol", 1e-5);
    aaNeed(mdp.integer("pme-order", 4) == 4, "pme-order has to be 4, it is " + mdp.text("pme-order"));
    has(mdp.choice("ewald-geometry", { "3d" }), "ewald-geometry", "3d");
    run.verletBufferTol = mdp.number("verlet-buffer-tolerance", 0.005);
    run.rlist           = std::max(r.rc, mdp.number("rlist", 1.0));
    const double spacing = mdp.number("fourierspacing", 0.12);
    const char*  meshName[3] = { "fourier-nx", "fourier-ny", "fourier-nz" };
    int          given = 0;
    for (int d = 0; d < 3; ++d) r.mesh[d] = int(mdp.integer(meshName[d], 0)), given += r.mesh[d] > 0;
    aaNeed(given == 0 || given == 3, "fourier-nx, fourier-ny and fourier-nz: all or none of them have to be given");
    aaNeed(given == 3 || spacing > 0.0, "fourierspacing has to be positive");
    const double bx = s.tilt[0] * s.box[0], cx = s.tilt[1] * s.box[0], cy = s.tilt[2] * s.box[1]; // the mesh follows the lengths of the box vectors
    const double length[3] = { s.box[0], std::sqrt(bx * bx + s.box[1] * s.box[1]), std::sqrt(cx * cx + cy * cy + s.box[2] * s.box[2]) };
    for (int d = 0; d < 3 && given == 0; ++d) r.mesh[d] = meshPoints(length[d], spacing);

    // output. As in GROMACS, energies are recorded in steps in which they are calculated.
    run.nstlog            = mdp.interval("nstlog", 1000);
    run.nstxout           = mdp.interval("nstxout", 0);
    run.nstvout           = mdp.interval("nstvout", 0);
    run.nstfout           = mdp.interval("nstfout", 0);
    run.nstxoutCompressed = mdp.interval("nstxout-compressed", 0);
    run.xtcPrecision      = float(mdp.number("compressed-x-precision", 1000.0));
    run.nstenergy         = mdp.interval("nstenergy", 1000);
    run.nstcalcenergy     = mdp.interval("nstcalcenergy", 100);
    if (run.nstcalcenergy < 0) run.nstcalcenergy = 100;
    if (run.nstenergy > 0 && run.nstcalcenergy > run.nstenergy) run.nstcalcenergy = run.nstenergy;
    if (run.nstcalcenergy > 0 && run.nstenergy % run.nstcalcenergy != 0)
    {
        run.nstenergy = (run.nstenergy / run.nstcalcenergy + 1) * run.nstcalcenergy;
        notes.push_back("nstenergy is raised to " + std::to_string(run.nstenergy) + ", a multiple of nstcalcenergy");
    }
    if (!mdp.text("energygrps").empty()) notes.push_back("energygrps is ignored: energies are not split into groups");

    // constraints
    has(mdp.choice("constraint-algorithm", { "Lincs" }), "constraint-algorithm", "LINCS");
    run.lincsOrder     = int(mdp.integer("lincs-order", 4));
    run.lincsIter      = int(mdp.integer("lincs-iter", 1));
    run.lincsWarnAngle = float(mdp.number("lincs-warnangle", 30.0));
    run.continuation   = mdp.yes("continuation");

    // coupling
    const int thermostat = mdp.choice("tcoupl", { "no", "V-rescale" });
    has(thermostat, "tcoupl", "V-rescale or no");
    r.vRescale         = thermostat == 1;
    const int barostat = mdp.choice("pcoupl", { "no", "C-rescale" });
    has(barostat, "pcoupl", "C-rescale or no");
    run.pressureCoupling = barostat == 1;
    run.nsttcouple       = mdp.interval("nsttcouple", -1);
    run.nstpcouple       = mdp.interval("nstpcouple", -1);
    run.tauP             = mdp.number("tau-p", 5.0);
    const int shape      = mdp.choice("pcoupltype", { "Isotropic", "Semiisotropic" });
    const auto refP = mdp.numbers("ref-p"), compress = mdp.numbers("compressibility");
    if (run.pressureCoupling)
    {
        has(shape, "pcoupltype", "isotropic or semiisotropic");
        run.semiIsotropic = shape == 1;
        const size_t values = run.semiIsotropic ? 2 : 1;
        for (const char* name : { "ref-p", "compressibility" })
            need(mdp.numbers(name).size() == values, mdp.at(name), "needs " + std::to_string(values) + (values == 1 ? " value" : " values, for the plane and for z"));
        for (size_t d = 0; d < 3; ++d) run.refP[d] = refP[d == 2 ? values - 1 : 0], run.compress[d] = compress[d == 2 ? values - 1 : 0];
        aaNeed(run.tauP > 0.0, "tau-p has to be positive");
        if (run.nstpcouple < 0) run.nstpcouple = couplingInterval(run.tauP, run.dt, 25, run.nPme, run.nPme == 1);
    }
    const int reference = mdp.choice("refcoord-scaling", { "No", "All", "COM" });
    has(reference, "refcoord-scaling", "no, all or com");
    r.posresReference = reference;

    // groups
    const int64_t     atoms = s.atoms();
    const IndexGroups groups(s, in.ndx, library);
    const auto        tauT = mdp.numbers("tau-t"), refT = mdp.numbers("ref-t");
    Numbering         tc   = numberGroups(groups, mdp.text("tc-grps"), mdp.at("tc-grps"), atoms, kMaxTcGroups);
    need(tauT.size() == tc.names.size() && refT.size() == tc.names.size(), mdp.at("tc-grps"), "tc-grps, tau-t and ref-t need the same number of entries");
    if (r.vRescale) aaNeed(tc.outside == 0, std::to_string(tc.outside) + " atoms aren't in any of the tc-grps");
    if (tc.outside > 0)
    {
        aaNeed(tc.names.size() < size_t(kMaxTcGroups), "too many temperature groups");
        for (uint8_t& c : tc.number) c = std::min(c, uint8_t(tc.names.size()));
        tc.names.push_back("rest");
    }
    r.groups.nTc = int(tc.names.size());
    r.tcNames    = tc.names;
    if (r.groups.nTc > 1) r.tc = tc.number;
    double shortest = std::numeric_limits<double>::max();
    for (size_t k = 0; k < tc.names.size(); ++k)
    {
        r.groups.tauT[k] = r.vRescale ? tauT[k] : -1.0;
        r.groups.refT[k] = r.vRescale ? refT[k] : 0.0;
        need(r.groups.refT[k] >= 0.0, mdp.at("ref-t"), "a temperature can't be negative");
        if (r.vRescale && tauT[k] > 0.0) shortest = std::min(shortest, tauT[k]);
    }
    if (r.vRescale && run.nsttcouple < 0) run.nsttcouple = couplingInterval(shortest, run.dt, 5, 1, true);

    const int comMode = mdp.choice("comm-mode", { "Linear", "None" });
    has(comMode, "comm-mode", "linear or none");
    run.nstcomm = std::abs(mdp.interval("nstcomm", 100));
    r.removeCom = comMode == 0 && run.nstcomm > 0;
    if (!r.removeCom) run.nstcomm = 0;
    Numbering com   = numberGroups(groups, mdp.text("comm-grps"), mdp.at("comm-grps"), atoms, kMaxComGroups);
    r.groups.nCom   = r.removeCom ? std::max(1, int(com.names.size())) : 0;
    if (!com.names.empty() && (com.names.size() > 1 || com.outside > 0)) r.com = com.number;
    if (r.posresReference == 2) r.posresCom.resize(std::max(size_t(1), com.names.size())); // filled in by scaleReferences

    const Numbering out = numberGroups(groups, mdp.text("compressed-x-grps"), mdp.at("compressed-x-grps"), atoms, 200);
    if (!out.names.empty() && out.outside > 0)
        for (int64_t a = 0; a < atoms; ++a)
            if (out.number[size_t(a)] != 255) r.xtcAtoms.push_back(int32_t(a));

    run.ldSeed = mdp.integer("ld-seed", -1);
    if (run.ldSeed == -1)
    {
        run.ldSeed = in.ldSeed != -1 ? in.ldSeed : int64_t(std::random_device{}() & 0x7fffffffU);
        if (r.vRescale || run.pressureCoupling) notes.push_back("ld-seed = " + std::to_string(run.ldSeed));
    }
}

// gen-vel = yes: velocities from a Maxwell distribution, scaled to gen-temp, without motion of the centre of mass. As in grompp the constraints are
// ignored here (the start of the run takes care of them). The random numbers are others than grompp's.
inline void makeVelocities(Mdp& mdp, RawSystem& s, std::vector<std::string>& notes)
{
    aaNeed(!s.run.run.continuation, "gen-vel = yes needs continuation = no, the new velocities don't obey the constraints yet");
    const double temperature = mdp.number("gen-temp", 300.0), kB = 8.31446261815324e-3;
    int64_t      seed = mdp.integer("gen-seed", -1);
    aaNeed(temperature >= 0.0, "gen-temp has to be positive");
    if (seed == -1) seed = int64_t(std::random_device{}() & 0x7fffffffU);
    notes.push_back("the velocities are new: " + mdp.text("gen-temp", "300") + " K, gen-seed = " + std::to_string(seed));
    std::mt19937_64                  random{ uint64_t(seed) };
    std::normal_distribution<double> normal;
    std::vector<double>              mass;
    for (const RawBlock& b : s.blocks)
        for (int c = 0; c < b.count; ++c)
            for (const RawAtom& a : s.molecules[size_t(b.molecule)].atoms) mass.push_back(a.site ? 0.0 : a.mass);
    s.v.assign(mass.size(), {});
    double twice = 0.0, total = 0.0, momentum[3] = {};
    size_t moving = 0;
    for (size_t a = 0; a < mass.size(); ++a)
    {
        if (mass[a] <= 0.0) continue;
        ++moving, total += mass[a];
        for (double& v : s.v[a]) v = std::sqrt(kB * temperature / mass[a]) * normal(random), twice += mass[a] * v * v;
    }
    const double scale = twice > 0.0 ? std::sqrt(3.0 * double(moving) * kB * temperature / twice) : 0.0;
    for (size_t a = 0; a < mass.size(); ++a)
        for (size_t d = 0; d < 3; ++d) s.v[a][d] *= scale, momentum[d] += mass[a] * s.v[a][d];
    for (size_t a = 0; a < mass.size(); ++a)
        for (size_t d = 0; d < 3; ++d)
            if (mass[a] > 0.0) s.v[a][d] -= momentum[d] / total;
}

// ----------------------------------------------------------------------------------------------------------- all together
struct GroFile
{
    std::vector<std::string>           names;
    std::vector<std::array<double, 3>> x, v; // as FP32 numbers, like stock; no v if the file has no velocities
    double                             box[3] = {}, tilt[3] = {}; // see RawSystem
};
// Fixed columns: 20 for numbers and names, then three or six numbers, all as wide as the first line says. Numbers of atoms and residues start again after 99999,
// so only the order counts.
inline GroFile readGro(const std::string& path)
{
    std::ifstream in(path);
    need(bool(in), path, "can't open the file");
    std::string line;
    int64_t     number = 0; // of the line
    const auto  next   = [&](const char* what) {
        need(bool(std::getline(in, line)), path, std::string("the file ends before ") + what);
        line.erase(line.find_last_not_of(" \t\r") + 1);
        return path + ":" + std::to_string(++number);
    };
    next("the number of atoms");
    const std::string where = next("the number of atoms");
    const int64_t     n     = integer64(trim(line), where);
    need(n > 0 && n <= std::numeric_limits<int32_t>::max(), where, "not a possible number of atoms");
    GroFile g;
    size_t  width = 0, columns = 0;
    for (int64_t i = 0; i < n; ++i)
    {
        const std::string at = next("the last atom");
        if (i == 0)
        {
            const size_t a = line.find('.', 20), b = a == std::string::npos ? a : line.find('.', a + 1);
            need(b != std::string::npos, at, "no positions behind column 20");
            width = b - a, columns = line.size();
            need(width >= 6 && width <= 32 && (columns == 20 + 3 * width || columns == 20 + 6 * width), at, "neither three nor six numbers of the same width");
        }
        need(line.size() == columns, at, "has " + std::to_string(line.size()) + " columns, the first atom " + std::to_string(columns));
        std::array<double, 3> q[2] = {};
        for (size_t k = 0; k < (columns - 20) / width; ++k)
        {
            const std::string part = line.substr(20 + k * width, width);
            need(part.find('.') != std::string::npos, at, "a number without a decimal point");
            q[k / 3][k % 3] = double(float(real(trim(part), at)));
        }
        g.names.push_back(trim(line.substr(10, 5)));
        g.x.push_back(q[0]);
        if (columns > 20 + 3 * width) g.v.push_back(q[1]);
    }
    const std::string at = next("the box");
    const Words       w  = words(line);
    need(w.size() == 3 || w.size() == 9, at, "a box has three or nine numbers");
    float b[9] = {}; // ax by cz ay az bx bz cx cy
    for (size_t k = 0; k < w.size(); ++k) b[k] = float(real(w[k], at));
    need(b[0] > 0.0f && b[1] > 0.0f && b[2] > 0.0f, at, "not a box");
    need(b[3] == 0.0f && b[4] == 0.0f && b[6] == 0.0f, at, "the first box vector has to lie along x, the second one in the xy plane (gmx editconf turns the system)");
    for (size_t d = 0; d < 3; ++d) g.box[d] = b[d];
    g.tilt[0] = double(b[5]) / b[0], g.tilt[1] = double(b[7]) / b[0], g.tilt[2] = double(b[8]) / b[1];
    while (std::getline(in, line)) need(trim(line).empty(), path, "there is something behind the box; only files with one frame can be read");
    return g;
}
inline GroFile readPositions(const std::string& path, const RawSystem& s, const std::string& topName)
{
    GroFile g = readGro(path);
    need(int64_t(g.x.size()) == s.atoms(), path, std::to_string(g.x.size()) + " atoms, but " + std::to_string(s.atoms()) + " in " + topName);
    size_t a = 0;
    for (const RawBlock& b : s.blocks)
        for (int c = 0; c < b.count; ++c)
            for (const RawAtom& t : s.molecules[size_t(b.molecule)].atoms)
            {
                // a .gro file has five columns for a name
                need(g.names[a] == t.name.substr(0, 5) || g.names[a] == t.name, path,
                     "atom " + std::to_string(a + 1) + " is called " + g.names[a] + ", in " + topName + " it is " + t.name + ". Order and names of the atoms have to be the same");
                ++a;
            }
    return g;
}

// refcoord-scaling, as grompp 2026 does it: `all` takes the box of the file with the references, `com` that of the start of the run. The centre of a COM
// group is that of all its atoms in molecules with restraints, whether they are restrained or not. comm-mode = none doesn't matter.
struct ToFractions // of the box vectors, in FP32 as grompp does it
{
    float d[3], yx, zx, zy; // the inverse of the box
    ToFractions(const double (&box)[3], const double (&tilt)[3])
    {
        const float bx = float(tilt[0] * box[0]), cx = float(tilt[1] * box[0]), cy = float(tilt[2] * box[1]);
        for (int k = 0; k < 3; ++k) d[k] = 1.0f / float(box[k]);
        yx = -bx * d[0] * d[1], zy = -cy * d[1] * d[2], zx = (bx * cy * d[1] - cx) * d[0] * d[2];
    }
    std::array<double, 3> operator()(float x, float y, float z) const { return { double(x * d[0] + yx * y + zx * z), double(y * d[1] + zy * z), double(z * d[2]) }; }
};
inline void scaleReferences(RawSystem& s, const GroFile& reference)
{
    RawRun& r = s.run;
    if (r.posresReference == 1)
    {
        const ToFractions fraction(reference.box, reference.tilt);
        for (RawBlock& b : s.blocks)
            for (auto& x : b.posresX) x = fraction(float(x[0]), float(x[1]), float(x[2]));
    }
    if (r.posresReference != 2) return;
    const int  groups = int(r.posresCom.size()); // atoms in none of them get this number
    const auto each   = [&](const auto& what) {
        size_t atom = 0;
        for (RawBlock& b : s.blocks)
        {
            const RawMolecule& m = s.molecules[size_t(b.molecule)];
            for (size_t a = 0; a < b.posresX.size(); ++a) what(r.com.empty() ? 0 : std::min(int(r.com[atom + a]), groups), m.atoms[a % m.atoms.size()].mass, b.posresX[a]);
            atom += m.atoms.size() * size_t(b.count);
        }
    };
    std::vector<std::array<double, 4>> sum(size_t(groups) + 1);
    bool                               rest = false;
    each([&](int g, double mass, const std::array<double, 3>& x) {
        for (size_t d = 0; d < 3; ++d) sum[size_t(g)][d] += double(float(mass)) * x[d];
        sum[size_t(g)][3] += double(float(mass));
        rest = rest || g == groups;
    });
    if (!rest) sum.pop_back();
    std::vector<std::array<float, 3>> centre;
    for (const auto& q : sum)
        centre.push_back(q[3] > 0.0 ? std::array<float, 3>{ float(q[0]) / float(q[3]), float(q[1]) / float(q[3]), float(q[2]) / float(q[3]) } : std::array<float, 3>{});
    each([&](int g, double, std::array<double, 3>& x) {
        for (size_t d = 0; d < 3; ++d) x[d] = double(float(x[d]) - centre[size_t(g)][d]);
    });
    r.posresCom.clear();
    const ToFractions fraction(s.box, s.tilt);
    for (const auto& c : centre) r.posresCom.push_back(fraction(c[0], c[1], c[2]));
}

inline RawSystem read(const TopInput& in, std::vector<std::string>& notes)
{
    Mdp                            mdp(in.mdp);
    const std::vector<std::string> library = libraryFolders(in);

    // define = -DNAME[=value] ..., include = -Ifolder ...
    std::vector<std::pair<std::string, std::string>> defines;
    std::vector<std::string>                         folders;
    for (const std::string& w : words(mdp.text("define") + " " + mdp.text("include")))
    {
        need(w.size() > 2 && w[0] == '-' && (w[1] == 'D' || w[1] == 'I'), in.mdp, "define and include take -Dname[=value] and -Ifolder, not " + w);
        const size_t equal = w.find('=');
        if (w[1] == 'I') folders.push_back((fs::path(in.top).parent_path() / w.substr(2)).string());
        else defines.push_back({ w.substr(2, equal == std::string::npos ? equal : equal - 2), equal == std::string::npos ? "" : w.substr(equal + 1) });
    }
    folders.insert(folders.end(), library.begin(), library.end());

    Preprocessor source(in.top, folders, defines);
    TopFile      file(source, notes);
    for (const std::string& name : source.unused()) stop(mdp.at("define"), "the topology never asks for " + name);

    const int constrain = mdp.choice("constraints", { "none", "h-bonds", "all-bonds" });
    aaNeed(constrain >= 0, mdp.at("constraints") + " has to be none, h-bonds or all-bonds, it is " + mdp.text("constraints"));
    const double massFactor = mdp.number("mass-repartition-factor", 1.0);
    aaNeed(massFactor >= 1.0, "mass-repartition-factor has to be at least 1");
    RawSystem s = assemble(file, Constrain(constrain), massFactor);

    GroFile gro = readPositions(in.gro, s, in.top);
    std::copy(gro.box, gro.box + 3, s.box), std::copy(gro.tilt, gro.tilt + 3, s.tilt);
    s.x = std::move(gro.x);

    readRun(mdp, s, in, library, notes);
    countFreedom(s);
    if (mdp.yes("gen-vel")) makeVelocities(mdp, s, notes);
    else s.v = std::move(gro.v);
    mdp.refuseTheRest();

    // position restraints
    const bool restrained = std::any_of(s.molecules.begin(), s.molecules.end(), [](const RawMolecule& m) { return !m[Term::PosRes].empty(); });
    if (restrained)
    {
        aaNeed(!in.restraint.empty(), "position restraints need a file with the reference positions (-r, it may be the same as -c)");
        const GroFile reference = readPositions(in.restraint, s, in.top);
        size_t        first     = 0;
        for (RawBlock& b : s.blocks)
        {
            const RawMolecule& m = s.molecules[size_t(b.molecule)];
            const size_t       n = m.atoms.size() * size_t(b.count);
            if (!m[Term::PosRes].empty())
                b.posresX.assign(reference.x.begin() + std::ptrdiff_t(first), reference.x.begin() + std::ptrdiff_t(first + n));
            first += n;
        }
        scaleReferences(s, reference);
    }
    return s;
}

} // namespace top
} // namespace v3
} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V3_TOP_READER_HPP
