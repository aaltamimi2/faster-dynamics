// AA-v3: the command line (ORION). The program has options of its own. After the word mdrun it takes those of gmx mdrun, and its files have the names that they have there: a script or a
// launcher can then start this program or GROMACS with the same line. Host code only.
#pragma once
#include "aa_v3_topology_loader.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace gmx5x::aa::v3
{
// This program can't do what is asked for, and it hasn't written anything. GROMACS itself may be able to. A launcher that wants to try sets GMX5X_REFUSE_EXIT to an exit code from 2 to 125 for that
struct AaRefused : std::runtime_error
{
    using std::runtime_error::runtime_error;
};
inline int aaRefuseExit()
{
    const char* const own  = std::getenv("GMX5X_REFUSE_EXIT");
    const int         code = own ? std::atoi(own) : 0;
    return code > 1 && code < 126 ? code : 1;
}

struct AaOptions
{
    std::string tpr, cpi;                     // to read
    TopInput    files;                        // instead of tpr
    std::string xtc, trr, edr, log, gro, cpt; // to write
    std::string lock;                         // there while this program writes to them
    double      cptMinutes = 15.0, maxHours = 0.0;
    int64_t     nsteps = -1, last = -1; // last: the last step of the run, once it is known
    int         nPme = 0;
    bool        resetHalfway = false, graphs = true, keepPlan = false, confout = true;
    bool        likeMdrun = false; // -nsteps counts from the checkpoint, and the exit code after -maxh is 0
    float       room = 1.0f;       // AaEngine::listRoom
    double      shrink = 0.0;      // AaEngine::shrink
    std::string why;               // a second attempt: what happened to the first
    std::vector<std::string> notes; // for the log
};

namespace command_line
{
// As in GROMACS a minus and a digit are a number, not an option
inline bool isOption(const std::string& a) { return a.size() > 1 && a[0] == '-' && !std::isdigit(static_cast<unsigned char>(a[1])) && a[1] != '.'; }

inline double number(const std::string& key, const std::string& text)
{
    std::size_t used = 0;
    double      v    = 0.0;
    try
    {
        v = std::stod(text, &used);
    }
    catch (const std::exception&)
    {
        used = 0;
    }
    if (used == 0 || used != text.size() || !(v > -1e18 && v < 1e18)) throw std::runtime_error(key + " needs a number, not " + text);
    return v;
}
inline double notNegative(const std::string& key, const std::string& text)
{
    const double v = number(key, text);
    if (v < 0.0) throw std::runtime_error(key + " needs a number that isn't negative, not " + text);
    return v;
}
// The name with its ending, or with another ending an answer that this program doesn't write such files
inline std::string withEnding(const std::string& key, const std::string& name, const std::string& ending)
{
    const std::size_t slash = name.find_last_of('/'), dot = name.find_last_of('.');
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) return name + ending;
    if (name.substr(dot) == ending) return name;
    // GROMACS adds the ending to a name such as run.1, and takes other kinds of files, such as .pdb or .tng
    for (const char* known : { ".tpr", ".cpt", ".trr", ".xtc", ".tng", ".h5md", ".edr", ".log", ".gro", ".g96", ".pdb", ".brk", ".ent", ".esp" })
        if (name.substr(dot) == known) throw AaRefused(key + " " + name + ": only " + ending + " files");
    return name + ending;
}
} // namespace command_line

// The program's own options
inline AaOptions aaOwnOptions(const std::vector<std::string>& args)
{
    using namespace command_line;
    AaOptions   o;
    std::string name = "md";
    bool        goOn = false;
    for (std::size_t k = 0; k < args.size(); ++k)
    {
        const std::string key  = args[k];
        const bool        more = k + 1 < args.size() && args[k + 1][0] != '-';
        const auto        next = [&]() -> std::string {
            if (!more) throw std::runtime_error(key + " needs a value");
            return args[++k];
        };
        if (key == "-s") o.tpr = next();
        else if (key == "-f") o.files.mdp = next();
        else if (key == "-c") o.files.gro = next();
        else if (key == "-p") o.files.top = next();
        else if (key == "-n") o.files.ndx = next();
        else if (key == "-r") o.files.restraint = next();
        else if (key == "-deffnm") name = next();
        else if (key == "-cpi") goOn = true, o.cpi = more ? next() : "";
        else if (key == "-cpt") o.cptMinutes = notNegative(key, next());
        else if (key == "-maxh") o.maxHours = notNegative(key, next());
        else if (key == "-nsteps") o.nsteps = int64_t(notNegative(key, next()));
        else if (key == "-npme") o.nPme = int(notNegative(key, next()));
        else if (key == "-resethway") o.resetHalfway = true;
        else if (key == "-nograph") o.graphs = false;
        else if (key == "-keepplan") o.keepPlan = true;
        else if (key == "-listroom") o.room = float(notNegative(key, next()));
        else throw std::runtime_error("unknown option " + key + "; -h lists them all");
    }
    o.xtc = name + ".xtc", o.trr = name + ".trr", o.edr = name + ".edr", o.log = name + ".log", o.gro = name + ".gro", o.cpt = name + ".aacpt", o.lock = name + ".lock";
    if (goOn && o.cpi.empty()) o.cpi = o.cpt;
    const TopInput& f = o.files;
    if (!(f.mdp + f.gro + f.top + f.ndx + f.restraint).empty())
    {
        if (!o.tpr.empty()) throw std::runtime_error("either -s, or -f, -c and -p");
        if (f.mdp.empty() || f.gro.empty() || f.top.empty()) throw std::runtime_error("-f, -c and -p belong together");
    }
    else if (o.tpr.empty()) o.tpr = "topol.tpr";
    return o;
}

// The options of gmx mdrun 2026, without the word mdrun. What only spreads work over CPU cores, ranks and cards means nothing here and is left out, with a note; what changes the run is refused
inline AaOptions aaMdrunOptions(const std::vector<std::string>& args)
{
    using namespace command_line;
    static const std::vector<std::string> kSpread = { "-dd", "-ddorder", "-npme", "-nt", "-ntmpi", "-ntomp", "-ntomp_pme", "-pin", "-pinoffset", "-pinstride", "-gputasks", "-rdd", "-rcon", "-dlb", "-dds",
                                                      "-ddcheck", "-noddcheck", "-nstlist", "-tunepme", "-notunepme", "-pme", "-pmefft", "-bonded", "-update", "-reprod", "-noreprod", "-pforce", "-resetstep" };
    static const std::vector<std::string> kUnused = { "-v", "-nov", "-xvg", "-dhdl", "-field", "-tpi", "-tpid", "-eo", "-px", "-pf", "-ro", "-ra", "-rs", "-rt", "-mtx", "-if", "-swap", "-append", "-nocpnum",
                                                      "-noresethway" }; // no word about them: the usual case anyway, or files of features that such a run doesn't have
    const auto  in = [](const std::vector<std::string>& list, const std::string& key) { return std::find(list.begin(), list.end(), key) != list.end(); };
    AaOptions   o;
    std::string all, spread; // -deffnm
    bool        goOn = false;
    o.likeMdrun      = true;
    for (std::size_t k = 0; k < args.size(); ++k)
    {
        const std::string key  = args[k];
        const bool        more = k + 1 < args.size() && !isOption(args[k + 1]);
        const auto        next = [&]() -> std::string {
            if (!more) throw std::runtime_error(key + " needs a value");
            return args[++k];
        };
        if (key == "-s") o.tpr = withEnding(key, next(), ".tpr");
        else if (key == "-deffnm") all = next();
        else if (key == "-cpi") goOn = true, o.cpi = more ? withEnding(key, next(), ".cpt") : "";
        else if (key == "-o") o.trr = more ? withEnding(key, next(), ".trr") : "";
        else if (key == "-x") o.xtc = more ? withEnding(key, next(), ".xtc") : "";
        else if (key == "-e") o.edr = more ? withEnding(key, next(), ".edr") : "";
        else if (key == "-g") o.log = more ? withEnding(key, next(), ".log") : "";
        else if (key == "-c") o.gro = more ? withEnding(key, next(), ".gro") : "";
        else if (key == "-cpo") o.cpt = more ? withEnding(key, next(), ".cpt") : "";
        else if (key == "-cpt")
        {
            o.cptMinutes = number(key, next());
            if (o.cptMinutes < 0.0) throw AaRefused("-cpt " + args[k] + ": a run always has checkpoints");
        }
        else if (key == "-maxh") o.maxHours = std::max(0.0, number(key, next()));
        else if (key == "-nsteps")
        {
            const double n = number(key, next());
            if (n < 0.0 && n != -2.0) throw AaRefused("-nsteps " + args[k] + ": a run without an end");
            o.nsteps = n < 0.0 ? -1 : int64_t(n);
        }
        else if (key == "-nb")
        {
            if (const std::string where = next(); where != "gpu" && where != "auto") throw AaRefused("-nb " + where + ": this program only runs on a GPU");
        }
        else if (key == "-gpu_id")
        {
            if (const std::string id = next(); id != "0") throw AaRefused("-gpu_id " + id + ": this program takes the first card that it sees, see CUDA_VISIBLE_DEVICES");
        }
        else if (key == "-confout" || key == "-noconfout") o.confout = key == "-confout";
        else if (key == "-resethway") o.resetHalfway = true;
        else if (in(kSpread, key) || in(kUnused, key))
        {
            if (in(kSpread, key)) spread += " " + key;
            while (k + 1 < args.size() && !isOption(args[k + 1])) ++k; // -dd has three values, a file may have none
        }
        else throw AaRefused("gmx mdrun " + key + ": this program doesn't have that option");
    }
    const auto name = [&](std::string& file, const char* usual, const char* ending) {
        if (file.empty()) file = (all.empty() ? std::string(usual) : all) + ending;
    };
    name(o.tpr, "topol", ".tpr"), name(o.xtc, "traj_comp", ".xtc"), name(o.trr, "traj", ".trr"), name(o.edr, "ener", ".edr"), name(o.log, "md", ".log"), name(o.gro, "confout", ".gro");
    name(o.cpt, "state", ".cpt"), o.lock = o.cpt + ".lock";
    if (goOn) name(o.cpi, "state", ".cpt");
    if (!spread.empty()) o.notes.push_back("without meaning here, where everything runs on one card:" + spread);
    return o;
}

inline AaOptions aaOptions(int argc, char** argv)
{
    std::vector<std::string> args(argv + 1, argv + argc);
    if (args.empty() || args[0] != "mdrun") return aaOwnOptions(args);
    args.erase(args.begin());
    return aaMdrunOptions(args);
}
} // namespace gmx5x::aa::v3
