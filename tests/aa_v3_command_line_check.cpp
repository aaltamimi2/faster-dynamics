// AA-v3: is the command line understood as gmx mdrun understands it? (ORION) Host program, no card:
//   g++ -std=c++17 -O1 -Wall -Wextra -Isrc tests/aa_v3_command_line_check.cpp -o command_line_check && ./command_line_check
#include "aa_v3_command_line.hpp"

#include <cstdio>
#include <functional>

using namespace gmx5x::aa::v3;

static int bad = 0, all = 0;

static std::vector<std::string> words(const std::string& line)
{
    std::vector<std::string> w;
    for (std::size_t at = 0; at < line.size();)
    {
        const std::size_t end = std::min(line.find(' ', at), line.size());
        if (end > at) w.push_back(line.substr(at, end - at));
        at = end + 1;
    }
    return w;
}
static AaOptions options(const std::string& line)
{
    std::vector<std::string> w = words("aa_v3_md " + line);
    std::vector<char*>       p;
    for (std::string& s : w) p.push_back(s.data());
    return aaOptions(int(p.size()), p.data());
}
static void expect(const std::string& line, const char* what, const std::function<bool(const AaOptions&)>& right)
{
    ++all;
    bool        good = false;
    std::string text;
    try
    {
        good = right(options(line));
    }
    catch (const std::exception& e)
    {
        text = std::string(": ") + e.what();
    }
    bad += !good;
    std::printf("%s  %s: %s%s\n", good ? "ok  " : "FAIL", line.c_str(), what, text.c_str());
}
// refused: GROMACS may be able to do it. Otherwise it is a mistake in the line
static void stops(const std::string& line, bool refused, const std::string& word)
{
    ++all;
    std::string text = "taken";
    int         kind = 0;
    try
    {
        options(line);
    }
    catch (const AaRefused& e)
    {
        kind = 1, text = e.what();
    }
    catch (const std::exception& e)
    {
        kind = 2, text = e.what();
    }
    const bool good = kind == (refused ? 1 : 2) && text.find(word) != std::string::npos;
    bad += !good;
    std::printf("%s  %s: %s: %s\n", good ? "ok  " : "FAIL", line.c_str(), refused ? "refused" : "a mistake", text.c_str());
}

int main()
{
    const auto files = [](const AaOptions& o, const char* tpr, const char* xtc, const char* trr, const char* edr, const char* log, const char* gro, const char* cpt, const char* cpi) {
        return o.tpr == tpr && o.xtc == xtc && o.trr == trr && o.edr == edr && o.log == log && o.gro == gro && o.cpt == cpt && o.cpi == cpi;
    };
    // its own options: as before
    expect("", "md.* and topol.tpr", [&](const AaOptions& o) { return files(o, "topol.tpr", "md.xtc", "md.trr", "md.edr", "md.log", "md.gro", "md.aacpt", "") && !o.likeMdrun && o.nsteps == -1; });
    expect("-s a.tpr -deffnm out/run -cpi -maxh 24 -npme 2 -nsteps 100", "names from -deffnm", [&](const AaOptions& o) {
        return files(o, "a.tpr", "out/run.xtc", "out/run.trr", "out/run.edr", "out/run.log", "out/run.gro", "out/run.aacpt", "out/run.aacpt") && o.maxHours == 24.0 && o.nPme == 2 && o.nsteps == 100;
    });
    expect("-cpi old.aacpt -deffnm new", "a checkpoint with another name", [&](const AaOptions& o) { return o.cpi == "old.aacpt" && o.cpt == "new.aacpt"; });
    expect("-f a.mdp -c b.gro -p c.top", "files of grompp", [&](const AaOptions& o) { return o.tpr.empty() && o.files.mdp == "a.mdp" && o.files.gro == "b.gro" && o.files.top == "c.top"; });
    stops("-f a.mdp", false, "belong together");
    stops("-ntomp 4", false, "unknown option");
    stops("-nsteps -5", false, "needs a value");
    stops("-maxh soon", false, "needs a number");
    // like gmx mdrun
    expect("mdrun", "GROMACS's own names", [&](const AaOptions& o) { return files(o, "topol.tpr", "traj_comp.xtc", "traj.trr", "ener.edr", "md.log", "confout.gro", "state.cpt", "") && o.likeMdrun && o.notes.empty(); });
    expect("mdrun -deffnm md", "all names from -deffnm, the run input too", [&](const AaOptions& o) { return files(o, "md.tpr", "md.xtc", "md.trr", "md.edr", "md.log", "md.gro", "md.cpt", ""); });
    expect("mdrun -deffnm md -s topol -x small -c end.gro -cpo state.cpt -cpi state.cpt -append", "single names win, endings are added", [&](const AaOptions& o) {
        return files(o, "topol.tpr", "small.xtc", "md.trr", "md.edr", "md.log", "end.gro", "state.cpt", "state.cpt");
    });
    expect("mdrun -s run.1 -deffnm part.0002", "a dot in a name isn't an ending", [&](const AaOptions& o) { return o.tpr == "run.1.tpr" && o.xtc == "part.0002.xtc"; });
    expect("mdrun -s ../b.c/run", "nor is one in a folder", [&](const AaOptions& o) { return o.tpr == "../b.c/run.tpr"; });
    expect("mdrun -cpi -deffnm md", "-cpi without a name", [&](const AaOptions& o) { return o.cpi == "md.cpt"; });
    // what gmx5x_hpc_run.sh starts
    expect("mdrun -ntmpi 1 -ntomp 1 -nb gpu -bonded cpu -update cpu -pme cpu -notunepme -cpt 5 -cpo state.cpt -maxh 23.5 -s md.tpr -deffnm md -cpi state.cpt -append", "the launcher's line", [&](const AaOptions& o) {
        return files(o, "md.tpr", "md.xtc", "md.trr", "md.edr", "md.log", "md.gro", "state.cpt", "state.cpt") && o.cptMinutes == 5.0 && o.maxHours == 23.5 && o.notes.size() == 1
               && o.notes[0].find("-ntmpi -ntomp -bonded -update -pme -notunepme") != std::string::npos && o.notes[0].find("-nb") == std::string::npos;
    });
    expect("mdrun -v -dd 1 1 1 -pin on -pinoffset 0 -npme -1 -nstlist 200 -px a.xvg -pf -deffnm md", "values of options that mean nothing here", [&](const AaOptions& o) {
        return o.xtc == "md.xtc" && o.nPme == 0 && o.notes.size() == 1 && o.notes[0].find("-dd -pin -pinoffset -npme -nstlist") != std::string::npos;
    });
    expect("mdrun -nsteps -2 -maxh -1", "the numbers that GROMACS has for \"as in the file\"", [&](const AaOptions& o) { return o.nsteps == -1 && o.maxHours == 0.0; });
    expect("mdrun -nsteps 0 -noconfout -resethway -gpu_id 0", "no steps, no last structure", [&](const AaOptions& o) { return o.nsteps == 0 && !o.confout && o.resetHalfway; });
    for (const char* line : { "-plumed plumed.dat", "-rerun a.trr", "-multidir a b", "-replex 100", "-ei sam.edi", "-awh a.xvg", "-tableb t.xvg", "-membed m.dat", "-noappend", "-cpnum", "-nonsense" })
        stops(std::string("mdrun -deffnm md ") + line, true, "doesn't have that option");
    stops("mdrun -nsteps -1", true, "without an end");
    stops("mdrun -nb cpu", true, "only runs on a GPU");
    stops("mdrun -gpu_id 1", true, "first card");
    stops("mdrun -c end.pdb", true, "only .gro files");
    stops("mdrun -x a.tng", true, "only .xtc files");
    stops("mdrun -cpt -1", true, "always has checkpoints");
    stops("mdrun -s", false, "needs a value");
    stops("mdrun -maxh 1h", false, "needs a number");
    std::printf("%s: %d of %d\n", bad ? "FAIL" : "PASS", all - bad, all);
    return bad != 0;
}
