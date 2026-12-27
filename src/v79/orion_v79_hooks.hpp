// CG-V79: what the small changes in GROMACS's own files need (ORION): which loop a run may use, and mdrun's own PLUMED. Neither CUDA nor GROMACS in here.
//
//   GMX5X_NATIVE             set: the engine does the run, see the launchers. Not set: stock does everything
//   GMX5X_LOOP=auto          the loop of V78 for every input that it takes and can keep (orion_v79_choice.hpp), the universal loop for all others (default)
//   GMX5X_LOOP=classic       the loop of V78 or nothing
//   GMX5X_LOOP=universal     the universal loop for every input
#ifndef GMX5X_ORION_V79_HOOKS_HPP
#define GMX5X_ORION_V79_HOOKS_HPP

#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace gmx5x
{
namespace v79
{

inline bool nativeRun() { return std::getenv("GMX5X_NATIVE") != nullptr; }
inline int  exitCode(const char* name) // that a launcher asks for: 2 to 125, or 0 for none
{
    const char* const own = std::getenv(name);
    const int         n   = own ? std::atoi(own) : 0;
    return n > 1 && n < 126 ? n : 0;
}

enum class LoopChoice
{
    Auto,
    Classic,
    Universal
};
inline LoopChoice loopChoice()
{
    const char*       set = std::getenv("GMX5X_LOOP");
    const std::string way = set ? set : "auto";
    if (way == "auto") return LoopChoice::Auto;
    if (way == "classic") return LoopChoice::Classic;
    if (way == "universal") return LoopChoice::Universal;
    throw std::invalid_argument("GMX5X_LOOP has to be auto, classic or universal, not " + way);
}
// May the universal loop get this run? Then mdrun needs no -pme, -bonded, -update, -ntmpi or -notunepme: the only values that make sense are set in runner.cpp.
inline bool loopIsOpen()
{
    const char* set = std::getenv("GMX5X_LOOP");
    return nativeRun() && !(set && std::string(set) == "classic");
}

// A run that began on the universal loop stays there: its checkpoints carry this word among the data of mdrun's modules, where stock and V78 pass over it.
constexpr const char* kLoopKey = "gmx5x-v79-loop";
inline std::string&   loopOfCheckpoint() // "universal", or empty: from V78, stock, or no checkpoint at all
{
    static std::string loop;
    return loop;
}
inline bool& universalRun() // the universal loop does this run, so its checkpoints get the word
{
    static bool on = false;
    return on;
}

// And they carry its plans, see orion_v79_plans.hpp
constexpr const char* kPlansKey = "gmx5x-v79-plans";
inline std::vector<int64_t>& plansOfCheckpoint() // that the run starts from
{
    static std::vector<int64_t> plans;
    return plans;
}
inline std::vector<int64_t>& plansForCheckpoint() // that is written next
{
    static std::vector<int64_t> plans;
    return plans;
}

// The loop of V78 takes at most three temperature groups, this one eight. Everything else is the check that V78 makes of a checkpoint's header.
inline const char* checkpointError(int64_t step, int temperatureGroups, bool modular, int part)
{
    if (step < 0 || temperatureGroups < 0 || temperatureGroups > 8 || modular || part < 1 || part == std::numeric_limits<int>::max())
        return "GMX5X_RESTART_REFUSED invalid step, thermostat groups or checkpoint type";
    return nullptr;
}

// The PLUMED that mdrun's own module has set up and given its input. The module fills this in and empties it when it goes.
using PlumedOfMdrun = std::function<void(const char* key, const void* value)>;
inline PlumedOfMdrun& plumedOfMdrun()
{
    static PlumedOfMdrun command;
    return command;
}

#ifdef __PLUMED_wrapper_Plumed_h // only in files that have PLUMED's own header
// A pointer without a type: flags 0, PLUMED takes it as it is; Plumed::cmd would refuse it. Exceptions can't come through the C interface, so its error becomes one here.
inline void callPlumed(plumed p, const char* key, const void* value)
{
    struct Error
    {
        int         code = 0;
        std::string what;
    } error;
    plumed_safeptr any{};
    any.ptr = value;
    plumed_nothrow_handler handler{};
    handler.ptr     = &error;
    handler.handler = [](void* to, int code, const char* what, const void*) {
        static_cast<Error*>(to)->code = code;
        static_cast<Error*>(to)->what = what ? what : "";
    };
    plumed_cmd_safe_nothrow(p, key, any, handler);
    if (error.code != 0) throw std::runtime_error("PLUMED: " + error.what + " (" + key + ")");
}
#endif

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_HOOKS_HPP
