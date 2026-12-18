// Whole-NS-period CUDA-graph epoch schedule generator matching GROMACS
// origin/main (05a553da8a) md.cpp step flags identically, including
// first-step initialization, shortened runs (step_rel = 0..nsteps inclusive),
// nsteps-1 half-step KE, and unscheduled final-step output (pre-update traj /
// post-update energy & log).
//
// Header-only C++17 (also safe inside .cu files).
// Owner lock in BOARD.md: src/neon_* ([NEON], 2026-12-17).

#ifndef GMX5X_NEON_EPOCH_SCHEDULER_HPP
#define GMX5X_NEON_EPOCH_SCHEDULER_HPP

#include <cstdint>
#include <vector>

namespace gmx5x
{

struct ScheduleConfig
{
    int     nstlist           = 25;
    int     nstlistPrune      = 4;
    int     nsttcouple        = 10;
    int     nstpcouple        = 10;
    int     nstcomm           = 100;
    int     nstcalcenergy     = 100;
    int     nstenergy         = 5000;
    int     nstlog            = 25000;
    int     nstxoutCompressed = 25000;
    bool    useTCouple        = true;
    bool    usePCouple        = true;
    bool    useStopCM         = true;
    int64_t initStep          = 0;
    int64_t nsteps            = -1;   // < 0 means unbounded; >= 0 runs step_rel = 0..nsteps inclusive
    bool    isNewSimulation   = true; // false on restart/continuation (md.cpp:907)
};

struct StepFlags
{
    bool isFirstStep             = false; // step_rel == 0 (or first step of run)
    bool isLastStep              = false; // nsteps >= 0 && step_rel == nsteps (md.cpp:868)
    bool bNS                     = false; // md.cpp:895
    bool doPrune                 = false; // inner-list prune (non-NS step)
    bool doXtc                   = false; // scheduled .xtc (pre-update, md.cpp:1369)
    bool doPreUpdateOutput       = false; // doXtc || isLastStep (pre-update x/v/f/confout/cpt at md.cpp:1369)
    bool isUnscheduledLastOutput = false; // isLastStep && !doPerStep(s, nstenergy)
    bool bCalcEnerStep           = false; // doPerStep(s, nstcalcenergy) ONLY (md.cpp:1063, passed to addDataAtEnergyStep)
    bool bCalcEner               = false; // bCalcEnerStep || doEne || doLog (md.cpp:1079)
    bool bCalcVir                = false; // bCalcEner || doPC (md.cpp:1075, leap-frog)
    bool bStopCM                 = false; // md.cpp:892
    bool bGStat                  = false; // bCalcVir || bCalcEner || bStopCM || doPerStep(s, nstgc) (md.cpp:1086)
    bool doTC                    = false; // V-rescale lambda apply in leap-frog (md.cpp:1125)
    bool precomputeNextTC        = false; // (!isLastStep) && compute V-rescale lambda for s+1 in fused L2 epilogue
    bool needHalfStepKE          = false; // doPerStep(s+1, nstgc) || step_rel+1 == nsteps (md.cpp:1133)
    bool needKE                  = false; // bGStat || needHalfStepKE (md.cpp:1751)
    bool needFullEkinTensor      = false; // true iff s or s+1 records/dumps full 6-comp ekin tensor (else Diag3/Trace1 safe)
    bool doPC                    = false; // C-rescale after coords (md.cpp:1860)
    bool doEne                   = false; // doPerStep(s, nstenergy) || isLastStep (md.cpp:1060)
    bool doLog                   = false; // doPerStep(s, nstlog) || (isFirstStep && isNewSimulation) || isLastStep (md.cpp:906)
    bool doFlushLog              = false; // doPerStep(s, nstlog) (md.cpp:1989)
};

inline bool doPerStep(int64_t step, int nst)
{
    return (nst > 0) && ((step % static_cast<int64_t>(nst)) == 0);
}

inline int gcdPos(int a, int b)
{
    if (a <= 0) return b > 0 ? b : 0;
    if (b <= 0) return a;
    while (b != 0)
    {
        int t = a % b;
        a     = b;
        b     = t;
    }
    return a;
}

inline int computeNstGlobalComm(const ScheduleConfig& c)
{
    int g = c.nstcalcenergy > 0 ? c.nstcalcenergy : 0;
    if (c.useTCouple && c.nsttcouple > 0) g = gcdPos(g, c.nsttcouple);
    if (c.usePCouple && c.nstpcouple > 0) g = gcdPos(g, c.nstpcouple);
    if (c.useStopCM && c.nstcomm > 0) g = gcdPos(g, c.nstcomm);
    return (g > 0) ? g : 100;
}

// Computes exact md.cpp (leap-frog, non-VV) step flags for step `s`.
// If `stepRel < 0`, derives `stepRel = s - c.initStep`.
// Note: GROMACS `mdrun -nsteps N` executes step_rel = 0, 1, ..., N (N + 1 iterations).
// On `isLastStep`, md.cpp evaluates forces, runs do_md_trajectory_writing (pre-update, line 1369),
// updates, runs compute_globals, and writes post-update energy/log (lines 1920-1985).
inline StepFlags computeStepFlags(const ScheduleConfig& c,
                                  int64_t               s,
                                  int64_t               stepRel     = -1,
                                  bool                  isFirstStep = false)
{
    StepFlags     f{};
    const int     nstgc = computeNstGlobalComm(c);
    const int64_t rel   = (stepRel >= 0) ? stepRel : (s - c.initStep);

    f.isFirstStep             = isFirstStep || (rel == 0);
    f.isLastStep              = (c.nsteps >= 0) && (rel == c.nsteps);
    f.bNS                     = doPerStep(s, c.nstlist) || f.isFirstStep;
    f.doPrune                 = (!f.bNS) && (c.nstlistPrune > 0) && (c.nstlist > 0)
                && doPerStep(s % c.nstlist, c.nstlistPrune);
    f.doXtc                   = doPerStep(s, c.nstxoutCompressed);
    f.doPreUpdateOutput       = f.doXtc || f.isLastStep;
    f.isUnscheduledLastOutput = f.isLastStep && !doPerStep(s, c.nstenergy);
    f.doEne                   = doPerStep(s, c.nstenergy) || f.isLastStep;
    f.doLog                   = doPerStep(s, c.nstlog) || (f.isFirstStep && c.isNewSimulation) || f.isLastStep;
    f.doFlushLog              = doPerStep(s, c.nstlog);
    f.bCalcEnerStep           = doPerStep(s, c.nstcalcenergy);
    const bool needEneVir     = f.doEne || f.doLog;
    f.bCalcEner               = f.bCalcEnerStep || needEneVir;
    f.doPC                    = c.usePCouple && doPerStep(s, c.nstpcouple);
    f.bCalcVir                = f.bCalcEner || f.doPC;
    f.bStopCM                 = c.useStopCM && doPerStep(s, c.nstcomm);
    f.bGStat                  = f.bCalcVir || f.bCalcEner || f.bStopCM || doPerStep(s, nstgc);
    f.doTC                    = c.useTCouple && c.nsttcouple > 0
             && doPerStep(s + static_cast<int64_t>(c.nsttcouple) - 1, c.nsttcouple);
    f.precomputeNextTC        = (!f.isLastStep) && c.useTCouple && c.nsttcouple > 0 && doPerStep(s, c.nsttcouple);
    const bool nextIsLast     = (c.nsteps >= 0) && (rel + 1 == c.nsteps);
    const bool nextHasCalcE   = doPerStep(s + 1, c.nstcalcenergy) || doPerStep(s + 1, c.nstenergy)
                              || doPerStep(s + 1, c.nstlog) || nextIsLast;
    const bool nextHasPreOut  = doPerStep(s + 1, c.nstxoutCompressed) || nextIsLast;
    f.needHalfStepKE          = doPerStep(s + 1, nstgc) || nextIsLast;
    f.needKE                  = f.bGStat || f.needHalfStepKE;
    f.needFullEkinTensor      = f.needKE
                              && (f.isFirstStep || f.isLastStep || f.bCalcEner || f.doPreUpdateOutput
                                  || nextHasCalcE || nextHasPreOut);
    return f;
}

struct EpochPlan
{
    int64_t                startStep          = 0;
    int                    length             = 0;
    uint64_t               graphKey           = 0; // FNV-1a hash of per-offset GPU-affecting flags + length
    bool                   hasFirstStep       = false;
    bool                   hasLastStep        = false;
    bool                   hasAnyXtc          = false;
    bool                   hasAnyEne          = false;
    bool                   hasAnyLog          = false;
    bool                   hasMidEpochOutput  = false; // any off > 0 with doPreUpdateOutput (must stop graph before off)
    bool                   canGraphWholeEpoch = false; // !hasFirstStep && !hasLastStep && !hasMidEpochOutput
    std::vector<StepFlags> steps;
};

// Packs only the flags that change which CUDA kernels/template args are captured into the graph,
// plus boundary/pre-update-output bits so first/last/shortened epochs never collide with steady-state keys.
// Steady-state host-only cadence (doEne, doLog, doFlushLog) does NOT alter steady-state graph keys.
inline uint16_t packGraphStepMask(const StepFlags& f)
{
    uint16_t m = 0;
    if (f.bNS) m |= (1U << 0);
    if (f.doPrune) m |= (1U << 1);
    if (f.bCalcEner) m |= (1U << 2);
    if (f.bCalcVir) m |= (1U << 3);
    if (f.bStopCM) m |= (1U << 4);
    if (f.bGStat) m |= (1U << 5);
    if (f.doTC) m |= (1U << 6);
    if (f.needKE) m |= (1U << 7);
    if (f.doPC) m |= (1U << 8);
    if (f.precomputeNextTC) m |= (1U << 9);
    if (f.isFirstStep) m |= (1U << 10);
    if (f.isLastStep) m |= (1U << 11);
    if (f.bCalcEnerStep) m |= (1U << 12);
    if (f.needFullEkinTensor) m |= (1U << 13);
    return m;
}

// Builds an epoch starting at `startStep` spanning up to `c.nstlist` steps,
// stopping before the next NS boundary when `startStep` is not aligned to `c.nstlist`,
// and clamping to `maxLen` (if > 0) and to `c.initStep + c.nsteps` inclusive (if `c.nsteps >= 0`).
inline EpochPlan buildEpochPlan(const ScheduleConfig& c,
                                int64_t               startStep,
                                int                   maxLen       = 0,
                                bool                  isFirstEpoch = false)
{
    EpochPlan ep{};
    ep.startStep = startStep;

    int len = (c.nstlist > 0) ? c.nstlist : 1;
    if (c.nstlist > 0 && (startStep % c.nstlist) != 0)
    {
        const int64_t remToNs = c.nstlist - (startStep % c.nstlist);
        if (remToNs < len) len = static_cast<int>(remToNs);
    }
    if (maxLen > 0 && maxLen < len)
    {
        len = maxLen;
    }
    if (c.nsteps >= 0)
    {
        const int64_t lastStep = c.initStep + c.nsteps;
        if (startStep > lastStep)
        {
            return ep; // length = 0
        }
        const int64_t remSteps = lastStep - startStep + 1; // inclusive of lastStep
        if (remSteps < len) len = static_cast<int>(remSteps);
    }

    ep.length = len;
    ep.steps.resize(static_cast<size_t>(ep.length));

    uint64_t h = 14695981039346656037ULL ^ static_cast<uint64_t>(ep.length);
    for (int off = 0; off < ep.length; ++off)
    {
        const int64_t   s   = startStep + off;
        const int64_t   rel = s - c.initStep;
        const StepFlags sf  = computeStepFlags(c, s, rel, isFirstEpoch && off == 0);
        ep.steps[static_cast<size_t>(off)] = sf;
        ep.hasFirstStep |= sf.isFirstStep;
        ep.hasLastStep |= sf.isLastStep;
        ep.hasAnyXtc |= sf.doXtc;
        ep.hasAnyEne |= sf.doEne;
        ep.hasAnyLog |= sf.doLog;
        if (off > 0 && sf.doPreUpdateOutput)
        {
            ep.hasMidEpochOutput = true;
        }
        h ^= static_cast<uint64_t>(packGraphStepMask(sf));
        h *= 1099511628211ULL;
    }
    ep.canGraphWholeEpoch = (!ep.hasFirstStep && !ep.hasLastStep && !ep.hasMidEpochOutput);
    ep.graphKey           = h;
    return ep;
}

// Pre-configured schedules matching the two locked Martini 3 benchmarks (v2026.4 / origin/main).
// Real v2026.4 dual-list rolling inner stride is 4 for both A and B.
inline ScheduleConfig makeSystemASchedule(int64_t nsteps = 25000000, int nstlistPrune = 4, int64_t initStep = 0)
{
    ScheduleConfig c{};
    c.nstlist           = 25;
    c.nstlistPrune      = nstlistPrune;
    c.nsttcouple        = 10;
    c.nstpcouple        = 10;
    c.nstcomm           = 100;
    c.nstcalcenergy     = 100;
    c.nstenergy         = 5000;
    c.nstlog            = 25000;
    c.nstxoutCompressed = 25000;
    c.initStep          = initStep;
    c.nsteps            = nsteps;
    return c;
}

inline ScheduleConfig makeSystemBSchedule(int64_t nsteps = 2500000, int nstlistPrune = 4, int64_t initStep = 0)
{
    ScheduleConfig c{};
    c.nstlist           = 50;
    c.nstlistPrune      = nstlistPrune;
    c.nsttcouple        = 10;
    c.nstpcouple        = 5;
    c.nstcomm           = 100;
    c.nstcalcenergy     = 1000;
    c.nstenergy         = 25000;
    c.nstlog            = 50000;
    c.nstxoutCompressed = 10000;
    c.initStep          = initStep;
    c.nsteps            = nsteps;
    return c;
}

} // namespace gmx5x

#endif // GMX5X_NEON_EPOCH_SCHEDULER_HPP
