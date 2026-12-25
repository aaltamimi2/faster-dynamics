// CG-V79: the universal loop as mdrun sees it (ORION). Neither CUDA nor GROMACS in here: mdrun's own files are the C++ compiler's, the engine
// (orion_v79_engine.cu) is nvcc's. Everything is in input order. Errors: Refusal, Stop or another std::exception.
#ifndef GMX5X_ORION_V79_ENGINE_HPP
#define GMX5X_ORION_V79_ENGINE_HPP

#include "orion_v79_system.hpp"

namespace gmx5x
{
namespace v79
{

// The state in front of a step, as a checkpoint of stock has it. The ratios of a tilted box never change.
struct RunState
{
    int64_t                            step = 0;
    std::array<double, 3>              edge{};
    std::vector<std::array<float, 3>>  x, v;
    CouplingCheckpoint                 coupling{};
    std::vector<std::array<double, 3>> pullCentres; // pull_com_prev_step, one per pull group; empty unless the input asks for it
    std::vector<int64_t>               plans;       // see orion_v79_plans.hpp; may be empty
};
// One coordinate of pulling in one step, in nm or rad, as stock keeps them
struct PullValue
{
    double                value = 0.0, reference = 0.0, force = 0.0;
    std::array<double, 3> d01{}, d23{}, d45{}, cylinder{};
};

class Engine
{
public:
    struct Live // what mdrun knows better than the .tpr file
    {
        int64_t initStep = 0, nsteps = 0;
        bool    continuation = false;
    };
    using Log = std::function<void(const std::string&)>;

    static Card card(); // the active one
    // The longest nearly empty part of a rectangular box along each axis, in 1/256 of it; 0: less than an eighth. x: positions, the next bead `step` numbers further
    static std::array<int, 3> emptyParts(const std::array<double, 3>& edge, const float* x, std::size_t beads, std::size_t step);

    // Reads the .tpr, checks it and makes a System of it. The card isn't touched.
    Engine(const std::string& tpr, const Live& live, Log log);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    const System& system() const;
    void          usePlumed(PlumedCommand cmd); // before start()

    // Makes plans if the state brings none and puts it onto the active card. fresh: a new run, not one from a checkpoint. Kinetic energies are made from the velocities unless
    // coupling.fromCheckpoint is set, centres of pull groups from the positions if there are none and the input needs them. May be called again.
    void start(const RunState& s, bool fresh);

    int64_t step() const;                 // the next one; everything before it is done and good
    int64_t first() const, last() const;  // of this run; the last one can come earlier than it was, see endAt()
    bool    endedByPlumed() const;        // PLUMED's wish: step last() is a regular end of the run
    int     base() const;                 // steps of a whole graph: multiples of it are the cheapest places to stop at
    bool    recorded(int64_t step) const; // is there a Record of this step?
    void    endAt(int64_t last);          // later than step()

    void                advance(int64_t to, bool checkpointThere); // all steps in front of `to`, but not the last one of the run
    HostFrame           output(bool withV, bool withF);            // does the next step; positions, velocities and forces in front of its update
    RunState            checkpoint(); // in front of the next step, announced to advance(). The run goes on like one that starts from it
    RunState            look();       // the same without consequences
    HostFrame           lastGood();   // after a Stop: positions and velocities at the last search step without a flag; may be empty
    std::vector<Record> records();    // of all steps that are done and haven't been handed out yet
    PullRows            pullRows();

    double                conservedPart(const Record& r) const; // what "Conserved En." has beyond the total energy
    PullValue             pullValue(const PullRows& rows, int64_t step, int coord) const;
    std::array<double, 3> pullCentre(const PullRows& rows, int64_t step, int group) const;

    std::string path() const;     // which code runs, for the log
    std::string summary() const;  // searches, graphs, plans, memory, warnings: at the end of a run
    uint32_t    warnings() const; // flags of events that don't stop a run

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_ENGINE_HPP
