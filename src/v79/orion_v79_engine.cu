// CG-V79: the only unit of the universal loop for nvcc (ORION). A test can name other parts: -DV79_PARTS_FILE='"..."' -DV79_PARTS=...
#include "orion_v79_engine.hpp"

#include "orion_v79_import.hpp"
#include "orion_v79_tpr.hpp"

#ifdef V79_PARTS
#    include V79_PARTS_FILE
#else
#    define V79_PARTS Parts
#    include "orion_v79_parts.cuh"
#endif

namespace gmx5x
{
namespace v79
{
namespace
{
using Used = V79_PARTS;

System read(const std::string& file, const Engine::Live& live)
{
    raw::Input in       = tpr::read(file);
    in.run.initStep     = live.initStep;
    in.run.nsteps       = live.nsteps;
    in.run.continuation = live.continuation;
    System s = Importer(in)(Finishers{ Used::sortTypes, Used::tailCorrection, Used::pull, Used::markBeads });
    checkCoupling(s.coupling);
    return s;
}

RunState plain(const HostState& h)
{
    RunState r;
    r.step = h.step;
    r.edge = { h.coupling.box[0], h.coupling.box[1], h.coupling.box[2] };
    r.x.resize(h.x.size()), r.v.resize(h.v.size());
    for (std::size_t i = 0; i < h.x.size(); ++i) r.x[i] = { h.x[i].x, h.x[i].y, h.x[i].z }, r.v[i] = { h.v[i].x, h.v[i].y, h.v[i].z };
    r.coupling    = saveCoupling(h.coupling);
    r.pullCentres = h.pullCentres;
    r.plans       = h.plans;
    return r;
}
} // namespace

struct Engine::Impl
{
    System                      s; // the loop refers to it
    Log                         log;
    PlumedCommand               plumed;
    std::unique_ptr<Loop<Used>> loop;

    Impl(const std::string& tpr, const Live& live, Log l) : s(read(tpr, live)), log(std::move(l)) {}

    HostState onCard(const RunState& r) const
    {
        const std::size_t n = std::size_t(s.size());
        demand(r.x.size() == n && r.v.size() == n, "size", "the start state has another number of beads than the run input");
        HostState h;
        h.step = r.step;
        h.x.resize(n), h.v.resize(n);
        CouplingCheckpoint c = r.coupling;
        if (!c.fromCheckpoint)
            for (auto& group : c.half)
                for (double& e : group) e = 0.0;
        for (std::size_t i = 0; i < n; ++i)
        {
            h.x[i] = make_float4(r.x[i][0], r.x[i][1], r.x[i][2], wordAsFloat(s.word[i]));
            h.v[i] = make_float4(r.v[i][0], r.v[i][1], r.v[i][2], s.mass[i] > 0.0f ? 1.0f / s.mass[i] : 0.0f);
            if (c.fromCheckpoint) continue;
            const double m = 0.5 * double(s.mass[i]), a = double(r.v[i][0]), b = double(r.v[i][1]), e = double(r.v[i][2]), k[6] = { a * a, b * b, e * e, a * b, a * e, b * e };
            for (int d = 0; d < 6; ++d) c.half[bead::tcGroup(s.word[i])][d] += m * k[d];
        }
        h.coupling    = startCoupling(Box{ r.edge, s.box.tilt }, c);
        h.pullCentres = r.pullCentres.empty() ? Used::firstPullCentres(s) : r.pullCentres;
        h.plans       = r.plans;
        return h;
    }
    const double* row(const PullRows& rows, int64_t step) const
    {
        const double* at = rows.data.data() + std::size_t(step - rows.first) * std::size_t(rows.values);
        if (step < rows.first || (step + 1 - rows.first) * rows.values > int64_t(rows.data.size()) || at[pullrow::kStep] != double(step)) throw std::logic_error("there is no row of pulling for step " + std::to_string(step));
        return at;
    }
};

Engine::Engine(const std::string& tpr, const Live& live, Log log) : impl_(new Impl(tpr, live, std::move(log))) {}
Engine::~Engine() = default;

Card               Engine::card() { return thisCard(); }
std::array<int, 3> Engine::emptyParts(const std::array<double, 3>& edge, const float* x, std::size_t beads, std::size_t step)
{
    lists::Points h;
    const Packer  k = makePacker(edge.data(), Tilt{});
    h.at.resize(beads);
    for (std::size_t i = 0; i < beads; ++i)
    {
        float4 r = make_float4(x[i * step], x[i * step + 1], x[i * step + 2], 0.0f);
        h.at[i]  = pack<false>(r, k);
    }
    lists::findGaps(h);
    return h.gap;
}
const System& Engine::system() const { return impl_->s; }
void          Engine::usePlumed(PlumedCommand cmd) { impl_->plumed = std::move(cmd); }
void          Engine::start(const RunState& r, bool fresh)
{
    Impl& me = *impl_;
    if (!me.loop)
    {
        me.loop.reset(new Loop<Used>(me.s, thisCard()));
        me.loop->log = me.log;
        if (me.plumed) me.loop->usePlumed(me.plumed);
    }
    me.loop->start(me.onCard(r), fresh);
}

int64_t Engine::step() const { return impl_->loop->step(); }
int64_t Engine::first() const { return impl_->loop->schedule().first(); }
int64_t Engine::last() const { return impl_->loop->schedule().last(); }
bool    Engine::endedByPlumed() const { return impl_->loop->endedByPlumed(); }
int     Engine::base() const { return impl_->loop->schedule().base(); }
bool    Engine::recorded(int64_t step) const { return impl_->loop->schedule().recorded(step); }
void    Engine::endAt(int64_t last) { impl_->loop->endAt(last); }

void                Engine::advance(int64_t to, bool checkpointThere) { impl_->loop->advance(to, checkpointThere); }
HostFrame           Engine::output(bool withV, bool withF) { return impl_->loop->output(withV, withF); }
RunState            Engine::checkpoint() { return plain(impl_->loop->checkpoint()); }
RunState            Engine::look() { return plain(impl_->loop->look()); }
HostFrame           Engine::lastGood() { return impl_->loop ? impl_->loop->lastGood() : HostFrame{}; }
std::vector<Record> Engine::records() { return impl_->loop->records(); }
PullRows            Engine::pullRows() { return impl_->loop->pullRows(); }

double    Engine::conservedPart(const Record& r) const { return couplingEnergy(impl_->s.coupling, r.thermostatWork, r.barostatWork, r.nextBox, r.boxVelocity); }
PullValue Engine::pullValue(const PullRows& rows, int64_t step, int coord) const
{
    const double* c = impl_->row(rows, step) + pullrow::coord(coord);
    PullValue     v;
    v.value = c[pullrow::kValue], v.reference = c[pullrow::kReference], v.force = c[pullrow::kForce];
    for (std::size_t d = 0; d < 3; ++d) v.d01[d] = c[pullrow::kD01 + d], v.d23[d] = c[pullrow::kD23 + d], v.d45[d] = c[pullrow::kD45 + d], v.cylinder[d] = c[pullrow::kCylinder + d];
    return v;
}
std::array<double, 3> Engine::pullCentre(const PullRows& rows, int64_t step, int group) const
{
    const double* c = impl_->row(rows, step) + pullrow::centre(int(impl_->s.pull->coords.size()), group);
    return { c[0], c[1], c[2] };
}

std::string Engine::path() const { return impl_->loop->path() + " epoch=" + std::to_string(base()); }
std::string Engine::summary() const
{
    const Loop<Used>&  l     = *impl_->loop;
    const std::size_t  nodes = l.longestChain();
    const Accumulators a     = l.counters();
    return "searches=" + std::to_string(l.searches()) + " new_plans=" + std::to_string(l.newPlans()) + " new_boxes=" + std::to_string(l.newBoxes()) + " kept_plans=" + std::to_string(l.keptPlans()) + " graphs=" + std::to_string(l.graphCount()) + " graph_nodes=" + std::to_string(nodes)
           + " graph_edges=" + std::to_string(nodes ? nodes - 1 : 0) + " all_serial=1 fallbacks=0 card_faults=" + std::to_string(l.cardFaults()) + " card_MB=" + std::to_string(l.bytes() >> 20) + " constraint_warnings=" + std::to_string(a.constraintWarnings)
           + (l.provenSteps() ? " twice=" + std::to_string(l.provenSteps()) : std::string())
           + (l.turns().got() ? " turns=" + std::to_string(l.turns().got()) + " turns_waited_s=" + std::to_string(l.turns().waited()) : std::string());
}
uint32_t Engine::warnings() const { return impl_->loop->counters().flags & uint32_t(kFlagsWarn); }

} // namespace v79
} // namespace gmx5x
