// CG-V79: are the plans in a checkpoint the ones that went in, and does a run notice that they are not its own? (ORION; src/v79/orion_v79_plans.hpp)
//   g++ -std=c++17 -O1 -Wall -Wextra -Isrc/v79 tests/v79/orion_v79_plans_check.cpp -o plans_check && ./plans_check
#include "orion_v79_plans.hpp"

#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>

using namespace gmx5x::v79;

namespace
{
int bad = 0, total = 0;
void check(bool good, const std::string& what)
{
    ++total, bad += !good;
    if (!good) std::printf("FAIL %s\n", what.c_str());
}

struct Sample
{
    Room               room{ 1.5f, 2.25f, 1.0f };
    ChargePlan         charges{};
    int                a = -7;
    bool               yes = true, no = false;
    double             tiny = std::numeric_limits<double>::denorm_min(), far = std::numeric_limits<double>::infinity();
    float              third = 1.0f / 3.0f;
    int64_t            most = INT64_MAX, least = INT64_MIN;
    std::vector<int>   order{ 5, 3, 0, 4, 1, 2 }, none;
    std::array<int, 3> mesh{ 48, 64, 100 };
    bool operator==(const Sample& o) const
    {
        return room == o.room && charges == o.charges && a == o.a && yes == o.yes && no == o.no && tiny == o.tiny && far == o.far && third == o.third && most == o.most && least == o.least
               && order == o.order && none == o.none && mesh == o.mesh;
    }
};
void fields(Numbers& to, Sample& s) { to(s.room, s.charges, s.a, s.yes, s.no, s.tiny, s.far, s.third, s.most, s.least, s.order, s.none, s.mesh); }

System base()
{
    System s;
    s.periods.dt = 0.02, s.periods.nsteps = 1000, s.periods.energyCalc = 100, s.periods.energyOut = 1000, s.periods.log = 5000, s.periods.xtc = 2500;
    s.box.edge  = { 10.0, 11.0, 12.0 };
    s.lj.nTypes = 2, s.lj.table = { { 1.0f, 2.0f }, { 3.0f, 4.0f }, { 3.0f, 4.0f }, { 5.0f, 6.0f } };
    s.el.form = Coulomb::Ewald, s.el.epsfac = 9.26, s.el.beta = 2.8;
    s.coupling.nsttcouple = s.coupling.nstpcouple = 10, s.coupling.nstcomm = 100;
    s.charge = { 1.0f, 0.0f, -1.0f }, s.word = { 0u, 1u, 0u }, s.mass = { 72.0f, 54.0f, 72.0f }, s.moleculeStart = { 0, 2, 3 }, s.exclStart = { 0, 1, 2, 2 }, s.exclBead = { 1, 0 };
    s.x = s.v = std::vector<std::array<float, 3>>(3);
    double t  = 300.0;
    s.buffers.lj      = [t](int steps) { return float(1e-3 * std::sqrt(t * steps)); };
    s.buffers.coulomb = [t](int steps, double rc, double beta) { return float(1e-3 * std::sqrt(t * steps) / (rc * (1.0 + beta))); };
    return s;
}
} // namespace

int main()
{
    // ---- numbers
    Sample  s, back;
    s.charges.form = Coulomb::Ewald, s.charges.direct = true, s.charges.rc = 2.35, s.charges.beta = 1.4553, s.charges.mesh = { 116, 117, -3 }, s.charges.order = 5;
    Numbers to;
    to(s);
    back      = Sample{};
    back.yes  = false, back.order.clear(), back.none = { 1, 2 };
    Numbers from(to.all());
    from(back);
    check(back == s && from.atEnd(), "a struct comes back as it was");
    check(to.all().size() == 3 + 8 + 9 + 6 + 1 + 1 + 3 - 1, "as many numbers as expected: " + std::to_string(to.all().size()));
    for (std::size_t n = 0; n < to.all().size(); ++n)
    {
        bool    noticed = false;
        Numbers cut(std::vector<int64_t>(to.all().begin(), to.all().begin() + std::ptrdiff_t(n)));
        try
        {
            Sample part;
            cut(part);
        }
        catch (const std::out_of_range&)
        {
            noticed = true;
        }
        check(noticed, "a list that ends after " + std::to_string(n) + " numbers");
    }
    for (int64_t wrong : { int64_t(-1), int64_t(1) << 40, INT64_MAX, INT64_MIN })
    {
        std::vector<int64_t> all{ wrong, 1, 2, 3 };
        bool                 noticed = false;
        try
        {
            std::vector<int> v;
            Numbers          list(all);
            list(v);
        }
        catch (const std::out_of_range&)
        {
            noticed = true;
        }
        check(noticed, "a vector with a wrong length");
    }

    // ---- the mark
    const Card    card{ 89, 46, 101376, std::size_t(8) << 30 };
    const int64_t mark = markOf(base(), card, "A");
    const auto    with = [&](const std::function<void(System&)>& change) {
        System t = base();
        change(t);
        return markOf(t, card, "A");
    };
#define SAME(...) check(with([]([[maybe_unused]] System& t) { __VA_ARGS__; }) == mark, "should be the same: " #__VA_ARGS__)
#define OTHER(...) check(with([](System& t) { __VA_ARGS__; }) != mark, "should be another: " #__VA_ARGS__)
    SAME();
    SAME(t.periods.nsteps = 5000), SAME(t.periods.initStep = 77), SAME(t.x[1][2] = 3.0f), SAME(t.v[0][0] = 1.0f), SAME(t.notes.push_back("text")), SAME(t.coupling.seed = 5);
    OTHER(t.periods.dt = 0.025), OTHER(t.periods.energyCalc = 50), OTHER(t.periods.energyOut = 500), OTHER(t.periods.log = 0), OTHER(t.periods.xtc = 5000), OTHER(t.periods.xOut = 100);
    OTHER(t.periods.vOut = 100), OTHER(t.periods.fOut = 100), OTHER(t.periods.search = 25), OTHER(t.coupling.nsttcouple = 20), OTHER(t.coupling.nstpcouple = 20), OTHER(t.coupling.nstcomm = 50);
    OTHER(t.coupling.nCom = 0), OTHER(t.coupling.nTc = 2), OTHER(t.box.edge[2] = 12.1), OTHER(t.box.tilt.yz = 0.1f);
    OTHER(t.lj.rc = 1.2f), OTHER(t.lj.form = Vdw::ForceSwitch), OTHER(t.lj.rSwitch = 0.9f), OTHER(t.lj.table[3][1] = 6.5f), OTHER(t.lj.nTypes = 1), OTHER(t.lj.table.pop_back());
    OTHER(t.el.form = Coulomb::ReactionField), OTHER(t.el.epsfac = 9.0), OTHER(t.el.rc = 1.2), OTHER(t.el.kRf = 0.1), OTHER(t.el.cRf = 0.1), OTHER(t.el.beta = 2.9);
    OTHER(t.charge[1] = 0.5f), OTHER(t.word[2] = 1u), OTHER(std::swap(t.word[0], t.word[1])), OTHER(t.mass[0] = 36.0f), OTHER(t.moleculeStart = { 0, 1, 3 }), OTHER(t.exclBead = { 2, 0 }), OTHER(t.exclStart = { 0, 2, 2, 2 });
    OTHER(t.buffers.lj = [](int steps) { return float(1e-3 * std::sqrt(300.1 * steps)); });
    OTHER(t.buffers.coulomb = [](int steps, double rc, double) { return float(1e-3 * std::sqrt(300.0 * steps) / rc); });
    OTHER(t.buffers.lj = [](int steps) { return steps > 40 ? INFINITY : float(1e-3 * std::sqrt(300.0 * steps)); });
    check(markOf(base(), card, "B") != mark, "another program");
    check(markOf(base(), { 80, 46, 101376, 0 }, "A") != mark && markOf(base(), { 89, 48, 101376, 0 }, "A") != mark && markOf(base(), { 89, 46, 65536, 0 }, "A") != mark, "another kind of card");
    check(markOf(base(), { 89, 46, 101376, 5 }, "A") == mark, "another amount of free memory");
    for (const char* name : { "GMX5X_PAIRS", "GMX5X_CHARGES", "GMX5X_TABLE", "GMX5X_EWALD", "GMX5X_EWALD_RC" })
    {
        setenv(name, "x", 1);
        check(markOf(base(), card, "A") != mark, std::string("switch ") + name);
        unsetenv(name);
    }
    setenv("GMX5X_LOOP", "universal", 1);
    check(markOf(base(), card, "A") == mark, "GMX5X_LOOP doesn't count");
    std::printf("%s: %d of %d\n", bad ? "FAIL" : "PASS", total - bad, total);
    return bad != 0;
}
