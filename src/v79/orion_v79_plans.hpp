// CG-V79: how a checkpoint keeps the plans of a run (ORION). Host code without CUDA and GROMACS.
//
// Planning takes about a second, also for 1,000,000 beads: too long for every checkpoint. So a run keeps its plans over a checkpoint, and the checkpoint
// holds them for the run that starts from it, as whole numbers. A mark in front of them stands for everything else that plans are made from: program, kind of card, run
// input, switches. If it differs, the new run makes its own plans.
#ifndef GMX5X_ORION_V79_PLANS_HPP
#define GMX5X_ORION_V79_PLANS_HPP

#include "orion_v79_system.hpp"

#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace gmx5x
{
namespace v79
{

// Steps after which a checkpoint gets new plans: the beads have moved on, others may be faster by now. Planning takes about a second, as long as 1,500 steps of a box with
// 1,000,000 beads or 20,000 steps of a small one.
// GMX5X_PLAN_LIFE=0: new plans at every checkpoint
inline int64_t planLife()
{
    const char* set = std::getenv("GMX5X_PLAN_LIFE");
    return set && *set ? std::atoll(set) : 4000000;
}

// Writes plain data as whole numbers, or reads it from them. What a struct consists of says a function fields(Numbers&, Struct&).
class Numbers
{
public:
    Numbers() = default;
    explicit Numbers(std::vector<int64_t> from) : all_(std::move(from)), reading_(true) {}

    template<class... T>
    void operator()(T&... x)
    {
        (one(x), ...);
    }
    const std::vector<int64_t>& all() const { return all_; }
    bool                        atEnd() const { return next_ == all_.size(); }

private:
    void number(int64_t& x)
    {
        if (!reading_) all_.push_back(x);
        else if (atEnd()) throw std::out_of_range("plans of a checkpoint");
        else x = all_[next_++];
    }
    template<class T>
    void one(T& x)
    {
        if constexpr (std::is_floating_point_v<T>)
        {
            double  d = double(x);
            int64_t i;
            std::memcpy(&i, &d, sizeof i);
            number(i);
            std::memcpy(&d, &i, sizeof d);
            x = T(d);
        }
        else if constexpr (std::is_integral_v<T> || std::is_enum_v<T>)
        {
            int64_t i = int64_t(x);
            number(i);
            x = T(i);
        }
        else fields(*this, x);
    }
    template<class T, std::size_t N>
    void one(std::array<T, N>& x)
    {
        for (T& y : x) one(y);
    }
    template<class T>
    void one(std::vector<T>& x)
    {
        int64_t n = int64_t(x.size());
        number(n);
        if (reading_ && (n < 0 || std::size_t(n) > all_.size() - next_)) throw std::out_of_range("plans of a checkpoint");
        if (reading_) x.resize(std::size_t(n));
        for (T& y : x) one(y);
    }

    std::vector<int64_t> all_;
    std::size_t          next_    = 0;
    bool                 reading_ = false;
};

// The sizes are here because a new member needs a place in fields()
inline void fields(Numbers& to, Room& r)
{
    static_assert(sizeof(Room) == 12);
    to(r.lists, r.charges, r.box);
}
inline void fields(Numbers& to, ChargePlan& p)
{
    static_assert(sizeof(ChargePlan) == 40);
    to(p.form, p.direct, p.rc, p.beta, p.mesh, p.order);
}

class Mark // FNV-1a, 4 bytes at a time
{
public:
    template<class T>
    void operator()(const T& x)
    {
        static_assert(std::is_arithmetic_v<T> || std::is_enum_v<T>);
        bytes(&x, sizeof x);
    }
    template<class T>
    void operator()(const std::vector<T>& v) // T without gaps
    {
        (*this)(v.size());
        if (!v.empty()) bytes(v.data(), v.size() * sizeof(T));
    }
    void operator()(const char* text) { text ? bytes(text, std::strlen(text) + 1) : (*this)(-1); }
    int64_t value() const
    {
        int64_t v;
        std::memcpy(&v, &h_, sizeof v);
        return v;
    }

private:
    void bytes(const void* from, std::size_t n)
    {
        const char* p = static_cast<const char*>(from);
        for (; n > 0; p += 4, n -= std::min<std::size_t>(n, 4))
        {
            uint32_t w = 0;
            std::memcpy(&w, p, std::min<std::size_t>(n, 4));
            h_ = (h_ ^ w) * 1099511628211ull;
        }
    }
    uint64_t h_ = 14695981039346656037ull;
};

// Everything that plans depend on, besides the positions and the box. The number of steps and the first one may change: that is how runs are extended.
inline int64_t markOf(const System& s, const Card& c, const char* program)
{
    Mark m;
    m(program);
    m(c.arch), m(c.sms), m(c.sharedBytes);
    for (const char* name : { "GMX5X_PAIRS", "GMX5X_CHARGES", "GMX5X_TABLE", "GMX5X_EWALD", "GMX5X_EWALD_RC", "GMX5X_DIVIDE", "GMX5X_HALO" })
    {
        const char* set = std::getenv(name);
        m(set);
    }
    for (std::size_t d = 0; d < 3; ++d) m(s.box.edge[d]);
    m(s.box.tilt.xy), m(s.box.tilt.xz), m(s.box.tilt.yz);
    m(s.lj.nTypes), m(s.lj.form), m(s.lj.rc), m(s.lj.rSwitch), m(s.lj.table);
    m(s.el.form), m(s.el.epsfac), m(s.el.rc), m(s.el.kRf), m(s.el.cRf), m(s.el.beta);
    m(s.charge), m(s.word), m(s.mass), m(s.moleculeStart), m(s.exclStart), m(s.exclBead);
    const Periods&          p = s.periods;
    const CouplingSettings& k = s.coupling;
    m(p.dt), m(k.nTc), m(k.nCom);
    for (const int every : { p.search, p.energyCalc, p.energyOut, p.log, p.xOut, p.vOut, p.fOut, p.xtc, k.nsttcouple, k.nstpcouple, k.nstcomm }) m(every);
    for (const int steps : { 1, 2, 5, 10, 20, 50 }) // tolerances and temperature
    {
        if (s.buffers.lj) m(s.buffers.lj(steps));
        if (s.buffers.coulomb) m(s.buffers.coulomb(steps, s.el.rc, 0.0)), m(s.buffers.coulomb(steps, 2.0, 1.7));
    }
    return m.value();
}

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_PLANS_HPP
