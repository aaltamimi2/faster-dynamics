// PLUMED's side of the variables on the card, tested without a card: plain loops play the engine. With and without its help PLUMED has to give the same forces, virial and values,
// and it has to notice an engine that calculates something else. run.sh builds and starts it. ORION, 2026-12-25
#define __PLUMED_WRAPPER_LINK_RUNTIME 1
#define __PLUMED_WRAPPER_EXTERN 0
#define __PLUMED_WRAPPER_CXX 1
#define __PLUMED_WRAPPER_LIBCXX11 1
#define __PLUMED_WRAPPER_IMPLEMENTATION 1
#define __PLUMED_HAS_DLOPEN
#include "Plumed.h"
#include "core/CardVariables.h" // the table

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using V3 = std::array<double, 3>;
static const int N = 1500, kSteps = 12;

struct Engine
{
    struct Variable
    {
        bool                             pairs;
        std::vector<int>                 a, b;
        std::vector<double>              w;
        std::array<double, 7>            f{};
        double                           cutoff = 0.0;
        std::vector<std::pair<int, int>> list;
        bool                             needed = false, fresh = false;
    };
    std::vector<Variable> v;
    std::vector<V3>       x, force;
    std::vector<double>   mass;
    V3                    L{ { 7.0, 8.5, 10.0 } };
    double                wrong = 0.0; // a planted error, relative
    bool                  inPairs = false; // in the contacts, otherwise in the centres
    gmx5x_plumed_card     table{ 1, 0, this, centre, pairs, need, value, push };

    static Engine& me(void* p) { return *static_cast<Engine*>(p); }
    V3             away(const V3& p, const V3& q) const // nearest image of q - p
    {
        V3 d;
        for (int k = 0; k < 3; ++k) { const double s = (q[k] - p[k]) / L[k] + 100.0; d[k] = (s - int(s + 0.5)) * L[k]; }
        return d;
    }
    static int centre(void* e, int n, const int* bead, const double* weight, int)
    {
        Variable c;
        c.pairs = false, c.a.assign(bead, bead + n);
        for (int i = 0; i < n; ++i) c.w.push_back(weight ? weight[i] : me(e).mass[bead[i]]);
        me(e).v.push_back(c);
        return int(me(e).v.size()) - 1;
    }
    static int pairs(void* e, int na, const int* a, int nb, const int* b, const double* f, double cutoff)
    {
        Variable c;
        c.pairs = true, c.a.assign(a, a + na), c.b.assign(b, b + nb), c.cutoff = cutoff, std::copy(f, f + 7, c.f.begin());
        me(e).v.push_back(c);
        return int(me(e).v.size()) - 1;
    }
    static void need(void* e, int n, int fresh) { me(e).v[n].needed = true, me(e).v[n].fresh = fresh != 0; }
    std::vector<V3> whole(const Variable& c) const // measured from the first bead
    {
        std::vector<V3> r(c.a.size(), V3{ { 0.0, 0.0, 0.0 } });
        for (std::size_t i = 1; i < r.size(); ++i) { const V3 d = away(x[c.a[i - 1]], x[c.a[i]]); for (int k = 0; k < 3; ++k) r[i][k] = r[i - 1][k] + d[k]; }
        return r;
    }
    static double contact(const std::array<double, 7>& f, double r, double& ds) // ds: its derivative over r
    {
        ds = 0.0;
        if (r > f[4]) return 0.0;
        const double y = (r - f[3]) * f[2];
        if (y <= 0.0) return f[5] + f[6];
        const double p = std::pow(y, f[0]), q = std::pow(y, f[1]), s = std::abs(y - 1.0) < 1e-9 ? f[0] / f[1] : (1.0 - p) / (1.0 - q);
        ds = std::abs(y - 1.0) < 1e-9 ? 0.5 * f[0] * (f[0] - f[1]) / f[1] : (-f[0] * p / y + s * f[1] * q / y) / (1.0 - q);
        ds *= f[5] * f[2] / r;
        return s * f[5] + f[6];
    }
    static void value(void* e, int n, double* out)
    {
        Engine&   g = me(e);
        Variable& c = g.v[n];
        const int a[6] = { 0, 1, 2, 0, 0, 1 }, b[6] = { 0, 1, 2, 1, 2, 2 };
        if (!c.needed) throw std::logic_error("a value that was not ordered");
        std::fill(out, out + (c.pairs ? 7 : 10), 0.0);
        if (!c.pairs)
        {
            const std::vector<V3> r = g.whole(c);
            for (std::size_t i = 0; i < r.size(); ++i) { out[0] += c.w[i]; for (int k = 0; k < 3; ++k) out[1 + k] += c.w[i] * r[i][k]; }
            for (int k = 0; k < 3; ++k) out[1 + k] /= out[0];
            for (std::size_t i = 0; i < r.size(); ++i) for (int k = 0; k < 6; ++k) out[4 + k] += c.w[i] * (r[i][a[k]] - out[1 + a[k]]) * (r[i][b[k]] - out[1 + b[k]]);
            for (int k = 0; k < 3; ++k) out[1 + k] += g.x[c.a[0]][k];
        }
        else
        {
            if (c.fresh)
            {
                c.list.clear();
                const bool one = c.b.empty();
                for (std::size_t i = 0; i < c.a.size(); ++i)
                    for (std::size_t j = one ? i + 1 : 0; j < (one ? c.a : c.b).size(); ++j)
                    {
                        const int p = c.a[i], q = one ? c.a[j] : c.b[j];
                        const V3  d = g.away(g.x[p], g.x[q]);
                        if (p != q && d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= c.cutoff * c.cutoff) c.list.push_back({ p, q });
                    }
            }
            for (const auto& pq : c.list)
            {
                const V3 d = g.away(g.x[pq.first], g.x[pq.second]);
                double   ds;
                out[0] += contact(c.f, std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), ds);
                for (int k = 0; k < 6; ++k) out[1 + k] -= ds * d[a[k]] * d[b[k]];
            }
        }
        if (c.pairs == g.inPairs) for (int k = c.pairs ? 0 : 1; k < (c.pairs ? 1 : 4); ++k) out[k] *= 1.0 + g.wrong;
    }
    static void push(void* e, int n, const double* f)
    {
        Engine&         g = me(e);
        const Variable& c = g.v[n];
        if (c.pairs)
        {
            for (const auto& pq : c.list)
            {
                const V3 d = g.away(g.x[pq.first], g.x[pq.second]);
                double   ds;
                contact(c.f, std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), ds);
                for (int k = 0; k < 3; ++k) g.force[pq.second][k] += f[0] * ds * d[k], g.force[pq.first][k] -= f[0] * ds * d[k];
            }
            return;
        }
        std::vector<V3> r = g.whole(c);
        V3              m{ { 0.0, 0.0, 0.0 } };
        double          w = 0.0;
        for (std::size_t i = 0; i < r.size(); ++i) { w += c.w[i]; for (int k = 0; k < 3; ++k) m[k] += c.w[i] * r[i][k]; }
        for (std::size_t i = 0; i < r.size(); ++i)
        {
            const double d[3] = { r[i][0] - m[0] / w, r[i][1] - m[1] / w, r[i][2] - m[2] / w };
            V3&          t    = g.force[c.a[i]];
            t[0] += c.w[i] * (f[0] + f[3] * d[0] + f[6] * d[1] + f[7] * d[2]);
            t[1] += c.w[i] * (f[1] + f[6] * d[0] + f[4] * d[1] + f[8] * d[2]);
            t[2] += c.w[i] * (f[2] + f[7] * d[0] + f[8] * d[1] + f[5] * d[2]);
        }
    }
};

struct Result
{
    std::vector<double>              forces, virial;
    std::vector<std::vector<double>> colvar;
    std::vector<int>                 asked; // beads that PLUMED wants in each step
    std::string                      error;
    int                              errorStep = -1, taken = 0;
};
static std::string script(const std::string& more)
{
    std::string s = "UNITS LENGTH=nm ENERGY=kj/mol TIME=ps\nWHOLEMOLECULES ENTITY0=1-200 ENTITY1=201-1400\nca: COM ATOMS=1-200\ncb: COM ATOMS=201-1400\n"
                    "cw: CENTER ATOMS=300-305 WEIGHTS=1,2,0,4,5,6\nce: CENTER ATOMS=700-760\nd: DISTANCE ATOMS=ca,cb COMPONENTS\nr: DISTANCE ATOMS=ca,cw\nan: ANGLE ATOMS=ca,cb,cw\n"
                    "to: TORSION ATOMS=ca,cw,ce,cb\n";
    std::string arg = "d.x,d.y,d.z,r,an,to";
    for (const char* t : { "RADIUS", "TRACE", "GTPC_1", "GTPC_2", "GTPC_3", "ASPHERICITY", "ACYLINDRICITY", "KAPPA2", "RGYR_1", "RGYR_2", "RGYR_3" })
        s += std::string("g_") + t + ": GYRATION TYPE=" + t + " ATOMS=1-200\n", arg += std::string(",g_") + t;
    s += "gm: GYRATION TYPE=RADIUS ATOMS=401-520 MASS_WEIGHTED\n"
         "c1: COORDINATION GROUPA=1-200 GROUPB=201-1400 R_0=0.6 NN=6 MM=12 NLIST NL_CUTOFF=1.5 NL_STRIDE=4\n"
         "c2: COORDINATION GROUPA=1-200 GROUPB=201-1400 SWITCH={RATIONAL R_0=0.55 NN=6 MM=12 D_MAX=0.8 NOSTRETCH} NLIST NL_CUTOFF=1.0 NL_STRIDE=3\n"
         "c3: COORDINATION GROUPA=1-200 SWITCH={RATIONAL R_0=0.5 D_0=0.1 NN=5 MM=9 D_MAX=1.5}\n";
    arg += ",gm,c1,c2,c3";
    s += "k: RESTRAINT ARG=" + arg + " AT=" ;
    const long n = 1 + std::count(arg.begin(), arg.end(), ',');
    for (long i = 0; i < n; ++i) s += i ? ",0.1" : "0.1";
    s += " KAPPA=";
    for (long i = 0; i < n; ++i) s += i ? ",3" : "3";
    return s + "\n" + more + "PRINT ARG=" + arg + ",k.bias STRIDE=1 FILE=NAME FMT=%23.15e\n";
}
static Result run(const std::string& name, const std::string& text, bool card, int always = 0, double wrong = 0.0, int wrongFrom = 0, bool inPairs = false)
{
    Result r;
    Engine e;
    e.table.always = always, e.inPairs = inPairs;
    std::mt19937_64                        random(7);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::normal_distribution<double>       g(0.0, 1.0);
    e.x.resize(N), e.mass.resize(N);
    for (int i = 0; i < N; ++i)
    {
        e.mass[i] = 36.0 + 36.0 * (i % 3);
        for (int k = 0; k < 3; ++k) e.x[i][k] = i > 0 && i < 200 ? e.x[i - 1][k] + 0.25 * g(random) : i > 700 && i < 760 ? e.x[i - 1][k] + 0.1 * g(random) : e.L[k] * u(random) * (k == 2 ? 0.5 : 1.0);
    }
    const auto inside = [&] { for (V3& p : e.x) for (int k = 0; k < 3; ++k) p[k] -= std::floor(p[k] / e.L[k]) * e.L[k]; };
    inside();
    const std::string colvar = name + ".colvar", input = name + ".dat", log = name + ".log";
    std::remove(colvar.c_str());
    std::string t = text;
    t.replace(t.find("FILE=NAME") + 5, 4, colvar);
    std::ofstream(input) << t;
    std::vector<double> charge(N, 0.0), force(3 * N), box(9, 0.0), virial(9);
    std::vector<int>    all(N);
    for (int i = 0; i < N; ++i) all[i] = i;
    int step = 0;
    try
    {
        PLMD::Plumed p;
        const int    precision = 8, n = N;
        const double one = 1.0, dt = 0.02;
        p.cmd("setRealPrecision", &precision), p.cmd("setMDEnergyUnits", &one), p.cmd("setMDLengthUnits", &one), p.cmd("setMDTimeUnits", &one);
        p.cmd("setPlumedDat", input.c_str()), p.cmd("setNatoms", &n), p.cmd("setMDEngine", "test_card"), p.cmd("setLogFile", log.c_str()), p.cmd("setTimestep", &dt), p.cmd("init");
        if (card)
        {
            int known = 0;
            p.cmd("checkAction GMX5X_CARD", &known);
            if (!known) throw std::runtime_error("this PLUMED doesn't have the patch: it doesn't know GMX5X_CARD");
            p.cmd("setCardVariables", static_cast<const void*>(&e.table));
        }
        r.taken = int(e.v.size());
        p.cmd("setAtomsNlocal", &n), p.cmd("setAtomsGatindex", all.data());
        for (; step < kSteps; ++step)
        {
            for (int k = 0; k < 3; ++k) e.L[k] *= 1.0 + 0.0005 * (step % 2 ? 1 : -1) * (k + 1), box[4 * k] = e.L[k];
            for (V3& q : e.x) for (double& c : q) c += 0.02 * g(random);
            if (step % 5 == 0) inside();
            for (auto& v : e.v) v.needed = v.fresh = false;
            e.wrong = step >= wrongFrom ? wrong : 0.0;
            e.force.assign(N, V3{ { 0.0, 0.0, 0.0 } });
            std::fill(force.begin(), force.end(), 0.0), std::fill(virial.begin(), virial.end(), 0.0);
            int stop = 0, wanted = 0;
            p.cmd("setStep", &step), p.cmd("prepareDependencies"), p.cmd("createFullList", &wanted);
            const int* list = nullptr;
            p.cmd("getFullList", &list), p.cmd("clearFullList");
            r.asked.push_back(wanted);
            p.cmd("setPositions", &e.x[0][0]), p.cmd("setMasses", e.mass.data()), p.cmd("setCharges", charge.data()), p.cmd("setBox", box.data());
            p.cmd("setStopFlag", &stop), p.cmd("setForces", force.data()), p.cmd("setVirial", virial.data());
            p.cmd("shareData"), p.cmd("performCalc");
            for (int i = 0; i < N; ++i) for (int k = 0; k < 3; ++k) r.forces.push_back(force[3 * i + k] + e.force[i][k]);
            r.virial.insert(r.virial.end(), virial.begin(), virial.end());
        }
    }
    catch (const std::exception& x)
    {
        r.error = x.what(), r.errorStep = step;
    }
    std::ifstream in(colvar);
    for (std::string line; std::getline(in, line);)
        if (!line.empty() && line[0] != '#')
        {
            std::istringstream  words(line);
            std::vector<double> row;
            for (double v; words >> v;) row.push_back(v);
            r.colvar.push_back(row);
        }
    return r;
}
static int bad = 0;
static void tell(bool ok, const std::string& what)
{
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    bad += !ok;
}
static double apart(const std::vector<double>& a, const std::vector<double>& b)
{
    if (a.size() != b.size() || a.empty()) return 1e30;
    double most = 0.0, size = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) most = std::max(most, std::abs(a[i] - b[i])), size = std::max(size, std::abs(b[i]));
    return size > 0.0 && most == most ? most / size : 1e30;
}
int main()
{
    char         line[400];
    const Result plain = run("plain", script(""), false), card = run("card", script(""), true);
    tell(plain.error.empty() && card.error.empty(), "both runs end: " + (plain.error + card.error).substr(0, 300));
    std::vector<double> a, b;
    double              worst = 0.0;
    std::size_t         same  = 0;
    for (std::size_t s = 0; s < card.colvar.size() && s < plain.colvar.size(); ++s)
        for (std::size_t i = 0; i < card.colvar[s].size() && i < plain.colvar[s].size(); ++i, ++same) worst = std::max(worst, std::abs(card.colvar[s][i] - plain.colvar[s][i]) / std::max(1.0, std::abs(plain.colvar[s][i])));
    std::snprintf(line, sizeof line, "%zu values in COLVAR, largest difference %.1e", same, worst);
    tell(!plain.colvar.empty() && same == std::size_t(kSteps) * plain.colvar[0].size() && worst < 1e-10, line);
    std::snprintf(line, sizeof line, "forces on %d beads in %d steps: %.1e of the largest one; virial %.1e", N, kSteps, apart(card.forces, plain.forces), apart(card.virial, plain.virial));
    tell(apart(card.forces, plain.forces) < 1e-9 && apart(card.virial, plain.virial) < 1e-9, line);
    std::snprintf(line, sizeof line, "%d variables on the card; beads that PLUMED asks for in a later step: %d with the card, %d without", card.taken, card.asked.empty() ? -1 : card.asked.back(), plain.asked.empty() ? -1 : plain.asked.back());
    tell(card.taken >= 8 && !card.asked.empty() && card.asked.back() == 0 && !plain.asked.empty() && plain.asked.back() == 1400, line);

    const auto stopsAt = [&](const std::string& what, const Result& r, int step, const std::string& kind) {
        const bool right = r.errorStep == step && r.error.find("the engine's card gives another " + kind) != std::string::npos;
        std::snprintf(line, sizeof line, "%s: %s", what.c_str(), r.error.empty() ? "nobody noticed" : ("stopped in step " + std::to_string(r.errorStep)).c_str());
        tell(right, line);
        if (!right) std::printf("%s\n", r.error.c_str());
    };
    stopsAt("centres that are wrong by 1e-4 from the start", run("wrong_c", script(""), true, 0, 1e-4, 0), 0, "centre");
    stopsAt("contacts that are wrong by 1e-5 from the start", run("wrong_p", script(""), true, 0, 1e-5, 0, true), 0, "value");
    stopsAt("contacts wrong from step 6 on, comparing in every step", run("later", script(""), true, 1, 1e-5, 6, true), 6, "value");
    const Result always = run("always", script(""), true, 1);
    std::snprintf(line, sizeof line, "comparing in every step, PLUMED goes on with its own numbers: forces %.1e of the largest one; virial %.1e", apart(always.forces, plain.forces), apart(always.virial, plain.virial));
    tell(always.error.empty() && apart(always.forces, plain.forces) < 1e-9 && apart(always.virial, plain.virial) < 1e-9, line);
    const std::string other  = "WRAPAROUND ATOMS=300-330 AROUND=1-20\n"; // moves beads for all lines behind it
    const Result      left   = run("left", script(other), true), left0 = run("left0", script(other), false);
    tell(left.taken == 0 && left.error.empty() && left.forces == left0.forces, "a script with an action that isn't known to be harmless: everything stays with PLUMED");
    std::printf("%s\n", bad ? "FAILED" : "PASS");
    return bad != 0;
}
