// What the reader and the importer make of run inputs, without a card and without GROMACS. (ORION)
//   orion_v79_inputs [-want WORD] FILE.tpr...      one line per file: a digest of the imported system, or the code word of the refusal
//   With -want every file has to be refused with this code word, or (-want taken) to be accepted: exit 1 if one isn't.
#include "atlas_v79_tail.hpp"
#include "orion_v79_import.hpp"
#include "orion_v79_plans.hpp"
#include "orion_v79_tpr.hpp"

#include <cstdio>
#include <cstring>
#include <string>

using namespace gmx5x::v79;

namespace
{
struct Digest
{
    uint64_t h = 1469598103934665603ULL;
    void     bytes(const void* p, std::size_t n)
    {
        for (std::size_t i = 0; i < n; ++i) h = (h ^ static_cast<const unsigned char*>(p)[i]) * 1099511628211ULL;
    }
    template<class T> void number(const T& v)
    {
        static_assert(std::is_arithmetic<T>::value, "numbers only: a struct may have padding");
        bytes(&v, sizeof v);
    }
};
} // namespace

int main(int argc, char** argv)
{
    std::string want;
    int         first = 1, bad = 0;
    if (argc > 2 && !std::strcmp(argv[1], "-want")) want = argv[2], first = 3;
    for (int a = first; a < argc; ++a)
    {
        std::string line, word = "taken";
        try
        {
            const System s = Importer(tpr::read(argv[a]))(Finishers{ sortTypes, tailCorrection, [](const raw::Input&, const System&) { return std::shared_ptr<const PullSetup>(); }, [](System&) {} });
            Digest       d;
            std::size_t  terms = 0;
            for (int k = 0; k < int(Kind::Count); ++k)
                for (const Term& t : s.of(Kind(k)))
                {
                    for (int i : t.a) d.number(i);
                    d.number(t.type), ++terms;
                }
            for (const TermType& q : s.types)
            {
                d.number(int(q.kind));
                for (float v : q.p) d.number(v);
            }
            d.number(markOf(s, Card{}, "inputs"));
            const std::size_t constraints = s.of(Kind::Constraint).size();
            char              text[256];
            std::snprintf(text, sizeof text, "%d beads, %zu terms, %zu constraints, lincs %d/%d, digest %016llx", s.size(), terms - constraints, constraints, s.lincs.order, s.lincs.iterations, static_cast<unsigned long long>(d.h));
            line = text;
            for (const std::string& n : s.notes) line += "\n    note: " + n;
        }
        catch (const Refusal& r)
        {
            word = r.code, line = std::string("refused: ") + r.what();
        }
        catch (const std::exception& e)
        {
            word = "error", line = std::string("error: ") + e.what();
        }
        const bool good = want.empty() || want == word;
        bad += !good;
        std::printf("%s%s: %s\n", good ? "" : "FAIL ", argv[a], line.c_str());
    }
    if (!want.empty()) std::printf(bad ? "FAIL: %d files\n" : "PASS\n", bad);
    return bad != 0;
}
