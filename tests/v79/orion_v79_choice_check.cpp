// Which runs GMX5X_LOOP=auto takes away from the loop of V78: src/v79/orion_v79_choice.hpp. No input, no GROMACS. (ORION)
//   g++ -std=c++17 -Wall -Wextra -Isrc/v79 -o check tests/v79/orion_v79_choice_check.cpp && ./check
#include "orion_v79_choice.hpp"

using namespace gmx5x::v79;

static int bad = 0;
static void check(const char* what, const std::string& have, const char* word)
{
    const bool good = *word ? have.rfind(std::string(word) + ": ", 0) == 0 : have.empty();
    std::printf("%s  %-62s %s\n", good ? "ok  " : "FAIL", what, have.empty() ? "V78 keeps it" : have.c_str());
    bad += !good;
}
static ClassicPlan box(double x, double y, double z, int sms, bool coupled = true)
{
    ClassicPlan p;
    p.box = p.inputBox = { x, y, z }, p.sms = sms, p.coupled = coupled, p.inner = 1.158;
    return p;
}
static ClassicPlan charges(int n, int beads, double cutoff)
{
    ClassicPlan p = box(20, 20, 20, 76);
    p.charges = n, p.chargedBeads = beads, p.cutoff = cutoff;
    return p;
}

int main()
{
    check("5.4 nm, RTX 4080", whyNotClassic(box(5.4, 5.4, 5.4, 76)), "box-height");
    check("8.1 nm with pressure coupling, RTX 4080", whyNotClassic(box(8.1, 8.1, 8.1, 76)), "box-height");
    check("8.1 nm without", whyNotClassic(box(8.1, 8.1, 8.1, 76, false)), "");
    check("8.3 nm with pressure coupling, RTX 4080", whyNotClassic(box(8.3, 8.3, 8.3, 76)), "");
    check("8.5 nm with pressure coupling, RTX 4080", whyNotClassic(box(8.5, 8.5, 8.5, 76)), "");
    check("the same on a card with 48 SMs", whyNotClassic(box(8.5, 8.5, 8.5, 48)), "box-height");
    check("10.6 nm on 48 SMs", whyNotClassic(box(10.6, 10.6, 10.6, 48)), "");
    check("12 nm on 28 SMs", whyNotClassic(box(12, 12, 12, 28)), "box-height");
    check("flat box, 12 x 12 x 7 nm", whyNotClassic(box(12, 12, 7, 76)), "box-height");
    ClassicPlan p = box(5.4, 5.4, 5.4, 76);
    p.bricks = false;
    check("5.4 nm with GMX5X_NB=i16", whyNotClassic(p), "");
    p = box(8.6, 8.6, 8.6, 76), p.inner = 1.60;
    check("8.6 nm with long inner lists", whyNotClassic(p), "box-height");
    p = box(8.1, 8.1, 8.1, 76), p.inputBox = { 8.5, 8.5, 8.5 };
    check("goes on: 8.5 nm in the input, 8.1 nm by now", whyNotClassic(p), "");
    p.box = { 7.9, 7.9, 7.9 };
    check("goes on: 8.5 nm in the input, 7.9 nm by now", whyNotClassic(p), "box-height");
    p.box = { 8.6, 8.6, 8.6 }, p.inputBox = { 8.1, 8.1, 8.1 };
    check("goes on: 8.1 nm in the input, 8.6 nm by now: as at the start", whyNotClassic(p), "box-height");

    // before V78 has a plan, for GMX5X_NB=i16: the inner radius isn't known yet
    p = box(8.3, 8.3, 8.3, 76), p.inner = 0.0;
    check("no plan yet, 8.3 nm, RTX 4080", tooLowForBricks(p), "");
    p = box(5.4, 5.4, 5.4, 76), p.inner = 0.0;
    check("no plan yet, 5.4 nm, RTX 4080", tooLowForBricks(p), "box-height");
    p = box(9.0, 9.0, 9.0, 48), p.inner = 0.0;
    check("no plan yet, 9.0 nm on 48 SMs", tooLowForBricks(p), "box-height");

    // the same boxes by their beads: V78's i16 lists for the small ones, the new loop for the others (measured with 48 SMs)
    const auto few = [](const char* what, int beads, bool mesh, int sms, bool want) {
        const bool have = beads <= fewBeads(mesh, sms);
        std::printf("%s  %-62s %s\n", have == want ? "ok  " : "FAIL", what, have ? "i16 lists" : "the new loop");
        bad += have != want;
    };
    few("9,839 beads with a mesh, 48 SMs", 9839, true, 48, true);
    few("17,798 beads with a mesh, 48 SMs", 17798, true, 48, false);
    few("2,969 beads with a reaction field, 48 SMs", 2969, false, 48, true);
    few("5,356 beads with a reaction field, 48 SMs", 5356, false, 48, false);
    few("9,839 beads with a reaction field, 48 SMs", 9839, false, 48, false);
    few("17,798 beads with a mesh, 76 SMs", 17798, true, 76, true); // 234 for each SM
    few("5,356 beads with a reaction field, 76 SMs", 5356, false, 76, true);

    // degrees of freedom of a temperature group: below three only whole numbers, the same cases as in solis_coupling_test.cu
    const auto group = [](double degrees, bool want) {
        const bool have = fewAndNotWhole(degrees);
        std::printf("%s  a temperature group with %-37g %s\n", have == want ? "ok  " : "FAIL", degrees, have ? "refused" : "taken");
        bad += have != want;
    };
    for (const double degrees : { 0.5, 1.3, 2.7, 2.999, 2.9998 }) group(degrees, true);
    for (const double degrees : { 0.0, 1.0, 2.0, 2.99995, 3.0, 3.0002, 3.7, 351234.5 }) group(degrees, false);

    // all-atom inputs belong to the other engine: share of charged particles and mean mass as counted in real inputs
    const auto kind = [](const char* what, double particles, double charged, double mean, bool want) {
        const bool have = looksAllAtom(particles, charged, mean * particles);
        std::printf("%s  %-62s %s\n", have == want ? "ok  " : "FAIL", what, have ? "all-atom" : "coarse-grained");
        bad += have != want;
    };
    kind("a protein in water with three sites", 23716, 23716, 6.14, true);
    kind("water with four sites", 28000, 21000, 4.50, true);
    kind("a small molecule in water with four sites", 3542, 2692, 4.67, true);
    kind("a coarse-grained membrane with ions", 25906, 1917, 68.25, false);
    kind("a melt of ions, 96 % charged", 18252, 17595, 71.36, false);
    kind("small beads, one in five charged", 233, 48, 62.27, false);
    kind("a liquid of united atoms without charges", 12000, 0, 14.0, false);
    kind("nothing", 0, 0, 0.0, false);

    check("5,700 charges on 17,100 beads, cutoff 4.2 nm", whyNotClassic(charges(5700, 17100, 4.2)), "charges");
    check("the same, cutoff 3.4 nm", whyNotClassic(charges(5700, 17100, 3.4)), "");
    check("3,600 charges, any cutoff", whyNotClassic(charges(3600, 3600, 4.9)), "");
    check("charged lipids and ions: 16,384 charges on 106,496 beads", whyNotClassic(charges(16384, 106496, 3.4)), "");
    check("ions only: 5,000 charges on 5,000 beads", whyNotClassic(charges(5000, 5000, 3.4)), "charges");
    p = box(20, 20, 40, 76), p.gap = 95;
    check("37 % of the box are nearly empty", whyNotClassic(p), "");
    p.gap = 96;
    check("38 % of the box are nearly empty", whyNotClassic(p), "empty-part");
    p.bricks = false;
    check("the same with GMX5X_NB=i16", whyNotClassic(p), "");

    check("5,000 charges, but no lists (direct sum)", whyNotClassic(charges(5000, 5000, 0.0)), "");
    p = charges(1734, 5202, 3.4), p.heldPairs = 578;
    check("1,734 charges, constraints join 578 excluded pairs", whyNotClassic(p), "held-charges");
    p.cutoff = 0.0;
    check("the same without lists (direct sum)", whyNotClassic(p), "");

    // two molecules of three beads, one of them with a charge, one ion, two neutral beads
    const std::vector<float> q = { 0, 1, 0, 0, 0, 0, -1, 0, 0 };
    const std::vector<int>   start = { 0, 2, 4, 6, 8, 10, 12, 12, 12, 12 }, excluded = { 1, 2, 0, 2, 0, 1, 4, 5, 3, 5, 3, 4 };
    const int beads = chargedBeads(q, start, excluded);
    std::printf("%s  beads of charged molecules: %d of 9, should be 4\n", beads == 4 ? "ok  " : "FAIL", beads);
    bad += beads != 4;

    // three molecules of three charges with all their pairs excluded: constraints 0-1 and 1-2 (all three pairs), 3-4 only (one pair), and none
    const std::vector<float> all(9, 1.0f), two = { 1, 0, 1, 1, 0, 1, 1, 1, 1 };
    const std::vector<int>   from = { 0, 2, 4, 6, 8, 10, 12, 14, 16, 18 }, partners = { 1, 2, 0, 2, 0, 1, 4, 5, 3, 5, 3, 4, 7, 8, 6, 8, 6, 7 }, constraints = { 0, 1, 2, 1, 4, 3 };
    const int pairs = heldPairs(all, from, partners, constraints), fewer = heldPairs(two, from, partners, constraints); // without a charge on beads 1 and 4 only 0-2 is left
    std::printf("%s  excluded pairs of charges that constraints join: %d and %d, should be 4 and 1\n", pairs == 4 && fewer == 1 ? "ok  " : "FAIL", pairs, fewer);
    bad += pairs != 4 || fewer != 1;
    std::printf(bad ? "FAIL: %d\n" : "PASS\n", bad);
    return bad != 0;
}
