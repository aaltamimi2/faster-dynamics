// Host driver for test_aa_energy_terms.py: reads one record per stdin line
// (step, 12 slots, 6 virF, 6 virPme, 6 virC, 6 ekinh, 6 ekinhOld, thermIntegral, 3 box, overflow) plus
// "params nrdf mass dt tinit baros" first; prints the header once, then one CSV line per record.
#include <iostream>
#include <sstream>
#include <string>

#include "../aa_energy_terms.hpp"

int main()
{
    using namespace gmx5x::aa;
    std::string    tag;
    AaThermoParams tp;
    std::cin >> tag >> tp.nrdf >> tp.totalMassAmu >> tp.dt >> tp.initTime >> tp.barosIntegral;
    if (tag != "params")
    {
        std::cerr << "need params first\n";
        return 2;
    }
    std::cout << aaThermoCsvHeader() << "\n";
    AaEnergyRecord r{};
    while (std::cin >> r.step)
    {
        for (double& v : r.energy) std::cin >> v;
        for (double& v : r.virialForce) std::cin >> v;
        for (double& v : r.virialPme) std::cin >> v;
        for (double& v : r.virialConstraint) std::cin >> v;
        for (double& v : r.ekinh) std::cin >> v;
        for (double& v : r.ekinhOld) std::cin >> v;
        std::cin >> r.thermIntegral >> r.box[0] >> r.box[1] >> r.box[2] >> r.overflowFlags;
        std::cout << aaThermoCsvLine(aaThermoRow(r, tp)) << "\n";
    }
    return 0;
}
