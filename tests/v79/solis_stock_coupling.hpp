// Stock GROMACS' own compiled coupling (libgromacs.so of the base commit) behind plain types, for solis_coupling_test.cu (SOLIS)
#pragma once
#include <cstdint>
#include <vector>
struct StockInput
{
    double  dt = 0;
    int64_t seed = 0;
    int     nTc = 1, nCom = 1, nsttcouple = 0, nstpcouple = 0, nstcomm = 0;
    float   nrdf[8] = {}, refT[8] = {}, tauT[8] = {};
    int     barostat = 0, boxCoupling = 0; // the numbers of gmx5x::v79::Barostat and BoxCoupling
    float   tauP = 0, ensembleT = -1, refP[3] = {}, compress[3] = {}, box[3][3] = {};
    double  tailPressure = 0; // bar nm^6
    std::vector<float>          x, v, mass; // x, v: 3 numbers per bead
    std::vector<unsigned short> tc, com, frozen; // com = 4: in no group; frozen: a bit per axis
};
struct StockOutput
{
    float  box[3][3], boxv[3][3], pres[3][3], lambda[8];
    double energy; // what is added to the total energy
    std::vector<float> x, v;
};
struct StockCoupling; // a run
StockCoupling* stockStart(const StockInput& in);
// One step as in md.cpp: thermostat, Parrinello-Rahman, leap-frog, kinetic energy, pressure, centre-of-mass motion, box. Virials: xx yy zz xy xz yz;
// `outside` is a matrix, row by row: what a pull or PLUMED adds to the virial of the forces.
void stockStep(StockCoupling& run, int64_t step, const std::vector<float>& f, const double (&forces)[6], const double (&outside)[9], const double (&constraints)[6], StockOutput& out);
