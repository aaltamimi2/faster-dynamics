// See solis_stock_coupling.hpp. Everything that couples is called from libgromacs.so; written out here are only the leap-frog loop (update.cpp,
// updateMDLeapfrogSimple), the sums over beads and the order of the calls (md.cpp).
#include "solis_stock_coupling.hpp"

#include <cmath>

#include "gromacs/gmxlib/nrnb.h"
#include "gromacs/math/units.h"
#include "gromacs/mdlib/coupling.h"
#include "gromacs/mdlib/gmx_omp_nthreads.h"
#include "gromacs/mdtypes/group.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/md_enums.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/pbcutil/pbc.h"
#include "gromacs/utility/logger.h"
#include "gromacs/utility/smalloc.h"
#include "gromacs/utility/vec.h"

struct StockCoupling
{
    StockInput                      in;
    t_inputrec                      ir;
    t_state                         state;
    std::unique_ptr<gmx_ekindata_t> kin;
    t_nrnb                          nrnb;
    gmx::MDLogger                   log;
    gmx::Matrix3x3                  mu, M;
    std::vector<unsigned short>     freezeGroup;
};
static const int kPair[6][2] = { { 0, 0 }, { 1, 1 }, { 2, 2 }, { 0, 1 }, { 0, 2 }, { 1, 2 } };

static void kineticEnergies(StockCoupling& r)
{
    const StockInput& in = r.in;
    std::vector<double> sum(size_t(in.nTc) * 9, 0.0);
    for (size_t i = 0; i < in.mass.size(); ++i)
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) sum[size_t(in.tc[i]) * 9 + size_t(3 * a + b)] += 0.5 * in.mass[i] * double(r.state.v[i][a]) * r.state.v[i][b];
    for (int g = 0; g < in.nTc; ++g)
    {
        t_grp_tcstat& t = r.kin->tcstat[size_t(g)];
        t.ekinh_old = t.ekinh;
        for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) t.ekinh[a][b] = real(sum[size_t(g * 9 + 3 * a + b)]);
        t.Th = gmx::calc_temp(t.ekinh[0][0] + t.ekinh[1][1] + t.ekinh[2][2], in.nrdf[g]);
    }
}

StockCoupling* stockStart(const StockInput& in)
{
    auto* r = new StockCoupling; // never deleted, t_inputrec would free memory that belongs to others
    r->in   = in;
    t_inputrec& ir = r->ir;
    ir.eI = IntegrationAlgorithm::MD, ir.delta_t = in.dt, ir.ld_seed = in.seed, ir.etc = TemperatureCoupling::VRescale, ir.nsttcouple = in.nsttcouple;
    ir.pbcType = PbcType::Xyz;
    ir.opts.ngtc = in.nTc;
    snew(ir.opts.nrdf, in.nTc), snew(ir.opts.ref_t, in.nTc), snew(ir.opts.tau_t, in.nTc);
    for (int g = 0; g < in.nTc; ++g) ir.opts.nrdf[g] = in.nrdf[g], ir.opts.ref_t[g] = in.refT[g], ir.opts.tau_t[g] = in.tauT[g];
    snew(ir.opts.nFreeze, 8); // group k freezes the axes of the bits of k
    for (int k = 0; k < 8; ++k) for (int d = 0; d < 3; ++d) ir.opts.nFreeze[k][d] = k >> d & 1;
    ir.ensembleTemperatureSetting = in.ensembleT >= 0 ? EnsembleTemperatureSetting::Constant : EnsembleTemperatureSetting::NotAvailable;
    ir.ensembleTemperature = in.ensembleT;
    PressureCouplingOptions& p = ir.pressureCouplingOptions;
    const PressureCoupling     kinds[4] = { PressureCoupling::No, PressureCoupling::Berendsen, PressureCoupling::CRescale, PressureCoupling::ParrinelloRahman };
    const PressureCouplingType types[4] = { PressureCouplingType::Isotropic, PressureCouplingType::SemiIsotropic, PressureCouplingType::Anisotropic, PressureCouplingType::SurfaceTension };
    p.epc = kinds[in.barostat], p.epct = types[in.boxCoupling], p.nstpcouple = in.nstpcouple, p.tau_p = in.tauP;
    clear_mat(p.ref_p), clear_mat(p.compress), clear_mat(ir.deform);
    for (int d = 0; d < 3; ++d) p.ref_p[d][d] = in.refP[d], p.compress[d][d] = in.compress[d];
    t_state& s = r->state;
    const int n = int(in.mass.size());
    s.changeNumAtoms(n);
    s.x.resizeWithPadding(n), s.v.resizeWithPadding(n);
    for (int i = 0; i < n; ++i) for (int d = 0; d < 3; ++d) s.x[i][d] = in.x[size_t(3 * i + d)], s.v[i][d] = in.v[size_t(3 * i + d)];
    clear_mat(s.box_rel), clear_mat(s.boxv), clear_mat(s.pres_prev);
    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) s.box[a][b] = in.box[a][b];
    s.therm_integral.assign(size_t(in.nTc), 0.0), s.baros_integral = 0.0;
    set_box_rel(&ir, &s);
    r->kin = std::make_unique<gmx_ekindata_t>(gmx::constArrayRefFromArray(ir.opts.ref_t, in.nTc), ir.ensembleTemperatureSetting, ir.ensembleTemperature, false, 0, 1);
    gmx_omp_nthreads_set(ModuleMultiThread::Update, 1);
    bool frozen = false;
    for (unsigned short k : in.frozen) frozen = frozen || k;
    if (frozen) r->freezeGroup = in.frozen;
    kineticEnergies(*r), kineticEnergies(*r); // old half step = start velocities
    return r;
}

void stockStep(StockCoupling& r, int64_t step, const std::vector<float>& f, const double (&forces)[6], const double (&outside)[9], const double (&constraints)[6], StockOutput& out)
{
    const StockInput& in = r.in;
    t_state&          s  = r.state;
    const auto&       p  = r.ir.pressureCouplingOptions;
    const int         n  = int(in.mass.size());
    const auto        due = [](int64_t k, int period) { return period > 0 && k % period == 0; };
    gmx::update_tcouple(step, &r.ir, &s, r.kin.get(), nullptr, n, in.tc);
    gmx::update_pcouple_before_coordinates(r.log, step, p, r.ir.deform, real(r.ir.delta_t), &s, &r.mu, &r.M);
    const bool rahman = p.epc == PressureCoupling::ParrinelloRahman && due(step + p.nstpcouple - 1, p.nstpcouple);
    const real dt = real(r.ir.delta_t), dtp = rahman ? real(p.nstpcouple * r.ir.delta_t) : 0.0F;
    for (int i = 0; i < n; ++i)
    {
        const real lambda = real(r.kin->tcstat[in.tc[size_t(i)]].lambda);
        for (int d = 0; d < 3; ++d)
        {
            const real inverse = in.frozen[size_t(i)] >> d & 1 ? 0.0F : 1.0F / in.mass[size_t(i)];
            real       vNew    = lambda * s.v[i][d] + f[size_t(3 * i + d)] * inverse * dt;
            if (rahman) vNew -= dtp * r.M(d, d) * s.v[i][d];
            s.v[i][d] = vNew;
            s.x[i][d] += vNew * dt;
        }
    }
    kineticEnergies(r);
    gmx::Matrix3x3 ekin, vir, pres;
    ekin.clear();
    for (int g = 0; g < in.nTc; ++g)
        if (in.nrdf[g] > 0)
            for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) ekin(a, b) += 0.5 * (r.kin->tcstat[size_t(g)].ekinh[a][b] + r.kin->tcstat[size_t(g)].ekinh_old[a][b]);
    tensor       fv, cv, pr;
    const double volume = double(s.box[0][0]) * s.box[1][1] * s.box[2][2];
    for (int c = 0; c < 6; ++c)
    {
        const int a = kPair[c][0], b = kPair[c][1];
        // stock puts the tail correction into the virial of the forces
        fv[a][b] = real(forces[c] + outside[3 * a + b] + (c < 3 ? -0.5 * in.tailPressure / (volume * gmx::c_presfac) : 0.0));
        if (a != b) fv[b][a] = real(forces[c] + outside[3 * b + a]);
        cv[a][b] = cv[b][a] = real(constraints[c]);
        vir(a, b) = fv[a][b] + cv[a][b], vir(b, a) = fv[b][a] + cv[b][a];
    }
    gmx::calc_pres(PbcType::Xyz, 0, s.box, ekin, vir, &pres);
    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) pr[a][b] = pres(a, b);
    if (in.nCom > 0 && due(step, in.nstcomm))
    {
        double sum[5][4] = {};
        for (int i = 0; i < n; ++i) for (int d = 0; d < 4; ++d) sum[in.com[size_t(i)]][d] += double(in.mass[size_t(i)]) * (d < 3 ? double(s.v[i][d]) : 1.0);
        for (int i = 0; i < n; ++i)
            for (int d = 0; d < 3; ++d)
            {
                const auto& c = sum[in.com[size_t(i)]];
                if (in.com[size_t(i)] < 4 && !(in.frozen[size_t(i)] >> d & 1)) s.v[i][d] -= real(c[d] / c[3]);
            }
    }
    gmx::update_pcouple_after_coordinates(nullptr, step, p, r.ir.ld_seed, in.ensembleT, r.ir.opts.nFreeze, r.ir.deform, real(r.ir.delta_t), n, r.freezeGroup, pr, fv, cv, &r.mu, &s,
                                          &r.nrnb, nullptr, true);
    out.energy = gmx::NPT_energy(p, r.ir.etc, gmx::constArrayRefFromArray(r.ir.opts.nrdf, in.nTc), *r.kin, false, &s, nullptr);
    if (due(step, p.nstpcouple)) copy_mat(pr, s.pres_prev);
    copy_mat(s.box, out.box), copy_mat(s.boxv, out.boxv), copy_mat(pr, out.pres);
    for (int g = 0; g < 8; ++g) out.lambda[g] = g < in.nTc ? real(r.kin->tcstat[size_t(g)].lambda) : 1.0F;
    out.x.resize(size_t(3 * n)), out.v.resize(size_t(3 * n));
    for (int i = 0; i < n; ++i) for (int d = 0; d < 3; ++d) out.x[size_t(3 * i + d)] = s.x[i][d], out.v[size_t(3 * i + d)] = s.v[i][d];
}
