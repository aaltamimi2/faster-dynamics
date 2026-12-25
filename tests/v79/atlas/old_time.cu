// Times of V78's bricks (LJ, up to 32 types) for the same systems as t_time.cu: old_time FILE.cgl RADIUS BRICKS WEIGHT. BRICKS 0: as V78 plans by itself; otherwise so
// many, with this weight. The headers are RC4's. Same columns as t_time.cu.
#include "bench_bricks.cu"

#include "clock79.cuh"
int main(int argc, char** argv)
try
{
    CK(cudaStreamCreateWithFlags(&gS, cudaStreamNonBlocking));
    Sys y;
    y.h = gmx5x::HostSystem::load(argv[1]), y.n = y.h.size();
    for (int d = 0; d < 3; ++d) y.L[d] = y.h.box[size_t(d)], y.s[d] = y.L[d] / 4294967296.0;
    const NbDevice dev = queryNbDevice(0);
    const float    rin = float(std::atof(argv[2]));
    Dev<double>    box;
    box.up(std::vector<double>(y.L, y.L + 3));
    const auto t0  = std::chrono::steady_clock::now();
    auto       lay = DeviceBricks::layoutFor(y.h, dev);
    const int  nB  = argc > 3 ? std::atoi(argv[3]) : 0;
    if (nB) lay.nBricks = nB, lay.other = std::atoi(argv[4]);
    const auto   made  = nB ? std::make_unique<DeviceBricks>(y.h, rin, lay) : std::make_unique<DeviceBricks>(y.h, rin, dev);
    const double start = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto&        src   = *made;
    auto&        l     = const_cast<BrickBuilder&>(src.builder());
    Dev<uint4>   pOrig, p;
    const auto   po = y.frame(0);
    pOrig.up(po);
    std::vector<int> s2o;
    src.order(pOrig.d, box.d, gS);
    HostRows::get(s2o, l.s.slotToOrig, size_t(y.n));
    std::vector<uint4> v(size_t(y.n));
    for (int q = 0; q < y.n; ++q) v[size_t(q)] = po[size_t(s2o[size_t(q)])];
    p.up(v);
    src.rows(p.d, box.d, gS);
    CK(cudaStreamSynchronize(gS));
    Force      f(y, src, box.d);
    const int  reps = y.n > 200000 ? 40 : 200;
    const auto mode = [&](bool semi) {
        f.s.isotropic = false, f.s.semiIsotropic = semi;
        StepFlags q{};
        q.bCalcVir = true;
        return inGraph([&] { launchShdNonbonded(f.s, q, p.d, src.list(), gS); }, reps, gS);
    };
    const double force = inGraph([&] { f.step(p.d); }, reps, gS), planar = mode(true), tensor = mode(false), energy = inGraph([&] { f.step(p.d, true); }, reps, gS);
    const double rows = inGraph([&] { src.rows(p.d, box.d, gS); }, reps / 4, gS), order = inGraph([&] { src.order(pOrig.d, box.d, gS); }, reps / 4, gS);
    std::vector<uint32_t> st;
    HostRows::get(st, l.k.status, 1);
    std::string name(argv[1]);
    name = name.substr(name.rfind('/') + 1);
    std::printf("%-12s %9d %6d %7d %5s %5s | %7.2f %7.2f %7.2f %7.2f | %7.2f %8.2f | %.2f s, V78, r=%s bricks=%d weight=%d%s\n", name.substr(0, name.find('.')).c_str(), y.n, y.h.nTypes, 0, "", "", force, planar, tensor, energy, rows, order,
                start, argv[2], l.g.nBrick, l.g.other, st[0] ? " STATUS" : "");
    return st[0] != 0;
}
catch (const std::exception& e) { std::printf("%s: error, %s\n", argv[1], e.what()); return 3; }
