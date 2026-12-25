// The same for V78's bricks: old_shape FILE.cgl RADIUS SMS [BRICKS WEIGHT]. Built with RC4's headers.
#include "bench_bricks.cu"
#include "shape79.h"
int main(int argc, char** argv)
try
{
    CK(cudaStreamCreateWithFlags(&gS, cudaStreamNonBlocking));
    Sys y;
    y.h = gmx5x::HostSystem::load(argv[1]), y.n = y.h.size();
    for (int d = 0; d < 3; ++d) y.L[d] = y.h.box[size_t(d)], y.s[d] = y.L[d] / 4294967296.0;
    NbDevice dev;
    dev.arch = 89, dev.sms = std::atoi(argv[3]), dev.sharedLimit = 101376;
    const float rin = float(std::atof(argv[2]));
    Dev<double> box;
    box.up(std::vector<double>(y.L, y.L + 3));
    auto      lay = DeviceBricks::layoutFor(y.h, dev);
    const int nB  = argc > 4 ? std::atoi(argv[4]) : 0;
    if (nB) lay.nBricks = nB, lay.other = std::atoi(argv[5]);
    const auto made = nB ? std::make_unique<DeviceBricks>(y.h, rin, lay) : std::make_unique<DeviceBricks>(y.h, rin, dev);
    auto&      src  = *made;
    auto&      l    = const_cast<BrickBuilder&>(src.builder());
    Dev<uint4> pOrig, p;
    const auto po = y.frame(0);
    pOrig.up(po);
    std::vector<int> s2o;
    src.order(pOrig.d, box.d, gS);
    HostRows::get(s2o, l.s.slotToOrig, size_t(y.n));
    std::vector<uint4> v(size_t(y.n));
    for (int q = 0; q < y.n; ++q) v[size_t(q)] = po[size_t(s2o[size_t(q)])];
    p.up(v);
    src.rows(p.d, box.d, gS);
    CK(cudaStreamSynchronize(gS));
    const HostRows r(l);
    std::printf("V78 %s r=%s: %d bricks (%d x %d strips), weight %d\n", argv[1], argv[2], l.g.nBrick, l.g.nx / 2, l.g.ny / 2, l.g.other);
    shape(r.desc, r.meta, dev.sms);
    return 0;
}
catch (const std::exception& e) { std::printf("%s: error, %s\n", argv[1], e.what()); return 3; }
