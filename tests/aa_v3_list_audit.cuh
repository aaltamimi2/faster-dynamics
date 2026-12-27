// Audit of the pair lists, and the whole engine with up to 2^21 atoms: part of aa_v3_engine_test.cu (ORION).
#ifndef GMX5X_AA_V3_LIST_AUDIT_CUH
#define GMX5X_AA_V3_LIST_AUDIT_CUH

static double seconds()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ------------------------------------------------------------------------------------------------------------------ pairs
// For every site the number of its pairs and the sum of a hash of them: equal sums mean the same pairs, each as often.
struct Tally
{
    std::vector<uint64_t> hash;
    std::vector<int32_t>  count;
    int64_t               all = 0;
    explicit Tally(size_t n) : hash(n, 0), count(n, 0) {}
    void add(int a, int b)
    {
        uint64_t h = uint64_t(uint32_t(std::min(a, b))) << 32 | uint32_t(std::max(a, b));
        h += 0x9e3779b97f4a7c15ull, h = (h ^ h >> 30) * 0xbf58476d1ce4e5b9ull, h = (h ^ h >> 27) * 0x94d049bb133111ebull, h ^= h >> 31;
        hash[size_t(a)] += h, hash[size_t(b)] += h, ++count[size_t(a)], ++count[size_t(b)], ++all;
    }
    // sites whose pairs differ
    size_t differ(const Tally& o) const
    {
        size_t n = 0;
        for (size_t k = 0; k < hash.size(); ++k) n += hash[k] != o.hash[k] || count[k] != o.count[k];
        return n;
    }
};

struct Audit
{
    const AaSystem&  s;
    size_t           sites; // canonical: solute, then the sites of every water, M included
    std::vector<V3>  x;
    double           L[3], T[3] = {}, rc; // edges ax, by, cz; bx, cx, cy
    explicit Audit(const AaSystem& sys) : s(sys), sites(size_t(s.nSolute) + size_t(s.water.sites) * size_t(s.nWaters)), rc(s.params.rc) {}

    void take(const AaFrame& f)
    {
        x.resize(sites);
        for (size_t k = 0; k < sites; ++k)
        {
            const size_t a = 3 * size_t(s.inputAtom[k]);
            x[k]           = V3{ f.x[a], f.x[a + 1], f.x[a + 2] };
        }
        for (int d = 0; d < 3; ++d) L[d] = f.box[d];
        T[0] = double(f.tilt.xy) * L[0], T[1] = double(f.tilt.xz) * L[0], T[2] = double(f.tilt.yz) * L[1];
    }
    // The block ax * by * cz is a cell of the lattice too: the image in it is the nearest one if any image is nearer than half of its shortest edge.
    double r2(int a, int b) const
    {
        const V3 &p = x[size_t(a)], &q = x[size_t(b)];
        double    d[3] = { p.x - q.x, p.y - q.y, p.z - q.z };
        const double z = std::rint(d[2] / L[2]);
        d[2] -= z * L[2], d[1] -= z * T[2], d[0] -= z * T[1];
        const double y = std::rint(d[1] / L[1]);
        d[1] -= y * L[1], d[0] -= y * T[0];
        d[0] -= L[0] * std::rint(d[0] / L[0]);
        return d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    }
    bool sameWater(int a, int b) const { return a >= s.nSolute && b >= s.nSolute && (a - s.nSolute) / s.water.sites == (b - s.nSolute) / s.water.sites; }
    bool excluded(int a, int b) const
    {
        if (a >= s.nSolute || b >= s.nSolute) return false;
        const auto from = s.exclAtom.begin() + s.exclStart[size_t(a)], to = s.exclAtom.begin() + s.exclStart[size_t(a) + 1];
        return std::binary_search(from, to, b);
    }
    // f(a, b, r2) for all pairs of sites nearer than `reach`, except within a water
    template<class F>
    void search(double reach, F&& f) const
    {
        // cells along the box vectors: q = u a + v b + w c; the rows of the inverse box say how far two faces are apart
        int          nc[3];
        const double iy = 1.0 / L[1], iz = 1.0 / L[2], ix = 1.0 / L[0], vz = -T[2] * iy * iz, uy = -T[0] * ix * iy, uz = (T[0] * T[2] * iy - T[1]) * ix * iz;
        const double apart[3] = { 1.0 / std::sqrt(ix * ix + uy * uy + uz * uz), 1.0 / std::sqrt(iy * iy + vz * vz), L[2] };
        for (int d = 0; d < 3; ++d) nc[d] = std::max(1, std::min(400, int(apart[d] / (0.5 * reach))));
        const auto cell = [&](const V3& q, int d) {
            const double v = d == 0 ? ix * q.x + uy * q.y + uz * q.z : d == 1 ? iy * q.y + vz * q.z : iz * q.z;
            return std::min(nc[d] - 1, int((v - std::floor(v)) * nc[d]));
        };
        const size_t        cells = size_t(nc[0]) * size_t(nc[1]) * size_t(nc[2]);
        std::vector<size_t> start(cells + 1, 0), at(sites);
        for (size_t k = 0; k < sites; ++k) ++start[(at[k] = (size_t(cell(x[k], 0)) * nc[1] + cell(x[k], 1)) * nc[2] + cell(x[k], 2)) + 1];
        for (size_t c = 0; c < cells; ++c) start[c + 1] += start[c];
        std::vector<int32_t> order(sites);
        std::vector<size_t>  next(start.begin(), start.end() - 1);
        for (size_t k = 0; k < sites; ++k) order[next[at[k]]++] = int32_t(k);
        std::vector<size_t> near;
        for (size_t c = 0; c < cells; ++c)
        {
            if (start[c] == start[c + 1]) continue;
            const int here[3] = { int(c / nc[2] / nc[1]), int(c / nc[2] % nc[1]), int(c % nc[2]) };
            near.clear();
            for (int i = -2; i <= 3; ++i)
                for (int j = -2; j <= 3; ++j)
                    for (int k = -2; k <= 3; ++k)
                    {
                        const auto wrap = [&](int v, int d) { return ((v % nc[d]) + nc[d]) % nc[d]; };
                        near.push_back((size_t(wrap(here[0] + i, 0)) * nc[1] + wrap(here[1] + j, 1)) * nc[2] + wrap(here[2] + k, 2));
                    }
            for (int i = -3; i <= 3; ++i) // the cells three to the left, which the loop above leaves out
                for (int j = -3; j <= 3; ++j)
                    for (int k = -3; k <= 3; ++k)
                        if (i == -3 || j == -3 || k == -3)
                        {
                            const auto wrap = [&](int v, int d) { return ((v % nc[d]) + nc[d]) % nc[d]; };
                            near.push_back((size_t(wrap(here[0] + i, 0)) * nc[1] + wrap(here[1] + j, 1)) * nc[2] + wrap(here[2] + k, 2));
                        }
            std::sort(near.begin(), near.end());
            near.erase(std::unique(near.begin(), near.end()), near.end());
            for (size_t e : near)
            {
                if (e < c) continue;
                for (size_t p = start[c]; p < start[c + 1]; ++p)
                    for (size_t q = e == c ? p + 1 : start[e]; q < start[e + 1]; ++q)
                    {
                        const int a = order[p], b = order[q];
                        const double d2 = r2(a, b);
                        if (d2 < reach * reach && !sameWater(a, b)) f(a, b, d2);
                    }
            }
        }
    }

    struct Result
    {
        size_t  wrong = 0, wrongExcluded = 0;  // sites whose pairs within the cutoff are not all there exactly once
        int64_t pairs = 0, excludedPairs = 0, listed = 0;
        double  closest[kNbKinds];             // least distance of two atoms in each kind of pairs
        double  farthest = 0.0;                // largest distance of two atoms of near waters
        double  room = 0.0;                    // nearest pair that isn't in the list, minus the cutoff
    };
    template<class Engine>
    Result compare(const Engine& e, bool room) const
    {
        Result q;
        for (double& c : q.closest) c = 1e9;
        Tally  want(sites), wantEx(sites), have(sites), haveEx(sites);
        search(rc, [&](int a, int b, double) { (excluded(a, b) ? wantEx : want).add(a, b); });
        std::vector<uint64_t> listed;
        const int             n = s.water.sites;
        const auto            hydrogen = [&](int a) { return a >= s.nSolute && ((a - s.nSolute) % n == 1 || (a - s.nSolute) % n == 2); };
        e.pairs.visitPairs(true, e.stream(), [&](int a, int b, int kind, bool ex) {
            if (sameWater(a, b)) { q.wrong += 1; return; }
            const double d2 = r2(a, b);
            ++q.listed;
            if (kind == kNbFar && !(hydrogen(a) && hydrogen(b))) return; // the kernel for far pairs takes hydrogens only
            if (kind >= 0 && kind < kNbKinds) q.closest[kind] = std::min(q.closest[kind], d2);
            if (kind == kNbNear) q.farthest = std::max(q.farthest, d2);
            if (d2 < rc * rc) (ex ? haveEx : have).add(a, b);
            if (room) listed.push_back(uint64_t(uint32_t(std::min(a, b))) << 32 | uint32_t(std::max(a, b)));
        });
        for (double& c : q.closest) c = std::sqrt(c);
        q.farthest = std::sqrt(q.farthest);
        q.wrong += want.differ(have), q.wrongExcluded = wantEx.differ(haveEx), q.pairs = want.all, q.excludedPairs = wantEx.all;
        if (room)
        {
            std::sort(listed.begin(), listed.end());
            double least = (rc + 0.1) * (rc + 0.1);
            search(rc + 0.1, [&](int a, int b, double d2) {
                if (d2 < least && !std::binary_search(listed.begin(), listed.end(), uint64_t(uint32_t(std::min(a, b))) << 32 | uint32_t(std::max(a, b)))) least = d2;
            });
            q.room = std::sqrt(least) - rc;
        }
        return q;
    }
};

// Least distance that the kernels of a kind of pairs are made for
static double allowed(const AaPairForces& p, int kind)
{
    return kind == kNbMiddle ? p.constants().water.smooth.r0 : 0.0;
}

// A slab or a droplet: whole molecules in a box that is larger by `vacuum` nm, with a mesh as fine as before.
static AaSystem withVacuum(const std::string& file, const std::array<double, 3>& vacuum)
{
    RawSystem raw = aaReplicate(tpr::read(file), 1, 1, 1, 0x1p-19);
    if (raw.tilt[0] != 0.0 || raw.tilt[1] != 0.0 || raw.tilt[2] != 0.0) throw std::runtime_error("a vacuum is only made in rectangular boxes");
    for (size_t d = 0; d < 3; ++d)
    {
        const double before = raw.box[d];
        raw.box[d] += vacuum[d];
        int  n      = std::min(256, 2 * int(std::ceil(0.5 * raw.run.mesh[d] * raw.box[d] / before)));
        auto smooth = [](int m) { for (int p : { 2, 3, 5, 7 }) while (m % p == 0) m /= p; return m == 1; };
        while (!smooth(n)) n += 2;
        raw.run.mesh[d] = n;
    }
    AaSystem s = aaBuildSystem(raw);
    s.run.pressureCoupling = false;
    return s;
}

static int lists(const std::string& file, int steps, double heat, const std::array<double, 3>& vacuum)
{
    AaSystem s = vacuum[0] + vacuum[1] + vacuum[2] > 0.0 ? withVacuum(file, vacuum) : aaLoadTpr(file);
    aaPrepareStart(s);
    if (vacuum[0] + vacuum[1] + vacuum[2] > 0.0)
        std::printf("  box %.2f x %.2f x %.2f nm with a vacuum of %.1f, %.1f, %.1f nm, mesh %d %d %d\n", double(s.box.box.x), double(s.box.box.y), double(s.box.box.z), vacuum[0], vacuum[1], vacuum[2],
                    s.params.pmeNx, s.params.pmeNy, s.params.pmeNz);
    if (heat != 1.0)
        for (auto* v : { &s.solVM, &s.vO, &s.vH1, &s.vH2 })
            for (float4& q : *v) q.x *= float(heat), q.y *= float(heat), q.z *= float(heat);
    s.run.nsteps = steps, s.run.nstenergy = s.run.nstlog = s.run.nstcalcenergy = steps;
    AaMd e;
    e.allocate(s, aaThisCard(), {});
    e.start();
    Audit   audit(s);
    size_t  wrong = 0, wrongEx = 0;
    double  room = 1e9, closest[kNbKinds], farthest = 0.0;
    int64_t pairs = 0, listed = 0;
    int     done = 0;
    for (double& c : closest) c = 1e9;
    std::string stop;
    for (int n = 0; n < steps && stop.empty(); ++n, ++done)
    {
        e.forcesOnly(n);
        e.copyState(0, n, false, false);
        audit.take(e.frame(0));
        const auto q = audit.compare(e, true);
        wrong += q.wrong, wrongEx += q.wrongExcluded, pairs = q.pairs, listed = q.listed, room = std::min(room, q.room);
        for (int k = 0; k < kNbKinds; ++k) closest[k] = std::min(closest[k], q.closest[k]);
        farthest = std::max(farthest, q.farthest);
        if (q.wrong || q.wrongExcluded) std::printf("  step %d: %zu sites with wrong pairs, %zu with wrong exclusions\n", n, q.wrong, q.wrongExcluded);
        e.finishStep(n);
        try { e.checkFlags(); }
        catch (const std::exception& x) { stop = x.what(); }
    }
    std::printf("%s, %d steps, velocities times %.2f: %zu sites, %lld pairs within %.2f nm, %lld in the list, skins %.3f and %.3f nm\n", file.c_str(), done, heat, audit.sites, (long long)pairs, audit.rc,
                (long long)listed, double(e.pairs.view().skinInner), double(e.pairs.view().skinOuter));
    line("sites with a missing, double or superfluous pair within the cutoff", double(wrong), 0.0);
    line("sites with a missing or double excluded pair", double(wrongEx), 0.0);
    std::printf("  nearest pair outside of the list: %.4f nm beyond the cutoff\n", room);
    for (int k : { int(kNbMiddle) })
    {
        if (closest[k] > 1e3) continue; // this system has no such pairs
        const std::string what = "kind " + std::to_string(k) + ": nearest two atoms " + std::to_string(closest[k]) + " nm, below the allowed distance by";
        line(what.c_str(), std::max(0.0, allowed(e.pairs, k) - closest[k]), 0.0);
    }
    std::printf("  near waters %s a test for the cutoff; farthest two atoms of them: %.4f nm\n", e.pairs.view().inside ? "without" : "with", farthest);
    if (e.pairs.view().inside)
    {
        line("near waters: farthest two atoms beyond the cutoff by", std::max(0.0, farthest - audit.rc), 0.0);
    }
    if (!stop.empty()) std::printf("  the run stopped by itself: %s\n", stop.c_str());
    return g_bad != 0;
}

static int copies(const std::string& file, int nx, int ny, int nz, bool withLists)
{
    double          t0 = seconds();
    const RawSystem raw  = tpr::read(file);
    // how far the copies reach: in a tilted box further than its longest edge
    const double    edge = std::max({ raw.box[0] * (nx + std::abs(raw.tilt[0]) * ny + std::abs(raw.tilt[1]) * nz), raw.box[1] * (ny + std::abs(raw.tilt[2]) * nz), raw.box[2] * nz }), grid = std::ldexp(1.0, int(std::ceil(std::log2(edge * 1.05))) - 24);
    const AaSystem  one  = aaBuildSystem(aaReplicate(raw, 1, 1, 1, grid));
    AaSystem        s    = aaBuildSystem(aaReplicate(raw, nx, ny, nz, grid));
    const int       many = nx * ny * nz;
    const size_t    atoms = one.inputAtom.size(), all = s.inputAtom.size();
    if (all != atoms * size_t(many)) { std::printf("  FAIL: %zu sites\n", all); return 1; }
    s.run.nsteps = 0;
    std::printf("%s, %d x %d x %d copies: %zu sites, box %.3f x %.3f x %.3f nm, mesh %d x %d x %d; built in %.1f s\n", file.c_str(), nx, ny, nz, all, double(s.box.box.x), double(s.box.box.y),
                double(s.box.box.z), s.params.pmeNx, s.params.pmeNy, s.params.pmeNz, seconds() - t0);

    // the judge: one copy in FP64
    const ref::Reference R(one);
    const auto           x = R.startPositions();
    ref::Terms           q;
    R.bonded(x, q), R.pairs(x, q), R.mesh(x, q);
    // In the virial, restraints count their places from the origin, so every copy has a share of its own there. And they are the only forces that push the whole system.
    double own[6] = {}, push[3] = {};
    if (!s.posres.empty())
    {
        const ref::Reference S(s);
        ref::Terms           together, alone;
        S.bonded(S.startPositions(), together), R.bonded(x, alone);
        for (int k = 0; k < 6; ++k) own[k] = together.virialForce[k] / many - alone.virialForce[k];
        for (const V3& f : together.bonded) push[0] += f.x, push[1] += f.y, push[2] += f.z;
    }
    // Forces of pairs within 1e-6 nm of the cutoff. In every copy the rounding decides for itself whether they count: `prism copies 4 4 4` has two pairs of M sites 7e-9 nm beyond it.
    std::vector<double> doubt(atoms, 0.0);
    std::vector<V3> want(atoms);
    double          rms = 0.0;
    for (size_t i = 0; i < x.size(); ++i)
    {
        const size_t ns = size_t(one.nSolute), w = i < ns ? 0 : (i - ns) / 3, k = i < ns ? i : ns + size_t(one.water.sites) * w + (i - ns) % 3;
        want[size_t(one.inputAtom[k])] = q.bonded[i] + q.pairs[i] + q.mesh[i], doubt[size_t(one.inputAtom[k])] = q.edge[i];
        rms += ref::dot(q.bonded[i] + q.pairs[i] + q.mesh[i], q.bonded[i] + q.pairs[i] + q.mesh[i]);
    }
    rms = std::sqrt(rms / double(x.size()));

    t0 = seconds();
    AaMd e;
    e.allocate(s, aaThisCard(), {});
    e.start();
    std::printf("  device memory %.1f MB (pair lists %.1f, mesh %.1f); first list after %.1f s\n", double(e.deviceBytes()) / 1048576.0, double(e.pairs.deviceBytes()) / 1048576.0,
                double(e.mesh.deviceBytes()) / 1048576.0, seconds() - t0);
    std::fflush(stdout);
    t0 = seconds();
    e.forcesOnly(0);
    e.copyState(0, 0, false, true);
    const AaFrame f = e.frame(0);
    e.finishStep(0);
    e.checkFlags();
    const auto records = e.records();
    std::printf("  one step in %.1f s\n", seconds() - t0);
    std::fflush(stdout);
    double worst = 0.0, spread = 0.0, sum[3] = {};
    for (size_t a = 0; a < all; ++a)
    {
        const V3 g{ f.f[3 * a], f.f[3 * a + 1], f.f[3 * a + 2] }, first{ f.f[3 * (a % atoms)], f.f[3 * (a % atoms) + 1], f.f[3 * (a % atoms) + 2] };
        worst = std::max(worst, ref::norm(g - want[a % atoms]) - doubt[a % atoms]), spread = std::max(spread, ref::norm(g - first) - doubt[a % atoms]);
        sum[0] += g.x, sum[1] += g.y, sum[2] += g.z;
    }
    std::printf("  %lld pairs within 1e-6 nm of the cutoff: their forces are allowed to be missing or superfluous\n", (long long)q.edgePairs);
    line("largest force error / rms force, all copies against FP64", worst / rms, 2e-5);
    line("largest difference between two copies / rms force", spread / rms, 2e-5);
    for (int d = 0; d < 3; ++d) sum[d] -= push[d];
    line("sum of all forces / (rms force * sqrt(atoms))", std::sqrt(sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]) / (rms * std::sqrt(double(all))), 1e-2);
    if (records.size() != 1) { std::printf("  FAIL: %zu records\n", records.size()); return 1; }
    double pot = 0.0, off = 0.0, vir = 0.0;
    for (int k = 0; k < kEnerCount; ++k) pot += q.energy[k];
    for (int k = 0; k < kExtraCount; ++k) pot += q.extra[k];
    for (int k = 0; k < kEnerCount; ++k) off = std::max(off, std::abs(records[0].energy[k] / many - q.energy[k]));
    for (int k = 0; k < kExtraCount; ++k)
        if (k != kExtraDispCorr) off = std::max(off, std::abs(records[0].extra[k] / many - q.extra[k]));
    for (int k = 0; k < 6; ++k) vir = std::max({ vir, std::abs(records[0].virialForce[k] / many - own[k] - q.virialForce[k]), std::abs(records[0].virialPme[k] / many - q.virialPme[k]) });
    line("largest error of an energy term per copy / potential energy", off / std::abs(pot), 2e-6);
    line("largest error of a virial element, as a pressure in bar", 2.0 * 16.6053907 * vir / double(one.box.volume), 0.1);

    if (!withLists) return g_bad != 0;
    t0 = seconds();
    Audit audit(s);
    e.copyState(0, 1, false, false); // the list of step 0 at the positions of step 1 has to be complete, too: its buffer is made for five steps
    audit.take(e.frame(0));
    const auto r = audit.compare(e, false);
    line("sites with a missing, double or superfluous pair within the cutoff", double(r.wrong), 0.0);
    line("sites with a missing or double excluded pair", double(r.wrongExcluded), 0.0);
    std::printf("  %lld pairs within the cutoff, %lld excluded ones; audit %.1f s\n", (long long)r.pairs, (long long)r.excludedPairs, seconds() - t0);
    return g_bad != 0;
}

// Speed: STEPS steps after as many for the start, with the outputs of a usual run. Several copies of a system for larger ones.
static int timing(const std::string& file, int steps, int nx, int ny, int nz)
{
    const RawSystem raw = tpr::read(file);
    AaSystem        s   = aaBuildSystem(nx * ny * nz > 1 ? aaReplicate(raw, nx, ny, nz, 0x1p-19) : raw);
    if (nx * ny * nz == 1) aaPrepareStart(s);
    s.run.nsteps = 4 * int64_t(steps), s.run.nstenergy = 1000, s.run.nstlog = 0, s.run.nstcalcenergy = 100, s.run.nstcomm = 100, s.run.nsttcouple = 10, s.run.nstpcouple = s.run.pressureCoupling ? 10 : 0;
    const size_t atoms = size_t(s.nSolute) + 3 * size_t(s.nWaters);
    double       t0 = seconds();
    AaMd         e;
    e.allocate(s, aaThisCard(), { 0 });
    e.start();
    e.run(0, steps);
    e.checkFlags();
    AA_V3_CHECK(cudaDeviceSynchronize());
    const double before = seconds() - t0;
    t0                  = seconds();
    e.run(steps, 2 * steps);
    e.checkFlags();
    AA_V3_CHECK(cudaDeviceSynchronize());
    const double t = seconds() - t0, us = 1e6 * t / steps;
    const auto   r = e.records();
    const AaThermo first = aaThermo(r.front(), s, aaTotalMass(s)), last = aaThermo(r.back(), s, aaTotalMass(s));
    std::printf("TIME %s x%d: %zu atoms, %d solute, mesh %d %d %d, dt %.4f ps: %.2f us/step, %.1f ns/day (%d steps, start %.1f s, %.0f MB); T %.1f -> %.1f K, conserved %+.2e kJ/mol per atom\n", file.c_str(), nx * ny * nz,
                atoms, s.nSolute, s.params.pmeNx, s.params.pmeNy, s.params.pmeNz, s.run.dt, us, 86400.0 * s.run.dt / us * 1e3, steps, before, double(e.deviceBytes()) / 1048576.0, first.temperature,
                last.temperature, (last.conserved - first.conserved) / double(atoms));
    return 0;
}

// Is the energy conserved? A record every EVERY steps. KIND: nve or nvt switches the couplings off, npt keeps those of the file.
// GROMACS books the potential work of C-rescale to first order, but not the kinetic energy that goes when the velocities are divided by mu. So the conserved energy
// of a growing box falls by 2 Ekin ln(L / L0). The last column adds that; without coupling it is the conserved energy itself.
static int energies(const std::string& file, int steps, int every, const std::string& kind, int warm)
{
    AaSystem s = aaLoadTpr(file);
    aaPrepareStart(s);
    if (warm > 0) // the run of the file first, so that the energies don't show how a prepared structure relaxes
    {
        const AaRun run = s.run;
        s.run.nsteps = warm, s.run.nstenergy = s.run.nstlog = s.run.nstxout = s.run.nstvout = s.run.nstfout = s.run.nstxoutCompressed = 0;
        AaMd w;
        w.followBox = true, w.listRoom = 1.5f, w.shrink = 0.03; // the box may still change a lot, and some places get denser
        w.allocate(s, aaThisCard(), {});
        w.start();
        for (int64_t k = 0; k < warm;)
        {
            k = w.run(k, warm);
            if (w.boxMoved() && k < warm) w.planAnew(s, k);
        }
        w.copyState(0, warm, true, false);
        const AaFrame f = w.frame(0);
        w.checkFlags();
        aaFromInput(f.x, f.v, s);
        s.box = makeAaBoxState(f.box[0], f.box[1], f.box[2]), s.run = run;
    }
    if (kind != "nve" && kind != "nvt" && kind != "npt") { std::printf("KIND is nve, nvt or npt\n"); return 2; }
    if (kind != "npt") s.run.pressureCoupling = false;
    // Without a thermostat two iterations of LINCS, as the GROMACS manual advises: with one, KIRA measured 0.5 kJ/mol per ns of heat for every constraint
    if (kind == "nve") s.run.nsttcouple = 0, s.run.lincsIter = std::max(2, s.run.lincsIter), std::fill(s.groups.tauT, s.groups.tauT + s.groups.nTc, -1.0);
    s.run.nsteps = steps, s.run.nstenergy = every, s.run.nstlog = 0, s.run.nstcalcenergy = every, s.run.nstcomm = 100;
    // Held atoms push the whole system. Every removal of that motion takes its energy out (a hexagonal prism lost 0.24 kJ/mol/ns per atom that way), so leave it in.
    if (kind == "nve" && !s.posres.empty()) s.run.nstcomm = 0;
    AaMd e;
    e.allocate(s, aaThisCard(), {});
    e.start();
    const double atoms = double(s.nSolute) + 3.0 * double(s.nWaters), mass = aaTotalMass(s);
    std::printf("ENERGIES %s, %s: %.0f atoms, dt %.4f ps\n%9s %16s %14s %9s %10s %9s %16s %16s\n", file.c_str(), kind.c_str(), atoms, s.run.dt, "step", "potential", "kinetic", "T/K", "p/bar", "box x", "conserved", "with scaling");
    double   first = 0.0, scaling = 0.0, st = 0.0, se = 0.0, stt = 0.0, ste = 0.0;
    AaThermo before;
    int      n = 0;
    const auto show = [&](const AaRecordV3& r) {
        const AaThermo t = aaThermo(r, s, mass);
        if (n) scaling += (t.kinetic + before.kinetic) / 3.0 * (std::log(t.box[0] / before.box[0]) + std::log(t.box[1] / before.box[1]) + std::log(t.box[2] / before.box[2]));
        const double whole = t.conserved + scaling, time = t.time;
        if (!n) first = whole;
        ++n, st += time, se += whole - first, stt += time * time, ste += time * (whole - first), before = t;
        std::printf("%9lld %16.4f %14.4f %9.3f %10.2f %9.5f %16.4f %16.4f\n", (long long)t.step, t.potential, t.kinetic, t.temperature, t.pressure, t.box[0], t.conserved, whole);
    };
    for (int64_t k = 0; k <= steps;)
    {
        const int64_t to = std::min<int64_t>(int64_t(steps) + 1, k + 20 * int64_t(every));
        e.run(k, to), k = to;
        for (const AaRecordV3& r : e.records()) show(r);
        std::fflush(stdout);
        e.checkFlags();
    }
    if (n > 2) std::printf("ENERGIES %s: slope of the last column %+.3e kJ/mol/ns per atom\n", kind.c_str(), 1000.0 * (n * ste - st * se) / (n * stt - st * st) / atoms);
    return 0;
}

// How full the buffers of the pair lists are. They are sized for the start structure and its planes between the bricks. Every rebuild moves the planes to balance
// the work, so N rebuilds in a row show whether the buffers last, even without moving an atom (STEPS = 0).
static int fill(const std::string& file, int rebuilds, int steps)
{
    AaSystem s = aaLoadTpr(file);
    aaPrepareStart(s);
    s.run.nsteps = std::max(1, 2 * rebuilds * steps), s.run.nstenergy = s.run.nstlog = 0;
    AaMd e;
    e.capture = false;
    e.allocate(s, aaThisCard(), {});
    const AaNbView& v  = e.pairs.view();
    const size_t    nb = size_t(v.nBricks);
    const auto      take = [&](auto* d, size_t n) {
        std::vector<std::decay_t<decltype(*d)>> h(n);
        AA_V3_CHECK(cudaMemcpyAsync(h.data(), d, n * sizeof(h[0]), cudaMemcpyDeviceToHost, e.stream()));
        AA_V3_CHECK(cudaStreamSynchronize(e.stream()));
        return h;
    };
    std::printf("FILL %s: %zu atoms, %d x %d x %d bricks. Fullest brick in %% of the buffer; cost: fullest brick against the mean\n", file.c_str(), size_t(s.nSolute) + 3 * size_t(s.nWaters), v.nx, v.ny, v.nz);
    const char* names[] = { "units", "waters", "slots", "cells", "special", "active", "columns", "picked", "pool" };
    const int   caps[]  = { v.capUnits, v.capWaters, v.capSlots, v.capCells, v.capSpecial, v.capActive, v.capCols, v.capPick, v.pool };
    std::printf("  rebuild ");
    for (const char* n : names) std::printf(" %8s", n);
    std::printf(" %8s %8s\n   buffer ", "cost", "empty");
    for (int c : caps) std::printf(" %8d", c);
    std::printf("\n");
    std::string stop;
    double      worst = 0.0;
    for (int n = 0; n <= rebuilds && stop.empty(); ++n)
    {
        try
        {
            if (n == 0) e.start();
            else
            {
                if (steps > 0) e.run(int64_t(n - 1) * steps, int64_t(n) * steps);
                else
                {
                    AA_V3_CHECK(cudaMemsetAsync(v.skinFlags, 1, sizeof(uint32_t), e.stream())); // "the outer list doesn't last"
                    e.pairs.enqueueRebuild(e.stream());
                }
                AA_V3_CHECK(cudaStreamSynchronize(e.stream()));
                e.checkFlags();
            }
        }
        catch (const std::exception& x)
        {
            stop = x.what();
        }
        const auto home = take(v.home, nb), outer = take(v.outer, nb), inner = take(v.inner, nb);
        const auto parts = take(v.parts, 2 * nb);
        const auto cost  = take(v.cost, nb);
        double     top[9] = {}, all = 0.0, high = 0.0;
        int        empty = 0;
        for (size_t b = 0; b < nb; ++b)
        {
            const uint4    p = parts[2 * b], q = parts[2 * b + 1];
            const uint32_t cols = 32u * ((p.x & 0xffffu) + (p.y & 0xffffu) + (p.z & 0xffffu) + (p.w & 0xffffu) + (q.x & 0xffffu) + (q.y & 0xffffu) + (q.z & 0xffffu));
            const double   now[] = { double(home[b].y), double(home[b].w), double(outer[b].y), double(outer[b].z), double(outer[b].w), double(inner[b].x + inner[b].y), double(cols), double(q.w),
                                     double(aaNbPoolBytes(uint32_t(inner[b].x), uint32_t(inner[b].y))) };
            for (int k = 0; k < 9; ++k) top[k] = std::max(top[k], now[k]);
            all += cost[b], high = std::max(high, double(cost[b])), empty += inner[b].x + inner[b].y == 0;
        }
        std::printf("  %7d ", n);
        for (int k = 0; k < 9; ++k) std::printf(" %7.1f%%", caps[k] > 0 ? 100.0 * top[k] / caps[k] : 0.0), worst = std::max(worst, caps[k] > 0 ? top[k] / caps[k] : 0.0);
        std::printf(" %8.2f %8d\n", high / (all / double(nb)), empty);
        std::fflush(stdout);
    }
    if (!stop.empty()) std::printf("  FAIL: %s\n", stop.c_str());
    return !stop.empty();
}


// Time of every group of launches: each one alone between two waits, minus a wait without work. Plain steps, and steps with energies and coupling.
struct Stopwatch
{
    AaMd&                         e;
    std::map<std::string, double> us;
    std::map<std::string, int>    n;
    template<class F>
    void take(const char* name, F&& f)
    {
        AA_V3_CHECK(cudaStreamSynchronize(e.stream()));
        const double t = seconds();
        f();
        AA_V3_CHECK(cudaStreamSynchronize(e.stream()));
        us[name] += 1e6 * (seconds() - t), ++n[name];
    }
    void launchLists(const AaStepV3& k) { take(k.rebuild ? "lists, rebuild step" : "lists, check step", [&] { e.launchLists(k); }); }
    void launchPairs(const AaStepV3& k) { take(k.energies ? "pair forces with energies" : "pair forces", [&] { e.launchPairs(k); }); }
    void launchBonded(const AaStepV3& k) { take(k.energies ? "bonded + locate with energies" : "bonded + locate", [&] { e.launchBonded(k); }); }
    void launchMesh(const AaStepV3& k) { take(k.energies ? "mesh with energies" : "mesh", [&] { e.launchMesh(k); }); }
    void launchUpdate(const AaStepV3& k) { take(k.tail() ? "update with sums" : "update", [&] { e.launchUpdate(k); }); }
    void launchTail(const AaStepV3& k, bool next) { take("tail", [&] { e.launchTail(k, next); }); }
    void launchMove(const AaStepV3& k) { take("move", [&] { e.launchMove(k); }); }
};
static int profile(const std::string& file, int steps, int nx, int ny, int nz)
{
    const RawSystem raw = tpr::read(file);
    AaSystem        s   = aaBuildSystem(nx * ny * nz > 1 ? aaReplicate(raw, nx, ny, nz, 0x1p-19) : raw);
    if (nx * ny * nz == 1) aaPrepareStart(s);
    s.run.nsteps = 4 * int64_t(steps), s.run.nstenergy = 1000, s.run.nstlog = 0, s.run.nstcalcenergy = 100, s.run.nstcomm = 100, s.run.nsttcouple = 10, s.run.nstpcouple = s.run.pressureCoupling ? 10 : 0;
    AaMd e;
    e.capture = false;
    e.allocate(s, aaThisCard(), { 0 });
    e.start();
    e.run(0, steps);
    Stopwatch w{ e, {}, {} };
    for (int k = 0; k < 200; ++k) w.take("nothing", [] {});
    for (int64_t n = steps; n < 2 * steps; ++n) aaRunStep(e.schedule().at(n), e.schedule().scalesV(n + 1), w);
    e.checkFlags();
    const double nothing = w.us["nothing"] / w.n["nothing"];
    std::printf("PROFILE %s x%d: %d atoms, an empty wait takes %.1f us\n", file.c_str(), nx * ny * nz, s.nSolute + 3 * s.nWaters, nothing);
    double all = 0.0;
    for (const auto& q : w.us)
    {
        if (q.first == "nothing") continue;
        const double each = q.second / w.n[q.first] - nothing, per = each * w.n[q.first] / steps;
        all += per;
        std::printf("    %-32s %9.1f us each, %9.2f us per step\n", q.first.c_str(), each, per);
    }
    std::printf("    %-32s %9s          %9.2f us per step\n", "all", "", all);
    return 0;
}

#endif // GMX5X_AA_V3_LIST_AUDIT_CUH
