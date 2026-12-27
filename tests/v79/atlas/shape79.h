// What each brick has to do in a force launch, from its description and the codes of its groups (int4: start of the rows, code, code; nS | nX << 8 | pure << 16).
#ifndef ATLAS_SHAPE79_H
#define ATLAS_SHAPE79_H
#include <algorithm>
#include <cstdio>
#include <queue>
#include <vector>
template<class Desc, class Meta>
void shape(const std::vector<Desc>& desc, const std::vector<Meta>& meta, int sms)
{
    struct Brick
    {
        int    own, halo, groups = 0, rows = 0, shared = 0, exclusive = 0, pure = 0, warp = 0; // warp: rows of the longest warp
        double pairs = 0;                                                                        // pair calculations per lane
    };
    std::vector<Brick> all;
    for (size_t b = 0; b < desc.size(); ++b)
    {
        int d[4];
        std::memcpy(d, &desc[b], sizeof d); // atomStart, atomCount, haloStart, haloCount (local slots in use, with the own beads)
        Brick q{ d[1], d[3] - d[1] };
        for (size_t w = 0; w < 32; ++w)
        {
            int rows = 0;
            const int two[] = { meta[b * 32 + w].y, meta[b * 32 + w].z }; // nvcc can't read this list inside of the for
            for (const int code : two)
                if (code)
                {
                    const int nS = code & 255, nX = (code >> 8) & 255;
                    ++q.groups, q.shared += nS, q.exclusive += nX, q.pure += (code >> 16) & 1, rows += 1 + nS + nX, q.pairs += 8 * nS + 4 * nX + 4;
                }
                else break;
            q.rows += rows, q.warp = std::max(q.warp, rows);
        }
        all.push_back(q);
    }
    const auto line = [&](const char* name, auto get) {
        double sum = 0, most = 0, least = 1e30;
        for (const Brick& q : all) sum += get(q), most = std::max(most, double(get(q))), least = std::min(least, double(get(q)));
        std::printf("    %-28s mean %8.1f  least %7.0f  most %7.0f  most / mean %.3f\n", name, sum / double(all.size()), least, most, most * double(all.size()) / std::max(sum, 1e-9));
    };
    line("own beads", [](const Brick& q) { return q.own; }), line("halo", [](const Brick& q) { return q.halo; }), line("groups", [](const Brick& q) { return q.groups; });
    line("groups of one type", [](const Brick& q) { return q.pure; }), line("shared rows", [](const Brick& q) { return q.shared; }), line("exclusive rows", [](const Brick& q) { return q.exclusive; });
    line("rows of the longest warp", [](const Brick& q) { return q.warp; }), line("pair calculations of a lane", [](const Brick& q) { return q.pairs; });
    // Bricks in launch order on `sms` multiprocessors, each takes the next one when it is free
    std::priority_queue<double, std::vector<double>, std::greater<double>> until;
    for (int i = 0; i < sms; ++i) until.push(0);
    double end = 0, total = 0;
    for (const Brick& q : all)
    {
        const double t = until.top() + q.pairs;
        until.pop(), until.push(t), end = std::max(end, t), total += q.pairs;
    }
    std::printf("    %zu bricks on %d multiprocessors: the last one ends after %.0f pair calculations of a lane, evenly shared it would be %.0f\n", all.size(), sms, end, total / sms);
}
#endif
