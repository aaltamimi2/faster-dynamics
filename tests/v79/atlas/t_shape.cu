// Shape of the Lennard-Jones lists for a card: what the longest brick has to do, which decides the time of a launch. No times.
//   t_shape CASES [name part]   or   t_shape - "name key=value ..."    keys: see bench79.cuh; sms arch shared: the card; old=FILE.cgl: the same box for V78 (old_shape.cu)
#include "forces79.cuh"
#include "lists79.cuh"
#include "old79.cuh"
#include "shape79.h"

#include <fstream>

int main(int argc, char** argv)
{
    std::vector<std::string> cases;
    if (argc > 2 && std::string(argv[1]) == "-") cases.assign(argv + 2, argv + argc);
    else if (argc > 1)
    {
        std::ifstream in(argv[1]);
        for (std::string l; std::getline(in, l);)
            if (!l.empty() && l[0] != '#' && (argc < 3 || l.substr(0, l.find(' ')).find(argv[2]) != std::string::npos)) cases.push_back(l);
    }
    cudaStream_t stream;
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (const auto& line : cases)
        try
        {
            const Options o(line);
            const Mix     m(o);
            const System  s = systemOf(m, o);
            const int     n = s.size();
            Card          card;
            card.arch = o.whole("arch", 89), card.sms = o.whole("sms", 66), card.sharedBytes = o.whole("shared", 101376), card.memory = std::size_t(1) << 34;
            lists::Planner::origins() = o.whole("trials", 2);
            Frame frame;
            frame.box = s.box, frame.x = &s.x;
            if (o.text("old", "") != "") saveOld(s, o.text("old", ""));
            const PairPlan plan = planPairs(s, frame, chargePlanOf(s, o), card, Room{});
            Pairs          pairs(s, plan);
            const Packer   k = makePacker(s.box.edge.data(), s.box.tilt);
            std::vector<uint4> at(size_t(n), make_uint4(0, 0, 0, 0)), w;
            for (int i = 0; i < n; ++i)
            {
                const float4 x = make_float4(s.x[size_t(i)][0], s.x[size_t(i)][1], s.x[size_t(i)][2], 0.0f);
                at[size_t(i)] = s.box.tilted() ? pack<true>(x, k) : pack<false>(x, k), at[size_t(i)].w = s.word[size_t(i)];
            }
            Dev<uint4>  input, slot;
            Dev<int>    to{ size_t(n) }, from{ size_t(n) };
            Dev<double> box;
            Dev<Accumulators> acc;
            Dev<float4> f{ size_t(n) };
            input.up(at, stream), box.up({ s.box.edge[0], s.box.edge[1], s.box.edge[2] }, stream), acc.up({ Accumulators{} }, stream);
            State st;
            st.n = n, st.f = f.d, st.box = box.d, st.tilt = s.box.tilt, st.tilted = s.box.tilted(), st.acc = acc.d, st.inputOfSlot = to.d, st.slotOfInput = from.d;
            pairs.order(stream, input.d, st);
            const auto place = down(to.d, size_t(n), stream);
            for (int i = 0; i < n; ++i) w.push_back(at[size_t(place[size_t(i)])]);
            slot.up(w, stream), st.p = slot.d;
            Step search;
            search.search = search.renew = true;
            pairs.rows(stream, st, search);
            const lists::Builder& b = *pairs.beads();
            const auto desc = down(b.k.desc, size_t(b.g.nBrick), stream);
            const auto meta = down(b.k.meta, size_t(b.g.nBrick) * 32, stream);
            std::printf("V79 %s\n  %s\n", line.c_str(), pairs.path().c_str());
            shape(desc, meta, card.sms);
        }
        catch (const std::exception& e)
        {
            std::printf("%s: %s\n", line.c_str(), e.what());
        }
    return 0;
}
