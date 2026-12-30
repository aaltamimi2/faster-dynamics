// PlainModel against LibTorch: every model of the list at random points. usage: test_plain N MODEL.ptc...   A name that starts with no_ has to be refused.
// PLANT=1e-4 test_plain N MODEL.ptc...: LibTorch gets one parameter that is wrong by this much, 20 times another one; how often does the comparison before the first use notice it?
#include <torch/torch.h>
#include "PlainModel.h"
#include <torch/csrc/jit/runtime/graph_executor.h>
#include <chrono>
#include <cstdio>
#include <cstring>
using namespace PLMD::function::pytorch;
static void torchWay(torch::jit::Module& m, const std::vector<float>& x, std::vector<float>& y, std::vector<float>& d) // as PytorchModel.cpp does it
{
    torch::Tensor in = torch::tensor(x).view({ 1, int64_t(x.size()) });
    in.set_requires_grad(true);
    std::vector<torch::jit::IValue> args{ in };
    torch::Tensor out = m.forward(args).toTensor();
    y.assign(out.data_ptr<float>(), out.data_ptr<float>() + out.numel()), d.clear();
    for (unsigned j = 0; j < y.size(); ++j)
    {
        auto g = torch::autograd::grad({ out.slice(1, j, j + 1) }, { in }, { torch::ones({ 1 }).expand({ 1, 1 }) }, true, false)[0].contiguous();
        d.insert(d.end(), g.data_ptr<float>(), g.data_ptr<float>() + g.numel());
    }
}
static bool plant(const char* file, const char* name, int nIn, int n, double much)
{
    torch::jit::Module m = torch::jit::load(file);
    const PlainModel   p(m, nIn);
    int                found = 0, tried = 0, points = 0;
    for (int t = 0; t < 20; ++t)
    {
        torch::jit::Module other = torch::jit::load(file);
        std::vector<torch::Tensor> all;
        for (auto x : other.parameters()) all.push_back(x);
        for (auto x : other.buffers()) all.push_back(x);
        int64_t numbers = 0, k = 0;
        for (auto& x : all) numbers += x.is_floating_point() ? x.numel() : 0;
        if (numbers == 0) { printf("      %-28s frozen, no parameters to change\n", name); return true; }
        k = int64_t(t) * 7919 % numbers;
        {
            torch::NoGradGuard none;
            for (auto& x : all)
            {
                if (!x.is_floating_point()) continue;
                if (k < x.numel()) { x.view(-1)[k].mul_(1 + much); break; }
                k -= x.numel();
            }
        }
        torch::jit::GraphOptimizerEnabledGuard ordinary(false);
        std::vector<float> y, d;
        int hits = 0;
        for (const auto& q : pointsAround(std::vector<float>(nIn, 1.0f), n)) torchWay(other, q, y, d), hits += !differs(p, nIn, q.data(), y.data(), d.data()).empty();
        ++tried, found += hits > 0, points += hits;
    }
    printf("%s %-28s one parameter wrong by %.0e: noticed in %2d of %d cases, at %.0f points on average\n", found == tried ? "ok   " : "     ", name, much, found, tried, double(points) / tried);
    return found == tried;
}
int main(int argc, char** argv)
{
    torch::set_num_threads(1);
    const int n = std::atoi(argv[1]);
    int bad = 0;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    for (int f = 2; f < argc; ++f)
    {
        const char* name = std::strrchr(argv[f], '/') ? std::strrchr(argv[f], '/') + 1 : argv[f];
        const int   nIn  = std::atoi(std::strrchr(name, '_') + 3); // ..._in7.ptc
        const bool  must = std::strncmp(name, "no_", 3) != 0;
        if (std::getenv("PLANT")) { if (must) plant(argv[f], name, nIn, n, std::atof(std::getenv("PLANT"))); continue; }
        torch::jit::Module m = torch::jit::load(argv[f]);
        std::unique_ptr<PlainModel> p;
        std::string why;
        try { p.reset(new PlainModel(m, nIn)); } catch (const std::exception& e) { why = e.what(); }
        if (!p) { printf("%s %-28s refused: %.150s\n", must ? "FAIL" : "ok  ", name, why.c_str()), bad += must; continue; }
        if (!must) { printf("FAIL %-28s should be refused, %zu operations\n", name, p->operations()), ++bad; continue; }
        std::vector<float> x(nIn, 1.0f), y, d;
        torchWay(m, x, y, d);
        torch::jit::GraphOptimizerEnabledGuard ordinary(std::getenv("OPTIMIZER") != nullptr); // LibTorch's optimizer takes less exact formulas from its second call on
        if (y.size() != p->outputs()) { printf("FAIL %s: %zu outputs, %u here\n", name, y.size(), p->outputs()), ++bad; continue; }
        std::vector<double> y1(y.size()), d1(d.size());
        const auto points = pointsAround(x, n);
        std::size_t numbers = 0, equal = 0, wrong = 0; double most = 0, tTorch = 0, tOwn = 0; std::string first;
        for (const auto& q : points)
        {
            const auto t0 = std::chrono::steady_clock::now(); torchWay(m, q, y, d);
            const auto t1 = std::chrono::steady_clock::now(); p->calculate(q.data(), y1.data(), d1.data());
            const auto t2 = std::chrono::steady_clock::now(); tTorch += std::chrono::duration<double, std::micro>(t1 - t0).count(), tOwn += std::chrono::duration<double, std::micro>(t2 - t1).count();
            const std::string s = differs(*p, nIn, q.data(), y.data(), d.data());
            if (!s.empty()) { if (first.empty()) first = s; ++wrong; }
            const auto look = [&](const std::vector<float>& a, const std::vector<double>& b) { for (std::size_t i = 0; i < a.size(); ++i) ++numbers, equal += a[i] == b[i] || (a[i] != a[i] && b[i] != b[i]), most = std::isfinite(a[i]) && a[i] != 0 ? std::max(most, std::abs(double(a[i]) - b[i]) / std::abs(double(a[i]))) : most; };
            look(y, y1), look(d, d1);
        }
        printf("%s %-28s %5zu operations, %zu points, %5.1f %% of the numbers with the same bits, largest difference %.1e, %.0f us -> %.2f us%s%s\n", wrong ? "FAIL" : "ok  ", name, p->operations(), points.size(), 100.0 * equal / numbers, most,
               tTorch / points.size(), tOwn / points.size(), wrong ? ", first: " : "", first.c_str());
        bad += wrong != 0;
    }
    printf("%s\n", bad ? "SOMETHING IS WRONG" : "all good");
    return bad != 0;
}
