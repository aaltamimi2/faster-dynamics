// Host driver for src/tests/test_aa_trr_io.py (VERA). Modes:
//   write <out.trr> <natoms> <nframes> <dir>   frame k from <dir>/k_{box,x,v,f}.f32 (+ <dir>/k_meta.txt: step time hasx hasv hasf)
//   read  <in.trr> <dir>                        every frame to <dir>/k_{box,x,v,f}.f32 + k_meta.txt
//   frame0 <in.trr> <dir>                       readTrrFrame0(x, v, boxDiag) to <dir>/f0_{x,v,box3}.f32 + f0_meta.txt
//   uncommitted <out.trr>                       writes one frame and never commits (leaves <out.trr>.part)
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "../aa_trr_io.hpp"

using gmx5x::aa::TrrFrame;

static std::vector<float> loadF32(const std::string& p)
{
    std::ifstream in(p, std::ios::binary);
    if (!in)
    {
        return {};
    }
    in.seekg(0, std::ios::end);
    const size_t n = size_t(in.tellg()) / 4;
    in.seekg(0);
    std::vector<float> v(n);
    in.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * 4));
    return v;
}
static void saveF32(const std::string& p, const float* a, size_t n)
{
    std::ofstream out(p, std::ios::binary);
    out.write(reinterpret_cast<const char*>(a), std::streamsize(n * 4));
}

int main(int argc, char** argv)
{
    try
    {
        const std::string mode = argc > 1 ? argv[1] : "";
        if (mode == "write" && argc == 6)
        {
            const int                natoms = std::stoi(argv[3]), nframes = std::stoi(argv[4]);
            const std::string        dir = argv[5];
            gmx5x::aa::TrrWriter     w(argv[2]);
            for (int k = 0; k < nframes; ++k)
            {
                const std::string pre = dir + "/" + std::to_string(k) + "_";
                long long         step;
                double            t;
                int               hx, hv, hf;
                std::ifstream     meta(pre + "meta.txt");
                meta >> step >> t >> hx >> hv >> hf;
                const std::vector<float> box = loadF32(pre + "box.f32"), x = loadF32(pre + "x.f32"),
                                         v = loadF32(pre + "v.f32"), f = loadF32(pre + "f.f32");
                w.writeFrame(step, t, box.data(), natoms, hx ? x.data() : nullptr, hv ? v.data() : nullptr,
                             hf ? f.data() : nullptr);
            }
            w.commit();
            std::cout << "wrote " << w.framesWritten() << "\n";
            return 0;
        }
        if (mode == "read" && argc == 4)
        {
            const std::vector<TrrFrame> frames = gmx5x::aa::readTrr(argv[2]);
            const std::string           dir    = argv[3];
            for (size_t k = 0; k < frames.size(); ++k)
            {
                const TrrFrame&   fr  = frames[k];
                const std::string pre = dir + "/" + std::to_string(k) + "_";
                std::ofstream     meta(pre + "meta.txt");
                uint32_t          tb, lb;
                std::memcpy(&tb, &fr.time, 4);
                std::memcpy(&lb, &fr.lambda, 4);
                meta << fr.step << " " << tb << " " << lb << " " << fr.natoms << " " << fr.hasBox << " " << fr.hasX
                     << " " << fr.hasV << " " << fr.hasF << "\n";
                if (fr.hasBox)
                {
                    saveF32(pre + "box.f32", fr.box, 9);
                }
                if (fr.hasX)
                {
                    saveF32(pre + "x.f32", fr.x.data(), fr.x.size());
                }
                if (fr.hasV)
                {
                    saveF32(pre + "v.f32", fr.v.data(), fr.v.size());
                }
                if (fr.hasF)
                {
                    saveF32(pre + "f.f32", fr.f.data(), fr.f.size());
                }
            }
            std::cout << "frames " << frames.size() << "\n";
            return 0;
        }
        if (mode == "frame0" && argc == 4)
        {
            std::vector<float> x, v;
            float              box[3];
            int64_t            step = -1;
            float              t    = -1;
            gmx5x::aa::readTrrFrame0(argv[2], x, v, box, &step, &t);
            const std::string pre = std::string(argv[3]) + "/f0_";
            saveF32(pre + "x.f32", x.data(), x.size());
            saveF32(pre + "v.f32", v.data(), v.size());
            saveF32(pre + "box3.f32", box, 3);
            std::ofstream(pre + "meta.txt") << step << "\n";
            std::cout << "frame0 natoms " << x.size() / 3 << "\n";
            return 0;
        }
        if (mode == "uncommitted" && argc == 3)
        {
            gmx5x::aa::TrrWriter w(argv[2]);
            const float          box[3] = { 1, 2, 3 }, x[3] = { 0.5F, 0.5F, 0.5F };
            w.writeFrameRect(0, 0.0, box, 1, x);
            w.flush();
            std::cout << "left part\n";
            return 0;
        }
        std::cerr << "usage: see header\n";
        return 2;
    }
    catch (const std::exception& e)
    {
        std::cerr << "ERROR " << e.what() << "\n";
        return 3;
    }
}
