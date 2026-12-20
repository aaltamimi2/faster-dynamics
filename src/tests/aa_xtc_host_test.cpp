// VERA (0.3) K7 host driver for src/tests/test_aa_xtc.py: frames from a little-endian binary file -> .xtc via
// AaXtcWriter. Input: int32 natoms, int32 nframes, float32 precision; per frame int64 step, float32 time,
// float32 box[9], float32 xyz[3*natoms]. Prints "OK <frames>" (exit 0) or "ERR <message>" (exit 2).
#include <cstdio>
#include <exception>
#include <vector>

#include "../aa_xtc_io.hpp"

template<typename T>
static bool get(FILE* f, T* v, size_t n = 1)
{
    return std::fread(v, sizeof(T), n, f) == n;
}

int main(int argc, char** argv)
{
    if (argc != 3)
    {
        std::printf("ERR usage: aa_xtc_host_test in.bin out.xtc\n");
        return 2;
    }
    FILE* in = std::fopen(argv[1], "rb");
    if (!in)
    {
        std::printf("ERR cannot open input\n");
        return 2;
    }
    int   natoms = 0, nframes = 0;
    float prec   = 0.0F;
    if (!get(in, &natoms) || !get(in, &nframes) || !get(in, &prec) || natoms <= 0 || nframes < 0)
    {
        std::printf("ERR bad input header\n");
        return 2;
    }
    try
    {
        gmx5x::aa::AaXtcWriter w(argv[2], natoms, prec);
        std::vector<float>     xyz(size_t(natoms) * 3);
        for (int k = 0; k < nframes; k++)
        {
            int64_t step = 0;
            float   time = 0.0F, box[9];
            if (!get(in, &step) || !get(in, &time) || !get(in, box, 9) || !get(in, xyz.data(), xyz.size()))
            {
                std::printf("ERR short input at frame %d\n", k);
                return 2;
            }
            w.writeFrame(step, time, box, xyz.data());
        }
        w.close();
        std::printf("OK %lld\n", static_cast<long long>(w.frames()));
    }
    catch (const std::exception& e)
    {
        std::printf("ERR %s\n", e.what());
        return 2;
    }
    std::fclose(in);
    return 0;
}
