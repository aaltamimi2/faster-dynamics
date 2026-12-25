// For comparisons with V78 (ATLAS).
#ifndef ATLAS_V79_OLD_CUH
#define ATLAS_V79_OLD_CUH
#include "forces79.cuh"

#include <fstream>

// A neutral system in a rectangular box as an input of V78 (HostSystem::save), for its own timing program.
inline void saveOld(const System& s, const std::string& file)
{
    const int n = s.size(), types = s.lj.nTypes;
    if (s.box.tilted() || types > 32 || !s.charge.empty() || s.lj.form != Vdw::PotentialShift) throw std::runtime_error("no input for V78: " + file);
    std::ofstream out(file, std::ios::binary);
    const auto    put = [&out](const auto& v) { out.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof v[0])); };
    put(std::vector<int>{ 0x43474c34, n, types, 0, int(s.exclBead.size()), 1, 0, 8, 2 }), put(std::vector<float>{ s.lj.rc, s.lj.shift6, s.lj.shift12, 30.0f });
    put(std::vector<double>{ s.box.edge[0], s.box.edge[1], s.box.edge[2] });
    std::vector<int4> x(static_cast<size_t>(n));
    for (size_t i = 0; i < x.size(); ++i)
    {
        float r[3];
        for (size_t d = 0; d < 3; ++d) r[d] = s.x[i][d];
        std::memcpy(&x[i], r, sizeof r), x[i].w = int(s.word[i] & bead::kTypeMask);
    }
    put(x), put(std::vector<float4>(size_t(n), make_float4(0, 0, 0, 1.0f / 72))), put(s.lj.table), put(s.exclStart), put(s.exclBead), put(std::vector<unsigned char>(size_t(n), 0)), put(std::vector<float>(size_t(n), 72.0f));
}
#endif
