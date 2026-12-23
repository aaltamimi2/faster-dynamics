// GROMACS .trr reader/writer for the AA engine (VERA 0.3; NOVA's M1 ask, inbox/vera/20261220_0155).
// Header-only C++17, no dependencies. Layout = upstream trrio.cpp / xdrfile_trr.c, XDR big-endian:
//   int magic 1993 | int 13 | string "GMX_trn_file" (xdr: uint 12 + 12 bytes) |
//   int ir_size e_size box_size vir_size pres_size top_size sym_size x_size v_size f_size natoms |
//   int step (32-bit in the format) | int nre | real t | real lambda |
//   [box 9 reals] [vir 9] [pres 9] [x natoms*3] [v natoms*3] [f natoms*3]
// Only single precision (real = float32) is supported: a mixed-precision stock run writes float32, and the
// engine's start state must be those exact bits (G0-U). Floats are moved as raw bit patterns (bitwise round trip,
// including -0.0 and subnormals). Atom order is whatever the caller passes: write canonical GROMACS order.
// gzip input is refused with a clear message (the AA-M0 outbox stores trr files as .trr.gz: gunzip first).
#ifndef GMX5X_AA_TRR_IO_HPP
#define GMX5X_AA_TRR_IO_HPP

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace gmx5x
{
namespace aa
{

struct TrrFrame
{
    int64_t            step      = 0;
    float              time      = 0.0F;  // ps, as stored (float32)
    float              lambda    = 0.0F;
    int                natoms    = 0;
    bool               hasBox    = false;
    bool               hasX      = false;
    bool               hasV      = false;
    bool               hasF      = false;
    float              box[9]    = { 0, 0, 0, 0, 0, 0, 0, 0, 0 };  // row-major box[0][0], box[0][1], ... box[2][2]
    std::vector<float> x, v, f;                                    // 3 * natoms each when present
};

namespace trr_detail
{
constexpr int32_t c_magic      = 1993;
constexpr char    c_version[]  = "GMX_trn_file";
constexpr int32_t c_versionLen = 12;

inline uint32_t floatBits(float f)
{
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}
inline float bitsFloat(uint32_t u)
{
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

class Reader
{
public:
    explicit Reader(const std::string& path) : path_(path)
    {
        FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp)
        {
            throw std::runtime_error("trr: cannot open " + path);
        }
        std::fseek(fp, 0, SEEK_END);
        const long n = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        if (n < 0)
        {
            std::fclose(fp);
            throw std::runtime_error("trr: cannot size " + path);
        }
        buf_.resize(size_t(n));
        const size_t got = n > 0 ? std::fread(buf_.data(), 1, size_t(n), fp) : 0;
        std::fclose(fp);
        if (got != size_t(n))
        {
            throw std::runtime_error("trr: short read of " + path);
        }
        if (buf_.size() >= 2 && buf_[0] == 0x1f && buf_[1] == 0x8b)
        {
            throw std::runtime_error("trr: " + path + " is gzip-compressed (gunzip it first)");
        }
    }
    bool atEnd() const { return pos_ == buf_.size(); }
    size_t pos() const { return pos_; }
    uint32_t u32()
    {
        need(4);
        const uint32_t u = (uint32_t(buf_[pos_]) << 24) | (uint32_t(buf_[pos_ + 1]) << 16)
                           | (uint32_t(buf_[pos_ + 2]) << 8) | uint32_t(buf_[pos_ + 3]);
        pos_ += 4;
        return u;
    }
    int32_t i32() { return int32_t(u32()); }
    float   f32() { return bitsFloat(u32()); }
    void    bytes(char* out, size_t n)
    {
        need(n);
        std::memcpy(out, buf_.data() + pos_, n);
        pos_ += n;
    }
    void skip(size_t n)
    {
        need(n);
        pos_ += n;
    }
    void floats(std::vector<float>& out, size_t n)
    {
        need(4 * n);
        out.resize(n);
        for (size_t k = 0; k < n; ++k)
        {
            out[k] = f32();
        }
    }
    [[noreturn]] void fail(const std::string& what) const
    {
        throw std::runtime_error("trr: " + path_ + " at byte " + std::to_string(pos_) + ": " + what);
    }

private:
    void need(size_t n) const
    {
        if (buf_.size() - pos_ < n)
        {
            fail("truncated (need " + std::to_string(n) + " more bytes)");
        }
    }
    std::string          path_;
    std::vector<uint8_t> buf_;
    size_t               pos_ = 0;
};
} // namespace trr_detail

// All frames (maxFrames < 0) or the first maxFrames frames.
inline std::vector<TrrFrame> readTrr(const std::string& path, int maxFrames = -1)
{
    trr_detail::Reader    r(path);
    std::vector<TrrFrame> frames;
    while (!r.atEnd() && (maxFrames < 0 || int(frames.size()) < maxFrames))
    {
        if (r.i32() != trr_detail::c_magic)
        {
            r.fail("bad magic (not a trr frame)");
        }
        const int32_t slen = r.i32();
        const int32_t n    = r.i32();
        if (slen != n + 1 || n <= 0 || n > 255)
        {
            r.fail("bad version string length");
        }
        r.skip(size_t((n + 3) / 4) * 4);
        int32_t sz[11];
        for (int k = 0; k < 11; ++k)
        {
            sz[k] = r.i32();
        }
        const int32_t irSize = sz[0], eSize = sz[1], boxSize = sz[2], virSize = sz[3], presSize = sz[4];
        const int32_t topSize = sz[5], symSize = sz[6], xSize = sz[7], vSize = sz[8], fSize = sz[9];
        TrrFrame      fr;
        fr.natoms = sz[10];
        if (irSize != 0 || eSize != 0 || topSize != 0 || symSize != 0)
        {
            r.fail("legacy ir/e/top/sym blocks are not supported");
        }
        if (fr.natoms < 0)
        {
            r.fail("negative natoms");
        }
        const int64_t vecBytes = int64_t(fr.natoms) * 3 * 4;
        const bool    single   = (boxSize == 0 || boxSize == 36) && (xSize == 0 || xSize == vecBytes)
                            && (vSize == 0 || vSize == vecBytes) && (fSize == 0 || fSize == vecBytes)
                            && (virSize == 0 || virSize == 36) && (presSize == 0 || presSize == 36);
        if (!single)
        {
            r.fail("not a single-precision trr (or inconsistent block sizes)");
        }
        if (boxSize == 0 && xSize == 0 && vSize == 0 && fSize == 0)
        {
            r.fail("frame has no box, x, v or f: precision undeterminable");
        }
        fr.step   = r.i32();
        (void)r.i32();  // nre
        fr.time   = r.f32();
        fr.lambda = r.f32();
        if (boxSize)
        {
            fr.hasBox = true;
            for (float& b : fr.box)
            {
                b = r.f32();
            }
        }
        r.skip(size_t(virSize) + size_t(presSize));
        if (xSize)
        {
            fr.hasX = true;
            r.floats(fr.x, size_t(fr.natoms) * 3);
        }
        if (vSize)
        {
            fr.hasV = true;
            r.floats(fr.v, size_t(fr.natoms) * 3);
        }
        if (fSize)
        {
            fr.hasF = true;
            r.floats(fr.f, size_t(fr.natoms) * 3);
        }
        frames.push_back(std::move(fr));
    }
    return frames;
}

inline TrrFrame readTrrFrame0(const std::string& path)
{
    std::vector<TrrFrame> fr = readTrr(path, 1);
    if (fr.empty())
    {
        throw std::runtime_error("trr: " + path + " has no frames");
    }
    return std::move(fr[0]);
}

// G0-U start state: frame 0 must carry x, v and a rectangular box (off-diagonal box terms exactly 0).
inline void readTrrFrame0(const std::string& path, std::vector<float>& x, std::vector<float>& v, float boxDiag[3],
                          int64_t* step = nullptr, float* time = nullptr)
{
    TrrFrame fr = readTrrFrame0(path);
    if (!fr.hasX || !fr.hasV || !fr.hasBox)
    {
        throw std::runtime_error("trr: frame 0 of " + path + " lacks x, v or box");
    }
    for (int k : { 1, 2, 3, 5, 6, 7 })
    {
        if (fr.box[k] != 0.0F)
        {
            throw std::runtime_error("trr: frame 0 of " + path + " has a non-rectangular box");
        }
    }
    boxDiag[0] = fr.box[0];
    boxDiag[1] = fr.box[4];
    boxDiag[2] = fr.box[8];
    x          = std::move(fr.x);
    v          = std::move(fr.v);
    if (step)
    {
        *step = fr.step;
    }
    if (time)
    {
        *time = fr.time;
    }
}

// Writes path + ".part"; commit() closes and renames it to path. An uncommitted writer leaves the .part file
// (a failed run keeps its frames as a receipt).
class TrrWriter
{
public:
    // A live writer appends only after the checkpoint has verified the output prefix.
    explicit TrrWriter(const std::string& path, bool append = false, bool live = false) :
        path_(path), part_(live || append ? path : path + ".part")
    {
        fp_ = std::fopen(part_.c_str(), append ? "ab" : "wb");
        if (!fp_)
        {
            throw std::runtime_error("trr: cannot create " + part_);
        }
    }
    TrrWriter(const TrrWriter&) = delete;
    TrrWriter& operator=(const TrrWriter&) = delete;
    ~TrrWriter()
    {
        if (fp_)
        {
            std::fclose(fp_);
        }
    }

    // box9 row-major (never null: stock always writes the box); x, v, f: 3 * natoms floats or nullptr.
    void writeFrame(int64_t step, double timePs, const float box9[9], int natoms, const float* x,
                    const float* v = nullptr, const float* f = nullptr, float lambda = 0.0F)
    {
        if (!fp_)
        {
            throw std::runtime_error("trr: write after commit on " + path_);
        }
        if (step < std::numeric_limits<int32_t>::min() || step > std::numeric_limits<int32_t>::max())
        {
            throw std::runtime_error("trr: step " + std::to_string(step) + " does not fit the format's int32");
        }
        if (natoms < 0 || int64_t(natoms) * 12 > std::numeric_limits<int32_t>::max())
        {
            throw std::runtime_error("trr: natoms out of range");
        }
        const int32_t vecBytes = natoms * 12;
        out_.clear();
        i32(trr_detail::c_magic);
        i32(trr_detail::c_versionLen + 1);
        i32(trr_detail::c_versionLen);
        for (int k = 0; k < trr_detail::c_versionLen; ++k)
        {
            out_.push_back(uint8_t(trr_detail::c_version[k]));
        }
        const int32_t sizes[11] = { 0, 0, 36, 0, 0, 0, 0, x ? vecBytes : 0, v ? vecBytes : 0, f ? vecBytes : 0, natoms };
        for (int32_t s : sizes)
        {
            i32(s);
        }
        i32(int32_t(step));
        i32(0);  // nre
        f32(float(timePs));
        f32(lambda);
        for (int k = 0; k < 9; ++k)
        {
            f32(box9[k]);
        }
        for (const float* a : { x, v, f })
        {
            if (a)
            {
                for (size_t k = 0; k < size_t(natoms) * 3; ++k)
                {
                    f32(a[k]);
                }
            }
        }
        if (std::fwrite(out_.data(), 1, out_.size(), fp_) != out_.size())
        {
            throw std::runtime_error("trr: short write to " + part_);
        }
        ++frames_;
    }

    void writeFrameRect(int64_t step, double timePs, const float boxDiag[3], int natoms, const float* x,
                        const float* v = nullptr, const float* f = nullptr)
    {
        const float box9[9] = { boxDiag[0], 0, 0, 0, boxDiag[1], 0, 0, 0, boxDiag[2] };
        writeFrame(step, timePs, box9, natoms, x, v, f);
    }

    void flush()
    {
        if (fp_)
        {
            if (std::fflush(fp_) != 0) throw std::runtime_error("trr: flush failed on " + path_);
        }
    }

    void commit()
    {
        if (!fp_)
        {
            return;
        }
        const bool ok = std::fflush(fp_) == 0;
        const bool closed = std::fclose(fp_) == 0;
        fp_ = nullptr;
        if (!ok || !closed || (part_ != path_ && std::rename(part_.c_str(), path_.c_str()) != 0))
        {
            throw std::runtime_error("trr: cannot finalize " + path_);
        }
    }

    int framesWritten() const { return frames_; }

private:
    void i32(int32_t s)
    {
        const uint32_t u = uint32_t(s);
        out_.push_back(uint8_t(u >> 24));
        out_.push_back(uint8_t(u >> 16));
        out_.push_back(uint8_t(u >> 8));
        out_.push_back(uint8_t(u));
    }
    void f32(float f) { i32(int32_t(trr_detail::floatBits(f))); }

    std::string          path_, part_;
    FILE*                fp_     = nullptr;
    int                  frames_ = 0;
    std::vector<uint8_t> out_;
};

} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_TRR_IO_HPP
