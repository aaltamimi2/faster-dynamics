// GROMACS .xtc writer for the AA engine's solute-only trajectory (VERA 0.3, K7; charter M2 "solute-only XTC").
// Header-only C++17 host code (+ a CUDA staging helper under __CUDACC__). Frame layout = upstream write_xtc
// (xtc_header + xtc_coord) for the classic magic 1995 format, XDR big-endian:
//   int 1995 | int natoms | int step | float time | float box[3][3] | int natoms |
//   natoms <= 9: float x[3*natoms]
//   else: float precision | int minint[3] | int maxint[3] | int smallidx | int nbytes | nbytes bytes (pad to 4)
// The compression is a literal port of the xdr3dfcoord writer that GROMACS (libxdrf.cpp) and xdrfile
// (xdrfile_compress_coord_float) share, including its float rounding (lf = x*precision +/- 0.5 in float, truncated)
// and the water-pair swap, so the bytes equal stock output for the same float coordinates. Tested by re-encoding
// stock 2026.4 M0 leg.xtc files byte for byte and against MDAnalysis's xdrfile writer (src/tests/test_aa_xtc.py).
// Upstream reads past magicints[] when consecutive atoms are > ~2600 nm apart; this port refuses those frames
// instead, and refuses coordinates whose scaled value overflows int (upstream returns an error there too).
#ifndef GMX5X_AA_XTC_IO_HPP
#define GMX5X_AA_XTC_IO_HPP

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace gmx5x
{
namespace aa
{

namespace xtc_detail
{

constexpr int c_magic    = 1995;
constexpr int c_firstIdx = 9;
constexpr int c_magicInts[] = { 0,        0,        0,       0,       0,       0,       0,       0,
                                0,        8,        10,      12,      16,      20,      25,      32,
                                40,       50,       64,      80,      101,     128,     161,     203,
                                256,      322,      406,     512,     645,     812,     1024,    1290,
                                1625,     2048,     2580,    3250,    4096,    5060,    6501,    8192,
                                10321,    13003,    16384,   20642,   26007,   32768,   41285,   52015,
                                65536,    82570,    104031,  131072,  165140,  208063,  262144,  330280,
                                416127,   524287,   660561,  832255,  1048576, 1321122, 1664510, 2097152,
                                2642245,  3329021,  4194304, 5284491, 6658042, 8388607, 10568983, 13316085,
                                16777216 };
constexpr int    c_lastIdx = int(sizeof(c_magicInts) / sizeof(c_magicInts[0]));
constexpr double c_maxAbs  = double(INT_MAX - 2);

inline void putU32(std::vector<unsigned char>& out, uint32_t v)
{
    out.push_back(static_cast<unsigned char>(v >> 24));
    out.push_back(static_cast<unsigned char>(v >> 16));
    out.push_back(static_cast<unsigned char>(v >> 8));
    out.push_back(static_cast<unsigned char>(v));
}
inline void putInt(std::vector<unsigned char>& out, int v)
{
    uint32_t u;
    std::memcpy(&u, &v, 4);
    putU32(out, u);
}
inline void putFloat(std::vector<unsigned char>& out, float v)
{
    uint32_t u;
    std::memcpy(&u, &v, 4);
    putU32(out, u);
}

// smallest number of bits that can represent `size`
inline int sizeofint(int size)
{
    unsigned int num         = 1;
    int          num_of_bits = 0;
    while (size >= int(num) && num_of_bits < 32)
    {
        num_of_bits++;
        num <<= 1;
    }
    return num_of_bits;
}

// bits needed for num_of_ints small unsigned ints of the given maximum sizes (packed by multiplication)
inline int sizeofints(int num_of_ints, const unsigned int sizes[])
{
    unsigned int num_of_bytes = 1, num_of_bits = 0, bytes[32], bytecnt, tmp;
    bytes[0] = 1;
    for (int i = 0; i < num_of_ints; i++)
    {
        tmp = 0;
        for (bytecnt = 0; bytecnt < num_of_bytes; bytecnt++)
        {
            tmp             = bytes[bytecnt] * sizes[i] + tmp;
            bytes[bytecnt]  = tmp & 0xff;
            tmp >>= 8;
        }
        while (tmp != 0)
        {
            bytes[bytecnt++] = tmp & 0xff;
            tmp >>= 8;
        }
        num_of_bytes = bytecnt;
    }
    unsigned int num = 1;
    num_of_bytes--;
    while (bytes[num_of_bytes] >= num)
    {
        num_of_bits++;
        num *= 2;
    }
    return int(num_of_bits + num_of_bytes * 8);
}

// The upstream int buffer: buf[0] = bytes done, buf[1] = bits pending, buf[2] = pending byte, then the bytes.
struct BitBuf
{
    std::vector<unsigned char> bytes;
    unsigned int               cnt      = 0;
    int                        lastbits = 0;
    unsigned int               lastbyte = 0;
    void reset(size_t cap)
    {
        bytes.assign(cap, 0);
        cnt      = 0;
        lastbits = 0;
        lastbyte = 0;
    }
};

inline void encodebits(BitBuf& b, int num_of_bits, int num)
{
    unsigned int cnt      = b.cnt;
    int          lastbits = b.lastbits;
    unsigned int lastbyte = b.lastbyte;
    while (num_of_bits >= 8)
    {
        lastbyte        = (lastbyte << 8) | static_cast<unsigned int>(num >> (num_of_bits - 8));
        b.bytes[cnt++]  = static_cast<unsigned char>(lastbyte >> lastbits);
        num_of_bits    -= 8;
    }
    if (num_of_bits > 0)
    {
        lastbyte = (lastbyte << num_of_bits) | static_cast<unsigned int>(num);
        lastbits += num_of_bits;
        if (lastbits >= 8)
        {
            lastbits -= 8;
            b.bytes[cnt++] = static_cast<unsigned char>(lastbyte >> lastbits);
        }
    }
    b.cnt      = cnt;
    b.lastbits = lastbits;
    b.lastbyte = lastbyte;
    if (lastbits > 0)
    {
        b.bytes[cnt] = static_cast<unsigned char>(lastbyte << (8 - lastbits));
    }
}

inline void encodeints(BitBuf& b, int num_of_ints, int num_of_bits, const unsigned int sizes[], const unsigned int nums[])
{
    unsigned int bytes[32], num_of_bytes = 0, bytecnt, tmp = nums[0];
    do
    {
        bytes[num_of_bytes++] = tmp & 0xff;
        tmp >>= 8;
    } while (tmp != 0);
    for (int i = 1; i < num_of_ints; i++)
    {
        if (nums[i] >= sizes[i])
        {
            throw std::runtime_error("xtc: encodeints value does not fit its size");
        }
        tmp = nums[i];
        for (bytecnt = 0; bytecnt < num_of_bytes; bytecnt++)
        {
            tmp            = bytes[bytecnt] * sizes[i] + tmp;
            bytes[bytecnt] = tmp & 0xff;
            tmp >>= 8;
        }
        while (tmp != 0)
        {
            bytes[bytecnt++] = tmp & 0xff;
            tmp >>= 8;
        }
        num_of_bytes = bytecnt;
    }
    if (num_of_bits >= int(num_of_bytes * 8))
    {
        for (unsigned int i = 0; i < num_of_bytes; i++)
        {
            encodebits(b, 8, int(bytes[i]));
        }
        encodebits(b, num_of_bits - int(num_of_bytes * 8), 0);
    }
    else
    {
        unsigned int i = 0;
        for (; i + 1 < num_of_bytes; i++)
        {
            encodebits(b, 8, int(bytes[i]));
        }
        encodebits(b, num_of_bits - int((num_of_bytes - 1) * 8), int(bytes[i]));
    }
}

// upstream rounding: lf is float; x*precision is a float product, +/-0.5 is done in double and stored to float
inline int roundCoord(float x, float precision, bool& overflow)
{
    float lf;
    if (x >= 0.0)
    {
        lf = static_cast<float>(static_cast<double>(x * precision) + 0.5);
    }
    else
    {
        lf = static_cast<float>(static_cast<double>(x * precision) - 0.5);
    }
    if (std::fabs(lf) > c_maxAbs || !(lf == lf))
    {
        overflow = true;
        return 0;
    }
    return static_cast<int>(lf);
}

}  // namespace xtc_detail

// Appends the coordinate block of one frame (from the second natoms field on) to `out`.
inline void aaXtcCompressCoords(const float* xyz, int natoms, float precision, std::vector<unsigned char>& out,
                                std::vector<int>& work, xtc_detail::BitBuf& bits)
{
    using namespace xtc_detail;
    if (natoms < 0)
    {
        throw std::runtime_error("xtc: negative atom count");
    }
    putInt(out, natoms);
    if (natoms <= 9)
    {
        for (int k = 0; k < 3 * natoms; k++)
        {
            putFloat(out, xyz[k]);
        }
        return;
    }
    if (precision <= 0)
    {
        precision = 1000;
    }
    putFloat(out, precision);
    const int size3 = 3 * natoms;
    work.assign(size_t(size3), 0);
    int  minint[3] = { INT_MAX, INT_MAX, INT_MAX }, maxint[3] = { INT_MIN, INT_MIN, INT_MIN };
    int  mindiff = INT_MAX, oldlint[3] = { 0, 0, 0 };
    bool overflow = false;
    for (int i = 0; i < natoms; i++)
    {
        int lint[3];
        for (int d = 0; d < 3; d++)
        {
            lint[d] = roundCoord(xyz[3 * i + d], precision, overflow);
            if (lint[d] < minint[d])
            {
                minint[d] = lint[d];
            }
            if (lint[d] > maxint[d])
            {
                maxint[d] = lint[d];
            }
            work[size_t(3 * i + d)] = lint[d];
        }
        const int diff = std::abs(oldlint[0] - lint[0]) + std::abs(oldlint[1] - lint[1]) + std::abs(oldlint[2] - lint[2]);
        if (diff < mindiff && i >= 1)
        {
            mindiff = diff;
        }
        for (int d = 0; d < 3; d++)
        {
            oldlint[d] = lint[d];
        }
    }
    if (overflow)
    {
        throw std::runtime_error("xtc: a coordinate times the precision overflows int");
    }
    for (int d = 0; d < 3; d++)
    {
        putInt(out, minint[d]);
    }
    for (int d = 0; d < 3; d++)
    {
        putInt(out, maxint[d]);
    }
    for (int d = 0; d < 3; d++)
    {
        if (float(maxint[d]) - float(minint[d]) >= c_maxAbs)
        {
            throw std::runtime_error("xtc: coordinate range overflows unsigned int");
        }
    }
    unsigned int sizeint[3], bitsizeint[3] = { 0, 0, 0 }, sizesmall[3], bitsize;
    for (int d = 0; d < 3; d++)
    {
        sizeint[d] = static_cast<unsigned int>(maxint[d] - minint[d] + 1);
    }
    if ((sizeint[0] | sizeint[1] | sizeint[2]) > 0xffffff)
    {
        for (int d = 0; d < 3; d++)
        {
            bitsizeint[d] = static_cast<unsigned int>(sizeofint(int(sizeint[d])));
        }
        bitsize = 0;  // flags the large-size path
    }
    else
    {
        bitsize = static_cast<unsigned int>(sizeofints(3, sizeint));
    }
    int smallidx = c_firstIdx;
    while (smallidx < c_lastIdx && c_magicInts[smallidx] < mindiff)
    {
        smallidx++;
    }
    if (smallidx + 8 >= c_lastIdx)
    {
        throw std::runtime_error("xtc: consecutive atoms too far apart (upstream reads past magicints)");
    }
    putInt(out, smallidx);
    const int maxidx   = smallidx + 8;  // min(LASTIDX, smallidx + 8), never capped here (checked above)
    const int minidx   = maxidx - 8;
    int       smaller  = c_magicInts[(c_firstIdx > smallidx - 1) ? c_firstIdx : smallidx - 1] / 2;
    int       smallnum = c_magicInts[smallidx] / 2;
    sizesmall[0] = sizesmall[1] = sizesmall[2] = static_cast<unsigned int>(c_magicInts[smallidx]);
    const int larger = c_magicInts[maxidx] / 2;
    bits.reset(size_t(natoms) * 16 + 64);  // worst case 96 + 6 bits per atom (upstream: 1.2 * size3 ints)
    int          prevcoord[3] = { 0, 0, 0 };
    unsigned int tmpcoord[30];
    int          prevrun = -1;
    int          i       = 0;
    while (i < natoms)
    {
        int  is_small = 0, is_smaller;
        int* thiscoord = work.data() + 3 * i;
        if (smallidx < maxidx && i >= 1 && std::abs(thiscoord[0] - prevcoord[0]) < larger
            && std::abs(thiscoord[1] - prevcoord[1]) < larger && std::abs(thiscoord[2] - prevcoord[2]) < larger)
        {
            is_smaller = 1;
        }
        else if (smallidx > minidx)
        {
            is_smaller = -1;
        }
        else
        {
            is_smaller = 0;
        }
        if (i + 1 < natoms)
        {
            if (std::abs(thiscoord[0] - thiscoord[3]) < smallnum && std::abs(thiscoord[1] - thiscoord[4]) < smallnum
                && std::abs(thiscoord[2] - thiscoord[5]) < smallnum)
            {
                // interchange first with second atom for better compression of water molecules
                for (int d = 0; d < 3; d++)
                {
                    const int t      = thiscoord[d];
                    thiscoord[d]     = thiscoord[3 + d];
                    thiscoord[3 + d] = t;
                }
                is_small = 1;
            }
        }
        for (int d = 0; d < 3; d++)
        {
            tmpcoord[d] = static_cast<unsigned int>(thiscoord[d] - minint[d]);
        }
        if (bitsize == 0)
        {
            for (int d = 0; d < 3; d++)
            {
                encodebits(bits, int(bitsizeint[d]), int(tmpcoord[d]));
            }
        }
        else
        {
            encodeints(bits, 3, int(bitsize), sizeint, tmpcoord);
        }
        for (int d = 0; d < 3; d++)
        {
            prevcoord[d] = thiscoord[d];
        }
        thiscoord += 3;
        i++;
        int run = 0;
        if (is_small == 0 && is_smaller == -1)
        {
            is_smaller = 0;
        }
        while (is_small && run < 8 * 3)
        {
            int tmpsum = 0;
            for (int j = 0; j < 3; j++)
            {
                const int t = thiscoord[j] - prevcoord[j];
                tmpsum += t * t;
            }
            if (is_smaller == -1 && tmpsum >= smaller * smaller)
            {
                is_smaller = 0;
            }
            for (int d = 0; d < 3; d++)
            {
                tmpcoord[run++] = static_cast<unsigned int>(thiscoord[d] - prevcoord[d] + smallnum);
            }
            for (int d = 0; d < 3; d++)
            {
                prevcoord[d] = thiscoord[d];
            }
            i++;
            thiscoord += 3;
            is_small = 0;
            if (i < natoms && std::abs(thiscoord[0] - prevcoord[0]) < smallnum
                && std::abs(thiscoord[1] - prevcoord[1]) < smallnum && std::abs(thiscoord[2] - prevcoord[2]) < smallnum)
            {
                is_small = 1;
            }
        }
        if (run != prevrun || is_smaller != 0)
        {
            prevrun = run;
            encodebits(bits, 1, 1);  // flag the change in run-length
            encodebits(bits, 5, run + is_smaller + 1);
        }
        else
        {
            encodebits(bits, 1, 0);  // run-length unchanged
        }
        for (int k = 0; k < run; k += 3)
        {
            encodeints(bits, 3, smallidx, sizesmall, &tmpcoord[k]);
        }
        if (is_smaller != 0)
        {
            smallidx += is_smaller;
            if (is_smaller < 0)
            {
                smallnum = smaller;
                smaller  = c_magicInts[smallidx - 1] / 2;
            }
            else
            {
                smaller  = smallnum;
                smallnum = c_magicInts[smallidx] / 2;
            }
            sizesmall[0] = sizesmall[1] = sizesmall[2] = static_cast<unsigned int>(c_magicInts[smallidx]);
        }
    }
    unsigned int nbytes = bits.cnt;
    if (bits.lastbits != 0)
    {
        nbytes++;
    }
    putInt(out, int(nbytes));
    out.insert(out.end(), bits.bytes.begin(), bits.bytes.begin() + nbytes);
    while (out.size() % 4 != 0)
    {
        out.push_back(0);  // XDR opaque padding
    }
}

// One whole frame (header + box + coordinates), appended to `out`.
inline void aaXtcEncodeFrame(int64_t step, float time, const float box[9], const float* xyz, int natoms, float precision,
                             std::vector<unsigned char>& out, std::vector<int>& work, xtc_detail::BitBuf& bits)
{
    using namespace xtc_detail;
    if (step < INT_MIN || step > INT_MAX)
    {
        throw std::runtime_error("xtc: step does not fit the 32-bit field of the 1995 format");
    }
    putInt(out, c_magic);
    putInt(out, natoms);
    putInt(out, static_cast<int>(step));
    putFloat(out, time);
    for (int k = 0; k < 9; k++)
    {
        putFloat(out, box[k]);
    }
    aaXtcCompressCoords(xyz, natoms, precision, out, work, bits);
}

// GROMACS t = tinit + step * delta_t in double, stored as real (float)
inline float aaXtcTime(double tinit, int64_t step, double dt)
{
    return static_cast<float>(tinit + double(step) * dt);
}

// Appending writer; one fwrite per frame, fflush on close (and on flush()).
class AaXtcWriter
{
public:
    AaXtcWriter(const std::string& path, int natoms, float precision = 1000.0F, bool append = false) :
        natoms_(natoms), precision_(precision)
    {
        if (natoms <= 0)
        {
            throw std::runtime_error("xtc: no atoms to write");
        }
        f_ = std::fopen(path.c_str(), append ? "ab" : "wb");
        if (!f_)
        {
            throw std::runtime_error("xtc: cannot open " + path);
        }
    }
    AaXtcWriter(const AaXtcWriter&) = delete;
    AaXtcWriter& operator=(const AaXtcWriter&) = delete;
    ~AaXtcWriter()
    {
        if (f_)
        {
            std::fclose(f_);
        }
    }
    // box: full 3x3 (row-major, GROMACS matrix); xyz: natoms*3 floats in index-group order
    void writeFrame(int64_t step, float time, const float box[9], const float* xyz)
    {
        frame_.clear();
        aaXtcEncodeFrame(step, time, box, xyz, natoms_, precision_, frame_, work_, bits_);
        if (std::fwrite(frame_.data(), 1, frame_.size(), f_) != frame_.size())
        {
            throw std::runtime_error("xtc: short write");
        }
        frames_++;
    }
    // rectangular box convenience (AaBoxState.box)
    void writeFrame(int64_t step, float time, float lx, float ly, float lz, const float* xyz)
    {
        const float box[9] = { lx, 0.0F, 0.0F, 0.0F, ly, 0.0F, 0.0F, 0.0F, lz };
        writeFrame(step, time, box, xyz);
    }
    void flush()
    {
        if (std::fflush(f_) != 0)
        {
            throw std::runtime_error("xtc: flush failed");
        }
    }
    void close()
    {
        if (f_)
        {
            const bool ok = std::fflush(f_) == 0;
            const bool cl = std::fclose(f_) == 0;
            f_            = nullptr;
            if (!ok || !cl)
            {
                throw std::runtime_error("xtc: close failed");
            }
        }
    }
    int64_t frames() const { return frames_; }

private:
    FILE*                      f_ = nullptr;
    int                        natoms_;
    float                      precision_;
    int64_t                    frames_ = 0;
    std::vector<unsigned char> frame_;
    std::vector<int>           work_;
    xtc_detail::BitBuf         bits_;
};

}  // namespace aa
}  // namespace gmx5x

#ifdef __CUDACC__
#    include "aa_types.cuh"

namespace gmx5x
{
namespace aa
{

// Pinned ring of solute frames. enqueue() copies x,y,z of xq[0, nSolute) (one strided cudaMemcpy2DAsync: 12 of
// every 16 bytes) and the AaBoxState into slot `slot` on the step stream and records the slot's event; the host
// waits on that event (wait()) before writing. Enqueue x(t_s) for output step s at the epoch boundary after step
// s-1's update (and its C-rescale), i.e. before step s runs: that is the state stock writes at step s, with the box
// step s runs in.
struct AaXtcStager
{
    int                      nSolute = 0;
    int                      slots   = 0;
    float*                   hx      = nullptr;  // pinned [slots][3 * nSolute]
    AaBoxState*              hbox    = nullptr;  // pinned [slots]
    std::vector<cudaEvent_t> done;

    void init(int nSoluteAtoms, int nSlots)
    {
        if (nSoluteAtoms <= 0 || nSlots <= 0)
        {
            throw std::runtime_error("xtc stager: empty");
        }
        nSolute = nSoluteAtoms;
        slots   = nSlots;
        check(cudaMallocHost(reinterpret_cast<void**>(&hx), sizeof(float) * 3 * size_t(nSolute) * size_t(slots)));
        check(cudaMallocHost(reinterpret_cast<void**>(&hbox), sizeof(AaBoxState) * size_t(slots)));
        done.assign(size_t(slots), nullptr);
        for (auto& e : done)
        {
            check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        }
    }
    void enqueue(int slot, const float4* d_xq, const AaBoxState* d_box, cudaStream_t s)
    {
        float* dst = hx + size_t(slot) * 3 * size_t(nSolute);
        check(cudaMemcpy2DAsync(dst, 3 * sizeof(float), d_xq, sizeof(float4), 3 * sizeof(float), size_t(nSolute),
                                cudaMemcpyDeviceToHost, s));
        check(cudaMemcpyAsync(hbox + slot, d_box, sizeof(AaBoxState), cudaMemcpyDeviceToHost, s));
        check(cudaEventRecord(done[size_t(slot)], s));
    }
    void wait(int slot) { check(cudaEventSynchronize(done[size_t(slot)])); }
    const float* x(int slot) const { return hx + size_t(slot) * 3 * size_t(nSolute); }
    const AaBoxState& box(int slot) const { return hbox[slot]; }
    void destroy()
    {
        for (auto& e : done)
        {
            if (e)
            {
                cudaEventDestroy(e);
            }
        }
        done.clear();
        if (hx)
        {
            cudaFreeHost(hx);
        }
        if (hbox)
        {
            cudaFreeHost(hbox);
        }
        hx   = nullptr;
        hbox = nullptr;
    }

private:
    static void check(cudaError_t e)
    {
        if (e != cudaSuccess)
        {
            throw std::runtime_error(std::string("xtc stager: ") + cudaGetErrorString(e));
        }
    }
};

}  // namespace aa
}  // namespace gmx5x
#endif  // __CUDACC__

#endif  // GMX5X_AA_XTC_IO_HPP
