// FP64 smooth PME of order 4 with FFTW, written apart from the kernels. Compares files of aa_v3_pme_test with it: aa_v3_pme_ref FILE ...
// TILT="xy xz yz": the box is tilted, bx = xy ax, cx = xz ax, cy = yz by. Its highest frequencies are -n/2 along x and y and n/2 along z, as in stock.
// g++ -O2 -std=c++17 tests/aa_v3_pme_ref.cpp -o aa_v3_pme_ref -l:libfftw3.so.3      (no header of FFTW needed)
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
extern "C"
{
void* fftw_plan_dft_r2c_3d(int, int, int, double*, std::complex<double>*, unsigned);
void* fftw_plan_dft_c2r_3d(int, int, int, std::complex<double>*, double*, unsigned);
void  fftw_execute(void*);
void  fftw_destroy_plan(void*);
}
using std::vector;
constexpr unsigned kEstimate = 64;
static void spline(double t, double (&w)[4], double (&d)[4]) // weights of the points first .. first + 3 for a charge t behind point first
{
    // cardinal B-spline of order 4 at t + 3 - k, from the recursion of order 2 -> 3 -> 4
    double a[4] = { 1 - t, t, 0, 0 }, b[4];
    b[0] = 0.5 * (1 - t) * a[0], b[1] = 0.5 * ((t + 1) * a[0] + (2 - t) * a[1]), b[2] = 0.5 * t * a[1], b[3] = 0;
    d[0] = -b[0], d[1] = b[0] - b[1], d[2] = b[1] - b[2], d[3] = b[2];
    const double k = 1.0 / 3;
    w[0] = k * (1 - t) * b[0], w[1] = k * ((t + 2) * b[0] + (2 - t) * b[1]), w[2] = k * ((t + 1) * b[1] + (3 - t) * b[2]), w[3] = k * t * b[2];
}
int main(int argc, char** argv)
{
    int   bad = 0;
    float ratio[3] = {}; // floats, as in the kernels
    if (const char* text = std::getenv("TILT"))
        if (std::sscanf(text, "%f %f %f", ratio, ratio + 1, ratio + 2) != 3) return 2;
    const double xy = ratio[0], xz = ratio[1], yz = ratio[2];
    const bool   tilted = xy != 0 || xz != 0 || yz != 0;
    for (int f = 1; f < argc; ++f)
    {
        FILE* in = std::fopen(argv[f], "rb");
        int   h[6];
        float r[8];
        double head[7];
        if (!in || std::fread(h, 4, 6, in) != 6 || std::fread(r, 4, 8, in) != 8 || std::fread(head, 8, 7, in) != 7) return 2;
        const int    nw = h[1], ns = h[2], n[3] = { h[3], h[4], h[5] }, atoms = 3 * nw + ns;
        const double L[3] = { r[0], r[1], r[2] }, a = h[0] == 4 ? r[3] : 0.0, beta = r[6], fc = r[7], pi = 3.14159265358979323846;
        vector<float> x(4 * size_t(atoms)), got(4 * size_t(atoms));
        if (std::fread(x.data(), 16, size_t(atoms), in) != size_t(atoms) || std::fread(got.data(), 16, size_t(atoms), in) != size_t(atoms)) return 2;
        std::fclose(in);
        const auto place = [&](int i, double (&p)[3]) {
            for (int d = 0; d < 3; ++d)
            {
                p[d] = x[4 * size_t(i) + d];
                if (i < nw && a != 0.0) p[d] += a * ((double(x[4 * size_t(i + nw) + d]) - x[4 * size_t(i) + d]) + (double(x[4 * size_t(i + 2 * nw) + d]) - x[4 * size_t(i) + d]));
            }
        };
        const auto charge = [&](int i) { return double(i < nw ? r[4] : i < 3 * nw ? r[5] : x[4 * size_t(i) + 3]); };
        const int  half = n[2] / 2 + 1, wide = 2 * half;
        vector<double> mesh(size_t(n[0]) * n[1] * wide, 0.0);
        auto*          spec = reinterpret_cast<std::complex<double>*>(mesh.data());
        void*          there = fftw_plan_dft_r2c_3d(n[0], n[1], n[2], mesh.data(), spec, kEstimate);
        void*          back  = fftw_plan_dft_c2r_3d(n[0], n[1], n[2], spec, mesh.data(), kEstimate);
        const auto     around = [&](int i, int (&at)[3][4], double (&w)[3][4], double (&d)[3][4]) {
            double p[3];
            place(i, p);
            double s[3] = { p[0] / L[0], p[1] / L[1], p[2] / L[2] };
            s[1] -= yz * s[2], s[0] -= xy * s[1] + xz * s[2];
            for (int c = 0; c < 3; ++c)
            {
                double u = s[c];
                u        = (u - std::floor(u)) * n[c];
                int first = int(u);
                spline(u - first, w[c], d[c]);
                for (int k = 0; k < 4; ++k) at[c][k] = (first + k) % n[c];
            }
        };
        int    at[3][4];
        double w[3][4], d[3][4];
        for (int i = 0; i < atoms; ++i)
        {
            const double q = charge(i);
            if (q == 0.0) continue;
            around(i, at, w, d);
            for (int j = 0; j < 4; ++j) for (int k = 0; k < 4; ++k) for (int l = 0; l < 4; ++l) mesh[(size_t(at[0][j]) * n[1] + at[1][k]) * wide + at[2][l]] += q * w[0][j] * w[1][k] * w[2][l];
        }
        fftw_execute(there);
        vector<double> b2[3];
        for (int c = 0; c < 3; ++c)
            for (int m = 0; m < n[c]; ++m)
            {
                std::complex<double> s = 0;
                const double         M[3] = { 1.0 / 6, 4.0 / 6, 1.0 / 6 };
                for (int k = 0; k < 3; ++k) s += M[k] * std::polar(1.0, 2 * pi * m * k / n[c]);
                b2[c].push_back(1.0 / std::norm(s));
            }
        const double V = L[0] * L[1] * L[2];
        double       E = 0, W[6] = {};
        for (int i = 0; i < n[0]; ++i)
            for (int j = 0; j < n[1]; ++j)
                for (int k = 0; k < half; ++k)
                {
                    auto& s = spec[(size_t(i) * n[1] + j) * half + k];
                    if (i + j + k == 0) { s = 0; continue; }
                    double m[3] = { double(2 * i < n[0] ? i : i - n[0]), double(2 * j < n[1] ? j : j - n[1]), double(k) };
                    m[1] -= xy * m[0], m[2] -= xz * m[0] + yz * m[1];
                    for (int c = 0; c < 3; ++c) m[c] /= L[c];
                    const double m2 = m[0] * m[0] + m[1] * m[1] + m[2] * m[2], g = fc / (pi * V) * std::exp(-pi * pi * m2 / (beta * beta)) / m2 * b2[0][i] * b2[1][j] * b2[2][k];
                    const double e = (k == 0 || 2 * k == n[2] ? 0.5 : 1.0) * g * std::norm(s), t = 2 * (1 / m2 + pi * pi / (beta * beta));
                    E += e;
                    // Xi = -1/2 (E delta - ...): half of minus the usual virial. A frequency of half the mesh counts for both signs.
                    static const int pair[6][2] = { { 0, 0 }, { 1, 1 }, { 2, 2 }, { 0, 1 }, { 0, 2 }, { 1, 2 } };
                    const bool       edge[3] = { 2 * i == n[0], 2 * j == n[1], 2 * k == n[2] };
                    for (int c = 0; c < 6; ++c)
                    {
                        const int p = pair[c][0], q = pair[c][1];
                        W[c] += -0.5 * e * ((p == q ? 1.0 : 0.0) - (p != q && (edge[p] || edge[q]) && !tilted ? 0.0 : t * m[p] * m[q]));
                    }
                    s *= g;
                }
        fftw_execute(back);
        fftw_destroy_plan(there), fftw_destroy_plan(back);
        double sum2 = 0, err2 = 0, most = 0;
        vector<double> F(3 * size_t(atoms), 0.0);
        for (int i = 0; i < atoms; ++i)
        {
            const double q = charge(i);
            if (q == 0.0) continue;
            around(i, at, w, d);
            double g[3] = {};
            for (int j = 0; j < 4; ++j) for (int k = 0; k < 4; ++k) for (int l = 0; l < 4; ++l)
            {
                const double v = mesh[(size_t(at[0][j]) * n[1] + at[1][k]) * wide + at[2][l]];
                g[0] += v * d[0][j] * w[1][k] * w[2][l], g[1] += v * w[0][j] * d[1][k] * w[2][l], g[2] += v * w[0][j] * w[1][k] * d[2][l];
            }
            for (int c = 0; c < 3; ++c) g[c] *= n[c];
            g[1] -= xy * g[0], g[2] -= xz * g[0] + yz * g[1];
            for (int c = 0; c < 3; ++c)
            {
                const double v = -q * g[c] / L[c];
                if (i < nw && a != 0.0) F[3 * size_t(i) + c] += (1 - 2 * a) * v, F[3 * size_t(i + nw) + c] += a * v, F[3 * size_t(i + 2 * nw) + c] += a * v;
                else F[3 * size_t(i) + c] += v;
            }
        }
        for (int i = 0; i < atoms; ++i)
            for (int c = 0; c < 3; ++c)
            {
                const double v = F[3 * size_t(i) + c], e = got[4 * size_t(i) + c] - v;
                sum2 += v * v, err2 += e * e, most = std::max(most, std::fabs(e));
            }
        double ev = 0, scale = 0;
        for (int c = 0; c < 6; ++c) ev = std::max(ev, std::fabs(head[1 + c] - W[c])), scale = std::max(scale, std::fabs(W[c]));
        const double rms = std::sqrt(sum2 / (3.0 * atoms)), ef = std::sqrt(err2 / sum2), em = most / rms, ee = std::fabs(head[0] / E - 1);
        const bool   ok = ef < 5e-6 && em < 1e-4 && ee < 1e-6 && ev / scale < 1e-6;
        bad += !ok;
        const char* name = std::strrchr(argv[f], '/');
        std::printf("%s %-22s forces rms %.1e largest %.1e (of rms %.0f)  energy %.1e of %.1f  virial %.1e  %d atoms\n", ok ? "ok  " : "FAIL", name ? name + 1 : argv[f], ef, em, rms, ee, E, ev / scale, atoms);
    }
    return bad != 0;
}
