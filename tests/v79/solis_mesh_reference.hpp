// Ewald sums in FP64 for solis_mesh_test.cu, written apart from the kernels: general 3 x 3 matrices, plain complex transforms, no tables.
#ifndef GMX5X_SOLIS_V79_MESH_REFERENCE_HPP
#define GMX5X_SOLIS_V79_MESH_REFERENCE_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

namespace reference
{
using Real    = double;
using Complex = std::complex<double>;
using Vec     = std::array<double, 3>;
using Matrix  = std::array<Vec, 3>; // rows: the box vectors a, b, c
constexpr double pi = 3.14159265358979323846;

struct Result
{
    double           energy = 0.0;
    Matrix           virial{}; // -1/2 sum of x f, x along the row
    std::vector<Vec> force;
};
inline double volume(const Matrix& h)
{
    return h[0][0] * (h[1][1] * h[2][2] - h[1][2] * h[2][1]) - h[0][1] * (h[1][0] * h[2][2] - h[1][2] * h[2][0]) + h[0][2] * (h[1][0] * h[2][1] - h[1][1] * h[2][0]);
}
// Rows: the vectors a*, b*, c* with a* a = 1, a* b = 0 ...
inline Matrix reciprocal(const Matrix& h)
{
    const double v = volume(h);
    Matrix       r;
    for (int i = 0; i < 3; ++i)
    {
        const Vec &p = h[size_t((i + 1) % 3)], &q = h[size_t((i + 2) % 3)];
        r[size_t(i)] = { (p[1] * q[2] - p[2] * q[1]) / v, (p[2] * q[0] - p[0] * q[2]) / v, (p[0] * q[1] - p[1] * q[0]) / v };
    }
    return r;
}
inline Vec combine(const Matrix& r, const Vec& n) // n0 r0 + n1 r1 + n2 r2
{
    Vec m{};
    for (size_t i = 0; i < 3; ++i)
        for (size_t d = 0; d < 3; ++d) m[d] += n[i] * r[i][d];
    return m;
}
inline void addMode(Result& out, double e, const Vec& m, double m2, double beta)
{
    out.energy += e;
    const double g = 1.0 / m2 + pi * pi / (beta * beta);
    for (size_t a = 0; a < 3; ++a)
        for (size_t b = 0; b < 3; ++b) out.virial[a][b] += e * (g * m[a] * m[b] - (a == b ? 0.5 : 0.0));
}

using Wave = std::array<int, 3>;
// One of m and -m for all waves with |m| up to `most`, sorted: the lines along c stay together
inline std::vector<Wave> wavesUpTo(const Matrix& h, double most)
{
    const Matrix r = reciprocal(h);
    int          top[3];
    for (size_t d = 0; d < 3; ++d) top[d] = int(most * std::sqrt(h[d][0] * h[d][0] + h[d][1] * h[d][1] + h[d][2] * h[d][2])) + 1;
    std::vector<Wave> all;
    for (int a = 0; a <= top[0]; ++a)
        for (int b = a ? -top[1] : 0; b <= top[1]; ++b)
            for (int c = a || b ? -top[2] : 1; c <= top[2]; ++c)
            {
                const Vec m = combine(r, { double(a), double(b), double(c) });
                if (m[0] * m[0] + m[1] * m[1] + m[2] * m[2] <= most * most) all.push_back({ a, b, c });
            }
    return all;
}
// The sum over these waves, without a mesh. s: fractions of the box vectors
inline Result overWaves(const Matrix& h, const std::vector<Vec>& s, const std::vector<double>& q, double epsfac, double beta, const std::vector<Wave>& waves, bool forces = true)
{
    const size_t n = s.size();
    const Matrix r = reciprocal(h);
    const double v = volume(h);
    int          top[3] = {};
    for (const Wave& w : waves)
        for (size_t d = 0; d < 3; ++d) top[d] = std::max(top[d], std::abs(w[d]));
    std::vector<std::vector<Complex>> turn(3);
    for (size_t d = 0; d < 3; ++d)
    {
        turn[d].resize(n * size_t(top[d] + 1));
        for (size_t i = 0; i < n; ++i)
            for (int k = 0; k <= top[d]; ++k) turn[d][i * size_t(top[d] + 1) + size_t(k)] = std::polar(1.0, 2.0 * pi * std::fmod(k * s[i][d], 1.0));
    }
    const auto at = [&](size_t d, size_t i, int k) {
        const Complex c = turn[d][i * size_t(top[d] + 1) + size_t(std::abs(k))];
        return k < 0 ? std::conj(c) : c;
    };
    Result out;
    out.force.assign(n, Vec{});
    std::vector<Complex> xy(n), wave(n);
    for (size_t k = 0; k < waves.size(); ++k)
    {
        const Wave&  w  = waves[k];
        const Vec    m  = combine(r, { double(w[0]), double(w[1]), double(w[2]) });
        const double m2 = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
        if (k == 0 || w[0] != waves[k - 1][0] || w[1] != waves[k - 1][1])
            for (size_t i = 0; i < n; ++i) xy[i] = q[i] * at(0, i, w[0]) * at(1, i, w[1]);
        Complex sum = 0.0;
        for (size_t i = 0; i < n; ++i) wave[i] = xy[i] * at(2, i, w[2]), sum += wave[i];
        const double weight = epsfac / (pi * v) * std::exp(-pi * pi * m2 / (beta * beta)) / m2; // both signs
        addMode(out, weight * std::norm(sum), m, m2, beta);
        if (!forces) continue;
        for (size_t i = 0; i < n; ++i)
        {
            const double f = 4.0 * pi * weight * std::imag(std::conj(sum) * wave[i]); // -dE/dx = 2 weight Im(conj(S) q e^i) 2 pi m
            for (size_t d = 0; d < 3; ++d) out.force[i][d] += f * m[d];
        }
    }
    return out;
}
// All waves that matter
inline Result exact(const Matrix& h, const std::vector<Vec>& s, const std::vector<double>& q, double epsfac, double beta, double reach = 1.95, bool forces = true)
{
    return overWaves(h, s, q, epsfac, beta, wavesUpTo(h, reach * beta), forces);
}

// sum of v[j] exp(sign 2 pi i j k / n), any n, by its smallest factor
inline void transform(std::vector<Complex>& v, int sign)
{
    const size_t n = v.size();
    size_t       f = 2;
    while (f < n && n % f) ++f;
    if (n < 2) return;
    const size_t                      part = n / f;
    std::vector<std::vector<Complex>> piece(f, std::vector<Complex>(part));
    for (size_t j = 0; j < n; ++j) piece[j % f][j / f] = v[j];
    if (part > 1)
        for (auto& p : piece) transform(p, sign);
    for (size_t k = 0; k < n; ++k)
    {
        v[k] = 0.0;
        for (size_t j = 0; j < f; ++j) v[k] += piece[j][k % part] * std::polar(1.0, sign * 2.0 * pi * double(j * k % n) / double(n));
    }
}
inline void transform3(std::vector<Complex>& mesh, const std::array<int, 3>& n, int sign)
{
    const size_t stride[3] = { size_t(n[1]) * size_t(n[2]), size_t(n[2]), 1 };
    for (int d = 0; d < 3; ++d)
    {
        const size_t         points = size_t(n[size_t(d)]);
        std::vector<Complex> line(points);
        for (size_t first = 0; first < mesh.size(); ++first)
        {
            if (first / stride[d] % size_t(n[size_t(d)])) continue;
            for (size_t k = 0; k < line.size(); ++k) line[k] = mesh[first + k * stride[d]];
            transform(line, sign);
            for (size_t k = 0; k < line.size(); ++k) mesh[first + k * stride[d]] = line[k];
        }
    }
}
// Cardinal B-spline of any order at x (0 to order), from its definition by truncated powers
inline double bspline(int order, double x)
{
    if (x <= 0.0 || x >= order) return 0.0;
    double sum = 0.0, binomial = 1.0, factorial = 1.0;
    for (int k = 1; k < order; ++k) factorial *= k;
    for (int k = 0; k <= order && x > k; ++k)
    {
        sum += (k % 2 ? -1.0 : 1.0) * binomial * std::pow(x - k, order - 1);
        binomial *= double(order - k) / (k + 1);
    }
    return sum / factorial;
}
// Smooth particle mesh Ewald in FP64. euler: the factors of Essmann et al., as in stock; otherwise the transform of the spline itself, as in the engine
inline Result mesh(const Matrix& h, const std::vector<Vec>& s, const std::vector<double>& q, double epsfac, double beta, const std::array<int, 3>& n, int order, bool euler)
{
    const Matrix         r = reciprocal(h);
    const double         v = volume(h);
    std::vector<Complex> grid(size_t(n[0]) * size_t(n[1]) * size_t(n[2]), 0.0);
    const auto           around = [&](size_t i, std::vector<int> (&at)[3], std::vector<double> (&w)[3], std::vector<double> (&d)[3]) {
        for (size_t c = 0; c < 3; ++c)
        {
            const double u = (s[i][c] - std::floor(s[i][c])) * n[c];
            const int    first = int(u);
            const double t = u - first;
            at[c].clear(), w[c].clear(), d[c].clear();
            for (int k = 0; k < order; ++k) // weight of point first + k: the spline around the charge, moved by the same distance for all charges
            {
                const double x = t + order - 1 - k;
                at[c].push_back((first + k) % n[c]);
                w[c].push_back(bspline(order, x));
                d[c].push_back(bspline(order - 1, x) - bspline(order - 1, x - 1.0));
            }
        }
    };
    std::vector<int>    at[3];
    std::vector<double> w[3], d[3];
    const auto          point = [&](int a, int b, int c) { return (size_t(a) * size_t(n[1]) + size_t(b)) * size_t(n[2]) + size_t(c); };
    for (size_t i = 0; i < s.size(); ++i)
    {
        around(i, at, w, d);
        for (size_t a = 0; a < size_t(order); ++a)
            for (size_t b = 0; b < size_t(order); ++b)
                for (size_t c = 0; c < size_t(order); ++c) grid[point(at[0][a], at[1][b], at[2][c])] += q[i] * w[0][a] * w[1][b] * w[2][c];
    }
    transform3(grid, n, -1);
    std::vector<double> factor[3];
    for (size_t c = 0; c < 3; ++c)
        for (int k = 0; k < n[c]; ++k)
        {
            if (euler)
            {
                Complex sum = 0.0;
                for (int j = 0; j + 1 < order; ++j) sum += bspline(order, j + 1.0) * std::polar(1.0, 2.0 * pi * k * j / n[c]);
                factor[c].push_back(1.0 / std::norm(sum));
            }
            else
            {
                const double x = pi * (2 * k < n[c] ? k : k - n[c]) / n[c];
                factor[c].push_back(k ? std::pow(x / std::sin(x), 2 * order) : 1.0);
            }
        }
    Result out;
    for (int a = 0; a < n[0]; ++a)
        for (int b = 0; b < n[1]; ++b)
            for (int c = 0; c < n[2]; ++c)
            {
                Complex& value = grid[point(a, b, c)];
                if (a + b + c == 0)
                {
                    value = 0.0;
                    continue;
                }
                const Vec    m  = combine(r, { double(2 * a < n[0] ? a : a - n[0]), double(2 * b < n[1] ? b : b - n[1]), double(2 * c <= n[2] ? c : c - n[2]) });
                const double m2 = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
                const double g  = epsfac / (pi * v) * std::exp(-pi * pi * m2 / (beta * beta)) / m2 * factor[0][size_t(a)] * factor[1][size_t(b)] * factor[2][size_t(c)];
                // Energy and virial from one half of the modes, as in stock and in the kernels: it makes a difference for the highest frequency of an even mesh
                if (2 * c <= n[2]) addMode(out, (c == 0 || 2 * c == n[2] ? 0.5 : 1.0) * g * std::norm(value), m, m2, beta);
                value *= g;
            }
    transform3(grid, n, 1);
    out.force.assign(s.size(), Vec{});
    for (size_t i = 0; i < s.size(); ++i)
    {
        around(i, at, w, d);
        Vec g{};
        for (size_t a = 0; a < size_t(order); ++a)
            for (size_t b = 0; b < size_t(order); ++b)
                for (size_t c = 0; c < size_t(order); ++c)
                {
                    const double u = std::real(grid[point(at[0][a], at[1][b], at[2][c])]);
                    g[0] += u * d[0][a] * w[1][b] * w[2][c], g[1] += u * w[0][a] * d[1][b] * w[2][c], g[2] += u * w[0][a] * w[1][b] * d[2][c];
                }
        const Vec f = combine(r, { -q[i] * g[0] * n[0], -q[i] * g[1] * n[1], -q[i] * g[2] * n[2] });
        out.force[i] = f;
    }
    return out;
}
// Forces of the pairs within rc, over all images
inline std::vector<Vec> pairs(const Matrix& h, const std::vector<Vec>& s, const std::vector<double>& q, double epsfac, double beta, double rc)
{
    std::vector<Vec> f(s.size(), Vec{});
    for (size_t i = 0; i < s.size(); ++i)
        for (size_t j = 0; j < i; ++j)
            for (int a = -1; a <= 1; ++a)
                for (int b = -1; b <= 1; ++b)
                    for (int c = -1; c <= 1; ++c)
                    {
                        Vec t{};
                        for (size_t d = 0; d < 3; ++d) t[d] = s[i][d] - s[j][d], t[d] -= std::rint(t[d]);
                        const Vec    x  = combine(h, { t[0] + a, t[1] + b, t[2] + c });
                        const double r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
                        if (r2 >= rc * rc) continue;
                        const double r = std::sqrt(r2), g = epsfac * q[i] * q[j] * (std::erfc(beta * r) / r + 2.0 * beta / std::sqrt(pi) * std::exp(-beta * beta * r2)) / r2;
                        for (size_t d = 0; d < 3; ++d) f[i][d] += g * x[d], f[j][d] -= g * x[d];
                    }
    return f;
}
// Root mean square of a - b, and of b
inline std::array<double, 3> difference(const std::vector<Vec>& a, const std::vector<Vec>& b)
{
    double e2 = 0.0, all = 0.0, most = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        for (size_t d = 0; d < 3; ++d)
        {
            const double e = a[i][d] - b[i][d];
            e2 += e * e, all += b[i][d] * b[i][d], most = std::max(most, std::fabs(e));
        }
    const double count = 3.0 * double(std::max<size_t>(1, a.size())), rms = std::sqrt(all / count);
    return { std::sqrt(e2 / count) / rms, most / rms, rms };
}
} // namespace reference

#endif
