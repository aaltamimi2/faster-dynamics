// AA-v3: tables of the CMAP correction (KIRA). Host only, FP64 inside, FP32 at the same places as grompp.
//
// A table has kCmapGrid x kCmapGrid points, 15 degrees apart from -180 on, first index phi, second psi. grompp keeps four numbers per point:
// V, dV/dphi, dV/dpsi and d2V/dphi dpsi, all per degree. The derivatives come from natural cubic splines over two periods. Inside a cell
// V is the bicubic polynomial through the four corners; its 16 coefficients are what the kernel reads (AaCmapCell).
#ifndef GMX5X_AA_V3_CMAP_TABLES_HPP
#define GMX5X_AA_V3_CMAP_TABLES_HPP

#include "aa_v3_types.hpp"

#include <array>
#include <vector>

namespace gmx5x
{
namespace aa
{
namespace v3
{

using AaCmapPoint = std::array<float, 4>; // V, dV/dphi, dV/dpsi, d2V/dphi dpsi

// Second derivatives of the natural cubic spline through y[0 .. n - 1] (grompp's spline1d).
inline void aaSplineSecond(double dx, const std::vector<double>& y, std::vector<double>& y2)
{
    const int           n = int(y.size());
    std::vector<double> u(n, 0.0);
    y2.assign(n, 0.0);
    for (int i = 1; i < n - 1; ++i)
    {
        const double p = 0.5 * y2[i - 1] + 2.0;
        const double q = (y[i + 1] - 2.0 * y[i] + y[i - 1]) / dx;
        y2[i]          = -0.5 / p;
        u[i]           = (3.0 * q / dx - 0.5 * u[i - 1]) / p;
    }
    y2[n - 1] = 0.0;
    for (int i = n - 2; i >= 0; --i) y2[i] = y2[i] * y2[i + 1] + u[i];
}

// Value and slope of that spline at grid point i.
inline void aaSplineAt(double dx, const std::vector<double>& y, const std::vector<double>& y2, int i, double& value, double& slope)
{
    value = y[i];
    slope = (y[i + 1] - y[i]) / dx - dx * (y2[i] / 3.0 + y2[i + 1] / 6.0);
}

// The points of one table from its values, as grompp's fillCmapGrids makes them.
inline std::vector<AaCmapPoint> aaCmapPoints(const std::vector<float>& value)
{
    constexpr int    n = kCmapGrid, wide = 2 * n, half = n / 2;
    constexpr double dx = 360.0 / n;
    // the table twice in both directions, shifted by half a period, so that the natural ends of the splines lie far away
    std::vector<std::vector<double>> row(wide, std::vector<double>(wide)), row2(wide);
    for (int i = 0; i < wide; ++i)
    {
        for (int j = 0; j < wide; ++j) row[i][j] = value[size_t((i + half) % n) * n + (j + half) % n];
        aaSplineSecond(dx, row[i], row2[i]);
    }
    std::vector<AaCmapPoint> out(size_t(n) * n);
    std::vector<double>      along(wide), slope(wide), second;
    for (int q = 0; q < n; ++q)
    {
        for (int k = 0; k < wide; ++k) aaSplineAt(dx, row[k], row2[k], q + half, along[k], slope[k]);
        std::vector<double> alongSecond, slopeSecond;
        aaSplineSecond(dx, along, alongSecond);
        aaSplineSecond(dx, slope, slopeSecond);
        for (int p = 0; p < n; ++p)
        {
            double v, dPhi, dPsi, cross;
            aaSplineAt(dx, along, alongSecond, p + half, v, dPhi);
            aaSplineAt(dx, slope, slopeSecond, p + half, dPsi, cross);
            out[size_t(p) * n + q] = { value[size_t(p) * n + q], float(dPhi), float(dPsi), float(cross) };
        }
    }
    return out;
}

// Appends the cells of one table.
inline void aaAppendCmapCells(const std::vector<AaCmapPoint>& point, std::vector<AaCmapCell>& cells)
{
    constexpr int    n  = kCmapGrid;
    constexpr double dx = 360.0 / n;
    // cubic a + b x + c x^2 + d x^3 with values f0, f1 and slopes d0, d1 at x = 0 and 1
    const auto cubic = [](double f0, double f1, double d0, double d1) {
        return std::array<double, 4>{ f0, d0, 3.0 * (f1 - f0) - 2.0 * d0 - d1, 2.0 * (f0 - f1) + d0 + d1 };
    };
    for (int p = 0; p < n; ++p)
    {
        for (int q = 0; q < n; ++q)
        {
            // along psi at the two ends in phi: V, and dV/dphi times the width of a cell
            std::array<double, 4> v[2], d[2];
            for (int e = 0; e < 2; ++e)
            {
                const AaCmapPoint& a = point[size_t((p + e) % n) * n + q];
                const AaCmapPoint& b = point[size_t((p + e) % n) * n + (q + 1) % n];
                v[e]                 = cubic(a[0], b[0], double(a[2]) * dx, double(b[2]) * dx);
                d[e] = cubic(double(a[1]) * dx, double(b[1]) * dx, double(a[3]) * dx * dx, double(b[3]) * dx * dx);
            }
            AaCmapCell cell;
            for (int k = 0; k < 4; ++k)
            {
                const std::array<double, 4> c = cubic(v[0][k], v[1][k], d[0][k], d[1][k]);
                for (int m = 0; m < 4; ++m) cell.c[4 * m + k] = float(c[m]);
            }
            cells.push_back(cell);
        }
    }
}

} // namespace v3
} // namespace aa
} // namespace gmx5x

#endif // GMX5X_AA_V3_CMAP_TABLES_HPP
