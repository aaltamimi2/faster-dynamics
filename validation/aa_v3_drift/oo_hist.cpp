// Histogram of the distances between n points in a rectangular periodic box, every pair once; cells of at least rmax, coordinates in [0, L). Used by thermo.py, which falls back to a k-d tree without this library.
// g++ -O3 -march=native -shared -fPIC -o oo_hist.so oo_hist.cpp
#include <cmath>
#include <vector>
extern "C" int oo_hist(const double* x, int n, const double* L, double rmax, int bins, const double* edge, long long* h) {
    int c[3]; for (int d = 0; d < 3; d++) { c[d] = int(L[d] / rmax); if (c[d] < 3) return 1; } const int nc = c[0] * c[1] * c[2];
    std::vector<int> cell(n), first(nc + 1, 0), put; std::vector<double> X(n), Y(n), Z(n), r2(n);
    for (int i = 0; i < n; i++) { int k[3]; for (int d = 0; d < 3; d++) { k[d] = int(x[3 * i + d] / L[d] * c[d]); if (k[d] < 0 || k[d] >= c[d]) { if (k[d] == c[d]) k[d]--; else return 2; } } cell[i] = (k[0] * c[1] + k[1]) * c[2] + k[2]; first[cell[i] + 1]++; }
    for (int k = 0; k < nc; k++) first[k + 1] += first[k]; put.assign(first.begin(), first.end() - 1); for (int i = 0; i < n; i++) { const int p = put[cell[i]]++; X[p] = x[3 * i]; Y[p] = x[3 * i + 1]; Z[p] = x[3 * i + 2]; }
    const double lim = rmax * rmax, w = bins / rmax;
    for (int a = 0; a < c[0]; a++) for (int b = 0; b < c[1]; b++) for (int e = 0; e < c[2]; e++) { const int A = (a * c[1] + b) * c[2] + e;
        for (int q = 13; q < 27; q++) { const int p[3] = {a + q / 9 - 1, b + q / 3 % 3 - 1, e + q % 3 - 1}; double s[3]; int m[3]; for (int d = 0; d < 3; d++) { m[d] = (p[d] + c[d]) % c[d]; s[d] = p[d] < 0 ? -L[d] : p[d] >= c[d] ? L[d] : 0.0; } const int B = (m[0] * c[1] + m[1]) * c[2] + m[2];
            for (int i = first[A]; i < first[A + 1]; i++) { const int j0 = q == 13 ? i + 1 : first[B], j1 = first[B + 1], k = j1 - j0; const double xi = X[i] - s[0], yi = Y[i] - s[1], zi = Z[i] - s[2]; const double *P = &X[j0], *Q = &Y[j0], *R = &Z[j0]; double* o = r2.data();
#pragma GCC ivdep
                for (int j = 0; j < k; j++) { const double u = P[j] - xi, v = Q[j] - yi, t = R[j] - zi; o[j] = u * u + v * v + t * t; }
                for (int j = 0; j < k; j++) if (o[j] < lim) { const double r = std::sqrt(o[j]); int g = int(r * w); if (g >= bins) g = bins - 1; if (r < edge[g]) g--; else if (g + 1 < bins && r >= edge[g + 1]) g++; h[g]++; } } } }
    return 0; }
