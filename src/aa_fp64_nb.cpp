// LYRA: FP64 short-range pair kernel for the multi-step reference integrator (aa_fp64_md.py). CPU only, no engine code.
// Same formulas as nb_short_range() in aa_fp64_oracle.py, which stays the reference: the selftest compares the two.
//   Coulomb  f qi qj [erfc(b r)/r - erfc(b rc)/rc]   non-excluded pairs, r < rc
//   excluded -f qi qj erf(b r)/r                     excluded pairs, r < rc
//   LJ       c12 Phi12 - c6 Phi6, force switch rsw..rc
// Virial Xi_ab = -1/2 sum_pairs r_a F_b. Rectangular boxes, every distance by minimum image.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace
{
struct List
{
    std::vector<int64_t> start;
    std::vector<int32_t> j;
};

inline double image(double d, double L, double iL) { return d - L * std::nearbyint(d * iL); }
} // namespace

extern "C" {

// Verlet list of non-excluded pairs i<j with r < rlist. excl: CSR with, for each i, the excluded j > i in rising order.
void* nb64_list(int32_t n, const double* x, const double* L, double rlist, const int64_t* exStart, const int32_t* exJ)
{
    List* list = new List;
    const double iL[3] = { 1.0 / L[0], 1.0 / L[1], 1.0 / L[2] };
    int nc[3];
    for (int a = 0; a < 3; ++a)
    {
        nc[a] = std::max(1, std::min(64, int(L[a] / (0.5 * rlist))));
    }
    const int64_t        ncell = int64_t(nc[0]) * nc[1] * nc[2];
    std::vector<int32_t> cell(n), next(n);
    std::vector<int32_t> head(size_t(ncell), -1);
    for (int32_t i = n - 1; i >= 0; --i)
    {
        int64_t c = 0;
        for (int a = 0; a < 3; ++a)
        {
            double s = x[3 * i + a] * iL[a];
            s -= std::floor(s);
            c = c * nc[a] + std::min(nc[a] - 1, int(s * nc[a]));
        }
        cell[i] = int32_t(c);
        next[i] = head[size_t(c)];
        head[size_t(c)] = i;
    }
    // cells of half the list radius: +-2 neighbours cover it; with fewer than 5 cells take every cell once
    std::vector<int> off[3];
    for (int a = 0; a < 3; ++a)
    {
        const double edge = L[a] / nc[a];
        const int    k    = int(std::ceil(rlist / edge));
        if (2 * k + 1 >= nc[a])
        {
            for (int d = 0; d < nc[a]; ++d) { off[a].push_back(d); }
        }
        else
        {
            for (int d = -k; d <= k; ++d) { off[a].push_back(d); }
        }
    }
    const double rl2 = rlist * rlist;
    list->start.assign(size_t(n) + 1, 0);
    std::vector<int32_t> tmp;
    for (int32_t i = 0; i < n; ++i)
    {
        list->start[size_t(i)] = int64_t(list->j.size());
        const int c = cell[i], cz = c % nc[2], cy = (c / nc[2]) % nc[1], cx = c / (nc[2] * nc[1]);
        tmp.clear();
        for (int ox : off[0])
        {
            const int ax = (cx + ox + nc[0]) % nc[0];
            for (int oy : off[1])
            {
                const int ay = (cy + oy + nc[1]) % nc[1];
                for (int oz : off[2])
                {
                    const int az = (cz + oz + nc[2]) % nc[2];
                    for (int32_t j = head[size_t((int64_t(ax) * nc[1] + ay) * nc[2] + az)]; j >= 0; j = next[j])
                    {
                        if (j <= i) { continue; }
                        const double dx = image(x[3 * j] - x[3 * i], L[0], iL[0]);
                        const double dy = image(x[3 * j + 1] - x[3 * i + 1], L[1], iL[1]);
                        const double dz = image(x[3 * j + 2] - x[3 * i + 2], L[2], iL[2]);
                        if (dx * dx + dy * dy + dz * dz < rl2) { tmp.push_back(j); }
                    }
                }
            }
        }
        std::sort(tmp.begin(), tmp.end());
        for (int32_t j : tmp)
        {
            if (!std::binary_search(exJ + exStart[i], exJ + exStart[i + 1], j)) { list->j.push_back(j); }
        }
    }
    list->start[size_t(n)] = int64_t(list->j.size());
    return list;
}

int64_t nb64_list_size(const void* p) { return int64_t(static_cast<const List*>(p)->j.size()); }

void nb64_list_free(void* p) { delete static_cast<List*>(p); }

// f: 3 blocks of 3n (LJ, Coulomb, exclusion correction); E[3]; V[27]; cnt[2] = non-excluded pairs < rc, excluded pairs < rc.
// p[14] = rc beta sh fel rsw A6 B6 C6 A12 B12 C12 (rest unused). First atom range [i0, i1): lets the caller use threads.
void nb64_force(const void* lp, int32_t n, int32_t i0, int32_t i1, const double* x, const double* L, const double* p,
                const double* q, const int32_t* type, int32_t nt, const double* c6m, const double* c12m,
                const int64_t* exStart, const int32_t* exJ, double* f, double* E, double* V, int64_t* cnt)
{
    const List*  list = static_cast<const List*>(lp);
    const double rc = p[0], beta = p[1], sh = p[2], fel = p[3], rsw = p[4];
    const double A6 = p[5], B6 = p[6], C6 = p[7], A12 = p[8], B12 = p[9], C12 = p[10];
    const double rc2 = rc * rc, tb = 2.0 * beta / std::sqrt(M_PI);
    const double iL[3] = { 1.0 / L[0], 1.0 / L[1], 1.0 / L[2] };
    double *     fl = f, *fc = f + 3 * size_t(n), *fx = f + 6 * size_t(n);
    auto         virial = [](double* v, double g, const double* d) {
        for (int a = 0; a < 3; ++a)
        {
            for (int b = 0; b < 3; ++b) { v[3 * a + b] -= 0.5 * g * d[a] * d[b]; }
        }
    };
    for (int32_t i = i0; i < i1; ++i)
    {
        double fli[3] = { 0, 0, 0 }, fci[3] = { 0, 0, 0 };
        for (int64_t k = list->start[size_t(i)]; k < list->start[size_t(i) + 1]; ++k)
        {
            const int32_t j = list->j[size_t(k)];
            const double  d[3] = { image(x[3 * j] - x[3 * i], L[0], iL[0]),
                                   image(x[3 * j + 1] - x[3 * i + 1], L[1], iL[1]),
                                   image(x[3 * j + 2] - x[3 * i + 2], L[2], iL[2]) };
            const double  r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if (!(r2 < rc2)) { continue; }
            ++cnt[0];
            const double r = std::sqrt(r2), qq = fel * q[i] * q[j];
            if (qq != 0.0)
            {
                const double br = beta * r, ec = std::erfc(br), gs = tb * std::exp(-br * br);
                E[1] += qq * (ec / r - sh);
                const double g = qq * (ec / r + gs) / r2;
                for (int a = 0; a < 3; ++a)
                {
                    fci[a] -= g * d[a];
                    fc[3 * size_t(j) + a] += g * d[a];
                }
                virial(V + 9, g, d);
            }
            const double c6 = c6m[type[i] * nt + type[j]], c12 = c12m[type[i] * nt + type[j]];
            if (c6 != 0.0 || c12 != 0.0)
            {
                const double ri2 = 1.0 / r2, ri6 = ri2 * ri2 * ri2, ri12 = ri6 * ri6;
                double       v6 = ri6 - C6, v12 = ri12 - C12, f6 = 6.0 * ri6 / r, f12 = 12.0 * ri12 / r;
                const double s = r - rsw;
                if (s > 0.0)
                {
                    const double s2 = s * s, s3 = s2 * s;
                    v6 -= A6 / 3 * s3 + B6 / 4 * s3 * s;
                    v12 -= A12 / 3 * s3 + B12 / 4 * s3 * s;
                    f6 += A6 * s2 + B6 * s3;
                    f12 += A12 * s2 + B12 * s3;
                }
                E[0] += c12 * v12 - c6 * v6;
                const double g = (c12 * f12 - c6 * f6) / r;
                for (int a = 0; a < 3; ++a)
                {
                    fli[a] -= g * d[a];
                    fl[3 * size_t(j) + a] += g * d[a];
                }
                virial(V, g, d);
            }
        }
        for (int a = 0; a < 3; ++a)
        {
            fl[3 * size_t(i) + a] += fli[a];
            fc[3 * size_t(i) + a] += fci[a];
        }
        for (int64_t k = exStart[i]; k < exStart[i + 1]; ++k)
        {
            const int32_t j = exJ[k];
            const double  d[3] = { image(x[3 * j] - x[3 * i], L[0], iL[0]),
                                   image(x[3 * j + 1] - x[3 * i + 1], L[1], iL[1]),
                                   image(x[3 * j + 2] - x[3 * i + 2], L[2], iL[2]) };
            const double  r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if (!(r2 < rc2)) { continue; }
            ++cnt[1];
            const double r = std::sqrt(r2), qq = fel * q[i] * q[j], br = beta * r, ef = std::erf(br);
            E[2] -= qq * ef / r;
            const double g = qq * (tb * std::exp(-br * br) - ef / r) / r2;
            for (int a = 0; a < 3; ++a)
            {
                fx[3 * size_t(i) + a] -= g * d[a];
                fx[3 * size_t(j) + a] += g * d[a];
            }
            virial(V + 18, g, d);
        }
    }
}

} // extern "C"
