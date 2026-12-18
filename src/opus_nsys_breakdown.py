#!/usr/bin/env python3
"""Per-step decomposition of a GROMACS mdrun nsys timeline (.sqlite export). stdlib + numpy.

Run on the VM without copying the trace (stdin script, read-only sqlite):
  python3 -B src/astra_remote.py ssh 'python3 - /workspace/.../timeline.sqlite A' < src/opus_nsys_breakdown.py
Optional 3rd arg: substring identifying the per-step nonbonded kernel (default 'nbnxn_kernel_Elec').

Step k := the k-th nonbonded kernel (exactly one per MD step). Period k = [NB launch k, NB launch k+1)
on the CPU (API call start) and [NB start k, NB start k+1) on the GPU. A period holds the tail of
step k (waits, F reduction, update/constraints/KE/coupling of step k) plus the head of step k+1
(pair search if k+1 is an NS step, x H2D/x->nbat, NB launch). Periods are therefore grouped by
phase r = k mod nstpcouple, and those with k+1 an NS step are reported separately as '->NS'.

Caveat: nsys API tracing adds ~1-2 us per CUDA API call, so CPU periods here are inflated versus an
untraced run (use the GMX_CYCLE_ALL run for absolute wall time; use this for structure).
"""
import bisect
import json
import sqlite3
import sys
from collections import defaultdict

import numpy as np

CAD = {"A": dict(nstlist=25, nstp=10, nstt=10, nste=100), "B": dict(nstlist=50, nstp=5, nstt=10, nste=1000)}
COPY_KIND = {1: "H2D", 2: "D2H", 8: "D2D", 9: "H2H", 10: "P2P"}
SKIP_HEAD = 5


def short(name):
    n = name.split("(")[0]
    n = n.replace("void ", "").replace("gmx::", "")
    if n.startswith("cub::"):
        n = "cub::" + n.split("::")[-1].split("<")[0]
    return n[:60]


def merged(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return out


def busy_in(union, starts, a, b):
    i = max(bisect.bisect_right(starts, a) - 1, 0)
    tot = 0
    while i < len(union) and union[i][0] < b:
        s, e = union[i]
        if e > a:
            tot += min(e, b) - max(s, a)
        i += 1
    return tot


def main():
    db, system = sys.argv[1], sys.argv[2]
    pat = sys.argv[3] if len(sys.argv) > 3 else "nbnxn_kernel_Elec"
    c = CAD[system]
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
    S = dict(con.execute("select id, value from StringIds"))
    K = con.execute("select start, end, correlationId, demangledName from CUPTI_ACTIVITY_KIND_KERNEL "
                    "order by start").fetchall()
    R = con.execute("select start, end, correlationId, nameId from CUPTI_ACTIVITY_KIND_RUNTIME "
                    "order by start").fetchall()
    M = (con.execute("select start, end, bytes, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY order by start").fetchall()
         if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables else [])
    MS = (con.execute("select start, end, bytes from CUPTI_ACTIVITY_KIND_MEMSET order by start").fetchall()
          if "CUPTI_ACTIVITY_KIND_MEMSET" in tables else [])
    launch = {corr: s for s, _e, corr, _n in R}

    nb = [(s, corr) for s, _e, corr, n in K if pat in S[n] and "prune" not in S[n]]
    nsteps = len(nb)
    g0 = [s for s, _ in nb]
    c0 = [launch.get(corr) for _, corr in nb]
    if any(x is None for x in c0):
        raise SystemExit("missing runtime launch records for NB kernels")

    union = merged([(s, e) for s, e, _c, _n in K] + [(s, e) for s, e, _b, _k in M] + [(s, e) for s, e, _b in MS])
    ustarts = [u[0] for u in union]

    def group(k):
        if (k + 1) % c["nstlist"] == 0:
            return "->NS"
        return f"r{k % c['nstp']}"

    rows = defaultdict(lambda: defaultdict(list))
    ker = defaultdict(lambda: defaultdict(float))
    api = defaultdict(lambda: defaultdict(float))
    mem = defaultdict(lambda: defaultdict(float))
    valid = range(SKIP_HEAD, nsteps - 1)
    for k in valid:
        gk = group(k)
        a, b = g0[k], g0[k + 1]
        rows[gk]["cpu_period_us"].append((c0[k + 1] - c0[k]) / 1e3)
        rows[gk]["gpu_period_us"].append((b - a) / 1e3)
        rows[gk]["gpu_busy_us"].append(busy_in(union, ustarts, a, b) / 1e3)
    for s, e, _corr, n in K:
        p = bisect.bisect_right(g0, s) - 1
        if SKIP_HEAD <= p < nsteps - 1:
            ker[group(p)][short(S[n])] += (e - s) / 1e3
    for s, e, b, kind in M:
        p = bisect.bisect_right(g0, s) - 1
        if SKIP_HEAD <= p < nsteps - 1:
            kk = COPY_KIND.get(kind, str(kind))
            mem[group(p)][kk + "_n"] += 1
            mem[group(p)][kk + "_kB"] += b / 1024
            mem[group(p)][kk + "_us"] += (e - s) / 1e3
    for s, e, _corr, n in R:
        p = bisect.bisect_right(c0, s) - 1
        if SKIP_HEAD <= p < nsteps - 1:
            api[group(p)][S[n].split("_v")[0]] += (e - s) / 1e3

    order = [f"r{r}" for r in range(c["nstp"])] + ["->NS"]
    out = {"system": system, "nb_kernels": nsteps, "periods": len(valid), "groups": {}}
    allc = np.concatenate([rows[g]["cpu_period_us"] for g in order if g in rows])
    allb = np.concatenate([rows[g]["gpu_busy_us"] for g in order if g in rows])
    out["mean_cpu_period_us"] = float(allc.mean())
    out["mean_gpu_busy_us"] = float(allb.mean())
    print(f"# {system}: {nsteps} NB kernels, {len(valid)} periods; mean CPU period {allc.mean():.1f} us/step "
          f"(traced); GPU busy {allb.mean():.1f} us/step ({100 * allb.mean() / allc.mean():.0f}%)")
    print(f"{'group':>6s} {'n':>5s} {'cpu_mean':>9s} {'cpu_med':>8s} {'gpu_busy':>8s} {'sync_wait':>9s} "
          f"{'launch':>7s} {'D2H n/kB':>12s} {'H2D n/kB':>12s}  top kernels (us/period)")
    for g in order:
        if g not in rows:
            continue
        n = len(rows[g]["cpu_period_us"])
        cp = np.array(rows[g]["cpu_period_us"])
        gb = np.array(rows[g]["gpu_busy_us"])
        sync = (api[g].get("cudaEventSynchronize", 0) + api[g].get("cudaStreamSynchronize", 0)) / n
        lau = api[g].get("cudaLaunchKernel", 0) / n
        d2h = f"{mem[g].get('D2H_n', 0) / n:.1f}/{mem[g].get('D2H_kB', 0) / n:.0f}"
        h2d = f"{mem[g].get('H2D_n', 0) / n:.1f}/{mem[g].get('H2D_kB', 0) / n:.0f}"
        topk = sorted(ker[g].items(), key=lambda kv: -kv[1])[:5]
        tk = ", ".join(f"{k.split('<')[0][-26:]}={v / n:.1f}" for k, v in topk)
        print(f"{g:>6s} {n:5d} {cp.mean():9.1f} {np.median(cp):8.1f} {gb.mean():8.1f} {sync:9.1f} {lau:7.1f} "
              f"{d2h:>12s} {h2d:>12s}  {tk}")
        out["groups"][g] = {"n": n, "cpu_period_mean_us": float(cp.mean()), "cpu_period_median_us": float(np.median(cp)),
                            "gpu_busy_mean_us": float(gb.mean()), "sync_wait_us": sync, "launch_api_us": lau,
                            "kernels_us": {k: v / n for k, v in ker[g].items()},
                            "memcpy": {k: v / n for k, v in mem[g].items()},
                            "api_us": {k: v / n for k, v in sorted(api[g].items(), key=lambda kv: -kv[1])[:8]}}
    tot_k = defaultdict(float)
    for g in ker:
        for k, v in ker[g].items():
            tot_k[k] += v
    out["kernel_us_per_step"] = {k: v / len(valid) for k, v in sorted(tot_k.items(), key=lambda kv: -kv[1])}
    print("kernel us/step: " + ", ".join(f"{k.split('<')[0][-30:]}={v:.2f}" for k, v in list(out["kernel_us_per_step"].items())[:9]))
    print("JSON " + json.dumps(out))


if __name__ == "__main__":
    main()
