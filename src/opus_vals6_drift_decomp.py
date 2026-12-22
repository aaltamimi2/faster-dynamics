#!/usr/bin/env python3
"""OPUS S3-6-OPUS-VALS6-PHYSICS: decomposition of the VAL-S6 conserved-energy drift.

Offline, read-only, CPU only. Reads the VAL-S6 evidence tree (energy xvg files,
checkpoint dumps, mdrun logs, receipts) and writes one path-free JSON.

Bookkeeping model, taken from GROMACS coupling.cpp (C-rescale, main 05a553da8a):
at every nstpcouple step
    ln mu_d = -f_d (P0 - P_c(d)) / 3 + noise_d,   f_d = beta_d * nstpcouple * dt / tau_p
    baros_integral -= 2 * sum_d (mu_d - 1) * Xi_dd   (Xi = force + constraint virial)
The velocity rescale v -> v / mu is not booked either. It is real energy: its leading part
-2 <K> sum ln mu is bounded, and the rest goes into the thermostat heat flow, which is measured
separately. The conserved slope is barostat-integral rate + thermostat rate (+ Etot trend). In a
stationary run the expected
barostat-integral rate is therefore
    R = -(2 / (3 tau_p)) * sum_c beta_c cov(P_c, Xi_c) - (1 / dt_p) * sum_d var(ln mu_d) <Xi_dd>
with channels c = xy: ((Pxx+Pyy)/2, Xixx+Xiyy) and z: (Pzz, Xizz) for semiisotropic
coupling, or iso: (P, trace Xi) for isotropic coupling.

Usage:
  CUDA_VISIBLE_DEVICES="" python3 -I src/opus_vals6_drift_decomp.py <val_s6_root> <out.json> [<staged_systems_dir>]
The optional third argument is the extracted systems/ directory of the staged 13-nm inputs;
only reference_1us/prod.log and reference_1us/prod_energy.xvg are read from it.
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

BOLTZ = 0.0083144626181532  # kJ/mol/K, GROMACS c_boltz
PRESFAC = 16.6054           # bar nm^3 mol / kJ, GROMACS c_presfac


def read_xvg(path):
    legends, rows = [], []
    with open(path) as fh:
        for ln in fh:
            if ln.startswith("@"):
                m = re.match(r'@ s(\d+) legend "(.*)"', ln)
                if m:
                    legends.append(m.group(2))
            elif ln.startswith("#") or not ln.strip():
                continue
            else:
                rows.append(ln.split())
    a = np.array(rows, dtype=float)
    cols = {"time": a[:, 0]}
    for i, name in enumerate(legends):
        cols[name] = a[:, i + 1]
    return cols


def log_params(path):
    txt = Path(path).read_text(errors="replace")
    head = txt[: txt.find("Started mdrun")] if "Started mdrun" in txt else txt
    p = {}
    for key in ("dt", "nstpcouple", "nsttcouple", "tau-p", "pcoupltype", "pcoupl", "tcoupl",
                "nstcalcenergy", "nstenergy", "nstlist"):
        m = re.search(r"^\s+%s\s+=\s+(\S+)" % re.escape(key), head, re.M)
        if m:
            p[key] = m.group(1)
    m = re.search(r"compressibility \(3x3\):\s*\n(.*\n.*\n.*\n)", head)
    if m:
        rows = re.findall(r"=\{\s*([-\d.eE+]+),\s*([-\d.eE+]+),\s*([-\d.eE+]+)\}", m.group(1))
        p["compress"] = [float(rows[i][i]) for i in range(3)]
    m = re.search(r"^\s+ref-t:\s+(.*)$", head, re.M)
    if m:
        p["ref_t"] = [float(x) for x in m.group(1).split()]
    for k in ("dt", "tau-p"):
        if k in p:
            p[k] = float(p[k])
    for k in ("nstpcouple", "nsttcouple", "nstcalcenergy", "nstenergy", "nstlist"):
        if k in p:
            p[k] = int(p[k])
    p["list_lines"] = [ln.strip() for ln in
                       re.findall(r"^\s+(?:outer list: |inner list: )?updated every.*$", txt, re.M)][:4]
    m = re.search(r"average pressure is off by at most ([\d.]+) bar", txt)
    p["pressure_off_by_at_most_bar"] = float(m.group(1)) if m else None
    m = re.search(r"GMX5X_NATIVE active (.*)$", txt, re.M)
    p["native_receipt"] = m.group(1).strip() if m else None
    m = re.search(r"Conserved energy drift:?\s+([-\d.eE+]+) kJ/mol/ps per atom", txt)
    p["gmx_printed_drift_kj_mol_ps_atom"] = float(m.group(1)) if m else None
    return p


def ols(t, y):
    """OLS slope with an AR(1)-corrected standard error."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    tc = t - t.mean()
    b = float((tc * (y - y.mean())).sum() / (tc * tc).sum())
    r = y - y.mean() - b * tc
    n = len(t)
    rho = float(np.corrcoef(r[:-1], r[1:])[0, 1]) if n > 3 and r.std() > 0 else 0.0
    rho = min(max(rho, 0.0), 0.999)
    neff = max(3.0, n * (1 - rho) / (1 + rho))
    s2 = float((r * r).sum() / max(1, n - 2))
    se = math.sqrt(s2 / (tc * tc).sum() * n / neff)
    return b, se, float(r.std()), rho


def block_se(fn, idx_blocks):
    vals = [fn(b) for b in idx_blocks]
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if len(vals) < 3:
        return None
    return float(np.std(vals, ddof=1) / math.sqrt(len(vals)))


def tpr_dir(root, tpr_id, prefer=""):
    order = [s for s in (prefer + "/tprs" if prefer else "", "tprs", "m5r/tprs", "m6r/tprs", "m1r/tprs") if s]
    for sub in order:
        d = root / sub / tpr_id
        if d.is_dir():
            return d
    return None


def load_leg(root, legdir):
    rc = json.loads((legdir / "receipt.json").read_text())
    segs = [s["base"] for s in rc["segments"]]
    data, jumps = None, []
    for base in segs:
        f = legdir / ("%s.energy.xvg" % base)
        if not f.exists():
            continue
        x = read_xvg(f)
        if data is None:
            data = x
            continue
        tb = data["time"][-1]
        dup = np.where(np.isclose(x["time"], tb))[0]
        if len(dup):
            j = int(dup[0])
            jumps.append({"t_ps": float(tb),
                          "conserved_jump": float(x["Conserved En."][j] - data["Conserved En."][-1]),
                          "total_jump": float(x["Total Energy"][j] - data["Total Energy"][-1])})
        keep = x["time"] > tb + 1e-9
        for k in data:
            if k in x:
                data[k] = np.concatenate([data[k], x[k][keep]])
    logf = legdir / ("%s.log" % segs[0])
    prm = log_params(logf)
    tid = rc.get("tpr", {}).get("tpr_id")
    natoms = None
    rel = legdir.relative_to(root).parts
    td = tpr_dir(root, tid, rel[0] if rel[0] in ("m1r", "m5r", "m6r") else "") if tid else None
    if td and (td / "tpr.json").exists():
        f = json.loads((td / "tpr.json").read_text()).get("fields", {})
        natoms = int(f["natoms"]) if f.get("natoms") else None
    cpts = [{"t_ps": c["t"], "baros": c.get("baros_integral"),
             "therm_sum": (float(sum(c["therm_integral"])) if c.get("therm_integral") else None)}
            for c in rc.get("cpt", []) if c.get("parsed")]
    return {"receipt": rc, "data": data, "jumps": jumps, "params": prm, "natoms": natoms,
            "cpts": cpts, "segments": segs, "tpr_id": tid}


def channels(d, semi):
    if semi:
        return {"xy": (0.5 * (d["Pres-XX"] + d["Pres-YY"]), d["Vir-XX"] + d["Vir-YY"]),
                "z": (d["Pres-ZZ"], d["Vir-ZZ"])}
    return {"iso": ((d["Pres-XX"] + d["Pres-YY"] + d["Pres-ZZ"]) / 3.0,
                    d["Vir-XX"] + d["Vir-YY"] + d["Vir-ZZ"])}


def predict_baros(d, sel, prm):
    """Expected barostat-integral rate (kJ/mol/ps) from the sampled P/virial frames."""
    semi = prm.get("pcoupltype", "").lower().startswith("semi")
    beta = prm["compress"]
    tau = prm["tau-p"]
    dtp = prm["nstpcouple"] * prm["dt"]
    kT = BOLTZ * prm["ref_t"][0]
    vol = float(np.mean(d["Volume"][sel]))
    ch = channels({k: v[sel] for k, v in d.items() if k.startswith(("Pres-", "Vir-"))}, semi)
    out = {"semi": semi, "beta": beta[0] if not semi else [beta[0], beta[2]], "tau_p": tau,
           "dt_p_ps": dtp, "volume_nm3": vol, "n_frames": int(sel.sum())}
    rcov = 0.0
    parts = {}
    for name, (pc, xc) in ch.items():
        b = beta[2] if name == "z" else beta[0]
        c = float(np.cov(pc, xc)[0, 1])
        parts[name] = {"cov_P_Xi": c, "var_P": float(np.var(pc, ddof=1)),
                       "rate_kj_mol_ps": -(2.0 / (3.0 * tau)) * b * c}
        rcov += parts[name]["rate_kj_mol_ps"]
    # mean term: var(ln mu_d) * <Xi_dd> per event (noise + deterministic part)
    xi = {k: float(np.mean(d["Vir-%s" % k][sel])) for k in ("XX", "YY", "ZZ")}
    if semi:
        fx = beta[0] * dtp / tau
        fz = beta[2] * dtp / tau
        vx = kT * fx * PRESFAC / (3 * vol) + (fx / 3) ** 2 * parts["xy"]["var_P"]
        vz = 2 * kT * fz * PRESFAC / (3 * vol) + (fz / 3) ** 2 * parts["z"]["var_P"]
        mean_event = vx * (xi["XX"] + xi["YY"]) + vz * xi["ZZ"]
    else:
        f = beta[0] * dtp / tau
        v = 2 * kT * f * PRESFAC / (9 * vol) + (f / 3) ** 2 * parts["iso"]["var_P"]
        mean_event = v * (xi["XX"] + xi["YY"] + xi["ZZ"])
    rmean = -mean_event / dtp
    out.update({"channels": parts, "rate_cov_kj_mol_ps": rcov, "rate_mean_kj_mol_ps": rmean,
                "rate_pred_kj_mol_ps": rcov + rmean})
    idx = np.where(sel)[0]
    blocks = np.array_split(idx, 10)

    def fn(bidx):
        if len(bidx) < 5:
            return None
        s = np.zeros(len(sel), bool)
        s[bidx] = True
        r = 0.0
        for name, (pc, xc) in channels({k: v[s] for k, v in d.items() if k.startswith(("Pres-", "Vir-"))}, semi).items():
            b = beta[2] if name == "z" else beta[0]
            r += -(2.0 / (3.0 * tau)) * b * float(np.cov(pc, xc)[0, 1])
        return r
    out["rate_cov_block_se"] = block_se(fn, blocks)
    return out


def reconstruct_dense(d, prm):
    """Per-event barostat bookkeeping when every coupling step is an energy frame."""
    if prm.get("nstenergy") != prm.get("nstpcouple"):
        return None
    res = {}
    for pairing in ("box_is_pre_scaling", "box_is_post_scaling"):
        acc = 0.0
        n = len(d["time"]) - 1
        for k in ("X", "Y", "Z"):
            box = d["Box-%s" % k]
            mu = box[1:] / box[:-1]
            vir = d["Vir-%s%s" % (k, k)][:-1] if pairing == "box_is_pre_scaling" else d["Vir-%s%s" % (k, k)][1:]
            acc += float(np.sum(-2.0 * (mu - 1.0) * vir))
        res[pairing] = acc
    res["n_events"] = n
    # empirical split for the pre-scaling pairing
    lnmu = {k: np.log(d["Box-%s" % k][1:] / d["Box-%s" % k][:-1]) for k in ("X", "Y", "Z")}
    vir = {k: d["Vir-%s%s" % (k, k)][:-1] for k in ("X", "Y", "Z")}
    cov_part = sum(float(np.cov(lnmu[k], vir[k])[0, 1]) for k in lnmu) * -2.0 * n
    mean_part = sum(float(np.mean(lnmu[k]) * np.mean(vir[k])) for k in lnmu) * -2.0 * n
    second = sum(float(np.mean(lnmu[k] ** 2) * np.mean(vir[k])) for k in lnmu) * -1.0 * n
    res["split_pre"] = {"cov_term": cov_part, "mean_lnmu_term": mean_part, "second_order_term": second}
    res["sd_lnmu"] = {k: float(np.std(v)) for k, v in lnmu.items()}
    return res


def window_stats(d, sel):
    out = {}
    for k in ("Box-X", "Box-Z", "Volume", "LJ (SR)", "Potential", "Pressure", "Temperature",
              "Kinetic En.", "Pres-ZZ"):
        if k in d:
            out[k] = float(np.mean(d[k][sel]))
    if "Pres-XX" in d:
        out["Pxy_avg"] = float(np.mean(0.5 * (d["Pres-XX"][sel] + d["Pres-YY"][sel])))
    if "Box-X" in d and "Box-Y" in d:
        out["Area-XY"] = float(np.mean(d["Box-X"][sel] * d["Box-Y"][sel]))
    return out


def analyse(root, legdir):
    L = load_leg(root, legdir)
    rc, d, prm, N = L["receipt"], L["data"], L["params"], L["natoms"]
    if d is None or "Total Energy" not in d:
        return None
    if "Conserved En." not in d:  # NVE: GROMACS prints no separate conserved term
        d["Conserved En."] = d["Total Energy"].copy()
    mx = rc.get("matrix", {}) or {}
    fit_from = float(mx.get("fit_from_ns") or 0.0) * 1000.0
    t = d["time"]
    sel = t >= fit_from - 1e-9
    res = {"leg": rc["leg_id"], "module": rc.get("module"), "system": rc.get("system"),
           "arm": rc.get("arm"), "engine": rc.get("kind"), "ensemble": mx.get("ensemble"),
           "natoms": N, "t_end_ps": float(t[-1]), "fit_from_ps": fit_from,
           "params": {k: prm.get(k) for k in ("dt", "nstpcouple", "nsttcouple", "tau-p", "pcoupltype",
                                               "pcoupl", "tcoupl", "compress", "ref_t", "nstenergy", "nstlist")},
           "pressure_off_by_at_most_bar": prm.get("pressure_off_by_at_most_bar"),
           "native_receipt": prm.get("native_receipt"),
           "gmx_printed_drift_first_segment": prm.get("gmx_printed_drift_kj_mol_ps_atom"),
           "segment_jumps": L["jumps"], "cpts": L["cpts"]}
    b, se, rms, rho = ols(t[sel], d["Conserved En."][sel])
    bt, set_, _, _ = ols(t[sel], d["Total Energy"][sel])
    res["conserved_slope_kj_mol_ns"] = b * 1000
    res["conserved_slope_se"] = se * 1000
    res["conserved_resid_rms"] = rms
    res["conserved_resid_lag1"] = rho
    res["total_slope_kj_mol_ns"] = bt * 1000
    res["total_slope_se"] = set_ * 1000
    if N:
        res["conserved_slope_per_atom"] = b * 1000 / N
        res["conserved_slope_per_atom_se"] = se * 1000 / N
    q = (rc.get("quick_drift") or {}).get("Conserved En.", {})
    res["vera_quick_slope_per_bead"] = q.get("slope_kj_mol_ns_bead")
    # integral rates between checkpoints (first interval starts at t=0 with zero integrals)
    rates = []
    prev = {"t_ps": 0.0, "baros": 0.0, "therm_sum": 0.0}
    for c in L["cpts"]:
        r = {"t0_ps": prev["t_ps"], "t1_ps": c["t_ps"]}
        dtn = (c["t_ps"] - prev["t_ps"]) / 1000.0
        if c["baros"] is not None and prev["baros"] is not None:
            r["baros_rate_kj_mol_ns"] = (c["baros"] - prev["baros"]) / dtn
        if c["therm_sum"] is not None and prev["therm_sum"] is not None:
            r["therm_rate_kj_mol_ns"] = (c["therm_sum"] - prev["therm_sum"]) / dtn
        s = (t >= prev["t_ps"] - 1e-9) & (t <= c["t_ps"] + 1e-9)
        if s.sum() > 3:
            r["conserved_slope_kj_mol_ns"] = ols(t[s], d["Conserved En."][s])[0] * 1000
            r["total_slope_kj_mol_ns"] = ols(t[s], d["Total Energy"][s])[0] * 1000
        rates.append(r)
        prev = c
    res["intervals"] = rates
    if mx.get("ensemble") == "NPT" or prm.get("pcoupl", "").lower() == "c-rescale":
        late = [r for r in rates if r["t0_ps"] >= fit_from - 1e-9 and "baros_rate_kj_mol_ns" in r]
        if late:
            w = np.array([r["t1_ps"] - r["t0_ps"] for r in late])
            res["baros_rate_meas_kj_mol_ns"] = float(np.sum(w * [r["baros_rate_kj_mol_ns"] for r in late]) / w.sum())
            res["therm_rate_meas_kj_mol_ns"] = float(np.sum(w * [r["therm_rate_kj_mol_ns"] for r in late]) / w.sum())
            res["integral_window_ps"] = [late[0]["t0_ps"], late[-1]["t1_ps"]]
            s = (t >= late[0]["t0_ps"] - 1e-9) & (t <= late[-1]["t1_ps"] + 1e-9)
        else:
            s = sel
        pred = predict_baros(d, s, prm)
        res["baros_pred"] = pred
        if "baros_rate_meas_kj_mol_ns" in res:
            res["baros_meas_over_pred"] = res["baros_rate_meas_kj_mol_ns"] / (pred["rate_pred_kj_mol_ps"] * 1000)
            cs = ols(t[s], d["Conserved En."][s])[0] * 1000
            res["conserved_slope_integral_window"] = cs
            res["md_drift_kj_mol_ns"] = cs - res["baros_rate_meas_kj_mol_ns"]
            if N:
                res["md_drift_per_atom"] = res["md_drift_kj_mol_ns"] / N
        res["dense_reconstruction"] = reconstruct_dense(d, prm)
    res["window_means"] = window_stats(d, sel)
    tw = {}
    for a, b2 in ((0, 2), (2, 5), (5, 10), (2, 10), (10, 20), (2, 20)):
        s2 = (t >= a * 1000 - 1e-9) & (t <= b2 * 1000 + 1e-9)
        if s2.sum() > 5 and t[-1] >= b2 * 1000 - 1e-6:
            tw["%d-%d" % (a, b2)] = window_stats(d, s2)
    res["time_window_means"] = tw
    return res


def reference_chunks(sysdir, leg_xvg=None):
    """Stock reference: per-chunk list state (from the appended log) and per-chunk means."""
    log = (sysdir / "reference_1us" / "prod.log").read_text(errors="replace")
    blocks = re.split(r"Started mdrun on rank 0", log)
    states = []
    for blk in blocks[:-1]:
        inner = re.findall(r"inner list: updated every\s+(\d+) steps, buffer ([\d.]+) nm, rlist ([\d.]+) nm", blk)
        outer = re.findall(r"outer list: updated every\s+(\d+) steps, buffer ([\d.]+) nm, rlist ([\d.]+) nm", blk)
        poff = re.findall(r"off by at most ([\d.]+) bar", blk)
        if inner:
            states.append({"inner_buffer_nm": float(inner[0][1]), "inner_rlist_nm": float(inner[0][2]),
                           "outer_rlist_nm": float(outer[0][2]) if outer else None,
                           "pressure_off_by_at_most_bar": float(poff[-1]) if poff else None})
    x = read_xvg(sysdir / "reference_1us" / "prod_energy.xvg")
    nch = len(states)
    t = x["time"]
    span = t[-1] / max(1, nch)
    out = []
    for k, st in enumerate(states):
        s = (t >= k * span - 1e-6) & (t <= (k + 1) * span + 1e-6)
        row = dict(st)
        row["t0_ns"] = k * span / 1000.0
        row["t1_ns"] = (k + 1) * span / 1000.0
        row["broken"] = st["inner_buffer_nm"] < 0.01
        for key in ("Potential", "Temperature", "Pressure", "Box-X", "Box-Z"):
            if key in x:
                row[key] = float(np.mean(x[key][s]))
        if "Box-X" in x and "Box-Y" in x:
            row["Area-XY"] = float(np.mean(x["Box-X"][s] * x["Box-Y"][s]))
        out.append(row)
    res = {"n_chunks": nch, "chunks": out}
    if leg_xvg is not None:
        y = read_xvg(leg_xvg)
        ty = y["time"]
        nat = []
        for k in range(nch):
            s = (ty >= k * span - 1e-6) & (ty <= (k + 1) * span + 1e-6)
            r = {"t0_ns": k * span / 1000.0}
            for key in ("Potential", "Temperature", "Pressure", "Box-X", "Box-Z", "LJ (SR)"):
                if key in y:
                    r[key] = float(np.mean(y[key][s]))
            r["Area-XY"] = float(np.mean(y["Box-X"][s] * y["Box-Y"][s]))
            nat.append(r)
        res["native_chunks"] = nat
    return res


def quarter_slopes(t, y, t0):
    idx = np.where(t >= t0)[0]
    q = len(idx) // 4
    return [float(np.polyfit(t[idx[k * q:(k + 1) * q]], y[idx[k * q:(k + 1) * q]], 1)[0] * 1000.0)
            for k in range(4)]


def extras(root, sysroot=None):
    """Side analyses quoted in the S3-6 report (all slopes in kJ/mol/ns, whole box)."""
    ex = {}
    m5 = root / "m5r" / "legs"
    nve = {}
    for sysn in ("A1", "A2"):
        rows = {}
        for dtfs in (20, 10, 5):
            x = read_xvg(m5 / ("isolate.%s.D01.NVE.%dfs.F" % (sysn, dtfs)) / "seg1.energy.xvg")
            t, e = x["time"], x["Total Energy"]
            s = t >= 20.0
            qs = quarter_slopes(t, e, 20.0)
            ck = [k for k in x if k.startswith("Constr")]
            rows[str(dtfs)] = {"slope": float(np.polyfit(t[s], e[s], 1)[0] * 1000.0),
                               "quarter_slopes": qs, "quarter_mean": float(np.mean(qs)),
                               "quarter_se": float(np.std(qs, ddof=1) / 2.0),
                               "constr_rmsd_mean": float(np.mean(x[ck[0]][s])) if ck else None,
                               "temperature_first_last_1ps": [float(x["Temperature"][s][:50].mean()),
                                                              float(x["Temperature"][s][-50:].mean())]}
        rows["ratio_20_over_10"] = rows["20"]["slope"] / rows["10"]["slope"]
        rows["ratio_10_over_5"] = rows["10"]["slope"] / rows["5"]["slope"]
        nve[sysn] = rows
    ex["nve_dt_scaling"] = nve
    dec = {}
    for leg in ("isolate.A1.D01.NPT.20fs.F", "isolate.A2.D01.NPT.20fs.F",
                "isolate.A1.D01.NVT.20fs.F", "isolate.A2.D01.NVT.20fs.F"):
        x = read_xvg(m5 / leg / "seg1.energy.xvg")
        t, c, e = x["time"], x["Conserved En."], x["Total Energy"]
        bk = np.zeros(len(t))
        if ".NPT." in leg:
            for k in "XYZ":
                mu = x["Box-%s" % k][1:] / x["Box-%s" % k][:-1]
                bk[1:] += np.cumsum(-2.0 * (mu - 1.0) * x["Vir-%s%s" % (k, k)][:-1])
        s = t >= 20.0

        def sl(y):
            return float(np.polyfit(t[s], y[s], 1)[0] * 1000.0)
        rc = json.loads((m5 / leg / "receipt.json").read_text())
        cpt = (rc.get("cpt") or [{}])[-1]
        r = {"conserved": sl(c), "barostat_dense": sl(bk), "thermostat": sl(c - e - bk), "etot": sl(e),
             "dense_booked_total": float(bk[-1]), "cpt_barostat_integral": cpt.get("baros_integral"),
             "detrended_conserved_rms": float(np.std(c[s] - np.polyval(np.polyfit(t[s], c[s], 1), t[s])))}
        dec[leg] = r
    ex["isolate_decomposition"] = dec
    x = read_xvg(root / "m6r/legs/tip3p.WAT.W01.NPT.2fs.T/seg1.energy.xvg")
    t, c, e = x["time"], x["Conserved En."], x["Total Energy"]
    win = {}
    for a, b in ((0, 200), (200, 1000), (1000, 2000)):
        s = (t >= a) & (t <= b)
        win["%d-%d_ps" % (a, b)] = {k: float(np.polyfit(t[s], y[s], 1)[0] * 1000.0)
                                    for k, y in (("cons_minus_tot", c - e), ("cons", c), ("tot", e))}
        win["%d-%d_ps" % (a, b)]["volume_nm3"] = float(x["Volume"][s].mean())
    ex["tip3p_npt_windows"] = win
    if sysroot is not None:
        cmp_ = {}
        for name, leg, sysd in (("Water_v4", "m1.A2W.prod.P10", "cs2_Water_protB_v4"),
                                ("SURF1319", "m1.A2S.prod.P10", "cs2_SURF1319_protB_v5")):
            a = read_xvg(root / "m1r/legs" / leg / "prod.energy.xvg")
            b = read_xvg(sysroot / sysd / "reference_1us" / "prod_energy.xvg")
            res = {}
            for key in ("Area-XY", "Box-Z", "Potential", "Temperature", "Pressure"):
                ms = []
                for z in (a, b):
                    y = z["Box-X"] * z["Box-Y"] if key == "Area-XY" else z[key]
                    tt = z["time"]
                    bl = np.array([y[(tt >= k * 50000.0) & (tt < (k + 1) * 50000.0)].mean() for k in range(20)])
                    ms.append((float(bl.mean()), float(bl.std(ddof=1) / math.sqrt(20))))
                d = ms[0][0] - ms[1][0]
                se = math.hypot(ms[0][1], ms[1][1])
                res[key] = {"native": ms[0], "stock_reference": ms[1], "diff": d, "se": se, "z": d / se}
            cmp_[name] = res
        ex["native_vs_stock_reference_20x50ns_blocks"] = cmp_
    return ex


def main():
    root = Path(sys.argv[1])
    out = Path(sys.argv[2])
    legs = []
    for sub in ("legs", "m1r/legs", "m5r/legs", "m6r/legs"):
        base = root / sub
        for ld in sorted(p for p in base.iterdir() if p.is_dir()):
            rcf = ld / "receipt.json"
            if not rcf.exists():
                continue
            rc = json.loads(rcf.read_text())
            if rc.get("verdict") not in ("COMPLETE", "COMPLETE_EXTENDED"):
                continue
            if not any((ld / ("%s.energy.xvg" % s["base"])).exists() for s in rc["segments"]):
                continue
            r = analyse(root, ld)
            if r is None:
                continue
            r["source"] = "%s/%s" % (sub, ld.name)
            legs.append(r)
    doc = {"schema": "opus.vals6_drift_decomp/1", "n_legs": len(legs), "legs": legs}
    sysroot = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    doc["extras"] = extras(root, sysroot)
    if sysroot is not None:
        doc["stock_reference"] = {
            "Water_v4": reference_chunks(sysroot / "cs2_Water_protB_v4",
                                         root / "m1r/legs/m1.A2W.prod.P10/prod.energy.xvg"),
            "SURF1319": reference_chunks(sysroot / "cs2_SURF1319_protB_v5",
                                         root / "m1r/legs/m1.A2S.prod.P10/prod.energy.xvg")}
    txt = json.dumps(doc, indent=1, sort_keys=True, default=float)
    bad = ["/%s/" % r for r in ("mnt", "home", "tmp", "workspace", "scratch")]
    hit = [b for b in bad if b in txt]
    if hit:
        raise SystemExit("refusing to write: path-like strings %s" % hit)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(txt + "\n")
    print("wrote %d legs" % len(legs))


if __name__ == "__main__":
    main()
