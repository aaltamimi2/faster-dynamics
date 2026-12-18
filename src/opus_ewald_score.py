#!/usr/bin/env python3
"""Score charged states from checkpoints/trajectory frames with the FP64 Ewald oracle (OPUS, System C+).

Independent drift check for the sparse-Ewald candidate: at EDR-boundary steps (e.g. 0, 20 ns, 50 ns), compare the
energies the candidate REPORTED (energy.xvg written with full float precision) against FP64 predictions for the
SAME full-precision configuration (checkpoint or TRR frame, box included):

  exact          : converged Ewald sum (alpha = 0.5, rc = 0.4995 L_min, K-sum to e^-41) - no truncation at all
  E_shift        : stock Potential-shift term  -ke * erfc(beta rc)/rc * sum_{non-excl pairs r < rc} q_i q_j
  SR_pred        : stock-convention Coulomb (SR) = pair erfc + E_shift - E_self(beta) - excl erf terms (beta = float32
                   calc_ewaldcoeff_q(rcoulomb, ewald-rtol), rc = float32 rcoulomb)            [GROMACS + candidate]
  recip_pred     : exact - (SR_pred - E_shift)                                             [candidate Coul. recip.]
  total_pred     : exact + E_shift = SR_pred + recip_pred                                 [candidate SR + recip]
  model_total    : candidate re-split in FP64 (alpha, rcElec, mMax from the SETUP box as chooseRecipParams; the
                   integer k-set frozen in the setup box, evaluated in the live box) + E_shift: what an exact-arithmetic
                   candidate would report, i.e. reported - model = pure FP32/accumulation noise.
Conventions follow src/neon_sparse_ewald.cuh finalizeSparseEwaldEnergyKernel<SplitBetaEnergy = true>.

Usage (runs anywhere with numpy/scipy; .cpt needs a gmx that can read it, i.e. the VM build for 2028-dev cpt):
  python3 src/opus_ewald_score.py --state md.cpt [more.cpt | frames.trr ...] --xvg energy.xvg \
      [--gmx /workspace/gmx5x-lab/build/main/bin/gmx] [--bench benchmarks/sp2_surf762_pme] [--out score.json]
TRR input: every frame is scored (filter with --steps 0,1000000). GRO input works but is only 1e-3 nm precise.
Exit code 0 if every scored frame satisfies |d_total_vs_model| <= --tol-model (default 0.05 kJ/mol); 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import opus_ewald_ref as v1  # noqa: E402
from opus_ewald_ref_v2 import kernel_kset, kernel_params  # noqa: E402
from neon_struct_metrics import iter_trr, read_cpt_via_gmx  # noqa: E402


def read_xvg(path: Path) -> tuple[np.ndarray, dict]:
    legends, rows = [], []
    for ln in path.read_text().splitlines():
        if ln.startswith("@ s") and "legend" in ln:
            legends.append(re.search(r'"(.*)"', ln).group(1))
        elif ln and ln[0] not in "#@":
            rows.append([float(v) for v in ln.split()])
    a = np.array(rows)
    return a[:, 0], {k: a[:, i + 1] for i, k in enumerate(legends)}


def states(paths, gmx, steps_filter):
    for p in paths:
        suf = p.suffix.lower()
        if suf == ".cpt":
            d = read_cpt_via_gmx(p, gmx)
            yield {"source": str(p), "step": int(d["step"]), "time_ps": float(d["time_ps"]), "H": np.asarray(d["box"], float),
                   "x": np.asarray(d["x"], float), "precision": "cpt (full)"}
        elif suf == ".trr":
            for step, t, box, x, _v in iter_trr(p):
                if steps_filter and int(step) not in steps_filter:
                    continue
                yield {"source": str(p), "step": int(step), "time_ps": float(t), "H": np.diag(np.asarray(box, float)),
                       "x": np.asarray(x, float), "precision": "trr (full)"}
        elif suf == ".gro":
            x, H, _ = v1.read_gro(p)
            yield {"source": str(p), "step": 0, "time_ps": 0.0, "H": np.asarray(H, float), "x": np.asarray(x, float),
                   "precision": "gro (1e-3 nm)"}
        else:
            raise SystemExit(f"unsupported state file {p}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--state", type=Path, nargs="+", required=True)
    ap.add_argument("--xvg", type=Path, default=None, help="energy.xvg (gmx energy, full float precision) of the same run")
    ap.add_argument("--gmx", default=None)
    ap.add_argument("--bench", type=Path, default=v1.DEFAULT_BENCH)
    ap.add_argument("--top", default="system.top")
    ap.add_argument("--mdp", default="prod.mdp")
    ap.add_argument("--setup-gro", default="prod.gro", help="setup box for the candidate model (TPR start box)")
    ap.add_argument("--steps", default="", help="comma-separated steps to score from TRR inputs")
    ap.add_argument("--tol-model", type=float, default=0.05, help="kJ/mol, |reported total - FP64 model| per frame")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.out is not None and a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    t0 = time.time()
    top = v1.parse_topology(a.bench / a.top)
    mdp = v1.read_mdp(a.bench / a.mdp)
    _xs, Hs, _ = v1.read_gro(a.bench / a.setup_gro)
    qall = top["q"]
    charged = np.flatnonzero(qall != 0.0)
    q = qall[charged]
    if abs(float(qall.sum())) > 1e-5:
        raise SystemExit("non-neutral box")
    pos = {int(i): k for k, i in enumerate(charged)}
    excl = np.array(sorted((pos[i], pos[j]) for i, j in top["excl_orig"]), dtype=np.int64).reshape(-1, 2)
    eps_r = float(mdp.get("epsilon-r", "1"))
    ke = float(np.float32(v1.ONE_4PI_EPS0 / eps_r))
    rc = float(np.float32(float(mdp["rcoulomb"])))
    beta = v1.calc_ewaldcoeff_q_float(rc, float(mdp.get("ewald-rtol", "1e-5")))
    shift = math.erfc(beta * rc) / rc
    dt = float(mdp.get("dt", "0.002"))
    Ls = np.diag(Hs).astype(float)
    kp = kernel_params(float(Ls.min()))
    nset_model = kernel_kset(kp["mMax"], Ls)
    xvg = read_xvg(a.xvg) if a.xvg else None
    steps_filter = {int(s) for s in a.steps.split(",") if s.strip()}
    frames, ok = [], True
    for st in states(a.state, a.gmx, steps_filter):
        H, x = st["H"], st["x"]
        if x.shape[0] != len(qall):
            raise SystemExit(f"{st['source']}: {x.shape[0]} atoms, topology has {len(qall)}")
        S = v1.Sys(x[charged], H, q, excl, ke)
        Lm = float(np.diag(H).min())
        ns = S.kset(0.50 * math.sqrt(math.log(1e18)) / math.pi)
        R = S.total(0.50, 0.4995 * Lm, ns, want_f=False)
        Esr, _f, _v = S.real_space(beta, rc, shift=0.0, want_f=False)
        m_in = (S.r < rc) & ~S.is_excl
        Esh = -ke * shift * float(np.sum(S.qq[m_in]))
        Eex, _f, _v = S.excl_erf(beta, rc=rc, want_f=False)
        Eself = S.self_energy(beta)
        sr_pred = Esr + Esh + Eex + Eself
        recip_pred = R["E"] - (Esr + Eex + Eself)
        # candidate model (FP64): kernel alpha/rcElec/mMax from the setup box, k-set frozen there
        Er, _f, _v = S.real_space(kp["alpha"], kp["rcElec"], want_f=False)
        Ex, _f, _v = S.excl_erf(kp["alpha"], want_f=False)
        Ek, _f, _v, _ = S.recip(kp["alpha"], nset_model, want_f=False)
        Es = S.self_energy(kp["alpha"])
        En, _vn = S.net_charge(kp["alpha"])
        model = Er + Ex + Ek + Es + En
        fr = {"source": st["source"], "precision": st["precision"], "step": st["step"], "time_ps": st["time_ps"],
              "box_nm": np.diag(H).tolist(), "exact": R["E"], "E_shift": Esh, "total_pred": R["E"] + Esh,
              "SR_pred": sr_pred, "recip_pred": recip_pred, "model_total": model + Esh,
              "model_minus_exact": model - R["E"], "n_pairs_in_rc": int(m_in.sum()),
              "growth_vs_setup": (np.diag(H) / Ls - 1.0).tolist()}
        if xvg is not None:
            t, d = xvg
            i = int(np.argmin(np.abs(t - st["time_ps"])))
            if abs(t[i] - st["time_ps"]) <= max(1e-6, 1e-9 * abs(st["time_ps"])) or abs(round(t[i] / dt) - st["step"]) == 0:
                rs, rr = float(d["Coulomb (SR)"][i]), float(d["Coul. recip."][i])
                fr.update({"reported_SR": rs, "reported_recip": rr, "reported_total": rs + rr,
                           "d_SR": rs - sr_pred, "d_recip": rr - recip_pred,
                           "d_total_vs_exact_shifted": rs + rr - (R["E"] + Esh),
                           "d_total_vs_model": rs + rr - (model + Esh)})
                fr["ok_model"] = bool(abs(fr["d_total_vs_model"]) <= a.tol_model)
                ok = ok and fr["ok_model"]
            else:
                fr["reported"] = f"no xvg row at t={st['time_ps']} ps"
        frames.append(fr)
        msg = (f"[score] step {st['step']:>9d} box {np.diag(H)[0]:.6f} exact {R['E']:.4f} total_pred {R['E']+Esh:.4f} "
               f"model-exact {model - R['E']:+.5f}")
        if "reported_total" in fr:
            msg += (f" | reported SR {fr['reported_SR']:.4f} (d {fr['d_SR']:+.4f}) recip {fr['reported_recip']:.4f} "
                    f"(d {fr['d_recip']:+.4f}) total-exact_shifted {fr['d_total_vs_exact_shifted']:+.4f} total-model {fr['d_total_vs_model']:+.4f}")
        print(msg + f" ({time.time()-t0:.1f}s)", flush=True)
    if len(frames) > 1 and all("d_total_vs_exact_shifted" in f for f in frames):
        d0 = frames[0]["d_total_vs_exact_shifted"]
        for f in frames:
            f["drift_vs_first"] = f["d_total_vs_exact_shifted"] - d0
    out = {"tool": "src/opus_ewald_score.py", "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
           "conventions": {"ke": ke, "rc_stock": rc, "beta_stock_float32": beta, "shift": shift,
                           "candidate_model": {**kp, "K_half": int(len(nset_model)), "setup_box_nm": Ls.tolist()},
                           "split": "finalizeSparseEwaldEnergyKernel<SplitBetaEnergy=true>"},
           "inputs": {"top_sha256": v1.sha256(a.bench / a.top), "mdp_sha256": v1.sha256(a.bench / a.mdp),
                      "xvg": str(a.xvg) if a.xvg else None, "xvg_sha256": v1.sha256(a.xvg) if a.xvg else None},
           "frames": frames, "ok": bool(ok), "tol_model": a.tol_model}
    if a.out is not None:
        v1.write(out, a.out, t0)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
