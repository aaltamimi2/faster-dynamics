#!/usr/bin/env python3
"""Read-only EDR and checkpoint comparison for A's untimed pruning controls."""
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import verify_equiv as eq


def report():
    base = eq.ROOT / "results/astra_gpu/main/A"
    inp = eq.prepared(base / "input")
    stock = inp["stock"]
    gmx = Path(stock["gmx"])
    eq.require(eq.sha256(gmx) == stock["gmx_sha256"]
               and eq.sha256(Path(stock["lib"])) == stock["lib_sha256"], "Decoder changed")
    raw = eq.ROOT / "results/astra_ablation/A"
    folders = {k: raw / k for k in ("noprune", "prune8", "prune4", "cpu", "cpu_outer")}
    for name in ("stocka_5", "stocka1_5", "l1_5", "n04_5", "stock-port", "stock-twin",
                 "stock-outer", "native03"):
        folders[name] = base / name / "thermo"
    records = {}
    for label, folder in folders.items():
        if (folder / "run.json").is_file():
            meta = eq.load_run(folder, "thermo").meta
            steps, env, cmd = meta["nsteps"], meta["env"], meta["command"]
        else:
            steps = 250000
            env = dict(line.split("=", 1) for line in (folder / "opts").read_text().splitlines())
            cmd = (folder / "cmd").read_text().split()
            eq.require(str(gmx) == cmd[0] and cmd[cmd.index("-s") + 1] == str(base / "input/prod.tpr")
                       and cmd[cmd.index("-nsteps") + 1] == str(steps), "Unexpected stock control")
        log = (folder / "md.log").read_text()
        with TemporaryDirectory(dir=raw) as tmp:
            xvg = Path(tmp) / "c.xvg"
            subprocess.run([gmx, "energy", "-f", folder / "md.edr", "-o", xvg, "-xvg", "none"],
                           text=True, input="Conserved-En.\n", check=True, capture_output=True)
            t, e = np.loadtxt(xvg, unpack=True)
        eq.require(len(e) == 1 + steps // 5000 and np.array_equal(t, 100 * np.arange(len(t)))
                   and np.isfinite(e).all(), "Incomplete A energy data")
        txt = subprocess.run([gmx, "dump", "-cp", folder / "md.cpt"], check=True,
                             text=True, capture_output=True).stdout
        terms = [float(v) for v in re.findall(r"(?:thermostat|barostat)-integral\[\d\]=\s*([+e.\d-]+)", txt)]
        eq.require(len(terms) == 3, "Missing checkpoint integrals")
        drift = float(np.polyfit(t / 1000, e, 1)[0] / eq.SYSTEMS["A"].atoms)
        records[label] = dict(steps=steps, drift_kj_mol_ns_bead=drift, checkpoint_integrals=terms,
                              env=env, cmd=cmd, edr_sha256=eq.sha256(folder / "md.edr"),
                              cpt_sha256=eq.sha256(folder / "md.cpt"),
                              geometry=[s.strip() for s in log.splitlines() if any(pattern in s for pattern in
                                        ("pair-list setup", "list: updated", "GMX5X_NATIVE active", "average pressure is off"))])
        print(f"{label:14} {steps:7d} {drift:+.6f}  {sum(terms):+.2f}")
    return dict(system="A", tpr_sha256=inp["tpr_sha256"], mdp_sha256=inp["snapshot"]["mdp_sha256"],
                stock=stock, runs=records)


if __name__ == "__main__":
    eq.write_json(eq.ROOT / "results/astra_ablation/A/prune_control_cpu_outer.json", report())
