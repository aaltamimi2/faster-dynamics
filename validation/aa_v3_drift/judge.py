#!/usr/bin/env python3
"""Recalculates the potential energy and the forces of saved frames of a run with double precision GROMACS and compares them with what the engine wrote for the
same steps. This is no dynamics: mdrun -rerun only evaluates the given positions.
  judge.py RUN_FOLDER [number of frames, default 3: spread over the run, the last one included]        writes RUN_FOLDER/judge.json"""
import json, os, struct, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import two_threads
import numpy as np
import gmxfiles, kit, tpr

GMX = os.environ.get("GMX_D", str(Path.home() / "gromacs-2021.7-double-local/bin/gmx_d"))          # GROMACS 2021.7 in double precision
SKIP = {"Kinetic En.", "Total Energy", "Conserved En.", "Temperature", "Pressure", "Pres. DC", "Constr. rmsd", "pV", "Enthalpy", "Volume", "Density", "Position Rest."}


def write(path, frames):
    s = b"GMX_trn_file"
    with open(path, "wb") as h:
        for k, q in enumerate(frames):
            n = len(q["x"]); f = lambda a: np.asarray(a, ">f8").tobytes()
            h.write(struct.pack(">3i", 1993, len(s) + 1, len(s)) + s + struct.pack(">13i", 0, 0, 72, 0, 0, 0, 0, 24 * n, 0, 0, n, k, 0) + struct.pack(">2d", float(k), 0.0) + f(q["cell"] if np.ndim(q["cell"]) == 2 else np.diag(q["cell"])) + f(q["x"]))


def rerun(system, frames, note=""):
    """Energies and forces of the frames in double precision: (edr, list of trr frames)"""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); write(d / "f.trr", frames)
        tpr.edit(kit.SYSTEMS[system].get("base", kit.INPUTS / system / "judge.tpr"), d / "j.tpr", {"nstenergy": 1, "nstcalcenergy": 1, "nstxout": 1, "nstvout": 0, "nstfout": 1, "nstxout-compressed": 0, "nstlog": 1, "tcoupl": 0, "nsttcouple": -1, "pcoupl": 0, "nstpcouple": -1})
        r = subprocess.run(["nice", "-n", "10", GMX, "-quiet", "-nobackup", "mdrun", "-s", "j.tpr", "-rerun", "f.trr", "-deffnm", "j", "-ntmpi", "1", "-ntomp", "1", "-nb", "cpu"], cwd=d, capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="1", GMX_MAXBACKUP="-1"))
        if r.returncode: raise SystemExit(f"{note} {system}: rerun failed\n{r.stderr[-1500:]}")
        return gmxfiles.edr(d / "j.edr"), list(gmxfiles.trr(d / "j.trr", "xf"))


def run_folder(run, want):
    system = json.loads((run / "run.json").read_text())["system"]
    e = gmxfiles.edr(run / "md.edr"); at = {int(s): k for k, s in enumerate(e["step"])}; frames = [q for q in gmxfiles.trr(run / "md.trr") if q["x"] is not None and int(q["step"]) in at]
    if not frames: raise SystemExit(f"{run}: no frame with a record of the energies at the same step")
    pick = sorted({int(round(k)) for k in np.linspace(0, len(frames) - 1, want + 1)[1:]}); frames = [frames[k] for k in pick]; j, g = rerun(system, frames, run)
    if "Per. Imp. Dih." in e and "Per. Imp. Dih." not in j and "Improper Dih." not in e and "Improper Dih." in j: j["Per. Imp. Dih."] = j.pop("Improper Dih.")      # periodic impropers have the short name up to 2021
    out = []
    for k, q in enumerate(frames):
        i = at[int(q["step"])]; terms = {n: (float(e[n][i]), float(j[n][k])) for n in j if n in e and n not in SKIP and n not in ("time", "step", "units") and not n.startswith(("Vir-", "Pres-", "#", "T-", "Box"))}
        row = {"step": int(q["step"]), "terms": terms, "only_engine": sorted(n for n in e if n not in j and n not in SKIP and n not in ("time", "step", "units") and not n.startswith(("Vir-", "Pres-", "#", "T-", "Box"))),
               "only_stock": sorted(n for n in j if n not in e and n not in SKIP and n not in ("time", "step", "units") and not n.startswith(("Vir-", "Pres-", "#", "T-", "Box")))}
        if q["f"] is not None:
            a, b = q["f"].astype(float), g[k]["f"].astype(float); df = np.sqrt(((a - b) ** 2).sum(1)); row |= {"relF": float(np.sqrt(((a - b) ** 2).sum() / (b ** 2).sum())), "worst": float(df.max()), "worst_atom": int(df.argmax()), "rmsF": float(np.sqrt((b ** 2).sum(1).mean()))}
        out.append(row); w = max(terms, key=lambda n: abs(terms[n][0] - terms[n][1]))
        print(f"{run.name} step {row['step']}: Potential {terms['Potential'][0]:.3f}, double precision {terms['Potential'][1]:.3f}, difference {terms['Potential'][0] - terms['Potential'][1]:+.3f} kJ/mol; largest in {w}: {terms[w][0] - terms[w][1]:+.3f}"
              + (f"; forces rel. {row['relF']:.2e}, worst atom {row['worst']:.3f} of rms {row['rmsF']:.0f} kJ/mol/nm" if "relF" in row else "") + (f"; only in one of the files: {row['only_engine']} {row['only_stock']}" if row["only_engine"] or row["only_stock"] else ""))
    (run / "judge.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__": run_folder(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 3)
