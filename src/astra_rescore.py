#!/usr/bin/env python3
"""Post-hoc, CPU-only checks on saved membrane coordinates using stock GROMACS.

No new trajectory or timing is produced. Compare instantaneous energies in
each existing EDR with the unmodified stock force field on the *same*
coordinates. Use each saved 0.001 nm XTC frame and, separately, the final
full-precision checkpoint. The two residuals have very different noise floors.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np

import astra_bench as bench
from astra_matched_pairs import A_PAIRS
from neon_struct_metrics import iter_trr
import verify_equiv as eq

SP = eq.SYSTEMS["A"]
N = 2_500_000
TERMS = ("Bond", "Angle", "Improper Dih.", "LJ (SR)", "Coulomb (SR)", "Potential")
MODES = {"checkpoint": "md.cpt", "trajectory": "md.xtc"}


def read_columns(text, steps):
    names, table = [], []
    for line in text.splitlines():
        found = re.match(r'^@\s+s(\d+)\s+legend\s+"(.*)"\s*$', line)
        if found:
            eq.require(int(found[1]) == len(names) and found[2] not in names, "Ambiguous XVG")
            names.append(found[2])
        elif line.strip() and not line.lstrip().startswith(("@", "#")):
            table.append([float(x) for x in line.split()])
    data = np.asarray(table, dtype=np.float64)
    eq.require(set(TERMS).issubset(names) and data.shape == (len(steps), 1 + len(names)),
               "Missing energy or frame in independent evaluation")
    eq.require(np.isfinite(data).all() and np.allclose(data[:, 0], np.array(steps)*eq.DT,
                                                       rtol=0, atol=1e-4), "Mismatched time or energy")
    return {k: data[:, 1 + names.index(k)] for k in TERMS}


def residuals(original, fresh, steps):
    eq.require(all(s >= 0 and s % SP.energy_stride == 0 for s in steps), "Unavailable EDR sample")
    idx = np.array(steps) // SP.energy_stride
    result = {}
    for name in TERMS:
        x, y = original[name][idx], fresh[name]
        eq.require(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(),
                   "Invalid aligned energies")
        if name == "Coulomb (SR)":
            eq.require(np.all(x == 0) and np.all(y == 0), "Unexpected non-zero electrostatics")
        delta = x - y
        result[name] = dict(saved_mean=float(x.mean()), cpu_mean=float(y.mean()),
                            mean_error=float(delta.mean()), rms=float(np.sqrt(np.mean(delta**2))),
                            max_abs=float(abs(delta).max()), worst_step=steps[int(abs(delta).argmax())])
    return result


def inputs():
    for version, native, seed in A_PAIRS:
        labels = (["stock-port", "stock-outer", native, "a48fresh"] if version == "v2026.4"
                  else ["stock-f4", "stock-outer50", native])
        yield version, seed, labels + ["a48p4"]


def rerun_command(binary, tpr, source):
    return [str(binary), "mdrun", "-s", str(tpr), "-rerun", str(source), "-deffnm", "cpu",
            "-ntmpi", "1", "-ntomp", "1", "-pin", "off", "-nb", "cpu", "-bonded", "cpu"]


def outputs(folder, mode):
    names = ["version.txt", "ldd.txt", "command.json", "console.txt", "cpu.log", "cpu.edr",
             "dump.txt", "energy.log", "cpu.xvg"]
    if mode == "checkpoint":
        names.extend(["state.trr", "convert.log", "checkpoint.dump"])
    return {name: eq.sha256(folder / name) for name in names}


def verify(dest):
    """Verify and replay the paired residuals on a restored copy, without running MD."""
    from astra_replay import match
    rows = eq.read_json(dest / "summary.json")["rows"]
    expected = [(v, seed, name, kind) for v, seed, labels in inputs()
                for name in labels for kind in MODES]
    actual = [(r["version"], r["seed"], r["label"], r["kind"]) for r in rows]
    eq.require(actual == expected, "Incomplete, repeated or changed energy evaluation")
    for row in rows:
        version, name, mode = (row[k] for k in ("version", "label", "kind"))
        base = eq.ROOT / "results/astra_gpu" / version / "A"
        inp = eq.prepared(base / "input")
        run = eq.load_run(base / name / "thermo", "thermo")
        folder = dest / version / name / mode
        command = eq.read_json(folder / "command.json")
        tpr = Path(run.meta["command"][3])
        root = Path("/workspace/gmx5x-lab")
        source = (root / folder.relative_to(eq.ROOT) / "state.trr" if mode == "checkpoint" else
                  root / run.path.relative_to(eq.ROOT) / "md.xtc")
        eq.require(outputs(folder, mode) == row["files"]
                   and command["command"] == rerun_command(inp["stock"]["gmx"], tpr, source)
                   and command["cpu_only"] and command["kind"] == "analysis"
                   and command["input_sha256"] == eq.sha256(eq.ROOT / source.relative_to(root))
                   and command["tpr_sha256"] == row["tpr_sha256"] == inp["tpr_sha256"]
                   and row["stock_lib_sha256"] == inp["stock"]["lib_sha256"]
                   and row["original_lib_sha256"] == run.meta["build"]["lib_sha256"]
                   and row["original_edr_sha256"] == run.meta["sha256"]["md.edr"]
                   and row["original_sha256"] == run.meta["sha256"][MODES[mode]],
                   f"Incorrect provenance for {version}/{name}/{mode}")
        steps = [N] if mode == "checkpoint" else eq.cadence(N, SP.xtc_stride, False)
        eq.require(row["samples"] == len(steps), "Missing residual samples")
        columns = read_columns((folder / "cpu.xvg").read_text(), steps)
        match(row["residuals"], residuals(run.energy, columns, steps), str(folder))
        if mode == "checkpoint":
            match(row["integral_records"], integral_records(folder / "checkpoint.dump"))
    print(len(rows), "stock CPU energy evaluations verified and replayed")


def integral_records(path):
    return [s.strip() for s in path.read_text().splitlines()
            if re.search(r"(?:therm|baros).*integr", s, re.I)]


def evaluate(trial, inp, mode, dest):
    """Keep raw logs and all new files outside every timed and physical run."""
    md = trial.meta
    binary = Path(inp["stock"]["gmx"])
    tpr = trial.path.parent.parent / "input/prod.tpr"
    label = trial.path.parent.name
    source = trial.path / MODES[mode]
    eq.require(md["nsteps"] == N and md["resetstep"] == 0 and md["system"] == "A"
               and md["tpr_sha256"] == inp["tpr_sha256"] == eq.sha256(tpr)
               and eq.sha256(source) == md["sha256"][source.name], "Source provenance changed")
    steps = [N] if mode == "checkpoint" else eq.cadence(N, SP.xtc_stride, False)
    folder = dest / label / mode
    folder.mkdir(parents=True, exist_ok=False)
    env = bench.clean_environment(folder)
    env["OMP_NUM_THREADS"] = "1"
    eq.require(bench.identity(str(binary), env, folder, "version.txt") == inp["stock"],
               "The loaded library and executable must match the TPR's stock build")
    extra = {}
    if mode == "checkpoint":
        dump = bench.run([binary, "dump", "-cp", source], env, folder,
                         "checkpoint.dump", stderr="checkpoint.log")
        extra["integral_records"] = integral_records(dump)
        # Compare integration totals for the complete trajectory. The
        # production ensemble checks separately use their own burn-in.
        extra["edr_change_kj_mol"] = {k: float(trial.energy[k][-1] - trial.energy[k][0])
                                      for k in ("Total Energy", "Conserved En.")}
        trr = folder / "state.trr"
        bench.run([binary, "trjconv", "-f", source, "-o", trr], env, folder, "convert.log", stdin="0\n")
        frame, = iter_trr(trr)
        eq.require(frame[0] == N and frame[1] == N*eq.DT and frame[3].shape == (SP.atoms, 3)
                   and np.isfinite(frame[3]).all(), "Wrong full-precision snapshot")
        source = trr
    cmd = rerun_command(binary, tpr, source)
    eq.write_json(folder / "command.json", dict(command=cmd, cpu_only=True, kind="analysis",
                                                input_sha256=eq.sha256(source), tpr_sha256=eq.sha256(tpr)))
    bench.run(cmd, env, folder, "console.txt")
    dump = bench.run([binary, "dump", "-e", "cpu.edr"], env, folder, "dump.txt", stderr="dump.log")
    all_text = dump.read_text()
    header, sep, _ = all_text.partition("time:")
    ids = [int(k) for k in re.findall(r"(?m)^\s*(\d+)  \S", header)]
    actual = [int(k) for k in re.findall(r"time:\s+\S+\s+step:\s+(\d+)", all_text)]
    eq.require(sep and ids == list(range(len(ids))) and len(ids) >= len(TERMS)
               and actual == steps, f"Incorrect re-evaluation steps in {folder}")
    selection = " ".join(str(i + 1) for i in ids) + "\n0\n"
    bench.run([binary, "energy", "-f", "cpu.edr", "-o", "cpu.xvg", "-dp"], env, folder,
              "energy.log", stdin=selection)
    columns = read_columns((folder / "cpu.xvg").read_text(), steps)
    return dict(label=label, kind=mode, samples=len(steps), original_sha256=md["sha256"][MODES[mode]],
                original_edr_sha256=md["sha256"]["md.edr"], original_lib_sha256=md["build"]["lib_sha256"],
                stock_lib_sha256=inp["stock"]["lib_sha256"], tpr_sha256=md["tpr_sha256"],
                files=outputs(folder, mode),
                residuals=residuals(trial.energy, columns, steps), **extra)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="scored")
    p.add_argument("--mode", choices=(*MODES, "both"), default="both")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--verify", action="store_true", help="Recheck all existing files without GROMACS")
    args = p.parse_args()
    eq.require(re.fullmatch("[a-zA-Z0-9_-]+", args.tag), "Invalid tag")
    modes = list(MODES) if args.mode == "both" else [args.mode]
    dest = eq.ROOT / "results/astra_rescore" / args.tag
    if args.verify:
        eq.require(not args.plan and args.mode == "both", "Verify the complete cohort")
        verify(dest)
        return
    if not args.plan:
        eq.require(eq.ROOT == Path("/workspace/gmx5x-lab") and not dest.exists(), "Use new remote folder")
    report = []
    for version, seed, labels in inputs():
        base = eq.ROOT / "results/astra_gpu" / version / "A"
        if args.plan:
            print(version, labels, modes)
            continue
        inp = eq.prepared(base / "input")
        eq.require(int(inp["resolved"]["ld-seed"]) == seed, "Unexpected TPR")
        for key in ("gmx", "lib"):
            eq.require(eq.sha256(Path(inp["stock"][key])) == inp["stock"][key+"_sha256"],
                       "Cannot identify stock binary")
        for name in labels:
            run = eq.load_run(base / name / "thermo", "thermo")
            for mode in modes:
                row = evaluate(run, inp, mode, dest / version)
                row.update(version=version, seed=seed)
                report.append(row)
                print(version, name, mode, json.dumps(
                    {k: round(v["mean_error"], 7) for k, v in row["residuals"].items()}), flush=True)
    if not args.plan:
        eq.write_json(dest / "summary.json", dict(purpose="same-coordinate analysis only",
                                                  error="saved minus stock CPU in kJ/mol", rows=report))


if __name__ == "__main__":
    main()
