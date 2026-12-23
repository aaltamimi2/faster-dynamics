#!/usr/bin/env python3
"""CPU-only comparison with the 16 stock grompp TPRs prepared by VERA.

Use --extended-nve-s2 for the paired 100 ps originals and 500 ps extensions.
Both originals must match without overrides. The 500 ps legs explicitly pass
--nsteps 250000 and are also checked for every other field.

Example (from the AA tree)
  python3 -B src/tests/aa_v2_input_matrix.py --gmx /path/to/gmx \
      --docker-bin .work/astra_v2/aa.mts --out /tmp/aa-inputs.json

The comparison reads original TPRs and hashes the inputs. It runs no MD.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ("nve.s2", "nve.s4", "nve.s2m", "nve.s4m", "nvt.s2", "nvt.s4", "npt.s2", "npt.s4")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stock(text):
    """Extract only recorded fields, never infer their values from a filename."""
    def get(key):
        matches = re.findall(r"(?m)^\s*" + re.escape(key) + r"\s*[:=]\s*(\S+)", text)
        # gmx dump also lists some output intervals in its module tree.
        if len(set(matches)) != 1:
            raise ValueError(f"expected a single value for gmx dump field {key}, got {len(matches)}")
        return matches[0]

    series = re.findall(r"(?m)^\s*atom\[\s*(\d+)\]=\{.*?\bm=\s*([^,]+)", text)
    # Only the last molecule type in these fixtures is TIP3P (O, H, H).
    if [i for i, _ in series[-3:]] != ["0", "1", "2"] or series[-2][1] != series[-1][1]:
        raise ValueError("expected TIP3P in the last molecule type")
    ref = {k.replace("-", "_"): int(get(k)) for k in ("lincs-order", "lincs-iter", "nstlist", "nsteps", "natoms")}
    ref.update({k: float(get(k)) for k in ("dt", "rcoulomb", "rvdw")})
    stride = 1
    if get("mts").lower() == "true":
        if get("mts-level2-forces") != "longrange-nonbonded" or int(get("mts-level2-factor")) != 2:
            raise ValueError("unsupported reference MTS schedule")
        stride = 2
    ref.update(ndof=int(get("nrdf")), npme=stride, hmr=float(get("mass-repartition-factor")) > 1,
               vrescale=get("tcoupl").lower() == "v-rescale", crescale=get("pcoupl").lower() == "c-rescale",
               grid=[int(get("fourier-n" + x)) for x in "xyz"], mO=float(series[-3][1]), mH=float(series[-2][1]))
    for field in ("nstenergy","nstcalcenergy","nstlog","nstcomm"):
        ref[field] = int(get(field))
    if ref["vrescale"]:
        ref["nsttcouple"] = int(get("nsttcouple"))
    if ref["crescale"]:
        ref["nstpcouple"] = int(get("nstpcouple"))
    return ref


def mismatch(ref, actual):
    errors = {}
    for key, expected in ref.items():
        v = actual.get(key)
        if isinstance(expected, float):
            # gmx dump reports masses with six significant decimal digits.
            matched = type(v) in (int, float) and math.isclose(expected, v, rel_tol=5e-6 if key in ("mH", "mO") else 1e-7)
        else:
            matched = type(v) is type(expected) and v == expected
        if not matched:
            errors[key] = [expected, v]
    return errors


def command(args):
    if args.docker_bin:
        return ["docker", "run", "--rm", "--network", "none", "--cpus", "1", "-u", f"{os.getuid()}:{os.getgid()}",
                "-v", f"{args.inputs}:{args.inputs}:ro", "-v", f"{args.docker_bin.resolve()}:/aa:ro",
                "--entrypoint", "/aa", args.image]
    if args.sif:
        return ["apptainer", "exec", "--cleanenv", "--no-home", "--bind", f"{args.inputs}:{args.inputs}:ro",
                str(args.sif.resolve()), "/opt/gmx5x_aa/bin/gmx5x_aa_v2"]
    return [str(args.engine.resolve())]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    for name in ("--engine", "--docker-bin", "--sif"):
        g.add_argument(name, type=Path)
    p.add_argument("--gmx", default="gmx")
    p.add_argument("--image", default="nvidia/cuda:12.2.2-devel-ubuntu22.04")
    p.add_argument("--inputs", type=Path, default=ROOT / ".work/vera/aa_v2/parity/inputs")
    p.add_argument("--extended-nve-s2", action="store_true",
                   help="also check 500 ps runs with the original MDP and explicit --nsteps 250000")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.inputs = args.inputs.resolve()
    if args.out.exists():
        p.error("use a new output file")
    rows, extensions = [], []
    env = {k: v for k, v in os.environ.items() if not k.startswith("GMX5X_AA_")}
    for system in ("ddao", "w7018"):
        folder = args.inputs / system
        for stem in VARIANTS + (("nve.s2.extended",) if args.extended_nve_s2 else ()):
            extended = stem == "nve.s2.extended"
            stem = "nve.s2" if extended else stem
            original = args.extended_nve_s2 and stem == "nve.s2" and not extended
            tpr = folder / (stem + ("_100ps.tpr" if original else ".tpr"))
            mdp = folder / (stem + ".mdp")
            ref = stock(subprocess.check_output([args.gmx, "dump", "-s", tpr], stderr=subprocess.PIPE, text=True))
            start = folder / ("start4" if ref["hmr"] else "start2") / "start.trr"
            cmd = command(args) + ["--dir", str(folder), "--mdp", mdp.name, "--top", "run.top",
                                   "--gro", "conf.gro", "--trr", str(start), "--check-inputs"]
            if original and ref["nsteps"] != 50000:
                raise ValueError("unexpected original nve.s2 step count")
            if extended:
                base = next(r["stock"] for r in rows if r["system"] == system and r["variant"] == stem)
                if ref != dict(base, nsteps=250000):
                    raise ValueError("500 ps reference differs from original beyond planned nsteps extension")
                cmd.extend(["--nsteps", "250000"])
            check = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=30)
            if check.returncode != 0:
                raise RuntimeError(f"{system} {stem} failed: {check.stderr[-500:]}")
            actual = json.loads(check.stdout.splitlines()[-1])
            if actual.get("status") != "OK":
                raise ValueError("no successful preflight record")
            hashes = {str(path.relative_to(folder)): sha(path) for path in
                      [mdp, tpr, start, folder / "run.top", folder / "conf.gro", *sorted(folder.glob("*.itp"))]}
            row = dict(system=system, variant=stem, sha256=hashes, resolved=actual, stock=ref,
                       failures=mismatch(ref, actual))
            if extended:
                row["overrides"] = ["--nsteps", "250000"]
                extensions.append(row)
            else:
                rows.append(row)
    ok = (len(rows) == 16 and len(extensions) == (2 if args.extended_nve_s2 else 0)
          and all(not r["failures"] for r in rows + extensions))
    report = dict(ok=ok, checks=sum(len(r["stock"]) for r in rows),
                  engine_sha256=sha(args.engine or args.docker_bin or args.sif), cases=rows)
    if args.extended_nve_s2:
        report.update(extensions=extensions, extension_checks=sum(len(r["stock"]) for r in extensions))
    with args.out.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")
    print(f"AA input matrix {'PASS' if ok else 'FAIL'}: {len(rows)} cases, {report['checks']} field comparisons")
    if args.extended_nve_s2:
        print(f"Additional 500 ps NVE controls: {len(extensions)} cases, {report['extension_checks']} comparisons")
    return int(not ok)


if __name__ == "__main__":
    sys.exit(main())
