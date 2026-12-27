#!/usr/bin/env python3
"""orion_v79_together_card.py PROGRAM OUT BOX.tpr...   All pair forces in one launch (GMX5X_TOGETHER=1) against the beads in a launch of their own (0), on a real card. (ORION)
There the two kernels don't have equal last bits, because nvcc fuses products and sums in another way. So for each box: step 1, the first one without energies, from the same positions: forces may
differ by 3e-6 of the rms force (3e-7 is usual); then the new way twice and after a restart, which have to give the same bits. About 10 s per box. STEPS=2000: steps of the second part.
A box may bring switches along: NAME=VALUE+NAME=VALUE:BOX.tpr. Exit code 1 if something is wrong."""
import math, os, pathlib, struct, subprocess, sys

program, out, bits, bad = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]), int(os.environ.get("STEPS", 2000)), 0
out.mkdir(parents=True, exist_ok=True)


def frame(path, number):  # x and f of a frame of a trr file
    d, at = path.read_bytes(), 0
    for k in range(number + 1):
        at += 12 + (struct.unpack_from(">i", d, at + 8)[0] + 3) // 4 * 4
        _, _, box, vir, pres, _, _, x, v, f, n, _, _ = struct.unpack_from(">13i", d, at)
        real = "d" if box == 72 else "f"
        at += 52 + 2 * struct.calcsize(real) + box + vir + pres
        if k == number:
            return struct.unpack_from(f">{3 * n}{real}", d, at), struct.unpack_from(f">{3 * n}{real}", d, at + x + v)
        at += x + v + f


def say(good, text):
    global bad
    bad += not good
    print("ok  " if good else "FAIL", text, flush=True)


def run(name, box, extra, steps, *options, new=True):
    env = {**os.environ, **extra, "GMX5X_TOGETHER": "1" if new else "0"}
    r = subprocess.run([str(program), "-s", str(box), "-deffnm", name, "-nsteps", str(steps), *map(str, options)], cwd=out, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=900)
    (out / f"{name}.txt").write_text(r.stdout)
    joint = ",together" in r.stdout
    if r.returncode or joint != new:
        return say(False, f"{name}: exit code {r.returncode}, {'one launch' if joint else 'apart'}, {(r.stdout.strip().splitlines() or ['no output'])[-1][:200]}")
    return r.stdout


def same(a, b):
    return all((out / f"{a}.{e}").read_bytes() == (out / f"{b}.{e}").read_bytes() for e in ("trr", "edr"))


for arg in sys.argv[3:]:
    way, _, file = arg.rpartition(":")
    extra, box = dict(w.split("=", 1) for w in way.split("+") if w), pathlib.Path(file).resolve()
    b = (box.parent.name if box.stem in ("eq", "md", "run", "prod", "RUN") else box.stem) + "".join("_" + v for v in extra.values())
    if run(f"{b}_new", box, extra, 1, "-frames", 1) and run(f"{b}_old", box, extra, 1, "-frames", 1, new=False):
        (x, f), (y, g) = frame(out / f"{b}_new.trr", 1), frame(out / f"{b}_old.trr", 1)
        rms = math.sqrt(sum(p * p for p in g) / len(g))
        df, most = math.sqrt(sum((p - q) ** 2 for p, q in zip(f, g)) / len(g)) / rms, max(abs(p - q) for p, q in zip(f, g)) / rms
        say(x == y and df < 3e-6, f"{b}: step 1, {'the same' if x == y else 'OTHER'} positions, forces of one launch against the old way: rms {df:.1e}, largest {most:.1e} of the rms force {rms:.0f} kJ/(mol nm)")
    if run(f"{b}_a", box, extra, bits) and run(f"{b}_b", box, extra, bits):
        say(same(f"{b}_a", f"{b}_b"), f"{b}: {bits} steps twice with the same bits")
    again = run(f"{b}_r", box, extra, bits, "-restart", bits // 3 + 1)
    if again:
        say("same bits" in again, f"{b}: the same bits after a restart at step {bits // 3 + 1}")
    for p in out.glob(f"{b}_*.[te][rd]r"):
        p.unlink()
print("ALL GOOD" if not bad else f"{bad} PROBLEMS")
sys.exit(bad != 0)
