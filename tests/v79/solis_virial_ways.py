#!/usr/bin/env python3
"""solis_virial_ways.py PROGRAM OUT BOX.tpr...   CG-V79.1: both kernels for steps with virial in boxes whose charges take the direct sum: the new one and, with GMX5X_MESH_VIRIAL=0, the old one.
For each box: step 0 with both kernels (forces and virial may differ by 1e-5 of their size, 1e-6 is usual), then the new kernel twice and after a restart (the same bits).
About 10 s per box on a card. STEPS=2000: steps of the second part. Exit code 1 if something is wrong."""
import math, os, pathlib, re, struct, subprocess, sys

program, out, boxes = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]), [pathlib.Path(p).resolve() for p in sys.argv[3:]]
bits, bad = int(os.environ.get("STEPS", 2000)), 0
out.mkdir(parents=True, exist_ok=True)

def forces(path): # of the first frame of a trr file
    d = path.read_bytes(); at = 12 + (struct.unpack_from(">i", d, 8)[0] + 3) // 4 * 4
    _, _, box, vir, pres, _, _, x, v, f, n, _, _ = struct.unpack_from(">13i", d, at); real = "d" if box == 72 else "f"
    at += 52 + 2 * struct.calcsize(real) + box + vir + pres
    return struct.unpack_from(f">{3 * n}{real}", d, at), struct.unpack_from(f">{3 * n}{real}", d, at + x + v)

def energies(path): # of the first frame of an edr file of V79
    d = path.read_bytes(); at, names = 12, []
    for k in range(2 * struct.unpack_from(">i", d, 8)[0]):
        n = struct.unpack_from(">i", d, at)[0]; names += [d[at + 4:at + 4 + n].decode()] if k % 2 == 0 else []; at += 4 + (n + 3) // 4 * 4
    return dict(zip(names, struct.unpack_from(f">{len(names)}d", d, at + 76)))

def run(name, box, steps, *options, old=False):
    env = dict(os.environ, GMX5X_EWALD="direct", **({"GMX5X_MESH_VIRIAL": "0"} if old else {}))
    r = subprocess.run([program, "-s", box, "-deffnm", name, "-nsteps", str(steps), *map(str, options)], cwd=out, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900)
    (out / f"{name}.txt").write_text(r.stdout)
    way = re.search(r"ewald=direct\([^)]*virial=([^,)]*)\)", r.stdout)
    if r.returncode or not way or (way[1] == "old") != old:
        say(False, f"{name}: exit code {r.returncode}, kernel {way and way[1]}, {(r.stdout.strip().splitlines() or ['no output'])[-1][:200]}"); return None
    return r.stdout

def say(good, text):
    global bad
    bad += not good; print("ok  " if good else "FAIL", text, flush=True)

def same(a, b): return all((out / f"{a}.{e}").read_bytes() == (out / f"{b}.{e}").read_bytes() for e in ("trr", "edr"))

for box in boxes:
    b = box.stem
    first = run(f"{b}_new", box, 1, "-frames", 1); before = run(f"{b}_old", box, 1, "-frames", 1, old=True)
    if not first or not before: continue
    (x, f), (y, g) = forces(out / f"{b}_new.trr"), forces(out / f"{b}_old.trr"); e, h = energies(out / f"{b}_new.edr"), energies(out / f"{b}_old.edr")
    vir = [k for k in e if k.startswith("Vir-")]; size = max(1.0, *(abs(h[k]) for k in vir)); off = max(abs(e[k] - h[k]) for k in vir) / size
    rms = math.sqrt(sum(p * p for p in g) / len(g)); df = math.sqrt(sum((p - q) ** 2 for p, q in zip(f, g)) / len(g)) / rms
    say(x == y and len(vir) == 9 and df < 1e-5 and off < 1e-5, f"{b}: step 0, new against old kernel: forces {df:.1e}, virial {off:.1e}, pressure {e['Pressure']:.5f} against {h['Pressure']:.5f} bar; {re.search(r'ewald=[^ ]*', first)[0]}")
    if run(f"{b}_a", box, bits) and run(f"{b}_b", box, bits): say(same(f"{b}_a", f"{b}_b"), f"{b}: {bits} steps twice with the same bits")
    again = run(f"{b}_r", box, bits, "-restart", bits // 3 + 1)
    if again: say("same bits" in again, f"{b}: the same bits after a restart at step {bits // 3 + 1}")
    for p in out.glob(f"{b}_*.[te][rd]r"): p.unlink()
print("ALL GOOD" if not bad else f"{bad} PROBLEMS"); sys.exit(bad != 0)
