"""Where a run goes wrong. For a run that stopped: repeat its last steps from a checkpoint with x, v and f of every step (GMX5X_OUTPUT_KEEPS_LISTS=1 leaves the lists as old as they were).

    python3 -B diagnose.py RUN.tpr TRAJECTORY.trr [RUN.log] [--last 12] [--beads 3]

1. One line for each step: is it what an FP64 step makes of the frame before it?
2. The first step that isn't, with every check that it fails.
3. The worst bead of that step and the beads that were the fastest at the end, step by step: speed, force by kinds, and the terms they belong to, with angles, lengths and distances.
If every step is right, the program did what the model asks for. Then the model or the time step makes the run stop, and not a kernel."""
import argparse
import re
from pathlib import Path

import numpy as np

from beadjudge import files, forces as fo, judge
from beadjudge.forces import near


def read(path):
    """Frames up to the first one that isn't whole or has numbers that aren't finite."""
    out, why = [], "the end of the file"
    try:
        for f in files.read_trr(path):
            bad = [k for k in ("x", "v", "f") if f[k] is not None and not np.isfinite(f[k]).all()]
            if bad:
                why = f"step {f['step']}: {' and '.join(bad)} not finite, first at bead {int(np.flatnonzero(~np.isfinite(f[bad[0]]).all(1))[0])}"
                break
            out.append(f)
    except Exception as err:                                                             # a run that stops may leave half a frame
        why = f"{type(err).__name__}: {err}"
    return out, why


def angle(a, b, c, L):
    u, v = near(a - b, L), near(c - b, L)
    return float(np.degrees(np.arccos(np.clip(u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-30), -1, 1))))


def terms_of(S, b):
    """Every term, constraint and site that a bead takes part in."""
    return [(k, tuple(int(i) for i in row), None if k + "_p" not in S else S[k + "_p"][m]) for k in S if k.isupper() and getattr(S[k], "ndim", 0) == 2 for m, row in enumerate(S[k]) if b in row]


def geometry(kind, at, x, L):
    """A number or two that say how the term is: straight angles inside of a dihedral, lengths, distances."""
    p = [x[i] for i in at]
    if kind.startswith("VSITE") or len(at) == 2:
        return " ".join(f"{float(np.linalg.norm(near(q - p[0], L))):.4f}" for q in p[1:]) + " nm"
    if len(at) == 3:
        return f"{angle(*p, L):.1f} deg"
    if len(at) == 4:
        return f"angles inside {angle(*p[:3], L):.1f} and {angle(*p[1:], L):.1f} deg"
    return ""


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("tpr"), a.add_argument("trr"), a.add_argument("log", nargs="?"), a.add_argument("--last", type=int, default=12), a.add_argument("--beads", type=int, default=3)
    a = a.parse_args()
    s = judge.System(a.tpr)
    S, q = s.S, s.step
    text = Path(a.log).read_text(errors="replace") if a.log else ""
    said = re.findall(r"^.*GMX5X_(?:PATH|PLANS) .*$", text, re.M)                       # the last start in the log, and the new plans that it made on the way
    k = max((i for i, w in enumerate(said) if "GMX5X_PATH " in w), default=len(said))
    plans = judge.Plans.read("".join(said[k : k + 1]), said[k + 1 :])
    fr, why = read(a.trr)
    if len(fr) < 2:
        raise SystemExit(f"{len(fr)} whole frames, then {why}")
    print(f"{S['n']} beads, steps {fr[0]['step']} to {fr[-1]['step']} ({len(fr)} frames), then: {why}")
    for n, lists, *_ in plans.all:
        print("lists: " + (f"radius {lists.radius + 5.1e-4:.3f} nm, new ones every {lists.every} steps" if lists else "every pair has to be there" + ("" if a.log else " (no log given)"))
              + (f"; those of the charges {lists.charges[0] + 5.1e-4:.3f} nm, every {lists.charges[1]} steps" if lists and lists.charges else "") + (f"; from step {n} on" if n > 0 else ""))
    for w in re.findall(r"^.*(?:STOP|card_faults|constraint_warnings|REFUSE).*$", text, re.M)[-4:]:
        print("log:", w.strip()[:300])

    # ---- 1 and 2: every step against FP64
    print("\n  step      relF   z rms   z max   at bead | constraints: rms here / FP64 | old pairs missing | fastest bead, times thermal | right?")
    thermal = np.sqrt(3 * fo.BOLTZ * s.T / np.where(q.has, q.m, 1.0))
    first, speeds = None, {f["step"]: np.linalg.norm(f["v"], axis=1) / thermal * q.has for f in fr if f["v"] is not None}
    try:
        for r in judge.steps(s, fr, lists=plans):
            bad = [c for c in judge.verdict(s, [r]) if not c.ok]
            z, f = r["force"], r.get("file_force")
            v = speeds[r["step"] + 1]
            print(f"{r['step']:>6}  {f['relF'] if f else float('nan'):8.1e}  {z['z_rms']:6.2f} {z['z_max']:7.1f}  {(f or z)['z_at']:>8} | "
                  + (f"{r['bonds'][0]:.1e} / {r['bonds'][1]:.1e}" if "bonds" in r else "none") + f" | {r['old']['missing'] + r['old'].get('missing_q', 0) if 'old' in r else 0} | {int(v.argmax())} {v.max():.1f} | " + ("yes" if not bad else "NO"))
            if bad and first is None:
                first = r["step"], bad, f["z_at"] if f else int(np.flatnonzero(s.body == z["z_at"])[0])
    except judge.JudgeError as err:
        print("the judge can't go on:", err)
    if first:
        print(f"\nThe first wrong step is {first[0]}:")
        for c in first[1]:
            print(f"  {c.name}: {c.text[:400]}")
    else:
        print("\nEvery step is right.")

    # ---- 3: the beads to look at
    top = np.max([speeds[f["step"]] for f in fr[-3:]], axis=0)
    for b in dict.fromkeys(([int(first[2])] if first else []) + [int(b) for b in np.argsort(-top)[: a.beads]]):
        tt = terms_of(S, b)
        print(f"\nbead {b}: up to {top[b]:.1f} times the thermal speed; body {int(s.body[b])} with {int((s.body == s.body[b]).sum())} beads; "
              f"{len(tt)} terms: " + ", ".join(sorted({k for k, _, _ in tt})))
        for f in fr[-a.last:]:
            x, L = f["x"].astype(float), f["box"]
            r = q.forces(f["step"], x, L, parts=True)
            force = {k: float(np.linalg.norm(w[b])) for k, w in judge.kinds(s, r).items()}
            d = np.linalg.norm(near(r["x"] - r["x"][b], L), axis=1)
            d[b] = np.inf
            print(f"  step {f['step']}: {speeds[f['step']][b]:.2f} | " + ", ".join(f"{k} {w:.0f}" for k, w in sorted(force.items(), key=lambda t: -t[1])[:4] if w >= 0.5) + f" kJ/mol/nm | nearest bead {int(d.argmin())} at {d.min():.3f} nm")
        x, L = fr[-1]["x"].astype(float), fr[-1]["box"]
        y, M = fr[max(0, len(fr) - a.last)]["x"].astype(float), fr[max(0, len(fr) - a.last)]["box"]
        for k, at, p in tt[:40]:
            print(f"    {k} {at}: {geometry(k, at, y, M)} at step {fr[max(0, len(fr) - a.last)]['step']}, {geometry(k, at, x, L)} at the end" + ("" if p is None else "; parameters " + " ".join(f"{float(w):.4g}" for w in np.ravel(p)[:6])))


if __name__ == "__main__":
    main()
