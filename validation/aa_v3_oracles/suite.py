#!/usr/bin/env python3
"""Runs the AA-v3 program on real systems and judges what it wrote with FP64 physics that shares no code with the program.

    python3 -B suite.py prepare KIT [CASE ...] [--short] [--warm N]   one folder: a .tpr per case, and run.sh, which makes all other inputs from them
    O=OUT bash KIT/run.sh PROGRAM                                     on the machine with the GPU; needs no Python
    python3 -B suite.py judge OUT KIT [CASE ...] [--part K/N] [-v]    CPU only, for the unpacked results
    python3 -B suite.py table OUT [OUT ...]                           how close everything came to its limit, one line for each judged case
    python3 -B suite.py list

--short: the most important cases with less output, for the CPU build of the program and for other cards. --warm N: steps of the warm-up of every case, 0 for none.
Environment: AA3_INPUTS folder made by make_inputs.sh (default .work/aa_v3/lyra/inputs), AA3_THREADS threads of the judge (default 2).
The membrane with 465,399 atoms needs 1.3 GB: judge it alone.

The runs of a case:
  start     one step from the input as a new simulation: positions put on the constraints, velocities corrected, centre of mass at rest
  warm      production for 4 to 40 ps; all runs below start from its last state
  steps     positions and velocities of every step, no forces and energies asked for: the kernels of production, judged step by step. Of long runs only the
            last steps are kept, when the pair lists are old
  energies  the same with forces and energies in the files
  restart   like steps, but stopped in the middle and continued from the checkpoint; the step across the gap has to be as good as any other
  graph1, graph2, single   production: frames far apart, twice with the same input and once without CUDA graphs. Held against FP64 dynamics between the
            frames, with up to ten single-precision twins as the measure (aa3judge/follow.py), and against each other"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from aa3judge import files, follow, forces, judge, tpr  # noqa: E402

INPUTS = Path(os.environ.get("AA3_INPUTS", HERE.parents[1] / ".work/aa_v3/lyra/inputs"))
TEN = {"nsttcouple": 10, "nstpcouple": 10, "nstcomm": 50, "nstcalcenergy": 100}
QUIET = {"nstxout": 0, "nstvout": 0, "nstfout": 0, "nstenergy": 0, "nstlog": 0, "nstxout-compressed": 0}
FAST = {"dt": 0.004, "lincs-order": 6, "lincs-iter": 2}
SEMI = {"pcoupl": 5, "pcoupltype": 1, "tau-p": 5.0, "ref-p": np.diag([1.0, 1.0, 1.0]), "compressibility": np.diag([4.5e-5, 4.5e-5, 3e-5])}
NVE = {"tcoupl": 0, "pcoupl": 0}
NPT = {"tcoupl": 6, "tau-t": 0.5, "ref-t": 300.0, "pcoupl": 5, "pcoupltype": 0, "tau-p": 2.0, "ref-p": np.diag([1.0] * 3), "compressibility": np.diag([4.5e-5] * 3)}
LONG = {"rcoulomb": 1.2, "rvdw": 1.2, "rvdw-switch": 1.0, "vdw-modifier": 5}
FLAT = {"tau-p": 1.0, "compressibility": np.diag([4.5e-5] * 3)}


class Case:
    """file, changes, factor for the masses of the hydrogens, steps between two mesh calculations; steps of the warm-up; steps: how many, and how many of them
    are kept; energies and restart: how many; every, halves: distance and number of the frames in production; make: a function that changes the state;
    only: the checks that count for the forces."""

    def __init__(self, file, changes=None, hmr=None, npme=1, warm=10000, steps=(80, 20), energies=6, restart=12, every=50, halves=2, make=None, only=""):
        self.file, self.changes, self.hmr, self.npme, self.warm, self.steps, self.energies = file, changes or {}, hmr, npme, warm, steps, energies
        self.restart, self.every, self.halves, self.make, self.only = restart, every, halves, make, only

    def shorten(self):
        if self.steps:
            n, keep = self.steps
            self.steps, self.warm, self.energies, self.restart = (min(n, 100), min(keep, 16 if n < 200 else 100)), self.warm // 2, min(self.energies, 4), min(self.restart, 12)
            self.every, self.halves = min(self.every, 20), 1


LARGE = {"steps": (64, 8), "energies": 2, "restart": 0, "every": 10, "halves": 1, "warm": 2000}
SMALL = {"steps": (300, 150), "energies": 30, "restart": 20, "warm": 20000}
CASES = {
    "dhfr": Case("dhfr"),                                                                # AMBER99SB-ILDN, TIP3P, 1.0 nm, tail correction
    "dhfr4": Case("dhfr", FAST, 3.0, 2),
    "dhfr-nve": Case("dhfr", {**NVE, "lincs-iter": 2}),
    "crambin": Case("crambin", {"nsttcouple": 5, "nstpcouple": 5, "nstcomm": 10}),       # CHARMM with torsion maps, force switch 1.0 to 1.2 nm
    "crambin4": Case("crambin", FAST, 3.0),
    "gbp": Case("gbp", {"nstpcouple": 20, "nstcomm": 100}, warm=5000),
    "opc": Case("opc"),                                                                  # AMBER19SB, OPC water with four sites
    "opc4": Case("opc4", npme=2),
    "bonds": Case("bonds", {"nstpcouple": 5, "lincs-iter": 2}, every=0),                 # constraints on all bonds
    "restraints": Case("rest", {"nsttcouple": 1, "nstcomm": 0, "comm-mode": 2}, every=0),    # atoms and torsions held, constant volume
    "restraints-all": Case("rest-all", {**FLAT, "ref-p": np.diag([1000.0] * 3)}, every=0),   # the same with references that follow the box, which shrinks
    "restraints-com": Case("rest-com", {**FLAT, "ref-p": np.diag([800.0, 800.0, -400.0])}, every=0),    # two centres, semi-isotropic
    "peptide-held": Case("small", {**FLAT, "ref-p": np.diag([800.0, 800.0, -400.0])}, **SMALL),
    "popc": Case("popc", warm=5000),                                                     # lipid membrane in equilibrium, semi-isotropic, CHARMM36
    "popc4": Case("popc", FAST, 3.0, 2, warm=5000),
    "egfr": Case("egfr", SEMI, **LARGE),                                                 # 465,399 atoms: protein in a membrane, semi-isotropic
    "egfr4": Case("egfr", {**SEMI, **FAST}, 3.0, 2, **LARGE),
    "porin": Case("porin", **LARGE),                                                     # 138,195 atoms made with CHARMM-GUI: three proteins in POPC, NBFIX, 4 fs
    "porin-held": Case("porin-held", **LARGE),                                           # the same in equilibration: 1 fs, positions and torsions held, two centres
    "water": Case("water", {"nsttcouple": 20, "nstpcouple": 20}),                        # nothing but TIP4P-Ew
    "slab": Case("water", {"pcoupl": 0, "fourier-n": (52, 52, 128)}, make="slab"),       # the same water as a film in vacuum
    "opls": Case("opls", {**NPT, "nsttcouple": 1, "nstpcouple": 10, "comm-mode": 0, "lincs-order": 4, "lincs-iter": 1}, **SMALL),    # OPLS-AA, water with four sites
    "tip4p-semi": Case("tip4p", {"lincs-order": 4, "lincs-iter": 2, "tau-t": 0.5, "tau-p": 2.0}, **SMALL),
    "mix4": Case("mix", FAST, 3.0, **SMALL),                                             # fourteen peptides: units with few atoms
    "squeeze": Case("mix", {**LONG, **FAST, **FLAT, "ref-p": np.diag([3000.0] * 3)}, 3.0, **{**SMALL, "warm": 0}),    # the box shrinks by 2.6 %: new plans for the lists
    "stretch": Case("mix", {**LONG, **FLAT, "ref-p": np.diag([-1500.0] * 3)}, **{**SMALL, "warm": 0}),                # and grows by 1.3 %
    "dodecahedron": Case("dodecahedron", {"lincs-order": 4, "lincs-iter": 1}, **SMALL),    # boxes that aren't rectangular: a peptide in TIP4P-Ew, isotropic pressure
    "octahedron": Case("octahedron", FAST, 3.0, 2, **SMALL),                             # CHARMM27 with torsion maps, 4 fs, mesh every second step
    "prism": Case("prism", {"nsttcouple": 5, "nstpcouple": 5}, **SMALL),                 # hexagonal, semi-isotropic, atoms held around one centre
    "aquaporin": Case("aquaporin", **LARGE),                                             # 109,992 atoms: four channels in POPC, hexagonal as published
    "contact": Case("mix", {**LONG, **NVE, "dt": 1e-6}, warm=0, steps=None, energies=1, restart=0, every=0, make="contacts", only="forces in the file"),    # up to 3e7 kJ/mol/nm
}
CARD = ["dhfr", "mix4", "opc4", "popc", "crambin4", "dodecahedron", "prism", "squeeze", "tip4p-semi", "contact", "dhfr4", "octahedron", "opls", "slab", "gbp", "peptide-held", "restraints-com",
        "bonds", "stretch", "water", "restraints-all", "restraints", "aquaporin", "porin", "porin-held", "egfr"]                             # --short, most important first
OPTIONAL = ("dodecahedron", "octahedron", "prism", "aquaporin")                          # make_inputs.sh needs more than the 2026 line of GROMACS for them


def slab(t):
    """The box 2.4 times as high, all molecules whole."""
    S, L = tpr.flatten(t), np.asarray(np.diag(t.box), float)
    x, w = t.x.astype(float), S["SETTLE"]
    group = np.concatenate([w, S["VSITE3"][np.argsort(S["VSITE3"][:, 1]), :1][np.argsort(np.argsort(w[:, 0]))]], 1) if "VSITE3" in S else w
    if group.size != S["n"]:
        raise SystemExit("the slab is made for pure water")
    o = x[w[:, 0]] - L * np.floor(x[w[:, 0]] / L)
    for k in group.T[::-1]:
        x[k] = o + forces.near(x[k] - x[w[:, 0]], L)
    return {"x": x, "box": L * [1, 1, 128 / 52]}


def contacts(t, seed=5):
    """Moves waters and solute atoms along the line to a neighbour until these 60 pairs are 0.12 to 0.24 nm apart. No other pair gets nearer than its pair."""
    S, rng = tpr.flatten(t), np.random.default_rng(seed)
    x, L, w, n = t.x.copy(), S["box"], S["SETTLE"], S["n"]
    owner = np.full(n, -1)
    owner[w.ravel()] = np.repeat(np.arange(len(w)), 3)
    wet = owner >= 0
    held = np.zeros(n, bool)
    held[S["CONSTR"][:, :2].ravel()] = True
    out = {(a, b) for a, b in S["excl"]} | {(b, a) for a, b in S["excl"]}
    solute, loose = np.flatnonzero(~wet), np.flatnonzero(~wet & ~held)
    kinds = [(w[:, 0], solute), (w[:, 1], solute), (w[:, 0], w[:, 0]), (w[:, 1], w[:, 0]), (loose, solute)]
    done, k = set(), 0
    for trial in range(200000):
        b, a = (rng.choice(q) for q in kinds[trial % 5])
        group = w[owner[b]] if wet[b] else np.array([b])
        d = forces.near(x[b] - x[a], L)
        r, want = np.linalg.norm(d), 0.12 + 0.12 * k / 59
        if not want < r < 0.40 or a in group or (a, b) in out or done & {a, *group}:
            continue
        new = x[group] + d * (want / r - 1)
        away = np.linalg.norm(forces.near(new[:, None] - x[None], L), axis=2)
        away[:, group] = 1.0
        if away.min() < (0.999 * want if wet[b] else 0.12):
            continue
        x[group] = new
        done |= {a, *group}
        k += 1
        if k == 60:
            return {"x": x}
    raise SystemExit(f"only {k} contacts")


def last_state(path):
    fr = None
    for fr in files.read_trr(path):
        pass
    return {k: fr[k] for k in ("x", "v", "box")}


def edit(src, changes, hmr=None, **state):
    """The bytes of an input with other settings; velocities keep their kinetic energy when masses change."""
    if hmr:
        t = tpr.read(src)
        old = tpr.flatten(t)["mass"]
        new = tpr.flatten(tpr.read(tpr.edit(src, None, changes, hmr=hmr)))["mass"]
        state["v"] = state.get("v", t.v) * np.sqrt(np.where(new > 0, old / np.where(new > 0, new, 1.0), 1.0))[:, None]
    return tpr.edit(src, None, changes, hmr=hmr, **state)


RUN = r"""#!/usr/bin/env bash
# run.sh PROGRAM : all runs, one after the other. Environment:
#   O=FOLDER     where the results go (default: next to this file)      LIMIT=SECONDS for one run (default 40)      SLOW=FACTOR for all limits (default 1)
#   BUDGET=SECONDS for everything (default 300): what is left then doesn't run      ONLY=PATTERN of names, such as '^(mix4|contact)-'
#   PACK=1 (default): the results into one lyra_out.tar.gz      PACK= : leave them as they are
# Exit code 0 if every run went through. Nothing but the program, bash and coreutils is needed.
K=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); P=$(realpath "${1:-/none}"); O=${O:-$K}; PACK=${PACK-1}; W=$O; [ -z "$PACK" ] || W=$O/lyra_run
[ -x "$P" ] || { echo "usage: $0 PROGRAM"; exit 1; }
mkdir -p "$W" && cd "$W" || exit 1
start=$(date +%s); limit=$((${LIMIT:-40} * ${SLOW:-1})); budget=$((${BUDGET:-300} * ${SLOW:-1})); bad=0; runs=0
new() { # NAME FROM OFFSET:HEX ... : a copy of an input with other settings
  [[ $1 =~ ${ONLY:-.} ]] || return
  local p ok=yes; rm -f "$1.tpr"; cat "$K/$2.tpr" > "$1.tpr" || ok=no # no chmod: some network drives don't allow it
  for p in "${@:3}"; do printf "$(sed 's/../\\x&/g' <<< "${p#*:}")" | dd of="$1.tpr" bs=1 seek="${p%%:*}" conv=notrunc status=none || ok=no; done
  [ $ok = yes ] || { echo "$1: can't write the input" | tee -a runs.txt; bad=$((bad + 1)); rm -f "$1.tpr"; }
}
take() { # NAME FROM ATOMS BOX X V : the last frame of FROM.trr (box, positions, velocities) into NAME.tpr, at these places of the file
  [[ $1 =~ ${ONLY:-.} ]] || return
  [ -s "$2.trr" ] || { echo "$1: no state to start from"; bad=$((bad + 1)); return; }
  local n=$((12 * $3)) a; a=$(($(stat -c %s "$2.trr") - 2 * n - 36))
  put() { dd if="$1.trr" of="$2.tpr" bs=1M iflag=skip_bytes,count_bytes oflag=seek_bytes conv=notrunc status=none skip="$3" seek="$4" count="$5"; }
  put "$2" "$1" $a "$4" 36; put "$2" "$1" $((a + 36)) "$5" $n; put "$2" "$1" $((a + 36 + n)) "$6" $n
}
last() { # NAME BYTES : keeps the end of NAME.trr
  [ ! -s "$1.trr" ] || { tail -c "$2" "$1.trr" > "$1.part" && mv "$1.part" "$1.trr"; }
}
go() { # NAME OPTIONS
  [[ $1 =~ ${ONLY:-.} ]] || return
  local n=$1 s t c left; shift; t=$(date +%s%N); left=$((start + budget - $(date +%s))); runs=$((runs + 1))
  case $n in *-graph[12]) s=${n%?} ;; *-single) s=${n%-single}-graph ;; *) s=$n ;; esac # three runs of the same input
  [ -e "$s.tpr" ] || s=$K/$s
  if [ $left -lt 1 ]; then echo "$n $*: not run, no time left" | tee -a runs.txt; bad=$((bad + 1)); return; fi
  timeout -k 5 $((limit < left ? limit : left)) "$P" -s "$s.tpr" -deffnm "$n" "$@" >> "$n.out" 2>&1; c=$?
  echo "$n $*: exit $c, $((($(date +%s%N) - t) / 1000000)) ms" | tee -a runs.txt
  [ $c = 0 ] || { bad=$((bad + 1)); tail -n 2 "$n.out" | cut -c1-300; }
  rm -f "$n.gro"
}
"""
END = r"""
echo "$runs runs, $bad with a problem, $(($(date +%s) - start)) s" | tee -a runs.txt
if [ -n "$PACK" ]; then
  ls | grep -E '\.(trr|edr|log|out|txt)$' | tar -cf - -T - | gzip -1 > "$O/lyra_out.tar.gz" && gzip -t "$O/lyra_out.tar.gz" && cd "$O" && rm -r "$O/lyra_run"
  (cd "$O" && sha256sum lyra_out.tar.gz | tee lyra_out.sha256; ls -la lyra_out.tar.gz | awk '{print $5 " bytes"}')
fi
[ $bad = 0 ]
"""


def prepare(kit, names, short, steps_warm):
    """One .tpr per case; what the other inputs differ in goes into run.sh, for the program, and into plan.json, for the judge."""
    kit.mkdir(parents=True)
    lines, plan, every_step, size = [], {}, {"nstxout": 1, "nstvout": 1}, 0
    for name in names:
        c = CASES[name]
        if short:
            c.shorten()
        if c.warm and steps_warm is not None:
            c.warm = steps_warm
        base = {**QUIET, **TEN, **c.changes}
        for period, what in (("nsttcouple", "tcoupl"), ("nstpcouple", "pcoupl")):
            if c.changes.get(what) == 0:
                base.pop(period)
        src, start, warm = INPUTS / f"{c.file}.tpr", f"{name}-start", None
        raw = edit(src, {**base, **every_step, "nsteps": 1, "continuation": 0}, c.hmr, **(globals()[c.make](tpr.read(src)) if c.make else {}))
        (kit / f"{start}.tpr").write_bytes(raw)
        t = tpr.read(raw)
        places = " ".join(str(k) for k in [t.natoms] + [t.at + t.where[k][0] for k in ("box", "x", "v")])

        def make(run, more, first=0):
            a, b = np.frombuffer(raw, np.uint8), np.frombuffer(tpr.edit(raw, None, {"continuation": 1, **more}), np.uint8)
            d = np.flatnonzero(a != b)
            cut = [(int(k[0]), b[k[0]:k[-1] + 1].tobytes().hex()) for k in np.split(d, np.flatnonzero(np.diff(d) > 8) + 1)]
            plan[run] = {"from": start, "changes": cut, "warm": warm, "first": first}
            lines.append(f"new {run} {start} " + " ".join(f"{k}:{w}" for k, w in cut))
            if warm:
                lines.append(f"take {run} {warm} {places}")

        def go(run, *options):
            lines.append(" ".join(["go", run, "-npme", str(c.npme), *options]))
            plan.setdefault(run, {"from": start, "changes": [], "warm": None, "first": 0})["npme"] = c.npme
        frame = 120 + 24 * t.natoms
        if not c.only:
            go(start)
        if c.warm:
            make(f"{name}-warm", {"nstxout": c.warm, "nstvout": c.warm, "nstenergy": max(c.warm // 10, 1), "nsteps": c.warm, "continuation": 0})
            go(f"{name}-warm")
            lines.append(f"last {name}-warm {frame}")
            warm = f"{name}-warm"
        size += frame * (3 + 3 * (c.every > 0) * (c.halves + 1) + (c.restart + 1 if c.restart else 0) + (c.energies + 1) * 1.5 + (c.steps[1] + 1 if c.steps else 0))
        if c.steps:
            n, keep = c.steps
            make(f"{name}-steps", {**every_step, "nsteps": n}, n - keep)
            go(f"{name}-steps")
            if keep < n:
                lines.append(f"last {name}-steps {(keep + 1) * frame}")
        if c.restart:
            make(f"{name}-restart", {**every_step, "nsteps": c.restart})
            go(f"{name}-restart", "-nsteps", str(c.restart // 2 + 1))
            go(f"{name}-restart", "-cpi")
        if c.every:
            make(f"{name}-graph", {"nstxout": c.every, "nstvout": c.every, "nsteps": c.halves * c.every})
            plan[f"{name}-graph"]["npme"] = c.npme
            for kind, options in (("graph1", ()), ("graph2", ()), ("single", ("-nograph",))):
                lines.append(" ".join(["go", f"{name}-{kind}", "-npme", str(c.npme), *options]))
        if c.energies:
            make(f"{name}-energies", {**every_step, "nstfout": c.npme, "nstenergy": c.npme, "nstcalcenergy": c.npme, "nsteps": c.energies})
            go(f"{name}-energies")
    (kit / "run.sh").write_text(RUN + "\n".join(lines) + END)
    (kit / "plan.json").write_text(json.dumps(plan, indent=0) + "\n")
    (kit / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n" for f in sorted(kit.iterdir()) if f.name != "SHA256SUMS"))
    print(f"{kit}: {len(names)} cases, {sum(s.startswith('go ') for s in lines)} runs, {sum(f.stat().st_size for f in kit.iterdir()) / 1e6:.1f} MB; about {size / 1e6:.0f} MB of results")


def judge_case(out, kit, name, verbose):
    c, book, good = CASES[name], {}, True
    plan = json.loads((kit / "plan.json").read_text())
    ran = {}
    for line in (out / "runs.txt").read_text().split("\n"):
        if ": exit " in line:
            ran.setdefault(line.split()[0], []).append(line.split(": exit ")[1].split(",")[0])

    def tell(run, ok, text, data=None):
        nonlocal good
        good &= bool(ok)
        lines = text.split("\n")
        print(f"{'PASS' if ok else 'FAIL'} {run}: " + ("\n".join(lines) if verbose else "\n".join([lines[0]] + [s for s in lines[1:] if s.strip().startswith("FAIL")])), flush=True)
        book[run] = {"passed": bool(ok), "text": lines, "data": data}

    def system(run):
        """The input of a run, made from the kit once more, with the state that the script took over from the warm-up."""
        q = plan[run]
        raw = bytearray((kit / f"{q['from']}.tpr").read_bytes())
        for at, new in q["changes"]:
            new = bytes.fromhex(new)
            raw[at:at + len(new)] = new
        y = judge.System(bytes(raw), q["npme"])
        if q["warm"]:
            y.S.update(last_state(out / f"{q['warm']}.trr"))
        return y

    def ended(*runs):
        """False, and a line about it, if one of these runs didn't end well."""
        bad = [f"{r}: exit {' '.join(ran.get(r, ['unknown']))}" for r in runs if ran.get(r) != ["0"] * (2 if r.endswith("-restart") else 1)]
        for b in bad:
            tell(b.split(":")[0], False, b.split(": ")[1])
        return not bad

    if f"{name}-warm" in plan:
        if not ended(f"{name}-warm"):
            return False
        log = [s for s in (out / f"{name}-warm.log").read_text(errors="replace").split("\n") if "rebuilds" in s]
        tell(f"{name}-warm", len(log) == 1, "; ".join(log))
    for kind in ("start", "steps", "energies", "restart"):
        run, t0 = f"{name}-{kind}", time.time()
        if run not in plan or not ended(run):
            continue
        y, first = system(run), plan[run]["first"]
        n = y.t.ir.nsteps - first
        try:
            if not first:
                tell(f"{run}, first frame", *judge.start(y, next(files.read_trr(out / f"{run}.trr"))))
            recs = list(judge.steps(y, out / f"{run}.trr", out / f"{run}.edr"))
            ok, text = judge.report(y, recs, "", only=c.only)
        except (judge.JudgeError, StopIteration, OSError) as e:
            tell(run, False, f"{type(e).__name__} {e}")
            continue
        text = f"{len(recs)} of {n} steps{f', the last ones of {n + first}' if first else ''}, {time.time() - t0:.0f} s\n" + "\n".join(text.split("\n")[1:])
        tell(run, ok and [r["step"] for r in recs] == list(range(first, first + n)), text,
             [{k: r[k] for k in ("step", "v_held", "x_share", "box", "mu", "lambda", "force", "file_force", "energy") if k in r} for r in recs])
    if f"{name}-graph" in plan and ended(*(f"{name}-{k}" for k in ("graph1", "graph2", "single"))):
        y, f = system(f"{name}-graph"), {}
        every, n = y.t.ir.out["nstxout"], y.t.ir.nsteps
        for kind in ("graph1", "graph2", "single"):
            f[kind] = follow.frames(out / f"{name}-{kind}.trr", list(range(0, n + 1, every)))
            if len(f[kind]) != n // every + 1:
                tell(f"{name}-{kind}", False, f"only {len(f[kind])} frames")
        if all(len(k) == n // every + 1 for k in f.values()):
            tell(f"{name}-graph1, first frame", *judge.start(y, f["graph1"][0]))
            one = follow.Stretch(y, f["graph1"][0], every)
            for kind in ("graph1", "single"):
                tell(f"{name}-{kind}", *one.check(f[kind][every]))
            for kind in ("graph2", "single"):
                same = all((f["graph1"][0][k] == f[kind][0][k]).all() for k in ("x", "v", "box"))
                ok, text, data = one.pair(f["graph1"][every], f[kind][every])
                tell(f"{name}-graph1-{kind}", ok and same, text + ("" if same else "; they don't start alike"), data)
            for s in range(every, n, every):
                tell(f"{name}-graph1, step {s}", *follow.Stretch(y, f["graph1"][s], s + every).check(f["graph1"][s + every]))
    if not book:
        tell(name, False, "no runs")
    (out / f"verdict-{name}.json").write_text(json.dumps(book, default=float))
    return good


def table(out):
    """One line for every judged case of a result folder: how close each quantity came to its limit."""
    log = [q for f in sorted(out.glob("*-start.log")) for q in f.read_text(errors="replace").split("\n") if " SMs" in q]
    print(f"{out.name}: {log[0].split(';')[0] if log else 'card unknown'}")
    print(f"{'case':16s}{'':6s}{'steps':>6s} |{'force error / rounding':>23s} |{'relF':>8s} |{'energy':>8s}{'pressure':>9s} |{'box':>5s} |{'graph / twin':>13s}{'repeat / twin':>14s}")
    print(f"{'':16s}{'':6s}{'':>6s} |{'rms (3)':>11s}{'one (10)':>12s} |{'':>8s} |{'% of the limit':>17s} |{'(2)':>5s} |{'(3)':>13s}{'(4.2)':>14s}")
    for name in CASES:
        f = out / f"verdict-{name}.json"
        if not f.exists():
            continue
        book = json.loads(f.read_text())
        recs = [r for v in book.values() if isinstance(v["data"], list) for r in v["data"]]
        far = {k: [max(a / b for q in v["data"]["run"] for a, b in zip(v["data"]["run"][q], v["data"]["twin"][q])) for n, v in book.items() if isinstance(v["data"], dict) and (n.count("graph1-") > 0) == k]
               for k in (False, True)}
        only = CASES[name].only                                                         # a case that is judged by its forces alone
        force = [r[k] for r in recs for k in (("file_force",) if only else ("force", "file_force")) if k in r]
        en = [(k, abs(d[1])) for r in recs if "energy" in r and not only for k, d in r["energy"]["terms"].items()]
        top = lambda q, form: format(max(q), form) if q else "-"
        squeezed = lambda k: k.startswith(("Pres", "Vir"))
        print(f"{name:16s}{'PASS' if all(v['passed'] for v in book.values()) and book else 'FAIL':6s}{len(recs):6d} |{top([q['z_rms'] for q in force], '.2f'):>11s}{top([q['z_max'] for q in force], '.1f'):>12s} |"
              f"{top([r['file_force']['relF'] for r in recs if 'file_force' in r], '.1e'):>8s} |{top([100 * v for k, v in en if not squeezed(k)], '.0f'):>8s}{top([100 * v for k, v in en if squeezed(k)], '.0f'):>9s} |"
              f"{top([abs(b) for r in recs for b in r['box']], '.1f'):>5s} |{top(far[False], '.1f'):>13s}{top(far[True], '.1f'):>14s}")


def main():
    a = sys.argv[1:]
    flags = {k: k in a for k in ("--short", "-v")}
    a, part, warm = [k for k in a if k not in flags], (0, 1), None
    if "--part" in a:
        k = a.index("--part")
        i, n = a[k + 1].split("/")
        part = int(i) - 1, int(n)
        del a[k:k + 2]
    if "--warm" in a:
        k = a.index("--warm")
        warm = int(a[k + 1])
        del a[k:k + 2]
    if a == ["list"]:
        for k, c in CASES.items():
            print(f"{k:12s} {c.file:10s}  mesh every {c.npme} step(s){'  hydrogens x ' + str(c.hmr) if c.hmr else ''}")
        return 0
    if len(a) >= 2 and a[0] == "table":
        for k in a[1:]:
            table(Path(k))
        return 0
    if len(a) >= 2 and a[0] == "prepare" and all(k in CASES for k in a[2:]):
        names = a[2:] or (CARD if flags["--short"] else [k for k in CASES if k != "egfr4"])
        without = [k for k in names if not a[2:] and k in OPTIONAL and not (INPUTS / f"{CASES[k].file}.tpr").exists()]
        if without:
            print(f"WITHOUT {' '.join(without)}: no inputs, see make_inputs.sh")
        prepare(Path(a[1]), [k for k in names if k not in without], flags["--short"], warm)
        return 0
    if len(a) >= 3 and a[0] == "judge" and all(k in CASES for k in a[3:]):
        out, kit = Path(a[1]), Path(a[2])
        plan = json.loads((kit / "plan.json").read_text())
        names = (a[3:] or [c for c in CASES if any(r.rsplit("-", 1)[0] == c for r in plan)])[part[0]::part[1]]
        card = next((s for f in sorted(out.glob("*.log")) for s in f.read_text(errors="replace").split("\n") if "SMs" in s), "card unknown")
        print(card.split(";")[0])
        bad = [c for c in names if not judge_case(out, kit, c, flags["-v"])]
        print(f"{len(names) - len(bad)} of {len(names)} cases PASS" + (f", FAIL: {', '.join(bad)}" if bad else ""))
        return 1 if bad or not names else 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
