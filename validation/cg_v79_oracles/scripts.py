#!/usr/bin/env python3
"""Random PLUMED scripts on run inputs that exist: centres, gyration tensors and contacts of many beads, printed and biased at all kinds of steps. The same number always gives the same script, named cv_NUMBER.

    BEAD_PLUMED=.../libplumed.so python3 -B scripts.py INPUTS OUT FIRST-LAST [--text]        INPUTS: folders NAME/run.tpr (systems.py, mixtures.py) or the cases of a kit (NAME/energies.tpr)
Then as with any other system: suite.py prepare KIT OUT, run.sh, suite.py judge.

From V79.1 on PLUMED leaves such sums to the card (contract, section 9). The scripts also hold what has to stay with PLUMED: tilted boxes, NOPBC, PAIR, other functions and units, beads that another action moves.
Every bias is weak enough for the run to last: PLUMED itself tells how large a force each variable puts on a bead."""
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from beadjudge import judge, plumed as pl, tpr  # noqa: E402
from beadjudge.bonded import rows  # noqa: E402

TYPES = ["RADIUS", "RADIUS", "TRACE", "GTPC_1", "GTPC_2", "GTPC_3", "ASPHERICITY", "ACYLINDRICITY", "KAPPA2", "RGYR_1", "RGYR_2", "RGYR_3"]


def atoms(at):
    """A list of beads as PLUMED reads it, with ranges a-b and a-b:step."""
    at, out, k = [int(i) + 1 for i in at], [], 0
    while k < len(at):
        m = k + 1
        step = at[m] - at[k] if m < len(at) else 0
        while step > 0 and m + 1 < len(at) and at[m + 1] - at[m] == step:
            m += 1
        if step > 0 and m - k >= 2:
            out.append(f"{at[k]}-{at[m]}" + (f":{step}" if step > 1 else ""))
            k = m + 1
        else:
            out.append(str(at[k]))
            k += 1
    return ",".join(out)


class Script:
    def __init__(self, number, run):
        self.rng, self.lines, self.args, self.groups, self.centres = np.random.default_rng(7000 + number), [], [], [], []
        self.S = judge.System(run).S
        self.n, self.m, self.at = self.S["n"], self.S["mass"], 0
        self.plain = self.odds(0.65)                                                       # only what the card can take: one other word, and the whole script stays with PLUMED
        self.loose = set()                                                                 # centres and variables that jump when a bead crosses the border of the box
        t, a = self.S["tpr"], 0
        self.molecules = []                                                                # first bead and number of beads of each molecule with four beads or more
        for k in t.blocks:
            size = t.moltypes[k.type].nr
            self.molecules += [(a + i * size, size) for i in range(k.n) if size >= 4]
            a += k.n * size

    def pick(self, *a):
        return a[self.rng.integers(len(a))]

    def odds(self, p):
        return self.rng.random() < p

    def some(self, a, b):
        return float(f"{self.rng.uniform(a, b):.4g}")

    def new(self, word):
        self.at += 1
        return f"{word}{self.at}"

    def group(self, most, least=1, massive=False):
        """Some beads: a molecule, a part of one, a range that cuts molecules, every so many, in any order, or two of these together. No bead twice."""
        for _ in range(100):
            kind = self.pick("molecule", "molecule", "piece", "range", "strided", "scattered", "few", "both", "again")
            if kind == "again" and self.groups:
                k = self.pick(*self.groups)
            elif kind in ("molecule", "piece") and self.molecules:
                a, size = self.pick(*self.molecules)
                k = np.arange(a, a + size)
                if kind == "piece":
                    k = k[int(self.rng.integers(0, size // 2)):][: int(self.rng.integers(1, size + 1))]
                if self.odds(0.2):
                    k = k[::-1]
            elif kind == "strided":
                step, a = int(self.rng.integers(2, 12)), int(self.rng.integers(0, self.n // 2))
                k = np.arange(a, self.n, step)[: int(self.rng.integers(2, most + 1))]
            elif kind == "scattered":
                k = self.rng.choice(self.n, size=int(self.rng.integers(2, min(most, 150) + 1)), replace=False)
                k = np.sort(k) if self.odds(0.5) else k
            elif kind == "few":
                k = self.rng.choice(self.n, size=int(self.rng.integers(1, 5)), replace=False)
            elif kind == "both" and self.molecules:
                a, size = self.pick(*self.molecules)
                b = int(self.rng.integers(0, self.n - 40))
                k = np.arange(b, min(self.n, b + int(self.rng.integers(2, most))))
                k = np.concatenate([np.arange(a, a + size), k[(k < a) | (k >= a + size)]])
            else:
                a = int(self.rng.integers(0, self.n - 8))
                k = np.arange(a, min(self.n, a + int(self.rng.integers(least, most + 1))))
            k = k[:most]
            if len(k) >= least and (not massive or self.m[k].sum() > 0):
                self.groups.append(k)
                return k
        raise RuntimeError("no group found")

    def add(self, text, *args):
        """args: what other actions may use, with the size that a change of it has: (name, scale). A variable that jumps gets a large one, so that every spring on it is a soft one."""
        name, what = text.split(": ", 1)
        if " NOPBC" in text or what.startswith(("POSITION", "DIPOLE")) or "COMPONENTS" in text or self.loose & set(re.split(r"[ ,=]", what)):
            self.loose |= {name, *(v for v, _ in args)}
            args = [(v, max(15 * k, 0.3)) for v, k in args]
        self.lines.append(text)
        self.args += args

    def place(self, c):
        """What a centre is made of: two of the same beads are at the same place, and an angle or a torsion through both has no value."""
        return next((re.search(r"(?:ATOMS|AT)=(\S+)", k)[1] for k in self.lines if k.startswith(f"{c}: ")), c)

    def centre(self):
        """A centre of many beads, or one that exists already, or a single bead."""
        if self.centres and self.odds(0.35):
            return self.pick(*self.centres)
        if self.odds(0.1):
            return str(int(self.rng.integers(1, self.n + 1)))
        c, how = self.new("c"), self.pick("COM", "COM", "COM", "CENTER", "MASS", "WEIGHTS", "WEIGHTS", "virtual", "CENTER" if self.plain else "fixed", "COM" if self.plain else "PHASES")
        if how == "virtual" and len(self.centres) >= 2:                                     # a centre of centres and beads
            some = [str(k) for k in self.rng.choice(self.centres, size=2, replace=False)] + [atoms(self.group(6))]
            self.add(f"{c}: CENTER ATOMS={','.join(some)}")
        elif how == "fixed":
            self.add(f"{c}: FIXEDATOM AT={self.some(0, 5)},{self.some(0, 5)},{self.some(0, 5)}")
        else:
            k = self.group(self.pick(20, 200, 900), massive=how in ("COM", "MASS"))
            nopbc = " NOPBC" if self.odds(0.12) and how != "PHASES" and not self.plain else ""
            if how == "WEIGHTS":
                k = k[:60]
                w = self.rng.uniform(0.1, 3.0, len(k)) * np.where(self.rng.random(len(k)) < 0.15, 0.0, 1.0)
                w[0] = 1.0
                self.add(f"{c}: CENTER ATOMS={atoms(k)} WEIGHTS={','.join(f'{v:.3g}' for v in w)}{nopbc}")
            else:
                self.add(f"{c}: {'COM' if how == 'COM' else 'CENTER'} ATOMS={atoms(k)}{' MASS' if how == 'MASS' else ' PHASES' if how == 'PHASES' else ''}{nopbc}")
        self.centres.append(c)
        return c

    def variable(self, L):
        """One more variable."""
        what = self.pick("contacts", "contacts", "contacts", "gyration", "gyration", "distance", "distance", "distance", "angle", "torsion", "position", "distance" if self.plain else "other")
        v, nopbc = self.new(what[0]), " NOPBC" if self.odds(0.15) and not self.plain else ""
        if what == "contacts":
            a = self.group(self.pick(8, 60, 400, 900))
            two = self.odds(0.75) or len(a) < 2
            b = self.group(self.pick(8, 60, 400, 900)) if two else None
            r0 = self.some(0.3, 0.9)
            nn = int(self.pick(6, 6, 6, 2, 4, 5, 8, 10, 12))
            mm = int(self.pick(0, 2 * nn, 2 * nn, nn + 2, nn + 5, 3 * nn))
            d0, far = self.pick(0.0, 0.0, self.some(0.02, 0.4)), ""
            how = self.pick("plain", "plain", "plain", "switch", "switch", "switch" if self.plain else "other")
            if how == "plain":
                f = f"R_0={r0} NN={nn} MM={mm}" + (f" D_0={d0}" if d0 else "")
            elif how == "switch":
                f = f"SWITCH={{RATIONAL R_0={r0} NN={nn} MM={mm}" + (f" D_0={d0}" if d0 else "") + (far := f" D_MAX={self.some(r0 + d0 + 0.3, 2.4)}" if self.odds(0.7) else "") + (" NOSTRETCH" if self.odds(0.3) else "") + "}"
            else:
                f = "SWITCH={" + self.pick(f"EXP R_0={r0}", f"GAUSSIAN R_0={r0} D_0={d0}", f"TANH R_0={r0}", f"CUBIC D_0={d0} D_MAX={self.some(d0 + 0.5, 2.0)}", f"SMAP R_0={r0} A=4 B=3") + "}"
            pair = two and len(a) == len(b) and self.odds(0.3) and not self.plain
            lists = f" NLIST NL_CUTOFF={self.some(max(0.6, r0), 2.2)} NL_STRIDE={int(self.rng.integers(1, 12))}" if self.odds(0.6) or len(a) * (len(b) if two else len(a)) > 300000 or self.plain and not far else ""
            if two and self.centres and self.odds(0.07):                                    # contacts with a centre
                b = None
                f = f"GROUPB={self.pick(*self.centres)} " + f
            self.add(f"{v}: COORDINATION GROUPA={atoms(a)} " + (f"GROUPB={atoms(b)} " if b is not None else "") + f + (" PAIR" if pair else "") + lists + nopbc, (v, 1.0))
        elif what == "gyration":
            k = self.group(self.pick(20, 200, 900), least=4, massive=True)
            self.add(f"{v}: GYRATION TYPE={self.pick(*TYPES)} ATOMS={atoms(k)}{' MASS_WEIGHTED' if self.odds(0.4) else ''}{nopbc}", (v, 0.1))
        elif what == "distance":
            a, b = self.centre(), self.centre()
            if self.place(a) == self.place(b):
                b = str(int(self.rng.integers(1, self.n + 1)))
            how = self.pick("", "", " COMPONENTS", " COMPONENTS", " SCALED_COMPONENTS")
            self.add(f"{v}: DISTANCE ATOMS={a},{b}{how}{nopbc}", *([(v, 0.1)] if not how else [(f"{v}.{k}", 0.1 if how == " COMPONENTS" else 0.02) for k in ("xyz" if how == " COMPONENTS" else "abc")]))
        elif what in ("angle", "torsion"):
            k = []
            while len(k) < (3 if what == "angle" else 4):
                c = self.centre()
                if self.place(c) not in map(self.place, k):
                    k.append(c)
            self.add(f"{v}: {what.upper()} ATOMS={','.join(k)}{nopbc}", (v, 0.2))
            self.loose |= {v} if what == "torsion" else set()                              # it jumps at 180 degrees, which RESTRAINT and METAD know, but ABMD doesn't
        elif what == "position":
            self.add(f"{v}: POSITION ATOM={self.centre()}{nopbc}", *[(f"{v}.{k}", 0.1) for k in "xyz"])
        else:
            a, b = self.centre(), self.centre()
            if a == b:
                b = str(int(self.rng.integers(1, self.n + 1)))
            line = self.pick(f"{v}: VOLUME", f"{v}: CELL", f"{v}: TIME", f"{v}: DISTANCES GROUPA={a} GROUPB={b} MEAN", f"{v}: DIPOLE GROUP={atoms(self.group(60, least=2))}")
            self.add(line, *{"VOLUME": [(v, 3.0)], "CELL": [(f"{v}.{k}", 0.05) for k in ("ax", "by", "cz")], "TIME": [], "DISTANCES": [(f"{v}.mean", 0.1)], "DIPOLE": [(v, 1.0)]}[line.split()[1]])


def bias(q, v, scale, value, F, first, stiffest):
    """A line of PLUMED with a bias on variable v that has this value now. F: the largest force on it at the start or, for a bias that grows, later. first: one that acts from the first step on. stiffest: the spring that
    the time step can stand on this variable, if it acts in every step."""
    b = q.new("b")
    d = scale * q.some(0.5, 2.0)
    n = int(q.rng.integers(2, 6)) if q.odds(0.3) else 1
    stride, F = f" STRIDE={n}" if n > 1 else "", np.sign(F) * min(abs(F), stiffest / n ** 2 * d)
    how = q.pick("RESTRAINT", "RESTRAINT", "SLOPE", "UPPER_WALLS", "LOWER_WALLS", *([] if first else ["near", "MOVINGRESTRAINT", "METAD", "METAD", "METAD", *([] if v in q.loose else ["ABMD"])]))
    if how == "RESTRAINT":
        return f"{b}: RESTRAINT ARG={v} AT={value + d * np.sign(F):.8g} KAPPA={abs(F) / d:.8g}{stride}"
    if how == "SLOPE":
        return f"{b}: RESTRAINT ARG={v} AT={value:.8g} KAPPA={abs(F) / d:.8g} SLOPE={-F:.8g}{stride}"
    if how == "UPPER_WALLS":
        return f"{b}: UPPER_WALLS ARG={v} AT={value - d:.8g} KAPPA={abs(F) / (2 * d):.8g}{stride}"
    if how == "LOWER_WALLS":
        return f"{b}: LOWER_WALLS ARG={v} AT={value + d:.8g} KAPPA={abs(F) / (2 * d):.8g}{stride}"
    if how == "near":                                                                       # a wall right beside the value: it comes and goes during the run
        return f"{b}: {q.pick('UPPER_WALLS', 'LOWER_WALLS')} ARG={v} AT={value + 0.01 * scale * q.some(-1, 1):.8g} KAPPA={min(abs(F) / (0.2 * scale), stiffest):.8g}"
    if how == "MOVINGRESTRAINT":
        return f"{b}: MOVINGRESTRAINT ARG={v} STEP0=0 AT0={value:.8g} KAPPA0={abs(F) / d:.8g} STEP1=200 AT1={value + 2 * d * np.sign(F):.8g} KAPPA1={abs(F) / d:.8g}"
    if how == "ABMD":
        return f"{b}: ABMD ARG={v} TO={value + 3 * d * np.sign(F):.8g} KAPPA={min(abs(F) / d, stiffest / (36 * d * d)):.8g}"
    pace, more = int(q.rng.integers(1, 7)), " BIASFACTOR=8 TEMP=300" if q.odds(0.4) else ""
    return f"{b}: METAD ARG={v} PACE={pace} HEIGHT={abs(F) * d / 6:.8g} SIGMA={d:.8g} FILE=HILLS_{b}{more}"


def once(S, text, folder, x, L):
    """What PLUMED makes of a script in one step: all variables, the largest force on a bead, the sum of all, and the sum of force^2 / mass: times a spring, that is the square of the frequency that it causes."""
    for p in folder.iterdir():
        p.unlink()
    (folder / "try.dat").write_text(text)
    with pl.Plumed(S, folder / "try.dat", folder) as p:
        r = p.finish(0, x, L, {"near": np.zeros((S["n"], 3)), "mesh": np.zeros((S["n"], 3)), "vir": {}, "x": x}, lambda: 0.0)
    out = {}
    if (folder / "ALL").exists():
        w = (folder / "ALL").read_text().split("\n")
        out = dict(zip(w[0].split()[2:], map(float, next(k for k in w if k.strip() and k[0] != "#").split())))
    f = np.sqrt((r["biased"] ** 2).sum(1))
    return out, float(f.max()), float(f.sum()), float((f ** 2 / np.maximum(S["mass"], 20.0)).sum())


def inside(x, L):
    """Where PLUMED gets to see the beads: in the box. With NOPBC that makes other variables, and walls beside the wrong value would tear the system apart."""
    H = np.asarray(rows(L), float)
    for k in (2, 1, 0):
        x = x - np.floor(x[:, k : k + 1] / H[k, k]) * H[k]
    return x


def write(number, inputs, out):
    rng = np.random.default_rng(7000 + number)
    block = [p for p in inputs if p[1]] if rng.random() < 0.85 else [p for p in inputs if not p[1]]
    source = block[rng.integers(len(block))][0]
    q = Script(number, source)
    q.rng = rng
    S = q.S
    x, L = inside(S["x"].astype(float), S["box"]), S["box"]
    noise = np.random.default_rng(1).normal(scale=3e-7, size=x.shape)
    units = q.pick(*["UNITS LENGTH=nm ENERGY=kj/mol TIME=ps\n"] * 8, "", "", *([] if q.plain else ["UNITS LENGTH=A ENERGY=kcal/mol\n"]))
    more = 10.0 if "LENGTH=A" in units else 1.0
    whole = f"WHOLEMOLECULES{q.pick('', '', ' STRIDE=2')} " + " ".join(f"ENTITY{k}={atoms(q.group(60, least=2))}" for k in range(int(q.rng.integers(1, 3)))) + "\n" if q.odds(0.3) else ""
    around = f"WRAPAROUND ATOMS={atoms(q.group(60, least=2))} AROUND={atoms(q.group(4))}\n" if q.odds(0.1) and not q.plain else ""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        want, start = int(q.rng.integers(3, 8)), units + whole + around
        while want:
            kept = (q.lines[:], q.args[:], q.centres[:])
            q.variable(L)
            try:                                                                              # PLUMED itself says whether a line is allowed; a value that isn't a number is no variable
                got, near = (once(S, start + "\n".join(q.lines) + "\nPRINT ARG=* FILE=ALL FMT=%.10g\n", tmp, y, L)[0] for y in (x, x + noise))
                assert all(np.isfinite(list(got.values()))), "not finite"
                assert all(abs(near[k] - got[k]) < 1e-4 * max(1.0, abs(got[k])) for k in got), "rounding decides its value"      # such as a torsion through the same centre twice
                want -= 1
            except (pl.PlumedError, AssertionError) as err:
                print(f"  cv_{number}: left out {q.lines[-1][:90]}: {str(err).strip().splitlines()[-1][:120]}", flush=True)
                q.lines, q.args, q.centres = kept
        biased, lines = [], []
        for k in q.rng.permutation(len(q.args)):
            v, scale = q.args[k]
            if len(biased) >= 4 or (biased and q.odds(0.35)):
                continue
            _, slope, all_, fast = once(S, start + "\n".join(q.lines) + f"\nRESTRAINT ARG={v} AT={got[v]:.10g} KAPPA=0 SLOPE=1\n", tmp, x, L)
            if not np.isfinite(slope) or slope < 1e-7:
                continue
            F = min(10 ** q.some(0.7, 2.3) / slope, 4000 / all_) * q.pick(-1, 1)                # 5 to 200 kJ/(mol nm) on the bead that gets the most, and no large group that flies away
            lines.append(bias(q, v, scale * more, got[v], F, not lines, 0.1 / (S["tpr"].ir.dt ** 2 * fast)))
            biased.append(v)
        some = [v for v, _ in q.args if q.odds(0.8)] or [q.args[0][0]]
        prints = [f"PRINT ARG={','.join(some)} STRIDE={q.pick(1, 1, 2, 3, 5)} FILE=COLVAR FMT=%14.8f"]
        if q.odds(0.5):
            prints.append(f"PRINT ARG=* STRIDE={q.pick(1, 4, 5, 7)} FILE=ALL FMT=%14.8f")
        if q.odds(0.1):
            prints.append("" if q.plain else f"DUMPDERIVATIVES ARG={q.pick(*q.args)[0]} STRIDE={q.pick(3, 5)} FILE=DERIVATIVES FMT=%14.8f")
        text = start + "\n".join(q.lines + lines + prints) + "\n"
        _, f, *_ = once(S, text, tmp, x, L)
    d = out / f"cv_{number}"
    shutil.rmtree(d, ignore_errors=True)
    (d / "plumed_start").mkdir(parents=True)
    shutil.copyfile(source, d / "run.tpr")
    shutil.copyfile(HERE / "data/model.ptc", d / "model.ptc")
    (d / "index.ndx").write_text(f"[ System ]\n{' '.join(map(str, range(1, q.n + 1)))}\n")
    (d / "plumed.dat").write_text(text)
    (d / "source").write_text(Path(source).parent.name + "\n")
    print(f"cv_{number}: on {Path(source).parent.name}, {q.n} beads, {len(q.args)} variables, {len(lines)} biased, at most {f:.1f} kJ/(mol nm) on a bead at the start", flush=True)
    return text


def main():
    a = [k for k in sys.argv[1:] if not k.startswith("--")]
    out, (first, last) = Path(a[1]), map(int, a[2].split("-"))
    inputs = []
    for p in sorted([*Path(a[0]).glob("*/run.tpr"), *Path(a[0]).glob("*/energies.tpr")]):
        try:
            t = tpr.read(p)
            charges = int(np.count_nonzero(tpr.flatten(t)["charge"]))
        except Exception:                                                                     # tables and other things that the judge doesn't read
            continue
        H = np.asarray(t.box, float)
        if t.natoms <= 4000 and charges <= 1500 and not (p.parent / "plumed.dat").exists() and t.ir.etc in (0, 6) and not p.parent.name.startswith("opt_"):      # these are for one setting each
            inputs.append((p, not np.abs(H - np.diag(np.diag(H))).any()))
    print(f"{len(inputs)} run inputs, {sum(b for _, b in inputs)} of them in rectangular boxes")
    for k in range(first, last + 1):
        text = write(k, inputs, out)
        if "--text" in sys.argv:
            print(re.sub(r"(\S{140})\S+", r"\1...", text))


if __name__ == "__main__":
    main()
