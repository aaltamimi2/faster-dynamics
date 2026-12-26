"""PLUMED as part of the judge: the reference library sees the same positions as the program under test, step by step, in a process of its own.

It gets the positions, masses, charges and box in the program's single precision and gives its forces back in double precision. The order of the calls is that of GROMACS
(applied_forces/plumed/plumedforceprovider.cpp); GROMACS takes half of PLUMED's virial into the virial of the forces. If the script asks for the potential energy, PLUMED also
scales all forces and the virial that it is given, as in the patched versions of GROMACS: finish() hands it the complete ones.

BEAD_PLUMED: libplumed.so of PLUMED 2.9 or later (default: next to the program plumed in the path). PLUMED writes its files into the folder it is started in."""
import ctypes
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

BOLTZ = 0.0083144626


# ---------------------------------------------------------------- the process with the library
class _Main(ctypes.Structure):
    _fields_ = [("p", ctypes.c_void_p)]


_HANDLER = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)


class _Nothrow(ctypes.Structure):
    _fields_ = [("ptr", ctypes.c_void_p), ("handler", _HANDLER)]


def _worker():
    a = json.loads(sys.stdin.buffer.readline())
    out, sys.stdout = os.fdopen(os.dup(1), "wb"), sys.stderr                           # PLUMED or a library may print: keep the answers apart
    os.dup2(2, 1)
    lib = ctypes.CDLL(a["lib"], mode=ctypes.RTLD_GLOBAL)
    lib.plumed_create.restype, lib.plumed_create.argtypes = _Main, []
    lib.plumed_finalize.restype, lib.plumed_finalize.argtypes = None, [_Main]
    lib.plumed_cmd_nothrow.restype, lib.plumed_cmd_nothrow.argtypes = None, [_Main, ctypes.c_char_p, ctypes.c_void_p, _Nothrow]
    wrong = []
    handler = _HANDLER(lambda ptr, code, what, opt: wrong.append((what or b"").decode(errors="replace")))
    main = lib.plumed_create()

    def cmd(key, val=None):
        lib.plumed_cmd_nothrow(main, key.encode(), ctypes.cast(val, ctypes.c_void_p) if val is not None else None, _Nothrow(None, handler))
        if wrong:
            raise RuntimeError(f"{key}: {wrong[0]}")

    ref, D, I = ctypes.byref, ctypes.c_double, ctypes.c_int
    arr = lambda v: v.ctypes.data_as(ctypes.c_void_p)                                  # noqa: E731

    def answer(**k):
        out.write(json.dumps(k).encode() + b"\n")
        out.flush()

    try:
        n, api, kind = a["n"], I(0), np.dtype(np.float32 if a["real"] == 4 else float)
        R = ctypes.c_float if a["real"] == 4 else D
        one = R(1.0)
        cmd("setRealPrecision", ref(I(a["real"])))
        for k in ("setMDEnergyUnits", "setMDLengthUnits", "setMDTimeUnits"):
            cmd(k, ref(one))
        cmd("setPlumedDat", ctypes.c_char_p(a["dat"].encode()))
        cmd("getApiVersion", ref(api))
        if api.value > 1 and a["kbt"]:
            cmd("setKbT", ref(R(a["kbt"])))
        if api.value > 2 and a["restart"]:
            cmd("setRestart", ref(I(1)))
        cmd("setNatoms", ref(I(n)))
        cmd("setMDEngine", ctypes.c_char_p(b"gromacs"))
        cmd("setLogFile", ctypes.c_char_p(b"PLUMED.OUT"))
        cmd("setTimestep", ref(R(a["dt"])))
        cmd("init")
        answer(api=api.value)
        read = lambda k: np.frombuffer(sys.stdin.buffer.read(8 * k), float).astype(kind)     # noqa: E731
        m, q = read(n), read(n)
        while True:
            line = sys.stdin.buffer.readline()
            if not line:
                break
            c = json.loads(line)
            if c["do"] == "checkpoint":
                if api.value > 3:
                    cmd("doCheckPoint", ref(I(1)))
                answer(ok=1)
                continue
            if c["do"] == "end":
                break
            x, box, need, stop, bias = read(3 * n), read(9), I(0), I(0), R(0.0)
            cmd("setStepLong", ref(ctypes.c_long(c["step"])))
            cmd("setPositions", arr(x))
            cmd("setMasses", arr(m))
            cmd("setCharges", arr(q))
            cmd("setBox", arr(box))
            cmd("prepareDependencies")
            cmd("isEnergyNeeded", ref(need))
            cmd("shareData")
            cmd("setStopFlag", ref(stop))
            answer(need=need.value)
            if need.value:                                                             # energy, forces and virial of everything else: PLUMED scales them
                e = read(1)
                f, w = read(3 * n), read(9)
                cmd("setEnergy", arr(e))
            else:
                f, w = np.zeros(3 * n, kind), np.zeros(9, kind)
            cmd("setForces", arr(f))
            cmd("setVirial", arr(w))
            cmd("performCalc")
            cmd("getBias", ref(bias))
            answer(stop=stop.value, bias=bias.value)
            out.write(f.astype(float).tobytes() + w.astype(float).tobytes())
            out.flush()
        lib.plumed_finalize(main)
        answer(ok=1)
    except (RuntimeError, struct.error) as e:
        answer(error=str(e))
        sys.exit(1)


# ---------------------------------------------------------------- the judge's side
def length_unit(dat):
    """The unit of length of a script, in nm. PLUMED multiplies the positions and the box of a program in single precision by its reciprocal, in single precision, too: with LENGTH=A all numbers change in the eighth digit."""
    w = re.search(r"^\s*UNITS\b.*?\bLENGTH=(\S+)", Path(dat).read_text(), re.M)
    return 1.0 if w is None else {"nm": 1.0, "A": 0.1, "um": 1000.0, "Bohr": 0.052917721067}.get(w[1]) or float(w[1])


class PlumedError(RuntimeError):
    pass


def library():
    p = os.environ.get("BEAD_PLUMED") or ""
    if not p and shutil.which("plumed"):
        p = str(Path(shutil.which("plumed")).resolve().parents[1] / "lib/libplumed.so")
    if not Path(p).exists():
        raise PlumedError("BEAD_PLUMED must name libplumed.so of PLUMED 2.9 or later")
    return p


def slope(old, f):
    """A bias on the potential energy adds the same share k of its force to every bead. Beads with another bias on top show something else, so k is what more than half of them agree on."""
    size = (old ** 2).sum(1)
    use = size > 1e-6 * size.max()
    k = (f[use] * old[use]).sum(1) / size[use]
    m = float(np.median(k)) if len(k) else 0.0
    return m if (np.abs(k - m) < 1e-9).mean() > 0.5 else 0.0


def _lines(path):
    """The lines of a file of PLUMED, and where in them its data are: [(number of the line, its time)]; no data if its first column isn't the time."""
    text, at, timed = Path(path).read_text(errors="replace").split("\n"), [], False
    for i, w in enumerate(text):
        k = w.split()
        if k[:2] == ["#!", "FIELDS"]:
            timed = k[2:3] == ["time"]
        elif k and k[0][0] != "#":
            at.append((i, float(k[0]) if timed and _NUMBER.match(k[0]) else math.nan))
    return text, at


def _put(path, text):
    new = Path(f"{path}.lyra_new")
    new.write_text("\n".join(text))
    os.replace(new, path)


def take_over(mine, theirs, end):
    """The next part of a run starts from the files that the program has written, not from those of the judge. Only the lines of the last moment (time end) may differ between them: there V79 rounds the
    beads that it puts into the box once more, after PLUMED has seen them (compare_files). A hill that lies a millionth beside the program's moves every bias after it. So these lines are taken from the
    program. Returns {(file, number of the data line): (what the judge had written, what stands there now)}; give_back puts them back in the end, so that they are compared, too."""
    kept = {}
    for p in sorted(Path(mine).iterdir()):
        q = Path(theirs) / p.name
        if not p.is_file() or p.name.startswith("bck.") or not q.is_file():
            continue
        (a, at), (b, bt) = _lines(p), _lines(q)
        for k, ((i, s), (j, t)) in enumerate(zip(at, bt)):
            if abs(s - end) < 2e-6 + 1e-6 * abs(end) and abs(t - end) < 2e-6 + 1e-6 * abs(end) and a[i] != b[j]:
                kept[p.name, k], a[i] = (a[i], b[j]), b[j]
        if any(name == p.name for name, _ in kept):
            _put(p, a)
    return kept


def give_back(mine, kept):
    for name in sorted({name for name, _ in kept}):
        a, at = _lines(Path(mine) / name)
        for (n, k), (old, new) in kept.items():
            if n == name and k < len(at) and a[at[k][0]] == new:
                a[at[k][0]] = old
        _put(Path(mine) / name, a)


DATA = Path(__file__).resolve().parents[1] / "data"


def rounded_network(dat, folder):
    """A script whose network (PYTORCH_MODEL) is off by one unit in the last place of 1 in single precision, now up, now down: data/make_model.py. LibTorch adds up in single precision, and the order
    depends on the vector instructions of the CPU, so on another machine other last digits are right, too. None if the script has no network, or one without such a twin: then nothing is allowed."""
    text, known = Path(dat).read_text(), (DATA / "model.ptc").read_bytes() if (DATA / "model.ptc").exists() else None
    for name in re.findall(r"^\s*(?:\S+:\s*)?PYTORCH_MODEL\b.*?\bFILE=(\S+)", text, re.M):
        p = Path(folder) / name
        if known and p.exists() and p.read_bytes() == known:
            text = text.replace(f"FILE={name}", f"FILE={DATA / 'model_rounded.ptc'}")
    return text if text != Path(dat).read_text() else None


def add_bias(r, L, sites, f, w, k):
    """Adds a bias to r, the result of forces.evaluate. f, w: PLUMED's forces and virial. k: how much it makes of the other forces (slope)."""
    f, w = f.copy(), 0.5 * w
    if sites.any:
        w = w + sites.spread(f, r["x"], L, virial=True)
    r["near"] = r["near"] + f
    r["vir"]["plumed"], r["biased"], r["scale"] = w, f, 1.0 + k
    if "parts" in r:
        r["parts"]["plumed"] = f
    if "noise" in r:
        r["noise"] = np.sqrt(r["noise"] ** 2 + (2e-6 ** 2) * (f ** 2).sum(1))
    return r


class Heard:
    """The bias of steps that PLUMED has seen before: a program that goes back and makes some steps again takes it from the first time. book: step -> Plumed.last; scaled: see Plumed."""
    stop = 0

    def __init__(self, sites, book, scaled=False):
        self.sites, self.book, self.scaled = sites, book, scaled

    def finish(self, s, x, L, r, energy):
        return add_bias(r, L, self.sites, *self.book[s][1:])


class Plumed:
    """One run of PLUMED in a folder. restart: as after mdrun -cpi. Used by step.Stepper(plumed=...).
    shadow: if the script asks for the potential energy, a second PLUMED runs in FOLDER_shadow with an energy that is off by one to two times this much, now up, now down. What it writes
    shows how far each number may be off for an error of the energy that the judge allows (compare_files). The same for a script with a network, whose twin has other last digits (rounded_network).
    twin: the second PLUMED goes on with its own files (again). Otherwise it starts from those that lie in folder now, also after a restart: a run that is judged from its stop on (suite.one_run).
    program: the folder of the program under test, whose files the next part of a run starts from (again, take_over).
    real: 4 = PLUMED itself gets and gives single precision, as from a program (selftest.py); 8 = it gets the rounded numbers in double precision and gives its forces as it has calculated them."""

    def __init__(self, S, dat, folder, restart=False, single=True, shadow=0.0, program=None, kept=None, real=8, twin=False):
        self.made, self.more, self.shadow, self.kept = (S, dat, folder, single, shadow, program, real), shadow, None, kept or {}
        network = rounded_network(dat, folder) if shadow else None
        if shadow and (network or re.search(r"^\s*(\S+:\s*)?ENERGY\b(?!=)", Path(dat).read_text(), re.M)):
            beside, script = Path(f"{folder}_shadow"), dat
            if not twin:
                shutil.rmtree(beside, ignore_errors=True)
                shutil.copytree(folder, beside)
            if network:
                script = beside / "judge_rounded.dat"
                script.write_text(network)
            self.shadow = Plumed(S, script, beside, restart, single)
        r, self.n, self.sites, self.folder = S["tpr"].ir, S["n"], S["sites"], Path(folder)
        self.real = (lambda v: np.asarray(np.asarray(v, np.float32), float)) if single else (lambda v: np.asarray(v, float))      # what the program under test rounds before PLUMED sees it
        u = np.float32(1.0 / length_unit(dat)) if single else 1.0
        self.seen = self.real if u == 1 or real == 4 else (lambda v: (np.asarray(v, np.float32) * u).astype(float) / float(u))      # positions and box
        kbt = float(self.real(float(self.real(r.ensemble_t)) * BOLTZ)) if r.ensemble_t is not None else 0.0     # GROMACS gives no kT if the groups have different temperatures
        env = {**os.environ, "OMP_NUM_THREADS": "1", "PLUMED_NUM_THREADS": "1"}
        self.err = open(self.folder / "judge_plumed.err", "ab")
        self.p = subprocess.Popen([sys.executable, "-B", "-I", str(Path(__file__).resolve()), "worker"], cwd=self.folder, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, env=env)
        self._send({"lib": library(), "real": real, "n": self.n, "dat": str(dat), "kbt": kbt, "restart": int(restart), "dt": float(self.real(r.dt))})
        self._answer()
        self._array(self.real(S["mass"]))
        self._array(self.real(S["charge"]))
        self.bias, self.stop, self.stopped, self.scaled, self.last = 0.0, 0, None, False, None     # stopped: the step in which PLUMED asked for the end of the run

    def _send(self, d):
        try:
            self.p.stdin.write(json.dumps(d).encode() + b"\n")
            self.p.stdin.flush()
        except BrokenPipeError:
            pass                                                                       # _answer tells why

    def _array(self, a):
        try:
            self.p.stdin.write(np.ascontiguousarray(a, float).tobytes())
            self.p.stdin.flush()
        except BrokenPipeError:
            pass

    def _answer(self):
        line = self.p.stdout.readline()
        if not line:
            raise PlumedError(f"PLUMED ended (code {self.p.wait()}): " + (self.folder / "judge_plumed.err").read_text(errors="replace")[-600:])
        d = json.loads(line)
        if "error" in d:
            raise PlumedError(d["error"])
        return d

    def _read(self, k):
        return np.frombuffer(self.p.stdout.read(8 * k), float).copy()

    def finish(self, s, x, L, r, energy):
        """Adds the bias to r, the result of forces.evaluate. energy(): the potential energy, asked for only if the script needs it. A step seen before isn't shown to PLUMED again."""
        from .bonded import rows
        if self.last is None or self.last[0] != s:
            if self.shadow is not None:
                self.shadow.finish(s, x, L, {"near": r["near"], "mesh": r["mesh"], "vir": dict(r["vir"]), "x": r["x"]}, lambda: energy() + self.more * (-1) ** s * (1 + 0.618034 * s % 1))
            self._send({"do": "step", "step": int(s)})
            self._array(self.seen(x))
            self._array(self.seen(rows(np.asarray(L, float))))
            self.scaled = bool(self._answer()["need"])
            old = r["near"] + r["mesh"]
            xi = 2.0 * sum(v for k, v in r["vir"].items() if k != "tail")
            if self.scaled:
                self._array(np.array([energy()]))
                self._array(old)
                self._array(xi)
            d = self._answer()
            self.stop, self.bias = d["stop"], d["bias"]
            if self.stop and self.stopped is None:
                self.stopped = int(s)
            f, w, k = self._read(3 * self.n).reshape(-1, 3), self._read(9).reshape(3, 3), 0.0
            if self.scaled:
                f, w = f - old, w - xi
                k = slope(old, f)
            self.last = (s, f, w, k)
        return add_bias(r, L, self.sites, *self.last[1:])

    def again(self, end=None):
        """Another PLUMED in the same folder, as after a restart of the run at the time end (ps)."""
        self.close(last=False)
        S, dat, folder, single, shadow, program, real = self.made
        if program is not None and end is not None:
            self.kept.update(take_over(folder, program, end))
        return Plumed(S, dat, folder, restart=True, single=single, shadow=shadow, program=program, kept=self.kept, real=real, twin=True)

    def checkpoint(self):
        if self.shadow is not None:
            self.shadow.checkpoint()
        self._send({"do": "checkpoint"})
        self._answer()

    def close(self, last=True):
        if self.shadow is not None:
            self.shadow.close(last)
        if self.p.poll() is None:
            self._send({"do": "end"})
            self._answer()
            self.p.wait(timeout=60)
        self.err.close()
        if last and self.kept:
            give_back(self.folder, self.kept)
            self.kept = {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        if a[0] is None:
            self.close()
        else:
            self.p.kill()
            self.p.wait()


# ---------------------------------------------------------------- its files
_NUMBER = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$|^[-+]?(nan|inf)$")


def read_fields(path):
    """A file of PLUMED (COLVAR, HILLS, ...) as a list of blocks (fields, settings, rows of words); a restart begins a new block."""
    out = []
    for line in open(path):
        w = line.split()
        if not w:
            continue
        if w[0] == "#!":
            if w[1] == "FIELDS":
                out.append((w[2:], {}, []))
            elif w[1] == "SET" and out:
                out[-1][1][w[2]] = " ".join(w[3:])
        elif w[0][0] != "#":
            out[-1][2].append(w)
    return out


def _last_digit(w):
    m = re.match(r"^[-+]?\d*\.?(\d*)(?:[eE]([-+]?\d+))?$", w)
    return 10.0 ** (int(m.group(2) or 0) - len(m.group(1))) if m else 0.0


def _largest(rows, j):
    """The largest number of a column, or 1 if all are smaller."""
    return max([1.0] + [abs(float(r[j])) for r in rows if len(r) > j and _NUMBER.match(r[j]) and math.isfinite(float(r[j]))])


def _change(rows, j):
    """The largest change of a column from one line to the next."""
    v = [float(r[j]) for r in rows if len(r) > j and _NUMBER.match(r[j])]
    v = [abs(b - a) for a, b in zip(v[:-1], v[1:])]
    return max((d for d in v if math.isfinite(d)), default=0.0)


# V79.1 adds up centres, gyration tensors and contacts on the card and gives PLUMED only the sums, so the last digits aren't those of PLUMED's own sums. This share of the largest number of a column is
# allowed then, and at least this much of 1: contacts are added as whole numbers, whose rounding doesn't shrink with the sum. The positions, in single precision, leave a variable hundreds of times more uncertain.
CARD = 1e-10
# PLUMED on another CPU, or built by another compiler: other last digits of a double (cv_56 on a V100's host: 7e-14 of the square of a bias force). A format like %14.8f shows them if a number is large.
DOUBLE = 1e-12


def _same_settings(a, b, card):
    """The lines "#! SET" of a block: the same text. With sums from the card the numbers there (weights of OPES) may be as far apart as those in the lines."""
    return a == b or bool(card) and a.keys() == b.keys() and all(
        a[k] == b[k] or _NUMBER.match(a[k]) and _NUMBER.match(b[k]) and abs(float(a[k]) - float(b[k])) <= 2 * max(_last_digit(a[k]), _last_digit(b[k])) + card * max(1.0, abs(float(a[k]))) for k in a)


ENOUGH = 20                                                        # so many lines of a file loose() looks at, if need be in several tries


def loose(S, dat, start, beside, frames, off):
    """How far does each number that PLUMED writes move if the positions do? PLUMED on the same frames [(step, x, box, potential energy)], as they are and with every coordinate off by up to so much (nm; a number, or one for each bead). A variable
    that hardly changes from line to line, like the shape of a stiff ring (cv_9: GYRATION TYPE=GTPC_2), shows little but its rounding, and no share of its largest change says how large that is.
    start: the files that PLUMED finds; beside: a name for a folder next to those that the script looks for. Yields {name of a file: {(block, column): the largest distance}} after each try, over all tries so far.
    One try says little about a file with a single line, like the hills of a system that comes apart in step 4: of two random numbers of the same size one is more than three times the other in one case of five.
    So there are as many tries as it takes to see ENOUGH lines of each block; a file that has them gets a single one, and a long one gets no wider limit."""
    d, out = Path(f"{beside}_moved"), {}

    def written(rng):
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(start, d)
        try:
            with Plumed(S, dat, d) as p:
                for s, x, L, e in frames:
                    y = np.asarray(x, float) + (np.reshape(off, (-1, 1)) * rng.uniform(-1.0, 1.0, np.shape(x)) if rng else 0.0)
                    p.finish(s, y, L, {"near": np.zeros_like(y), "mesh": np.zeros_like(y), "vir": {"none": np.zeros((3, 3))}, "x": y}, lambda e=e: e)
            return {a.name: _until(read_fields(a)) for a in d.iterdir() if a.is_file() and a.open(errors="replace").readline().split()[:3] == ["#!", "FIELDS", "time"]}
        finally:
            shutil.rmtree(d, ignore_errors=True)
    still, seed, more = written(None), 0, True
    while more:
        seed, more = seed + 1, False
        for name, B in written(np.random.default_rng(seed)).items():
            far = out.setdefault(name, {})
            for k, ((names, _, ra), (_, _, rb)) in enumerate(zip(still.get(name, ()), B)):
                n = min(len(ra), len(rb))                          # at least one: _until leaves out empty blocks
                more |= seed * n < ENOUGH
                for j in range(len(names) if (seed - 1) * n < ENOUGH else 0):
                    far[k, j] = max([far.get((k, j), 0.0), *(abs(float(u[j]) - float(v[j])) for u, v in zip(ra, rb) if len(u) == len(v) == len(names) and _NUMBER.match(u[j]) and _NUMBER.match(v[j]))])
        yield {name: dict(far) for name, far in out.items()}


def _until(blocks, end=math.inf):
    """The lines up to a time (ps). PLUMED writes the head of a file with its first line, so a block without lines isn't there."""
    return [(n, s, r) for n, s, rows_ in blocks if n[:1] == ["time"] and (r := [k for k in rows_ if float(k[0]) < end + 1e-5])]


def compare_files(mine, theirs, units=2.0, shadow=None, ends=(), card=0.0, share=0.0, until=None, moved=None):
    """Every number of theirs (but the time of day) against mine, within some units of the last digit; shadow: the same file of a run with another energy, whose distance is allowed on top. Returns (lines
    compared, list of what is wrong). The time may come from a time step in single precision, as in GROMACS, or in double precision.
    In a file with the outputs of a network (NAME.node-0, ...) it is the largest distance within three lines: a bias depends on the distance of two outputs, and where both are off by the same it isn't seen.
    ends: times (ps) at which a part of the run ended. V79 puts the beads into the box there after PLUMED has seen them, so that the last frame and the checkpoint hold the same numbers. Each bead
    that crosses the boundary is rounded once more, by about a ten-thousandth of what it moves in a step. So there a number may be off by a thousandth of its largest change from line to line.
    card: CARD if the program has added up on the card for PLUMED, otherwise 0. For two runs of their own: share: what a number may be off, of its largest change from line to line; until: only the lines up to
    this time (ps); moved: what loose() has found for this file, of which a number may be off by three times as much."""
    a, b, c = read_fields(mine), read_fields(theirs), {}
    if until is not None:
        a, b = _until(a, until), _until(b, until)
    for k, ((names, _, rs), (_, _, ts)) in enumerate(zip(a, read_fields(shadow) if shadow else ())):
        far = {(i, j): abs(float(w) - float(p)) for i, (u, v) in enumerate(zip(rs, ts)) for j, (p, w) in enumerate(zip(u, v)) if _NUMBER.match(p) and _NUMBER.match(w)}
        near = 3 if any(".node-" in n for n in names) else 0
        c.update({(k, i, j): max(far.get((i + h, j), 0.0) for h in range(-near, near + 1)) for i, j in far})
    bad, lines = [], 0
    if [x[0] for x in a] != [x[0] for x in b]:
        bad.append(f"{len(b)} blocks with fields {[' '.join(x[0])[:80] for x in b][:3]}, not {len(a)} with {[' '.join(x[0])[:80] for x in a][:3]}")
    for k, ((names, sa, ra), (_, sb, rb)) in enumerate(zip(a, b)):
        if not _same_settings(sa, sb, card):
            bad.append(f"block {k + 1}: settings {sb} instead of {sa}")
        if len(ra) != len(rb):
            bad.append(f"block {k + 1}: {len(rb)} lines instead of {len(ra)}")
        for i, (u, v) in enumerate(zip(ra, rb)):
            lines += 1
            if len(u) != len(v):
                bad.append(f"block {k + 1}, line {i + 1}: {len(v)} words instead of {len(u)}")
                continue
            at = float(u[0]) if names[:1] == ["time"] and _NUMBER.match(u[0]) else math.inf
            last = any(abs(at - e) < 2e-6 + 1e-6 * abs(e) for e in ends)
            for j, (name, p, q) in enumerate(zip(names, u, v)):
                same = p == q or name == "clock"
                if not same and _NUMBER.match(p) and _NUMBER.match(q):
                    want, digit = float(p), max(_last_digit(p), _last_digit(q))
                    room = units * digit * (1 + 1e-9) + c.get((k, i, j), 0.0)
                    if abs(want - at) <= 2 * digit + abs(at) * 2.0 ** -24:      # this column shows the time
                        room += abs(want) * 2.0 ** -24
                    if last:
                        room += 1e-3 * _change(ra, j)
                    room += (card + DOUBLE) * _largest(ra, j)
                    if share:
                        room += share * _change(ra, j)
                    if moved:
                        room += 3.0 * moved.get((k, j), 0.0)
                    same = abs(want - float(q)) <= room
                if not same:
                    bad.append(f"block {k + 1}, line {i + 1}, {name}: {q} instead of {p}")
                    break
    return lines, bad


if __name__ == "__main__" and sys.argv[1:] == ["worker"]:
    _worker()
