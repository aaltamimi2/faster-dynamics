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
        n, api, one = a["n"], I(0), D(1.0)
        cmd("setRealPrecision", ref(I(8)))
        for k in ("setMDEnergyUnits", "setMDLengthUnits", "setMDTimeUnits"):
            cmd(k, ref(one))
        cmd("setPlumedDat", ctypes.c_char_p(a["dat"].encode()))
        cmd("getApiVersion", ref(api))
        if api.value > 1 and a["kbt"]:
            cmd("setKbT", ref(D(a["kbt"])))
        if api.value > 2 and a["restart"]:
            cmd("setRestart", ref(I(1)))
        cmd("setNatoms", ref(I(n)))
        cmd("setMDEngine", ctypes.c_char_p(b"gromacs"))
        cmd("setLogFile", ctypes.c_char_p(b"PLUMED.OUT"))
        cmd("setTimestep", ref(D(a["dt"])))
        cmd("init")
        answer(api=api.value)
        read = lambda k: np.frombuffer(sys.stdin.buffer.read(8 * k), float).copy()     # noqa: E731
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
            x, box, need, stop, bias = read(3 * n), read(9), I(0), I(0), D(0.0)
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
                f, w = np.zeros(3 * n), np.zeros(9)
            cmd("setForces", arr(f))
            cmd("setVirial", arr(w))
            cmd("performCalc")
            cmd("getBias", ref(bias))
            answer(stop=stop.value, bias=bias.value)
            out.write(f.tobytes() + w.tobytes())
            out.flush()
        lib.plumed_finalize(main)
        answer(ok=1)
    except (RuntimeError, struct.error) as e:
        answer(error=str(e))
        sys.exit(1)


# ---------------------------------------------------------------- the judge's side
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


class Plumed:
    """One run of PLUMED in a folder. restart: as after mdrun -cpi. Used by step.Stepper(plumed=...).
    shadow: if the script asks for the potential energy, a second PLUMED runs in FOLDER_shadow with an energy that is off by one to two times this much, now up, now down. What it writes
    shows how far each number may be off for an error of the energy that the judge allows (compare_files)."""

    def __init__(self, S, dat, folder, restart=False, single=True, shadow=0.0):
        self.made, self.more, self.shadow = (S, dat, folder, single, shadow), shadow, None
        if shadow and re.search(r"^\s*(\S+:\s*)?ENERGY\b(?!=)", Path(dat).read_text(), re.M):
            twin = Path(f"{folder}_shadow")
            if not restart:
                shutil.rmtree(twin, ignore_errors=True)
                shutil.copytree(folder, twin)
            self.shadow = Plumed(S, dat, twin, restart, single)
        r, self.n, self.sites, self.folder = S["tpr"].ir, S["n"], S["sites"], Path(folder)
        self.real = (lambda v: np.asarray(np.asarray(v, np.float32), float)) if single else (lambda v: np.asarray(v, float))      # what the program under test rounds before PLUMED sees it
        kbt = float(self.real(float(self.real(r.ensemble_t)) * BOLTZ)) if r.ensemble_t is not None else 0.0     # GROMACS gives no kT if the groups have different temperatures
        env = {**os.environ, "OMP_NUM_THREADS": "1", "PLUMED_NUM_THREADS": "1"}
        self.err = open(self.folder / "judge_plumed.err", "ab")
        self.p = subprocess.Popen([sys.executable, "-B", "-I", str(Path(__file__).resolve()), "worker"], cwd=self.folder, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, env=env)
        self._send({"lib": library(), "n": self.n, "dat": str(dat), "kbt": kbt, "restart": int(restart), "dt": float(self.real(r.dt))})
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
        if self.last is not None and self.last[0] == s:
            f, w, k = self.last[1:]
        else:
            if self.shadow is not None:
                self.shadow.finish(s, x, L, {"near": r["near"], "mesh": r["mesh"], "vir": dict(r["vir"]), "x": r["x"]}, lambda: energy() + self.more * (-1) ** s * (1 + 0.618034 * s % 1))
            self._send({"do": "step", "step": int(s)})
            self._array(self.real(x))
            self._array(self.real(rows(np.asarray(L, float))))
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
        f, w = f.copy(), 0.5 * w
        if self.sites.any:
            w = w + self.sites.spread(f, r["x"], L, virial=True)
        r["near"] = r["near"] + f
        r["vir"]["plumed"], r["biased"], r["scale"] = w, f, 1.0 + k
        if "parts" in r:
            r["parts"]["plumed"] = f
        if "noise" in r:
            r["noise"] = np.sqrt(r["noise"] ** 2 + (2e-6 ** 2) * (f ** 2).sum(1))
        return r

    def again(self):
        """Another PLUMED in the same folder, as after a restart of the run."""
        self.close()
        S, dat, folder, single, shadow = self.made
        return Plumed(S, dat, folder, restart=True, single=single, shadow=shadow)

    def checkpoint(self):
        if self.shadow is not None:
            self.shadow.checkpoint()
        self._send({"do": "checkpoint"})
        self._answer()

    def close(self):
        if self.shadow is not None:
            self.shadow.close()
        if self.p.poll() is None:
            self._send({"do": "end"})
            self._answer()
            self.p.wait(timeout=60)
        self.err.close()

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


def _change(rows, j):
    """The largest change of a column from one line to the next."""
    v = [float(r[j]) for r in rows if len(r) > j and _NUMBER.match(r[j])]
    v = [abs(b - a) for a, b in zip(v[:-1], v[1:])]
    return max((d for d in v if math.isfinite(d)), default=0.0)


def compare_files(mine, theirs, units=2.0, shadow=None, ends=()):
    """Every number of theirs (but the time of day) against mine, within some units of the last digit; shadow: the same file of a run with another energy, whose distance is allowed on top. Returns (lines
    compared, list of what is wrong). The time may come from a time step in single precision, as in GROMACS, or in double precision.
    ends: times (ps) at which a part of the run ended. V79 puts the beads into the box there after PLUMED has seen them, so that the last frame and the checkpoint hold the same numbers. Each bead
    that crosses the boundary is rounded once more, by about a ten-thousandth of what it moves in a step. So there a number may be off by a thousandth of its largest change from line to line."""
    a, b = read_fields(mine), read_fields(theirs)
    c = {(k, i, j): float(w) for k, (_, _, rs) in enumerate(read_fields(shadow) if shadow else ()) for i, u in enumerate(rs) for j, w in enumerate(u) if _NUMBER.match(w)}
    bad, lines = [], 0
    if [x[0] for x in a] != [x[0] for x in b]:
        bad.append(f"{len(b)} blocks with fields {[' '.join(x[0])[:80] for x in b][:3]}, not {len(a)} with {[' '.join(x[0])[:80] for x in a][:3]}")
    for k, ((names, sa, ra), (_, sb, rb)) in enumerate(zip(a, b)):
        if sa != sb:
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
                    room = units * digit * (1 + 1e-9) + abs(c.get((k, i, j), want) - want)
                    if abs(want - at) <= 2 * digit + abs(at) * 2.0 ** -24:      # this column shows the time
                        room += abs(want) * 2.0 ** -24
                    if last:
                        room += 1e-3 * _change(ra, j)
                    same = abs(want - float(q)) <= room
                if not same:
                    bad.append(f"block {k + 1}, line {i + 1}, {name}: {q} instead of {p}")
                    break
    return lines, bad


if __name__ == "__main__" and sys.argv[1:] == ["worker"]:
    _worker()
