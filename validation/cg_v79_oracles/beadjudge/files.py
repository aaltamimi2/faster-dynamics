"""Files of a run: .trr, .edr (single or double precision), .xvg, spot dumps. Own readers, fail on anything unexpected."""
import os
import re
import struct
import time
from pathlib import Path

import numpy as np


# names of energy terms in GROMACS 2021 and today
OLD_NAMES = {"Restricted Angles": "Restr. Angles", "Restricted Dih.": "Restr. Dih.", "Flat-bottom posres": "Flat-b. P-R."}


class FileError(Exception):
    pass


def read_trr(path, want=None):
    """Yields frames as dicts: step, t, lam, box (three edges, or the matrix of a tilted box), x, v, f (None if not in the frame), double. want(step) -> False skips the data."""
    with open(path, "rb") as fh:
        while True:
            head = fh.read(12)
            if not head:
                return
            if len(head) < 12:
                raise FileError(f"{path}: cut off in a frame header")
            magic, _, n = struct.unpack(">iii", head)
            if magic != 1993 or not 0 < n < 100:
                raise FileError(f"{path}: not a .trr file")
            fh.read((n + 3) // 4 * 4)
            h = struct.unpack(">13i", fh.read(52))
            box_b, vir_b, pres_b, x_b, v_b, f_b, natoms, step = h[2], h[3], h[4], h[7], h[8], h[9], h[10], h[11]
            if h[0] or h[1] or h[5] or h[6]:
                raise FileError(f"{path}: unknown parts in a frame")
            size = box_b // 9 if box_b else (x_b or v_b or f_b) // (3 * natoms)
            if size not in (4, 8):
                raise FileError(f"{path}: numbers of {size} bytes")
            real = ">f8" if size == 8 else ">f4"
            t, lam = np.frombuffer(fh.read(2 * size), real)
            total = box_b + vir_b + pres_b + x_b + v_b + f_b
            if want is not None and not want(step):
                fh.seek(total, 1)
                continue
            raw = fh.read(total)
            if len(raw) != total:
                raise FileError(f"{path}: cut off in the frame of step {step}")
            at, out = 0, {"step": step, "t": float(t), "lam": float(lam), "double": size == 8}
            for key, b in (("box", box_b), ("vir", vir_b), ("pres", pres_b), ("x", x_b), ("v", v_b), ("f", f_b)):
                out[key] = np.frombuffer(raw, real, b // size, at).reshape(-1, 3).astype(np.float64) if b else None
                at += b
            m = out["box"]
            if m is None or np.abs(np.triu(m, 1)).max() > 0:
                raise FileError(f"{path}: frame without a box, or one whose vectors don't have the usual form")
            if np.abs(np.tril(m, -1)).max() == 0:
                out["box"] = np.diag(m).copy()
            for key in "xvf":
                if out[key] is not None and len(out[key]) != natoms:
                    raise FileError(f"{path}: {key} has {len(out[key])} of {natoms} atoms")
            yield out


def read_spots(folder, n):
    """Spot dumps (GMX5X_SPOT_STEPS) of a folder as frames in the order of the input, by step: files v73-...-spot-STEP.bin with a line "V73LE1 spot STEP", records "KEY BYTES" with their
    data, and END. They hold the state in front of a step and the force that its update used, also in the middle of a graph. spread: forces of sites have gone to their beads."""
    found = {int(m[1]): p for p in Path(folder).iterdir() for m in [re.fullmatch(r"v73-.*-spot-(\d+)\.bin", p.name)] if m}
    if not found:
        raise FileError(f"{folder}: no spot dumps")
    for s in sorted(found):
        r, p = {}, found[s]
        with open(p, "rb") as fh:
            head = fh.readline(200).split()
            if head[:2] != [b"V73LE1", b"spot"] or int(head[2]) != s:
                raise FileError(f"{p}: not the spot dump of step {s}")
            while True:
                w = fh.readline(200).split()
                if w == [b"END"]:
                    break
                if len(w) != 2 or w[0].decode() in r:
                    raise FileError(f"{p}: cut off, or a record twice")
                r[w[0].decode()] = fh.read(int(w[1]))
                if len(r[w[0].decode()]) != int(w[1]):
                    raise FileError(f"{p}: cut off in {w[0].decode()}")
        out, o = {"step": s, "t": None, "double": False}, np.arange(n)
        if "original" in r:                                         # slot -> bead of the input
            o = np.frombuffer(r["original"], "<i4")
            if len(o) != n or not np.array_equal(np.sort(o), np.arange(n)):
                raise FileError(f"{p}: the order of the beads is no permutation")
        for k in "xvf":
            a = np.frombuffer(r[k], "<f4")
            if a.size not in (3 * n, 4 * n):
                raise FileError(f"{p}: {a.size} numbers in {k}")
            out[k] = np.empty((n, 3))
            out[k][o] = a.reshape(n, -1)[:, :3]
        b = np.frombuffer(r["box"], "<f4").astype(float)
        if b.size == 9 and np.abs(b.reshape(3, 3) - np.diag(b[::4])).max() == 0:
            b = b[::4]
        out["box"], flags = b.copy() if b.size == 3 else b.reshape(3, 3).copy(), int(np.frombuffer(r["flags"], "<i4")[0]) if "flags" in r else 0
        out["spread"] = bool(flags & 16)
        yield out


def write_spots(folder, frames, seed=1):
    """Frames as spot dumps, the beads in a random order and four numbers wide. For the self-test."""
    rng = np.random.default_rng(seed)
    for f in frames:
        o, L = rng.permutation(len(f["x"])).astype("<i4"), np.asarray(f["box"])
        wide = lambda a: np.c_[np.asarray(a)[o], np.zeros(len(o))].astype("<f4").tobytes()       # noqa: E731
        with open(Path(folder) / f"v73-0-spot-{f['step']}.bin", "wb") as fh:
            fh.write(f"V73LE1 spot {f['step']}\n".encode())
            for k, d in (("x", wide(f["x"])), ("v", wide(f["v"])), ("f", wide(f["f"])), ("box", (np.diag(L) if L.ndim == 1 else L).astype("<f4").tobytes()), ("original", o.tobytes()),
                         ("flags", np.array([16], "<i4").tobytes())):
                fh.write(f"{k} {len(d)}\n".encode() + d)
            fh.write(b"END\n")


def write_trr(path, frames, double=False):
    real, size = (">f8", 8) if double else (">f4", 4)
    with open(path, "wb") as fh:
        for fr in frames:
            n = len(fr["x"] if fr.get("x") is not None else fr["v"])
            b = [3 * n * size if fr.get(k) is not None else 0 for k in "xvf"]
            fh.write(struct.pack(">iii", 1993, 13, 12) + b"GMX_trn_file")
            fh.write(struct.pack(">13i", 0, 0, 9 * size, 0, 0, 0, 0, b[0], b[1], b[2], n, fr["step"], 0))
            fh.write(np.array([fr.get("t", 0.0), 0.0]).astype(real).tobytes())
            box = np.asarray(fr["box"], float)
            fh.write((np.diag(box) if box.ndim == 1 else box).astype(real).tobytes())
            for k in "xvf":
                if fr.get(k) is not None:
                    fh.write(np.asarray(fr[k]).astype(real).tobytes())


def read_edr(path):
    """Energy file of format 5: list of dicts {name: value} with 'step' and 't'. Reads the last value of each term, not the sums."""
    d = memoryview(open(path, "rb").read())
    at = 0

    def ints(n, kind="i"):
        nonlocal at
        v = struct.unpack_from(f">{n}{kind}", d, at)
        at += struct.calcsize(f">{n}{kind}")
        return v

    def text():
        nonlocal at
        n = ints(1)[0]
        if not 0 <= n < 200:
            raise FileError(f"{path}: a name of {n} characters")
        v = bytes(d[at:at + n]).decode("latin-1")
        at += (n + 3) // 4 * 4
        return v

    magic, version, nre = ints(3)
    if magic != -55555 or version != 5 or not 0 < nre < 500:
        raise FileError(f"{path}: not an energy file of version 5")
    names = []
    for _ in range(nre):
        names.append(text())
        text()
    names = [OLD_NAMES.get(k, k) for k in names]
    if names.count("Improper Dih.") == 2:                          # before 2024 harmonic and periodic impropers had the same name, in this order
        names[len(names) - 1 - names[::-1].index("Improper Dih.")] = "Per. Imp. Dih."
    if len(set(names)) != nre:
        raise FileError(f"{path}: a term appears twice")
    out = []
    while at < len(d):
        start, real = at, None                                     # a frame starts with -2e10 in the precision of the file
        for size, kind in ((4, "f"), (8, "d")):
            if abs(struct.unpack_from(f">{kind}", d, at)[0] + 2e10) < 1e3:
                real = (size, kind)
        if real is None:
            raise FileError(f"{path}: the frame at byte {start} doesn't start as it should")
        at += real[0]
        if ints(2) != (-7777777, 5):
            raise FileError(f"{path}: the frame at byte {start} has another version")
        t, = ints(1, "d")
        step, = ints(1, "q")
        nsum, = ints(1)
        ints(1, "q")
        ints(1, "d")
        n, _, nblock = ints(3)
        if nblock:
            raise FileError(f"{path}: blocks in an energy file are not supported")
        ints(3)
        if n not in (0, nre):
            raise FileError(f"{path}: {n} of {nre} terms in the frame of step {step}")
        size, kind = real
        rec = {"step": step, "t": t}
        width = 3 * size if nsum > 0 else size
        vals = np.frombuffer(d, f">f{size}", n * width // size, at).astype(float)
        vals = vals.reshape(n, -1)
        at += n * width
        rec.update(zip(names, vals[:, 0]))
        out.append(rec)
    return out


def read_xvg(path):
    names, rows = [], []
    for line in open(path):
        if line[:1] == "@":
            w = line.split()
            if len(w) > 3 and w[1][:1] == "s" and w[2] == "legend":
                names.append(line.split('"')[1])
        elif line[:1] not in "#" and line.strip():
            rows.append([float(v) for v in line.split()])
    return names, np.array(rows)


def read_gro(path):
    """x, v and box of a .gro as mdrun writes it: three decimals, four for velocities."""
    with open(path) as fh:
        next(fh)
        n = int(next(fh))
        a = np.array([[float(w[k : k + 8]) for k in range(20, 68, 8)] for w in (next(fh) for _ in range(n))])
        b = [float(w) for w in next(fh).split()]
    if len(a) != n or len(b) not in (3, 9):
        raise FileError(f"{path}: {len(a)} of {n} beads, box of {len(b)} numbers")
    return a[:, :3], a[:, 3:], np.array(b) if len(b) == 3 else np.array([[b[0], b[3], b[4]], [b[5], b[1], b[6]], [b[7], b[8], b[2]]])


def write_edr(path, names, records):
    """Energy file in double precision, as read_edr reads it. records: dicts with 'step', 't' and the names."""
    def text(s):
        b = s.encode()
        return struct.pack(">i", len(b)) + b + b"\0" * (-len(b) % 4)
    with open(path, "wb") as fh:
        fh.write(struct.pack(">iii", -55555, 5, len(names)) + b"".join(text(k) + text("") for k in names))
        for r in records:
            fh.write(struct.pack(">diidqiqd", -2e10, -7777777, 5, r["t"], r["step"], 0, 1, 0.0))
            fh.write(struct.pack(">6i", len(names), 0, 0, 32 * len(names), 0, 0))
            fh.write(np.array([r[k] for k in names], dtype=">f8").tobytes())


def write_xvg(path, names, rows):
    """As mdrun writes the values of pulling: time, then every number with six digits."""
    with open(path, "w") as fh:
        fh.write("".join(f'@ s{k} legend "{v}"\n' for k, v in enumerate(names)) + "".join(f"{r[0]:.4f}" + "".join(f"\t{v:g}" for v in r[1:]) + "\n" for r in rows))


def room():
    """For a machine that others use, too: waits until BEAD_ROOM megabytes of memory are free. Without this variable it doesn't wait."""
    need = int(os.environ.get("BEAD_ROOM", 0)) * 1024
    while need and int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) < need:
        time.sleep(3)
