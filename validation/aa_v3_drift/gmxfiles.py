"""Readers for the files of a run, written from the formats of GROMACS (fileio/enxio.cpp, trrio.cpp, xtcio.cpp). They share no code with the engine's writers or the other lanes' readers.

  edr(path)          dict of arrays: 'time' (ps), 'step', one per energy term; 'units'. Single and double precision, frames of any size.
  trr(path)          generator of dicts: step, time, box (3 edges), x, v, f (float32 arrays or None)
  xtc(path)          generator of (step, time, box, x)
"""
import struct
from pathlib import Path
import numpy as np


def edr(path, last=None):
    """All frames up to time `last`. A frame that a crash cut short at the end of the file is left out, anything else that doesn't fit raises an error."""
    b = np.memmap(path, dtype=np.uint8, mode="r"); raw = b.tobytes() if len(b) < 2 ** 28 else memoryview(b)
    i32 = lambda o: struct.unpack_from(">i", raw, o)[0]
    if i32(0) != -55555: raise ValueError(f"{path}: not an .edr of version 2 or later")
    n, at, names, units = i32(8), 12, [], []
    for _ in range(n):
        for out in (names, units):
            k = i32(at); out.append(bytes(raw[at + 4:at + 4 + k]).decode()); at += 4 + (k + 3) // 4 * 4
    real = 8 if struct.unpack_from(">d", raw, at)[0] == -2e10 else 4                  # each frame starts with the number -2e10 in the precision of the file
    fr = ">f8" if real == 8 else ">f4"
    head = np.dtype([("first", fr), ("magic", ">i4"), ("version", ">i4"), ("t", ">f8"), ("step", ">i8"), ("nsum", ">i4"), ("nsteps", ">i8"), ("dt", ">f8"), ("nre", ">i4"), ("reserved", ">i4"), ("nblock", ">i4")])
    size = {0: 4, 1: 4, 2: 8, 3: 8, 4: 1}                                             # int, float, double, int64, char
    T, S, E = [], [], []

    def layout(o):
        """length of the frame at byte o, where its energies start, their record"""
        if o + head.itemsize > len(raw): return None
        h = np.frombuffer(raw, head, 1, o)[0]
        if h["first"] != np.array(-2e10, fr) or h["magic"] != -7777777 or h["version"] != 5: raise ValueError(f"{path}: no frame at byte {o}")
        p, data = o + head.itemsize, 0
        for _ in range(h["nblock"]):
            if p + 8 > len(raw): return None
            sub = i32(p + 4); p += 8
            for _ in range(sub):
                if p + 8 > len(raw): return None
                kind, count = i32(p), i32(p + 4); p += 8
                if kind not in size: raise ValueError(f"{path}: a block of type {kind}")
                data += size[kind] * count
        p += 12                                                                       # size of the energies in memory, two spare numbers
        rec = np.dtype([("e", fr)] + ([("sums", fr, 2)] if h["nsum"] > 1 else []))
        return p + rec.itemsize * int(h["nre"]) + data - o, p - o, rec, (int(h["nsum"]) > 1, int(h["nre"]), int(h["nblock"]))

    while at < len(raw):
        q = layout(at)
        if q is None or at + q[0] > len(raw): break                                   # cut short
        length, start, rec, key = q
        if key[1] not in (0, n): raise ValueError(f"{path}: {key[1]} energies in a frame, {n} names")
        many = (len(raw) - at) // length                                              # all frames of the same layout in one go
        v = np.ndarray((many,), np.dtype({"names": ["h", "e"], "formats": [head, (rec, (key[1],))], "offsets": [0, start], "itemsize": length}), raw, at)
        ok = (v["h"]["first"] == np.array(-2e10, fr)) & (v["h"]["magic"] == -7777777) & ((v["h"]["nsum"] > 1) == key[0]) & (v["h"]["nre"] == key[1]) & (v["h"]["nblock"] == key[2])
        k = many if ok.all() else int(np.argmin(ok))
        if key[2] and k > 1: k = 1 if layout(at + length)[0] != length else k         # blocks may change their size
        if k < 1: raise ValueError(f"{path}: frame at byte {at}")
        if key[1]: T.append(np.array(v["h"]["t"][:k], float)); S.append(np.array(v["h"]["step"][:k], np.int64)); E.append(np.array(v["e"]["e"][:k], float))
        at += k * length
        if last is not None and T and T[-1][-1] > last: break
    if not T: raise ValueError(f"{path}: no frame")
    t, s, e = np.concatenate(T), np.concatenate(S), np.concatenate(E)
    if last is not None: m = t <= last + 1e-9; t, s, e = t[m], s[m], e[m]
    out = {"time": t, "step": s, "units": dict(zip(names, units))}
    for j, m in enumerate(names):
        if m in out: raise ValueError(f"{path}: {m} twice")
        out[m] = e[:, j]
    return out


def trr(path, want="xvf"):
    with open(path, "rb") as f:
        while True:
            h = f.read(8)
            if len(h) < 8: return
            magic, _ = struct.unpack(">2i", h)
            if magic != 1993: raise ValueError(f"{path}: not a .trr frame at byte {f.tell() - 8}")
            k = struct.unpack(">i", f.read(4))[0]; f.read((k + 3) // 4 * 4)
            q = f.read(52)
            if len(q) < 52: return
            _, _, sb, sv, sp, _, _, sx, svv, sf, natoms, step, _ = struct.unpack(">13i", q)
            real = sb // 9 if sb else (sx or svv or sf) // (3 * natoms)
            r = ">f8" if real == 8 else ">f4"
            t = np.frombuffer(f.read(2 * real), r)
            box = np.frombuffer(f.read(sb), r).reshape(3, 3).astype(float) if sb else None
            f.seek(sv + sp, 1); a = {}
            for c, n in (("x", sx), ("v", svv), ("f", sf)):
                if n and c in want:
                    d = f.read(n)
                    if len(d) < n: return                                             # cut short
                    a[c] = np.frombuffer(d, r).reshape(-1, 3).astype(np.float32 if real == 4 else np.float64)
                else:
                    f.seek(n, 1); a[c] = None
            if box is not None and np.abs(box - np.diag(np.diag(box))).max() > 0: raise ValueError(f"{path}: the box isn't rectangular")
            yield {"step": step, "time": float(t[0]), "box": None if box is None else np.diag(box).copy(), "atoms": natoms, **a}


def xtc(path):
    """Positions in compressed form, unpacked by MDAnalysis's copy of GROMACS's own library."""
    import sys
    sys.modules.setdefault("rdkit", None)
    from MDAnalysis.lib.formats.libmdaxdr import XTCFile
    with XTCFile(str(path)) as f:
        for q in f: yield int(q.step), float(q.time), np.diag(np.asarray(q.box, float)).copy(), q.x


def last_state(path):
    """Last frame with positions and velocities of a .trr."""
    out = None
    for q in trr(path, "xv"):
        if q["x"] is not None and q["v"] is not None: out = q
    if out is None: raise ValueError(f"{path}: no frame with positions and velocities")
    return out
