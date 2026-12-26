"""Files of a run: .trr, .edr (single or double precision), .xvg. Own readers, fail on anything unexpected."""
import os
import struct
import time
from pathlib import Path

import numpy as np


# names of energy terms in GROMACS 2021 and today
OLD_NAMES = {"Restricted Angles": "Restr. Angles", "Restricted Dih.": "Restr. Dih.", "Flat-bottom posres": "Flat-b. P-R."}


class FileError(Exception):
    pass


FIRST = 0                                       # first step of the run in question, set by judge.System


def whole(step):
    """A .trr file (an .xtc file as well) holds the lower 32 bits of a step only: at 20 fs they begin again after 43 microseconds, with negative numbers. This is the step next to FIRST that has these bits."""
    return FIRST + (step - FIRST + 2 ** 31) % 2 ** 32 - 2 ** 31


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
            box_b, vir_b, pres_b, x_b, v_b, f_b, natoms, step = h[2], h[3], h[4], h[7], h[8], h[9], h[10], whole(h[11])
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


def write_trr(path, frames, double=False):
    real, size = (">f8", 8) if double else (">f4", 4)
    with open(path, "wb") as fh:
        for fr in frames:
            n = len(next(fr[k] for k in "xvf" if fr.get(k) is not None))
            b = [3 * n * size if fr.get(k) is not None else 0 for k in "xvf"]
            fh.write(struct.pack(">iii", 1993, 13, 12) + b"GMX_trn_file")
            fh.write(struct.pack(">13i", 0, 0, 9 * size, 0, 0, 0, 0, b[0], b[1], b[2], n, (fr["step"] + 2 ** 31) % 2 ** 32 - 2 ** 31, 0))
            fh.write(np.array([fr.get("t", 0.0), 0.0]).astype(real).tobytes())
            box = np.asarray(fr["box"], float)
            fh.write((np.diag(box) if box.ndim == 1 else box).astype(real).tobytes())
            for k in "xvf":
                if fr.get(k) is not None:
                    fh.write(np.asarray(fr[k]).astype(real).tobytes())


def read_edr(path, sums=None):
    """Energy file of format 5: list of dicts {name: value} with 'step' and 't'. These are the values of the step itself. sums: a list that gets (step, steps in the sums, steps since the record before,
    {name: (sum, sum of the squared deviations from the mean)}) for every record; one step alone has no sums."""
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
        count, = ints(1, "q")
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
        if sums is not None:
            sums.append((step, nsum, count, {k: (v[2], v[1]) for k, v in zip(names, vals)} if nsum > 0 else {}))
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


def write_edr(path, names, records, sums=None):
    """Energy file in double precision, as read_edr reads it. records: dicts with 'step', 't' and the names. sums: for each record what read_edr gives."""
    def text(s):
        b = s.encode()
        return struct.pack(">i", len(b)) + b + b"\0" * (-len(b) % 4)
    with open(path, "wb") as fh:
        fh.write(struct.pack(">iii", -55555, 5, len(names)) + b"".join(text(k) + text("") for k in names))
        for r, (_, n, count, S) in zip(records, sums or [(0, 0, 1, None)] * len(records)):
            fh.write(struct.pack(">diidqiqd", -2e10, -7777777, 5, r["t"], r["step"], n, count, 0.0))
            fh.write(struct.pack(">6i", len(names), 0, 0, 32 * len(names), 0, 0))
            fh.write(np.array([(r[k], S[k][1], S[k][0]) if n else r[k] for k in names], dtype=">f8").tobytes())


def write_xvg(path, names, rows):
    """As mdrun writes the values of pulling: time, then every number with six digits."""
    with open(path, "w") as fh:
        fh.write("".join(f'@ s{k} legend "{v}"\n' for k, v in enumerate(names)) + "".join(f"{r[0]:.4f}" + "".join(f"\t{v:g}" for v in r[1:]) + "\n" for r in rows))


PLAN = b"gmx5x-v79-plans"


def read_plan(path):
    """The last plan of a run of V79, from the checkpoint that it leaves behind: step (in which the plan was made), height of the box, and the line that V79.1 writes into its log for a new plan. None if the checkpoint
    holds no plan. V79 keeps its plans there as a list of 64-bit whole numbers, reals with their bits. The place of each number was found by comparing: in all of 162 checkpoints with the first plan of their run
    the numbers are those of the line GMX5X_PATH in its log."""
    b = Path(path).read_bytes()
    at = b.rfind(PLAN)
    if at < 0:
        return None
    k = at + (len(PLAN) + 3) // 4 * 4
    kind, n = struct.unpack_from(">II", b, k) if len(b) >= k + 8 else (0, 0)
    if kind != ord("A") or n < 30 or len(b) < k + 8 + 12 * n:
        raise FileError(f"{path}: no whole list of numbers for the plan")
    v = np.frombuffer(b, [("kind", ">u4"), ("number", ">i8")], n, k + 8)
    if (v["kind"] != ord("l")).any():
        raise FileError(f"{path}: the plan has something else than whole numbers")
    whole, real = v["number"].tolist(), v["number"].astype(">i8").view(">f8").tolist()
    step, height, rc, beta, every, search, own, r, r_own = whole[1], real[4], real[10], real[11], whole[16], whole[17], whole[18], real[22], real[23]
    if not (step >= 0 and 0.5 < height < 1e4 and 1 <= every <= search <= 10000 and (r == 0 or 0.1 < r < 10) and (r_own == 0 or 0.1 < r_own < 10 and 1 <= own <= 10000) and 0 <= beta < 100 and 0 <= rc < 100):
        raise FileError(f"{path}: the numbers of the plan make no sense; are they in other places now?")
    line = f"step={step}" + (f" bricks={whole[24]}({whole[25]}x{whole[26]}),r={r:.3f},every={every}" if r else " bricks=none") + f" search={search}"
    line += (f" chargebricks=(own),r={r_own:.3f},every={own}" if r_own else "") + (f" rcoulomb={rc:.3f} beta={beta:.5f}" if beta else "")
    return {"step": step, "height": height, "line": line}


# entries of the state in a checkpoint, in the order of their bits (mdtypes/state.h, StateEntry)
STATE = """lambda box box_rel box_v pres_prev nh_xi therm_integral x v sdx cgp ld_rng ld_rngi disre_initf disre_rm3tav orire_initf orire_dtav svir_prev nh_vxi veta vol0 nhpres_xi nhpres_vxi fvir_prev fep_state mc_rng mc_rngi
baros_integral pull_com_prev_step""".split()
KINETIC = "ekin_n ekinh dekindl mvcos ekinf ekinh_old ekinscalef_nhc ekinscaleh_nhc vscale_nhc ekin_total".split()          # behind them, with bits of their own (StateKineticEntry): what the thermostat remembers


def read_state(path):
    """The state in a checkpoint of GROMACS (fileio/checkpoint.cpp, version 23): step, t, and what it holds of STATE and KINETIC, tensors as 3x3. The name of the computer in the head of the file is passed over."""
    b, at = Path(path).read_bytes(), 0

    def whole_(n):
        nonlocal at
        at += 4 * n
        return struct.unpack_from(f">{n}i", b, at - 4 * n)

    def text():
        nonlocal at
        n = whole_(1)[0]
        if not 0 <= n < 65536:
            raise FileError(f"{path}: no checkpoint that the judge can read")
        at += (n + 3) // 4 * 4
    try:
        if whole_(1)[0] != 171817:
            raise FileError(f"{path}: no checkpoint of GROMACS")
        for _ in range(6):
            text()
        if (version := whole_(1)[0]) != 23:
            raise FileError(f"{path}: a checkpoint of version {version}, not 23")
        whole_(1)
        text()
        whole_(7)
        out, at = dict(zip(("step", "t"), struct.unpack_from(">qd", b, at))), at + 16
        flags = whole_(5 + 9)[5:7]                                 # one bit for each entry
        for names, has in zip((STATE, KINETIC), flags):
            for k, name in enumerate(names):
                if has >> k & 1:
                    if name in ("ekinh", "ekinf", "ekinh_old"):    # one tensor for each temperature group: their number stands in front of them
                        whole_(1)
                    n, kind = whole_(2)
                    a = np.frombuffer(b, {0: ">i4", 1: ">f4", 2: ">f8", 3: ">i8"}[kind], n, at)
                    out[name] = a.astype(a.dtype.newbyteorder("="))
                    at += a.nbytes
        for k in ("box", "box_v", "pres_prev", "x", "v", "pull_com_prev_step"):
            if k in out:
                out[k] = out[k].reshape(-1, 3)
        if "ekinh" in out:
            out["ekinh"] = out["ekinh"].reshape(-1, 3, 3)
        return out
    except (struct.error, ValueError, KeyError) as err:
        raise FileError(f"{path}: not a whole checkpoint: {err}") from err


def read_centres(path):
    """(step, centres of the pull groups one step earlier) from a checkpoint; None in place of the centres if it holds none: only pull-pbc-ref-prev-step-com needs them. Row 0 is the group of the fixed points."""
    c = read_state(path)
    return c["step"], c.get("pull_com_prev_step")


def room(tpr=None):
    """For a machine that others use, too: waits until BEAD_ROOM megabytes of memory are free. Without this variable it doesn't wait.
    tpr: a run input. The judge needs about 56 times its size (1.4 kB for each bead); what is beyond 900 MB has to be free in addition."""
    need = int(os.environ.get("BEAD_ROOM", 0)) * 1024
    if need and tpr is not None and Path(tpr).exists():
        need += max(0, 56 * Path(tpr).stat().st_size // 1024 - 900 * 1024)
    while need and int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) < need:
        time.sleep(3)
