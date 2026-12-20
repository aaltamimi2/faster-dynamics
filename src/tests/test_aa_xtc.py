"""K7 solute XTC writer (src/aa_xtc_io.hpp): byte-identical to stock GROMACS 2026.4 and to xdrfile (MDAnalysis).

1. Stock M0 leg.xtc files (R: archive, read-only) are decoded and re-encoded: the bytes must be the stock file's bytes
   (the decoded floats re-quantize to the same integers, so this pins header, box, compression and padding).
2. Varied synthetic frames (chain, water triplets, random box, negative, <= 9 atoms, the large-range path, other
   precisions) must give the bytes of MDAnalysis's XTCFile writer (xdrfile: the same float rounding as GROMACS).
3. Overflow and NaN are refused (upstream returns an error there).
"""
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
R_M0 = Path(os.environ.get("AA_R_M0", "/mnt/r/gmx5x-lab/aa_gpu_kernel_20261220/m0"))
STOCK = ["legs/011_formal_ddao_npt_g0_r1/leg.xtc", "legs/018_formal_ddao_nvt_g1_r1/leg.xtc",
         "legs/001_equil_ddao_npt_g0/leg.xtc", "legs/006_smoke_ddao_npt_g1/leg.xtc"]


def _xtcfile():
    sys.modules.setdefault("rdkit", None)  # MDAnalysis' optional rdkit converter breaks on this numpy (memory)
    from MDAnalysis.lib.formats.libmdaxdr import XTCFile
    return XTCFile


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    exe = tmp_path_factory.mktemp("xtc") / "aa_xtc_host_test"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-o", str(exe),
                    str(HERE / "aa_xtc_host_test.cpp")], check=True, capture_output=True, timeout=300)
    return exe


def write_input(path, frames, natoms, prec):
    """frames: [(step, time, box3x3, xyz natoms x 3)]"""
    with open(path, "wb") as f:
        f.write(struct.pack("<iif", natoms, len(frames), prec))
        for step, time, box, xyz in frames:
            f.write(struct.pack("<qf", int(step), float(np.float32(time))))
            f.write(np.asarray(box, dtype="<f4").reshape(9).tobytes())
            f.write(np.asarray(xyz, dtype="<f4").reshape(3 * natoms).tobytes())


def encode(host, tmp_path, frames, natoms, prec, name="out"):
    inp, out = tmp_path / f"{name}.bin", tmp_path / f"{name}.xtc"
    write_input(inp, frames, natoms, prec)
    r = subprocess.run([str(host), str(inp), str(out)], capture_output=True, text=True, timeout=120)
    return r.returncode, r.stdout.strip(), (out.read_bytes() if out.exists() else b"")


def mda_bytes(tmp_path, frames, prec, name="ref"):
    XTCFile = _xtcfile()
    out = tmp_path / f"{name}.xtc"
    with XTCFile(str(out), "w") as f:
        for step, time, box, xyz in frames:
            f.write(np.asarray(xyz, dtype=np.float32), np.asarray(box, dtype=np.float32), int(step),
                    float(np.float32(time)), float(prec))
    return out.read_bytes()


def read_frames(path):
    XTCFile = _xtcfile()
    frames, prec = [], None
    with XTCFile(str(path)) as f:
        for fr in f:
            frames.append((int(fr.step), float(fr.time), np.array(fr.box, dtype=np.float32),
                           np.array(fr.x, dtype=np.float32)))
            prec = float(fr.prec)
    return frames, prec


@pytest.mark.parametrize("rel", STOCK)
def test_stock_m0_xtc_reencodes_byte_for_byte(host, tmp_path, rel):
    src = R_M0 / rel
    if not src.is_file():
        pytest.skip(f"stock {rel} not on R: here")
    data = src.read_bytes()
    frames, prec = read_frames(src)
    assert frames and struct.unpack(">ii", data[:8]) == (1995, frames[0][3].shape[0])
    rc, msg, out = encode(host, tmp_path, frames, frames[0][3].shape[0], prec)
    assert rc == 0 and msg == f"OK {len(frames)}", msg
    assert len(out) == len(data)
    if out != data:
        k = next(i for i in range(len(out)) if out[i] != data[i])
        pytest.fail(f"first differing byte at {k} of {len(out)}")


def chain(rng, n, start, step=0.14):
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return (start + np.cumsum(d * step * rng.uniform(0.7, 1.1, size=(n, 1)), axis=0)).astype(np.float32)


def waters(rng, nw, L):
    o = rng.uniform(0, L, size=(nw, 3))
    h1 = o + rng.normal(scale=0.06, size=(nw, 3))
    h2 = o + rng.normal(scale=0.06, size=(nw, 3))
    return np.stack([o, h1, h2], axis=1).reshape(-1, 3).astype(np.float32)


CASES = {
    "ddao_chain": lambda rng: chain(rng, 35, np.array([3.0, 2.5, 3.1])),
    "chain_negative": lambda rng: chain(rng, 35, np.array([-0.05, 0.01, -0.3])),
    "waters": lambda rng: waters(rng, 60, 6.0),
    "random_box": lambda rng: rng.uniform(0, 6.0, size=(35, 3)).astype(np.float32),
    "mixed_runs": lambda rng: np.concatenate([waters(rng, 5, 2.0), chain(rng, 20, np.array([4.0, 4.0, 4.0])),
                                              rng.uniform(0, 6.0, size=(7, 3)), waters(rng, 4, 1.0)]).astype(np.float32),
    "ten_atoms": lambda rng: chain(rng, 10, np.array([1.0, 1.0, 1.0])),
    "large_range": lambda rng: np.concatenate([rng.uniform(0, 3, size=(20, 3)),
                                               rng.uniform(17000, 20000, size=(15, 3))]).astype(np.float32),
    "ties": lambda rng: (np.round(rng.uniform(0, 6, size=(35, 3)) * 2000) / 2000).astype(np.float32),
    # upstream skips atom 0's distance from the origin in mindiff: an atom 0 at the origin must not set smallidx
    "origin_first": lambda rng: np.concatenate([[[0.0004, 0.0, 0.0002]], rng.uniform(0, 6.0, size=(34, 3))]
                                               ).astype(np.float32),
}


@pytest.mark.parametrize("prec", [1000.0, 100.0, 10000.0])
@pytest.mark.parametrize("case", sorted(CASES))
def test_matches_the_xdrfile_writer(host, tmp_path, case, prec):
    if case == "large_range" and prec > 1000.0:
        pytest.skip("beyond the int range at this precision")
    rng = np.random.default_rng(abs(hash((case, prec))) % (2 ** 32))
    frames = []
    for k in range(4):
        xyz = CASES[case](rng)
        L = np.float32(6.0 + 0.01 * k)
        box = np.diag([L, L * np.float32(1.01), L * np.float32(0.99)]).astype(np.float32)
        frames.append((k * 1000, np.float32(k * 2.0), box, xyz))
    natoms = frames[0][3].shape[0]
    rc, msg, out = encode(host, tmp_path, frames, natoms, prec)
    assert rc == 0, msg
    ref = mda_bytes(tmp_path, frames, prec)
    assert out == ref
    back, bprec = read_frames(tmp_path / "out.xtc")
    assert bprec == prec and [b[0] for b in back] == [f[0] for f in frames]
    for (step, t, box, xyz), (bs, bt, bbox, bx) in zip(frames, back):
        assert bt == float(np.float32(t)) and np.array_equal(bbox, box)
        assert np.max(np.abs(bx - xyz)) <= 0.5 / prec * 1.0001 + 1e-6 * np.max(np.abs(xyz))


@pytest.mark.parametrize("natoms", [1, 3, 9])
def test_nine_atoms_or_fewer_are_stored_as_floats(host, tmp_path, natoms):
    rng = np.random.default_rng(natoms)
    xyz = rng.uniform(-2, 8, size=(natoms, 3)).astype(np.float32)
    box = np.diag([6.0, 6.0, 6.0]).astype(np.float32)
    frames = [(7, np.float32(0.014), box, xyz)]
    rc, msg, out = encode(host, tmp_path, frames, natoms, 1000.0)
    assert rc == 0 and out == mda_bytes(tmp_path, frames, 1000.0)
    assert len(out) == 4 * (4 + 9 + 1 + 3 * natoms)
    assert np.frombuffer(out[56:], dtype=">f4").astype(np.float32).tobytes() == xyz.astype(np.float32).tobytes()


@pytest.mark.parametrize("bad", ["overflow", "nan", "inf"])
def test_refuses_coordinates_the_format_cannot_hold(host, tmp_path, bad):
    rng = np.random.default_rng(5)
    xyz = chain(rng, 35, np.array([3.0, 3.0, 3.0]))
    xyz[7, 1] = {"overflow": 3.0e6, "nan": np.nan, "inf": np.inf}[bad]
    rc, msg, _ = encode(host, tmp_path, [(0, 0.0, np.diag([6.0] * 3).astype(np.float32), xyz)], 35, 1000.0)
    assert rc == 2 and msg.startswith("ERR xtc:"), msg


def test_step_and_time_follow_the_stock_header(host, tmp_path):
    rng = np.random.default_rng(9)
    xyz = chain(rng, 35, np.array([3.0, 3.0, 3.0]))
    box = np.diag([5.99334, 5.99334, 5.99334]).astype(np.float32)
    frames = [(s, np.float32(np.float64(s) * 0.002), box, xyz) for s in (0, 5000, 2_000_000_000)]
    rc, msg, out = encode(host, tmp_path, frames, 35, 1000.0)
    assert rc == 0
    off, seen = 0, []
    while off < len(out):
        magic, nat, step, t = struct.unpack(">iiif", out[off:off + 16])
        nb = struct.unpack(">i", out[off + 88:off + 92])[0]
        seen.append((magic, nat, step, t))
        off += 92 + (nb + 3) // 4 * 4
    assert off == len(out)
    assert seen == [(1995, 35, s, float(np.float32(np.float64(s) * 0.002))) for s in (0, 5000, 2_000_000_000)]
    rc, msg, _ = encode(host, tmp_path, [(2 ** 31, 0.0, box, xyz)], 35, 1000.0, name="big")
    assert rc == 2 and "32-bit" in msg
