"""aa_trr_io.hpp (VERA): bitwise round trips against two independent TRR implementations.

Independent implementations: MDAnalysis' libmdaxdr (xdrfile_trr.c) and LYRA's aa_fp64_oracle.read_trr / write_trr.
The real stock-file check (AA-M0 step0 TRRs) is a one-off receipt in the delivery note, not a hermetic test.
"""
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
sys.path.insert(0, str(SRC))
import aa_fp64_oracle as oracle  # noqa: E402

try:
    from MDAnalysis.lib.formats.libmdaxdr import TRRFile
except Exception:  # pragma: no cover
    TRRFile = None

SPECIALS = np.array([0.0, -0.0, 1.0e-45, -1.0e-45, 1.17549435e-38, 3.4028235e38, -3.4028235e38, 1.0 / 3.0],
                    dtype=np.float32)


def bits(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32)).view(np.uint32)


class TrrIo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="aa_trr_"))
        cls.exe = cls.tmp / "trr_host"
        cxx = shutil.which("g++") or shutil.which("c++")
        if cxx is None:
            raise unittest.SkipTest("no C++ compiler")
        subprocess.run([cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-o", str(cls.exe),
                        str(HERE / "aa_trr_io_host_test.cpp")], check=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_exe(self, *args, ok=True):
        p = subprocess.run([str(self.exe), *map(str, args)], capture_output=True, text=True, timeout=60)
        if ok:
            self.assertEqual(p.returncode, 0, p.stderr)
        return p

    def frames(self, natoms=37, nframes=3, seed=5):
        rng = np.random.default_rng(seed)
        out = []
        for k in range(nframes):
            box = np.diag(rng.uniform(5.0, 7.0, 3)).astype(np.float32)
            x = rng.uniform(-1, 7, (natoms, 3)).astype(np.float32)
            v = rng.normal(0, 1.2, (natoms, 3)).astype(np.float32)
            f = rng.normal(0, 800, (natoms, 3)).astype(np.float32)
            x.reshape(-1)[:len(SPECIALS)] = SPECIALS
            f.reshape(-1)[-len(SPECIALS):] = SPECIALS
            has = (True, k != 1, k == 0)  # frame 0: x v f (G0-U frame 0); frame 1: x only; frame 2: x v
            out.append(dict(step=k * 1000 + 7, time=np.float32(0.002) * np.float32(k * 1000 + 7), box=box,
                            x=x, v=v if has[1] else None, f=f if has[2] else None))
        return out

    def write_with_cpp(self, path, frs):
        d = self.tmp / ("in_" + path.stem)
        d.mkdir()
        for k, fr in enumerate(frs):
            pre = d / f"{k}_"
            Path(str(pre) + "meta.txt").write_text(
                f"{fr['step']} {float(fr['time'])!r} {int(fr['x'] is not None)} {int(fr['v'] is not None)} "
                f"{int(fr['f'] is not None)}\n")
            for key in ("box", "x", "v", "f"):
                if fr[key] is not None:
                    np.asarray(fr[key], dtype="<f4").tofile(str(pre) + f"{key}.f32")
        self.run_exe("write", path, len(frs[0]["x"]), len(frs), d)

    def read_with_cpp(self, path):
        d = self.tmp / ("out_" + path.stem)
        d.mkdir()
        p = self.run_exe("read", path, d)
        n = int(p.stdout.split()[-1])
        out = []
        for k in range(n):
            pre = str(d / f"{k}_")
            step, tb, lb, natoms, hb, hx, hv, hf = map(int, Path(pre + "meta.txt").read_text().split())
            fr = dict(step=step, time_bits=tb, lambda_bits=lb, natoms=natoms)
            for key, has, shape in (("box", hb, (3, 3)), ("x", hx, (natoms, 3)), ("v", hv, (natoms, 3)),
                                    ("f", hf, (natoms, 3))):
                fr[key] = np.fromfile(pre + f"{key}.f32", dtype="<f4").reshape(shape) if has else None
            out.append(fr)
        return out

    def test_cpp_writer_read_by_mdanalysis_and_oracle_bitwise(self):
        if TRRFile is None:
            self.skipTest("MDAnalysis missing")
        frs = self.frames()
        path = self.tmp / "cpp.trr"
        self.write_with_cpp(path, frs)
        self.assertFalse(Path(str(path) + ".part").exists())
        orc = oracle.read_trr(path)
        self.assertEqual(len(orc), len(frs))
        with TRRFile(str(path), "r") as fh:
            mda = list(fh)
        self.assertEqual(len(mda), len(frs))
        for fr, o, m in zip(frs, orc, mda):
            self.assertEqual(o["precision"], 4)
            self.assertEqual(o["step"], fr["step"])
            self.assertEqual(m.step, fr["step"])
            self.assertEqual(int(bits(np.float32(o["time"]))[0]), int(bits(fr["time"])[0]))
            self.assertTrue(np.array_equal(bits(o["box"]), bits(fr["box"])))
            self.assertTrue(np.array_equal(bits(m.box), bits(fr["box"])))
            for key, mkey, flag in (("x", "x", "hasx"), ("v", "v", "hasv"), ("f", "f", "hasf")):
                if fr[key] is None:
                    self.assertNotIn(key, o)
                    self.assertFalse(getattr(m, flag))
                else:
                    self.assertTrue(np.array_equal(bits(o[key]), bits(fr[key])), key)
                    self.assertTrue(np.array_equal(bits(getattr(m, mkey)), bits(fr[key])), key)

    def test_single_frame_bytes_identical_to_oracle_writer(self):
        fr = self.frames(nframes=1)[0]
        a, b = self.tmp / "one_cpp.trr", self.tmp / "one_orc.trr"
        self.write_with_cpp(a, [fr])
        oracle.write_trr(b, fr["x"], fr["box"], v=fr["v"], f=fr["f"], step=fr["step"], t=float(fr["time"]))
        self.assertEqual(a.read_bytes(), b.read_bytes())

    def test_cpp_reader_on_mdanalysis_written_file_bitwise(self):
        if TRRFile is None:
            self.skipTest("MDAnalysis missing")
        frs = self.frames(natoms=53, seed=9)
        path = self.tmp / "mda.trr"
        with TRRFile(str(path), "w") as fh:
            for fr in frs:
                fh.write(fr["x"], fr["v"], fr["f"], fr["box"], fr["step"], float(fr["time"]), 0.0, len(fr["x"]))
        got = self.read_with_cpp(path)
        self.assertEqual(len(got), len(frs))
        for fr, g in zip(frs, got):
            self.assertEqual(g["step"], fr["step"])
            self.assertEqual(g["time_bits"], int(bits(fr["time"])[0]))
            self.assertTrue(np.array_equal(bits(g["box"]), bits(fr["box"])))
            for key in ("x", "v", "f"):
                if fr[key] is None:
                    self.assertIsNone(g[key], key)
                else:
                    self.assertTrue(np.array_equal(bits(g[key]), bits(fr[key])), key)

    def test_frame0_rect_and_refusals(self):
        fr = self.frames(nframes=1, seed=3)[0]
        path = self.tmp / "f0.trr"
        oracle.write_trr(path, fr["x"], fr["box"], v=fr["v"], f=fr["f"], step=fr["step"], t=float(fr["time"]))
        d = self.tmp / "f0out"
        d.mkdir()
        self.run_exe("frame0", path, d)
        self.assertTrue(np.array_equal(np.fromfile(d / "f0_x.f32", "<f4").view(np.uint32), bits(fr["x"]).ravel()))
        self.assertTrue(np.array_equal(np.fromfile(d / "f0_v.f32", "<f4").view(np.uint32), bits(fr["v"]).ravel()))
        self.assertTrue(np.array_equal(np.fromfile(d / "f0_box3.f32", "<f4").view(np.uint32),
                                       bits(np.diag(fr["box"]))))
        self.assertEqual(int((d / "f0_meta.txt").read_text()), fr["step"])
        # no velocities -> refused
        nov = self.tmp / "nov.trr"
        oracle.write_trr(nov, fr["x"], fr["box"], step=0)
        p = self.run_exe("frame0", nov, d, ok=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("lacks x, v or box", p.stderr)
        # triclinic box -> refused by the rectangular helper
        tri = self.tmp / "tri.trr"
        box = fr["box"].copy()
        box[2, 0] = np.float32(0.5)
        oracle.write_trr(tri, fr["x"], box, v=fr["v"], step=0)
        p = self.run_exe("frame0", tri, d, ok=False)
        self.assertIn("non-rectangular", p.stderr)

    def test_refuses_gzip_double_truncated_and_bad_magic(self):
        fr = self.frames(nframes=1, natoms=5)[0]
        good = self.tmp / "g.trr"
        oracle.write_trr(good, fr["x"], fr["box"], v=fr["v"], step=0)
        raw = good.read_bytes()
        cases = {}
        import gzip
        cases["gz"] = (gzip.compress(raw), "gzip")
        cases["trunc"] = (raw[:-3], "truncated")
        cases["magic"] = (struct.pack(">i", 1994) + raw[4:], "bad magic")
        # a double-precision frame (box 72 bytes, x 24*natoms)
        n = 5
        head = struct.pack(">iii12s", 1993, 13, 12, b"GMX_trn_file")
        sizes = [0, 0, 72, 0, 0, 0, 0, 24 * n, 0, 0, n, 0, 0]
        dbl = head + struct.pack(">13i", *sizes) + struct.pack(">dd", 0.0, 0.0) + np.zeros(9 + 3 * n, ">f8").tobytes()
        cases["double"] = (dbl, "single-precision")
        for name, (blob, needle) in cases.items():
            p_ = self.tmp / f"bad_{name}.trr"
            p_.write_bytes(blob)
            d = self.tmp / f"bad_{name}"
            d.mkdir()
            p = self.run_exe("read", p_, d, ok=False)
            self.assertEqual(p.returncode, 3, name)
            self.assertIn(needle, p.stderr, name)
        # negative control: the untouched file parses
        d = self.tmp / "good_out"
        d.mkdir()
        self.assertEqual(self.run_exe("read", good, d).stdout.split()[-1], "1")

    def test_uncommitted_writer_leaves_part_only(self):
        out = self.tmp / "unc.trr"
        self.run_exe("uncommitted", out)
        self.assertFalse(out.exists())
        part = Path(str(out) + ".part")
        self.assertTrue(part.exists())
        fr = oracle.read_trr(part)
        self.assertEqual(len(fr), 1)
        self.assertEqual(fr[0]["natoms"], 1)


if __name__ == "__main__":
    unittest.main()
