#!/usr/bin/env python3
"""Host-only verification for V72D headers (src/neon_bonded_v72d.cuh & src/neon_coupling_kernels_v72d.cuh)."""
import hashlib
import math
import os
import random
import re
import struct
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def f32(x: float) -> float:
    return struct.unpack("=f", struct.pack("=f", float(x)))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("=I", struct.pack("=f", float(x)))[0]


def f64_bits(x: float) -> int:
    return struct.unpack("=Q", struct.pack("=d", float(x)))[0]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_new_file_from_patch(patch_path: Path, suffix: str) -> bytes:
    """Extract a newly added file (matching suffix) from a unified git diff."""
    lines = patch_path.read_bytes().splitlines(keepends=True)
    in_file = False
    in_hunk = False
    found = False
    out: list[bytes] = []
    for ln in lines:
        if ln.startswith(b"diff --git "):
            if in_file:
                break
            in_file = ln.strip().endswith(suffix.encode("ascii"))
            found = found or in_file
            in_hunk = False
        elif in_file and ln.startswith(b"@@ "):
            in_hunk = True
        elif in_file and in_hunk:
            if ln.startswith(b"+"):
                out.append(ln[1:])
            elif ln.startswith(b"\\ No newline") and out and out[-1].endswith(b"\n"):
                out[-1] = out[-1][:-1]
    if not found:
        raise FileNotFoundError(f"{suffix} not found in {patch_path}")
    return b"".join(out)


def shfl_xor_butterfly_f32(vals: list[float]) -> list[float]:
    assert len(vals) == 32
    cur = [f32(v) for v in vals]
    for o in (16, 8, 4, 2, 1):
        cur = [f32(cur[i] + cur[i ^ o]) for i in range(32)]
    return cur


def ref_v0tree(tri_red: list[list[float]], n_constraints: int, dt: float,
               vir: bool, ener: bool, do_spread: bool,
               force_vir_in: list[float], shake_vir_in: list[float], rmsd_in: float):
    """Exact model of opus_bonded::v72::v0Tree<VIR, ENER> (128-thread, 4 warps)."""
    n_small = len(tri_red)
    assert 0 <= n_small <= 128
    s_r = [[0.0] * 13 for _ in range(4)]
    for w in range(4):
        for c in range(13):
            lane_vals = [f32(tri_red[w * 32 + l][c]) if (w * 32 + l) < n_small else 0.0 for l in range(32)]
            red = shfl_xor_butterfly_f32(lane_vals)
            s_r[w][c] = red[0]
    fv = [float(v) for v in force_vir_in]
    sv = [float(v) for v in shake_vir_in]
    rmsd = f32(rmsd_in)
    dtd = float(f32(dt))
    for c in range(13):
        s = 0.0
        for w2 in range(4):
            s = float(s + float(s_r[w2][c]))
        if c < 6:
            if vir:
                sv[c] = (0.5 / (dtd * dtd)) * s
        elif c < 12:
            if vir and do_spread:
                fv[c - 6] = float(fv[c - 6] + (-0.5 * s))
        else:
            if ener:
                rmsd = f32(math.sqrt(s / n_constraints)) if n_constraints > 0 else f32(0.0)
    return fv, sv, rmsd


def model_v72d_warp0(tri_red: list[list[float]], n_constraints: int, dt: float,
                     vir: bool, ener: bool, do_spread: bool,
                     force_vir_in: list[float], shake_vir_in: list[float], rmsd_in: float,
                     zero_accum_count: int = 18):
    """Exact model of detail::reduceDeferredTriWarp0 + fusedReduceAndCoupleFastFloat4Kernel shVir."""
    n_small = len(tri_red)
    c_start = 0 if vir else 12
    c_end = 13 if ener else (12 if do_spread else 6)
    sh_vir = [float(force_vir_in[i]) for i in range(6)] + [
        (0.0 if vir else float(shake_vir_in[i])) for i in range(6)
    ]
    lane_sum = [0.0] * 32
    for w in range(4):
        if w * 32 >= n_small:
            break
        r = [[0.0] * 32 for _ in range(13)]
        for c in range(13):
            for l in range(32):
                t = w * 32 + l
                r[c][l] = f32(tri_red[t][c]) if (t < n_small and c_start <= c < c_end) else 0.0
        for c in range(13):
            if c_start <= c < c_end:
                red = shfl_xor_butterfly_f32(r[c])
                lane_sum[c] = float(lane_sum[c] + float(red[c]))
    fv_glob = [float(v) for v in force_vir_in]
    sv_glob = [float(v) for v in shake_vir_in]
    rmsd = f32(rmsd_in)
    dtd = float(f32(dt))
    for l in range(32):
        if l < 6:
            if vir:
                v = (0.5 / (dtd * dtd)) * lane_sum[l]
                sh_vir[6 + l] = v
                if (6 + l) >= zero_accum_count:
                    sv_glob[l] = v
        elif l < 12:
            if vir and do_spread:
                k = l - 6
                nv = float(sh_vir[k] + (-0.5 * lane_sum[l]))
                sh_vir[k] = nv
                if k >= zero_accum_count:
                    fv_glob[k] = nv
        elif l == 12:
            if ener:
                rmsd = f32(math.sqrt(lane_sum[12] / n_constraints)) if n_constraints > 0 else f32(0.0)
    return sh_vir[:6], sh_vir[6:12], rmsd, fv_glob, sv_glob


class TestNeonV72D(unittest.TestCase):
    def test_frozen_headers_intact(self):
        # Verify both authoritative patch artifacts for neon_coupling_kernels.cuh independently
        # (V71.3 RF vs. C03 sparse Ewald; clean checkouts hold the C03 file at src/neon_coupling_kernels.cuh).
        v713_coupling = "a9ffd728497f42e1a69cbb9cd4277918185b44c534cc4b1885c9469799779b5e"
        c03_coupling = "25718aa81ef332db4763e523ed2cc35111b593ff0306e2edb483e73ca67f99dd"
        patch_expected = {
            "patches/gromacs-05a553da8a-gmx5x-v71.3-rf.patch": v713_coupling,
            "patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch": c03_coupling,
        }
        for rel, digest in patch_expected.items():
            p = ROOT / rel
            self.assertTrue(p.is_file(), f"missing {rel}")
            extracted = extract_new_file_from_patch(p, "neon_coupling_kernels.cuh")
            self.assertEqual(
                hashlib.sha256(extracted).hexdigest(),
                digest,
                f"frozen patch header mutated: {rel}",
            )

        # Standalone unversioned header must match one of the two exact frozen revisions (never relaxed).
        standalone = ROOT / "src/neon_coupling_kernels.cuh"
        self.assertTrue(standalone.is_file(), "missing src/neon_coupling_kernels.cuh")
        self.assertIn(
            sha256(standalone),
            {v713_coupling, c03_coupling},
            "src/neon_coupling_kernels.cuh does not match frozen V71.3 or C03 digest",
        )

        # Versioned standalone headers in src/ remain pinned directly.
        expected = {
            "src/neon_coupling_kernels_v72b.cuh": "4e5d0eec7ddf2b3ee36d4fa518023cd03964e57c468510aa1ae7db2a74272d22",
            "src/neon_coupling_kernels_v72b2.cuh": "7f872102b2578ac294703947393df98d979deb6ae5d82d2fac3f363956e5d093",
            "src/opus_bonded_v72.cuh": "9e7319696aa7c6d1512cc7576a902ddcc23650746a37eefc37eb4e519dc9ec2e",
        }
        for rel, digest in expected.items():
            p = ROOT / rel
            self.assertTrue(p.is_file(), f"missing {rel}")
            self.assertEqual(sha256(p), digest, f"frozen file mutated: {rel}")

    def test_butterfly_all_lanes_bitwise_identical(self):
        rng = random.Random(20261218)
        for _ in range(200):
            vals = [f32(rng.uniform(-1e4, 1e4) * (10.0 ** rng.randint(-6, 4))) for _ in range(32)]
            vals[rng.randrange(32)] = -0.0
            vals[rng.randrange(32)] = 0.0
            vals[rng.randrange(32)] = f32(1e-40)
            red = shfl_xor_butterfly_f32(vals)
            b0 = f32_bits(red[0])
            self.assertTrue(all(f32_bits(x) == b0 for x in red))

    def test_deferred_reduce_bitwise_matches_v0tree(self):
        rng = random.Random(72)
        for n_small in (0, 1, 2, 15, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128):
            tri = []
            for _ in range(n_small):
                row = [f32(rng.uniform(-500.0, 500.0)) for _ in range(12)]
                row.append(f32(rng.uniform(0.0, 1e-6)))  # dd*dd >= 0
                tri.append(row)
            if n_small > 0:
                tri[0] = [-0.0] * 13
            for vir in (False, True):
                for ener in (False, True):
                    if not (vir or ener):
                        continue
                    for do_spread in (False, True):
                        for n_con in (0, 3 * max(1, n_small)):
                            fv0 = [rng.uniform(-1e5, 1e5) for _ in range(6)]
                            sv0 = [rng.uniform(-1e5, 1e5) for _ in range(6)]
                            rm0 = f32(rng.uniform(0.0, 0.01))
                            dt = f32(0.02)
                            rfv, rsv, rrm = ref_v0tree(tri, n_con, dt, vir, ener, do_spread, fv0, sv0, rm0)
                            # zero_accum_count = 18: sh_vir must match ref bitwise
                            mfv, msv, mrm, _, _ = model_v72d_warp0(
                                tri, n_con, dt, vir, ener, do_spread, fv0, sv0, rm0, zero_accum_count=18
                            )
                            self.assertEqual([f64_bits(x) for x in mfv], [f64_bits(x) for x in rfv])
                            self.assertEqual([f64_bits(x) for x in msv], [f64_bits(x) for x in rsv])
                            self.assertEqual(f32_bits(mrm), f32_bits(rrm))
                            # zero_accum_count = 0: global arrays must also match ref bitwise
                            _, _, mrm0, gfv, gsv = model_v72d_warp0(
                                tri, n_con, dt, vir, ener, do_spread, fv0, sv0, rm0, zero_accum_count=0
                            )
                            self.assertEqual([f64_bits(x) for x in gfv], [f64_bits(x) for x in rfv])
                            self.assertEqual([f64_bits(x) for x in gsv], [f64_bits(x) for x in rsv])
                            self.assertEqual(f32_bits(mrm0), f32_bits(rrm))

    def test_struct_fields_match_between_headers(self):
        b_txt = (ROOT / "src/neon_bonded_v72d.cuh").read_text()
        c_txt = (ROOT / "src/neon_coupling_kernels_v72d.cuh").read_text()

        def extract_fields(txt, name):
            m = re.search(rf"struct\s+{name}\s*\{{(.*?)\}};", txt, re.S)
            self.assertIsNotNone(m, f"missing struct {name}")
            out = []
            for line in m.group(1).splitlines():
                line = line.split("//")[0].strip()
                if not line:
                    continue
                lhs = line.split("=")[0].strip().rstrip(";")
                out.append(" ".join(lhs.split()))
            return out

        self.assertEqual(extract_fields(b_txt, "TriReduceArgs"), extract_fields(c_txt, "DeferredTriReduce"))

    def test_no_restrict_on_constrRmsd_in_fast_kernel(self):
        c_txt = (ROOT / "src/neon_coupling_kernels_v72d.cuh").read_text()
        m = re.search(r"void fusedReduceAndCoupleFastFloat4Kernel\((.*?)\)\s*\{", c_txt, re.S)
        self.assertIsNotNone(m)
        sig = m.group(1)
        for line in sig.splitlines():
            if "constrRmsd" in line:
                self.assertNotIn("__restrict__", line)

    def test_v72d_coupling_minimal_diff_from_v72b2(self):
        old_lines = (ROOT / "src/neon_coupling_kernels_v72b2.cuh").read_text().splitlines()
        new_lines = (ROOT / "src/neon_coupling_kernels_v72d.cuh").read_text().splitlines()
        # First 4680 lines must be strictly identical
        self.assertEqual(old_lines[:4680], new_lines[:4680])
        self.assertIn("DeferredTriReduce", "\n".join(new_lines[4680:]))


if __name__ == "__main__":
    unittest.main()
