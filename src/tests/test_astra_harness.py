"""Regression and negative tests for the locked-input benchmark.

Run with python3 -B -m unittest discover -s src/tests. The generated fixtures
are tiny, synthetic and isolated under results. No GPU, network or gmx needed.
"""
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
from unittest import TestCase, mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import astra_bench as runner
import verify_equiv as eq

SPEC = replace(eq.SYSTEMS["B"], atoms=2, xtc_atoms=12)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def frame(step=0, atoms=12, shear=0, precision=1000):
    box = (1., shear, 0., 0., 1., 0., 0., 0., 1.)
    header = struct.pack(">iiif9fi", 1995, atoms, step, step * eq.DT, *box, atoms)
    return header + struct.pack(">f8i", precision, 0, 0, 0, 0, 0, 0, 9, 4) + b"test"


def log_block(key):
    n, ref, nrdf = (2, 303.15, [6622.59, 7423.41]) if key == "A" else (1, 300, [202695])
    lines = ["ref-t: " + " ".join([str(ref)] * n), "nrdf: " + " ".join(map(str, nrdf)),
             "tau-t: " + " ".join(["1.0"] * n)]
    for name, value in (("compressibility", .0003), ("ref-p", 1.)):
        for i, row in enumerate(np.eye(3) * value):
            lines.append(f" {name}[ {i}]={{ " + ", ".join(map(str, row)) + "}")
    return "\n".join(lines)


def run_record(directory, kind="step0"):
    meta = dict(system="B", kind=kind, nsteps=0, resetstep=0, flags={}, build={"gmx": "/bin/gmx"},
                device={"kind": "gpu", "uuid": "GPU-demo"}, tpr_sha256="tpr", mdp_sha256="mdp")
    energy = {"Vir-" + i + j: np.array([float(i == j)]) for i in "XYZ" for j in "XYZ"}
    energy.update(Temperature=np.array([300.]), Potential=np.array([-100.]))
    return eq.Run(directory, meta, {"nstlist_changes": [], "outer_list": []}, energy)


class HarnessTest(TestCase):
    def setUp(self):
        root = eq.ROOT / "results"
        root.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.x = self.base / "stock"
        self.y = self.base / "trial"
        for path in self.x, self.y:
            path.mkdir()

    def test_published_manifest_members(self):
        """Check every public byte, allowing only the exact archive-only omissions."""
        for key, count in (("A", 18), ("B", 11), ("C", 11)):
            sp = eq.SYSTEMS[key]
            root = eq.BENCH / sp.directory
            manifest = root / "SHA256SUMS.txt"
            self.assertEqual(eq.sha256(manifest), sp.manifest_sha256)
            entries = {name: h for h, name in
                       (line.split("  ./", 1) for line in manifest.read_text().splitlines())}
            self.assertEqual(len(entries), count)
            self.assertEqual(entries[sp.mdp], sp.mdp_sha256)
            private = {sp.gro, "ff/martini_v3.0.0.itp", "index.ndx"}
            if key != "A":
                private.add("surf/SURF1268.gro" if key == "B" else "surf/SURF762.gro")
            actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
            actual.remove(manifest.name)
            self.assertIn(actual, (set(entries), set(entries) - private))
            for name in actual:
                self.assertEqual(eq.sha256(root / name), entries[name], name)

    def test_both_original_manifests(self):
        if not any((eq.BENCH / eq.SYSTEMS[k].directory / eq.SYSTEMS[k].gro).exists()
                   for k in ("A", "B")):
            self.skipTest("Full private RF fixtures required")
        for s, count in (("A", 18), ("B", 11)):
            self.assertEqual(len(eq.snapshot(s)["files"]), count)

    def test_one_byte_and_rewritten_manifest(self):
        data = b"dt = 0.020\n"
        manifest = (sha(data) + "  ./sim.mdp\n").encode()
        d = self.x / "sim.mdp"
        m = self.x / "SHA256SUMS.txt"
        d.write_bytes(data)
        m.write_bytes(manifest)
        fake = replace(SPEC, directory="stock", mdp="sim.mdp",
                       mdp_sha256=sha(data), manifest_sha256=sha(manifest))
        with mock.patch.dict(eq.SYSTEMS, {"B": fake}):
            self.assertEqual(eq.snapshot("B", self.base)["mdp_sha256"], sha(data))
            d.write_bytes(data.replace(b"020", b"021"))
            with self.assertRaisesRegex(eq.Invalid, "input changed"):
                eq.snapshot("B", self.base)
            m.write_text(sha(d.read_bytes()) + "  ./sim.mdp\n")
            with self.assertRaisesRegex(eq.Invalid, "SHA256SUMS"):
                eq.snapshot("B", self.base)
            m.write_bytes(manifest)
            d.write_bytes(data)
            (self.x / "other").write_text("extra")
            with self.assertRaisesRegex(eq.Invalid, "untracked"):
                eq.snapshot("B", self.base)

    def test_coupling_groups_and_matrix(self):
        for key in "AB":
            source = log_block(key)
            eq.check_coupling(key, source)
            for change in (source.replace("tau-t: 1.0", "tau-t: 2.0"), source.replace("nrdf:", "removed:"),
                           source.replace("0.0003", "0.0002"), source.replace("ref-p", "invalid")):
                with self.assertRaises(eq.Invalid):
                    eq.check_coupling(key, change)

    def test_resolved_intervals(self):
        for key in "AB":
            path = eq.ROOT / f"results/astra_gpu/v2026.4/{key}/input/input.json"
            if not path.exists():
                self.skipTest("Optional recorded TPR summaries unavailable")
            params = eq.read_json(path)["resolved"]
            eq.check_parameters(key, params)
            for field in ("nsttcouple", "nstpcouple", "nstlist", "nstcomm", "nstcalcenergy",
                          "nstxout-compressed", "nstenergy", "lincs-order", "tau-p", "epsilon-rf"):
                with self.assertRaises(eq.Invalid):
                    eq.check_parameters(key, dict(params, **{field: "777"}))

    def test_fixed_cadence(self):
        self.assertEqual(eq.cadence(25000, 10000, False), [0, 10000, 20000])
        self.assertEqual(eq.cadence(25000, 50000, True), [0, 25000])
        self.assertEqual(eq.cadence(0, 25000, True), [0])
        self.assertEqual(eq.cadence(25000, 25000, True), [0, 25000])

    def test_xtc_selection_box_precision_and_cadence(self):
        file = self.base / "trajectory"
        file.write_bytes(frame() + frame(10000))
        self.assertEqual(eq.xtc_headers(file, SPEC, 12500).shape, (2, 3))
        for invalid in (frame(1), frame(atoms=13), frame(shear=1e-8), frame(precision=10),
                        frame() + frame(5000), frame()[:-1], frame()[:15], frame() + b"junk"):
            file.write_bytes(invalid)
            with self.assertRaises((eq.Invalid, struct.error)):
                eq.xtc_headers(file, SPEC, 0)

    def force_samples(self):
        for folder in self.x, self.y:
            np.array([[3, 4, 0], [-1, 0, 0]], dtype="<f4").tofile(folder / "forces.f32")
            (folder / "console.txt").write_text("step 0 atom 1 force 5\nstep 0 atom 2 force 1\n")
        return run_record(self.x), run_record(self.y)

    def test_force_parity_detects_direction_despite_equal_norm(self):
        a, b = self.force_samples()
        with mock.patch.dict(eq.SYSTEMS, {"B": SPEC}):
            self.assertEqual(eq.initial(a, b)["relative_force_l2"], 0.)
            np.array([[3, -4, 0], [-1, 0, 0]], dtype="<f4").tofile(self.y / "forces.f32")
            eq.force_array(self.y, SPEC)
            with self.assertRaisesRegex(eq.Invalid, "Force parity"):
                eq.initial(a, b)

    def test_bad_force_data(self):
        for value in (np.nan, np.inf, 9.):
            self.force_samples()
            np.array([value] * 6, dtype="<f4").tofile(self.x / "forces.f32")
            with self.assertRaises(eq.Invalid):
                eq.force_array(self.x, SPEC)
        self.force_samples()
        (self.x / "console.txt").write_text("step 0 atom 2 force 1\n")
        with self.assertRaisesRegex(eq.Invalid, "order"):
            eq.force_array(self.x, SPEC)
        (self.x / "forces.f32").write_bytes(b"broken")
        with self.assertRaisesRegex(eq.Invalid, "truncated"):
            eq.force_array(self.x, SPEC)

    def test_energy_and_virial_gates(self):
        for term in ("Potential", "Temperature", "Vir-XY"):
            a, b = self.force_samples()
            b.energy[term][0] += 1.
            with mock.patch.dict(eq.SYSTEMS, {"B": SPEC}), self.assertRaises(eq.Invalid):
                eq.initial(a, b)

    def test_virial_roundoff_keeps_original_diagnostics(self):
        a, b = self.force_samples()
        for run in (a, b):
            for axis in "XYZ":
                run.energy["Vir-" + axis + axis][0] = 81000.
        a.energy["Vir-XZ"][0], a.energy["Vir-ZX"][0] = -2110.56543, -2111.03516
        b.energy["Vir-XZ"][0] = b.energy["Vir-ZX"][0] = -2110.89917
        with mock.patch.dict(eq.SYSTEMS, {"B": SPEC}):
            report = eq.initial(a, b)
            xz = report["energy"]["Vir-XZ"]
            self.assertFalse(xz["within_original_limit"])
            self.assertGreater(xz["absolute_error"], xz["original_limit"])
            self.assertLess(xz["absolute_error"], xz["limit"])
            self.assertAlmostEqual(report["stock_max_asymmetry"], .46973)
            self.assertEqual(report["candidate_max_asymmetry"], 0.)
            b.energy["Vir-XY"][0], b.energy["Vir-YX"][0] = 2., -2.
            with self.assertRaisesRegex(eq.Invalid, "asymmetry"):
                eq.initial(a, b)
            b.energy["Vir-XY"][0] = b.energy["Vir-YX"][0] = 3.
            with self.assertRaisesRegex(eq.Invalid, "Vir-XY"):
                eq.initial(a, b)
            b.energy["Vir-XY"][0] = b.energy["Vir-YX"][0] = 0.
            b.energy["Vir-XX"][0] += 5
            with self.assertRaisesRegex(eq.Invalid, "Vir-XX"):
                eq.initial(a, b)

    def test_virial_frobenius_rejects_aggregate_error(self):
        a, b = self.force_samples()
        b.energy["Vir-XY"][0] = b.energy["Vir-YX"][0] = .00013
        with mock.patch.dict(eq.SYSTEMS, {"B": SPEC}), self.assertRaisesRegex(eq.Invalid, "Virial error"):
            eq.initial(a, b)

    def test_incompatible_runs(self):
        for field in ("device", "nsteps", "mdp_sha256", "tpr_sha256", "system", "resetstep"):
            a, b = self.force_samples()
            b.meta[field] = "changed"
            with self.assertRaisesRegex(eq.Invalid, field):
                eq.compatible(a, b)
        with self.assertRaisesRegex(eq.Invalid, "itself"):
            eq.compatible(a, a)

    def test_static_list_control_compares_both_outer_radii_and_rejects_timing(self):
        a, b = self.force_samples()
        a.meta.update(kind="thermo", env={"GMX_DISABLE_DYNAMICPRUNING": "1"},
                      flags={"stock_outer_control": True})
        b.meta.update(kind="thermo")
        b.metrics["outer_list"] = [["50", "1.352"], ["50", "1.491"]]
        (a.path / "md.log").write_text("Using a 8x8 pair-list setup:\n"
                "  updated every 50 steps, buffer 0.252 nm, rlist 1.352 nm\n"
                "  updated every 50 steps, buffer 0.391 nm, rlist 1.491 nm\n")
        eq.check_native_selection(a.meta, a.metrics)
        eq.compatible(a, b)
        b.metrics["outer_list"][1][1] = "1.490"
        with self.assertRaisesRegex(eq.Invalid, "pair-list"):
            eq.compatible(a, b)
        a.meta.update(kind="time")
        with self.assertRaisesRegex(eq.Invalid, "untimed"):
            eq.check_native_selection(a.meta, a.metrics)

    def outer_fixture(self):
        stock = run_record(self.x / "thermo", "thermo")
        stock.meta.update(system="A", command=["gmx", "mdrun"], nsteps=1250000, env={})
        control = run_record(self.base / "outer" / "thermo", "thermo")
        control.meta.update(stock.meta, flags={"stock_outer_control": True},
                            env={"GMX_DISABLE_DYNAMICPRUNING": "1"})
        return stock, control

    def test_outer_control_only_differs_in_single_pruning_switch(self):
        with mock.patch.object(eq, "outer_lists", return_value=[["25", "1.411"]]):
            eq.check_outer_reference(*self.outer_fixture())
            for key, change in (("command", ["gmx", "mdrun", "-ntomp", "4"]),
                                ("flags", {"stock_outer_control": True, "pin": "off"}),
                                ("env", {"GMX_DISABLE_DYNAMICPRUNING": "1", "OTHER": "1"}),
                                ("build", {"gmx": "/bin/other"}),
                                ("nsteps", 1250001), ("tpr_sha256", "other")):
                stock, control = self.outer_fixture()
                control.meta[key] = change
                with self.subTest(key=key), self.assertRaises(eq.Invalid):
                    eq.check_outer_reference(stock, control)
            for key, value in (("system", "B"), ("kind", "time")):
                stock, control = self.outer_fixture()
                stock.meta[key] = control.meta[key] = value
                with self.subTest(key=key), self.assertRaises(eq.Invalid):
                    eq.check_outer_reference(stock, control)

    def test_ensemble_control_preserves_tuned_failures_and_never_sets_timing(self):
        stock, control = self.outer_fixture()
        candidate = run_record(self.y / "thermo", "thermo")
        candidate.meta.update(stock.meta)
        for gate in ("timing", "step0", "checkpoint", "outputs"):
            with self.subTest(gate=gate), self.assertRaisesRegex(eq.Invalid, "only used for A"):
                eq.compare(gate, self.x, self.y, outer_control=control.path.parent)
        for gate in ("thermo", "structure"):
            with (mock.patch.object(eq, "outer_lists", return_value=[["25", "1.411"]]),
                  mock.patch.object(eq, "prepared", return_value={"stock": stock.meta["build"]}),
                  mock.patch.object(eq, "load_run", side_effect=[stock, candidate, control]),
                  mock.patch.object(eq, gate, side_effect=[{"ok": False}, {"ok": True}]) as compare):
                result = eq.compare(gate, self.x, self.y, outer_control=control.path.parent)
                self.assertFalse(result["tuned_stock_diagnostics"][gate]["ok"])
                self.assertTrue(result["ok"])
                self.assertIs(compare.call_args_list[0].args[0], stock)
                self.assertIs(compare.call_args_list[1].args[0], control)
                self.assertIs(compare.call_args_list[1].args[1], candidate)

    def test_variance_limit_floors_caps_and_preserves_diagnostics(self):
        z = eq.fluctuation_check(1., 1.0582, .05, .10, 1000, True)
        self.assertFalse(z["within_floor"])
        self.assertTrue(z["ok"])
        self.assertAlmostEqual(z["relative_limit"], 3 / np.sqrt(1000))
        self.assertFalse(eq.fluctuation_check(1., 1.0582, .05, .10, 12500, True)["ok"])
        self.assertFalse(eq.fluctuation_check(1., 1.101, .05, .10, 100, True)["ok"])
        with self.assertRaises(eq.Invalid):
            eq.fluctuation_check(1., float("nan"), .05, .10, 1000, True)

    def test_lincs_or_scaling_warning(self):
        (self.x / "md.log").write_text("")
        for message in ("LINCS WARNING", "pressure scaling more than 1%", "non-finite force"):
            (self.x / "console.txt").write_text(message)
            with self.assertRaisesRegex(eq.Invalid, "LINCS"):
                eq.log_metrics(self.x, {"system": "B"}, 10)

    def test_moments_and_missing_samples(self):
        d = self.x / "thermo"
        d.mkdir()
        (self.base / "input").mkdir()
        eq.write_json(self.base / "input/input.json", dict(resolved={"nstcalcenergy": "1000"}))
        run = run_record(d, "thermo")
        run.energy = {"Temperature": np.array([300., 301., 302.])}
        text = "time: 0 step: 0\n"
        for i in (1, 2):
            text += (f"time: {500*i} step: {25000*i}\nnsteps: 25000\nnsum: 25\nheader\n"
                     f"Temperature {300+i} 24 {25*(300+i)}\n")
        dump = d / "energy.dump"
        dump.write_text(text)
        means, std, n = eq.energy_moments(run)
        self.assertEqual(n, 50)
        np.testing.assert_allclose(means["Temperature"], [301, 302])
        self.assertAlmostEqual(std["Temperature"], np.sqrt((48 + 12.5) / 49))
        for bad in (text.replace("nsum: 25", "nsum: 24"), text.replace(" 24 ", " nan "),
                    text.replace("Temperature 301", "Pressure 301"), text.split("time: 1000")[0]):
            dump.write_text(bad)
            with self.assertRaises(eq.Invalid):
                eq.energy_moments(run)

    def test_autocorrelation_and_mean_cap(self):
        x = np.repeat(np.linspace(1., 2., 10), 10)
        self.assertLess(eq.standard_error(x)[1], len(x))
        with self.assertRaises(eq.Invalid):
            eq.standard_error(x[:9])
        self.assertFalse(eq.mean_check(x, x + 1., .15, .5)["ok"])
        self.assertTrue(eq.mean_check(x, x, .15, .5)["ok"])

    def test_no_inherited_graph_or_observer(self):
        with mock.patch.dict(os.environ, {"LD_PRELOAD": "x", "GMX_CUDA_GRAPH": "0", "OMP_NUM_THREADS": "99"}):
            env = runner.clean_environment(self.base)
            for key in ("GMX_CUDA_GRAPH", "OMP_NUM_THREADS", "LD_PRELOAD"):
                self.assertNotIn(key, env)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")

    def test_only_three_uninstrumented_matching_gpu_trials(self):
        runs = {}
        for i in range(1, 4):
            sub = self.x / f"time{i:02}"
            sub.mkdir()
            run = run_record(sub, "time")
            run.meta.update(nsteps=400000, process_seconds=41., command=["/bin/gmx", "mdrun"], env={})
            run.metrics.update(seconds=40., ns_day=400001 * .02 * 86.4 / 40)
            runs[sub] = run
        with mock.patch.object(eq, "load_run", side_effect=lambda p, _: runs[p]):
            self.assertEqual(eq.timing(self.x)[1]["repeats"], 3)
            for key, value in (("device", {"kind": "cpu"}), ("env", {"LD_PRELOAD": "x"}),
                               ("command", ["/bin/gmx", "mdrun", "-nstlist", "99"])):
                with mock.patch.dict(run.meta, {key: value}), self.assertRaises(eq.Invalid):
                    eq.timing(self.x)
            with mock.patch.dict(run.metrics, {"seconds": 29}), self.assertRaises(eq.Invalid):
                eq.timing(self.x)
            with mock.patch.dict(run.metrics, {"ns_day": 123}), self.assertRaises(eq.Invalid):
                eq.timing(self.x)
            sub.rmdir()
            with self.assertRaises(eq.Invalid):
                eq.timing(self.x)

    def test_command_and_hash_guard(self):
        sub = self.x / "step0"
        sub.mkdir()
        values = dict(schema=eq.SCHEMA, kind="step0", device="gpu")
        eq.write_json(sub / "run.json", values)
        (sub / "command.json").write_text(json.dumps(dict(values, device="cpu")))
        with self.assertRaisesRegex(eq.Invalid, "launch"):
            eq.load_run(sub, "step0")
