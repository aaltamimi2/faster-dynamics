"""Use tiny synthetic receipts for negative tests of the local audit."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from unittest import TestCase

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import astra_matched_pairs
import astra_pack_release as pack
import astra_phase4
import astra_release_audit as audit
import astra_replicas
import astra_replay
import astra_refresh
import astra_report
import astra_rescore
import astra_series50
from verify_equiv import Invalid


class ReleaseTests(TestCase):
    def setUp(self):
        self.steps = 2_000_000
        self.trial = dict(
            kind="time", system="A", nsteps=self.steps, resetstep=5000,
            build=dict(gmx="/opt/bin/gmx"), device=dict(uuid="GPU-synthetic-fixture"),
            metrics=dict(nstlist_changes=[], energy_frames=401, xtc_frames=81,
                         log_steps=list(range(0, self.steps+1, 25_000)), seconds=230.,
                         ns_day=1.728 * (self.steps-4_999)/230.),
            command="/opt/bin/gmx mdrun -s /stock/input/prod.tpr -deffnm md -nsteps 2000000 "
                    "-ntmpi 1 -ntomp 6 -pin on -nb gpu -bonded gpu -update cpu -resetstep 5000",
            process_seconds=231., flags=dict(ntomp=6, update="cpu", device="gpu", bonded="gpu", pin="on"),
            env=dict(CUDA_VISIBLE_DEVICES="GPU-synthetic-fixture", OMP_NUM_THREADS="6"))
        self.trial["command"] = self.trial["command"].split()

    def check(self):
        return audit.audit_timer(self.trial, "A", self.steps)

    def test_two_clocks(self):
        row = self.check()
        self.assertAlmostEqual(row["complete_ns_day"], 1.728*self.steps/231.)
        self.assertEqual(row["ns_day"], self.trial["metrics"]["ns_day"])

    def test_modified_cmdline(self):
        self.trial["command"].extend(["-nstlist", "50"])
        with self.assertRaises(Invalid):
            self.check()

    def test_release_requires_same_tpr_and_pinned_config(self):
        path = "/workspace/gmx5x-lab/results/astra_gpu/main/A/input/prod.tpr"
        stock = dict(self.trial, kind="step0", nsteps=0, tpr_sha256="t", mdp_sha256="m",
                     command=["gmx", "mdrun", "-s", path])
        pinned = dict(stock, env=dict(LD_PRELOAD="/v2026.4/observer.so", GMX5X_PRUNE="8"))
        actual = dict(pinned, env=dict(LD_PRELOAD="/main/observer.so", GMX5X_PRUNE="8"))
        audit.check_inputs((stock, actual), pinned, "A", "main", "t", "m")
        for variant in [dict(actual, command=["gmx", "mdrun", "-s", "/other/input/prod.tpr"]),
                        dict(actual, flags=dict(actual["flags"], ntomp=2)),
                        dict(actual, env=dict(actual["env"], GMX5X_PRUNE="4"))]:
            with self.assertRaises(Invalid):
                audit.check_inputs((stock, variant), pinned, "A", "main", "t", "m")

    def test_changed_clock(self):
        self.trial["metrics"]["ns_day"] *= 1.0001
        with self.assertRaises(Invalid):
            self.check()

    def test_wrong_frame(self):
        self.trial["metrics"]["log_steps"][2] += 1
        with self.assertRaises(Invalid):
            self.check()

    def test_static_control(self):
        self.trial["env"]["GMX_DISABLE_DYNAMICPRUNING"] = "1"
        with self.assertRaises(Invalid):
            self.check()

    def test_wrong_gpu(self):
        self.trial["device"]["uuid"] = "GPU-extra"
        with self.assertRaises(Invalid):
            self.check()

    def test_prelaunch_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stock-port/time01"
            path.mkdir(parents=True)
            meta = dict(self.trial, label="stock-port", mdp_sha256="a"*64,
                        tpr_sha256="b"*64, started="2026-12-17T18:00:01Z")
            raw = json.dumps({k: v for k, v in meta.items() if k not in ("metrics", "process_seconds")})
            (path / "command.json").write_text(raw)
            meta["sha256"] = {"command.json": sha256(raw.encode()).hexdigest()}
            (path / "run.json").write_text(json.dumps(meta))
            self.assertEqual(audit.receipt(path), meta)
            meta["flags"]["ntomp"] = 12
            (path / "run.json").write_text(json.dumps(meta))
            with self.assertRaises(Invalid):
                audit.receipt(path)
            (path / "command.json").write_text(raw + " ")
            with self.assertRaisesRegex(Invalid, "receipt modified"):
                audit.receipt(path)

    def test_graph_flag(self):
        self.trial["flags"]["graph"] = True
        with self.assertRaises(Invalid):
            astra_phase4.command(self.trial, False)
        self.trial["flags"]["update"] = "gpu"
        self.assertIn("--graph", astra_phase4.command(self.trial, False))

    def test_clock_identity_and_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gpu.csv"
            with path.open("w") as f:
                w = csv.writer(f)
                w.writerow(["time", "uuid"])
                for row in range(35):
                    w.writerow([row, "GPU-synthetic-fixture", "2820 MHz", "10251 MHz", "40", "155 W", "P2", "90 %", "3 %"])
            self.assertEqual(audit.clock_stats(path, 34, "GPU-synthetic-fixture")["sm_mhz"], [2820] * 3)
            with self.assertRaises(Invalid):
                audit.clock_stats(path, 60, "GPU-synthetic-fixture")
            path.write_text(path.read_text().replace("GPU-synthetic-fixture", "GPU-extra", 1))
            with self.assertRaises(Invalid):
                audit.clock_stats(path, 34, "GPU-synthetic-fixture")

    def test_aggregation_cases(self):
        row = {"series": {}, "times_ps": [0, 200, 400, 600], "summary": {}}
        for tail in ("tail06", "tail07"):
            row["series"][tail + "_N_clusters"] = [2, 1, 2, 1]
            row["summary"][tail + "_N_agg_w_mean"] = 170.
        s = astra_replicas.series_stats(row)
        self.assertEqual(s["tail06"]["one_core_frames"], 2)
        self.assertEqual(s["tail07"]["transitions_ps"], [200, 400, 600])

    def test_cross_platform_roundoff(self):
        a = {"effective": 20.35887191285851, "ok": True, "failures": []}
        b = dict(a, effective=20.358871912858753)
        self.assertTrue(astra_series50.same_check(a, b))
        astra_replay.match(a, b)
        for changed in (dict(a, effective=20.359), dict(a, ok=False), dict(a, ok=1),
                        dict(a, failures=["Temperature"]), dict(a, extra=1)):
            self.assertFalse(astra_series50.same_check(a, changed))
            with self.assertRaises(Invalid):
                astra_replay.match(a, changed)

    def test_no_waiver_for_replayed_failures(self):
        original = {"ok": False, "failures": ["Improper Dih."], "values": [1., 2., 3.]}
        astra_replay.match(original, dict(original))
        for changed in (dict(original, ok=True), dict(original, failures=[]),
                        dict(original, values=[1., 2.]), dict(original, values=[1., 2., float("nan")])):
            with self.assertRaises(Invalid):
                astra_replay.match(original, changed)

    def test_volume_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            groups = ["01_sources", "01_binaries", "01_provenance", "01_receipts", "02_phase4",
                      "03_opus", "05_development", "06_history", "07_upstream", "07_build"]
            names = [g + "_01.tar.zst" for g in groups] + ["04_" + item + ".tar.zst" for item in pack.SMOKE]
            rows = "file\tbytes\tsha256\n"
            sums = ""
            for name in sorted(names):
                path = base / name
                path.write_bytes(b"contents")
                rows += f"{name}\t8\t{pack.digest(path)}\n"
                sums += f"{pack.digest(path)}  {name}\n"
            index = base / "manifest.tsv"
            index.write_text(rows)
            (base / "final_sha256sums.txt").write_text(sums)
            self.assertEqual(pack.verify_index(base, contents=True), (len(names), 8*len(names)))
            (base / names[0]).write_bytes(b"changed!")
            with self.assertRaises(ValueError):
                pack.verify_index(base, contents=True)
            # Independent index validation doesn't need any of the large volumes.
            self.assertEqual(pack.verify_index(base), (len(names), 8*len(names)))
            for tampered in (rows.replace(names[0], "../" + names[0]),
                             rows.replace(names[0], names[1]), rows.replace("01_sources", "01_misc")):
                index.write_text(tampered)
                with self.assertRaises(ValueError):
                    pack.verify_index(base)

    def test_frozen_presentation(self):
        original="GPU-synthetic"
        current=dict(gpu="Example card",paired_ratio=5.2)
        archived=dict(current,gpu=original)
        published=dict(current,gpu=astra_report.PUBLIC_DEVICE)
        verify=astra_report.check_presentation
        for dat in (current,archived):
            verify(dat,current,"gpu",original)
        verify(published,current,"gpu",original,public=True)
        for bad,public in ((archived,True),(current,True),(published,False),
                           (dict(archived,gpu="GPU-other"),False),
                           (dict(published,paired_ratio=5.3),True),
                           (dict(archived,extra="bad"),False)):
            with self.assertRaises(Invalid):
                verify(bad,current,"gpu",original,public=public)
        self.assertEqual(current,dict(gpu="Example card",paired_ratio=5.2))

    def test_mixed_verdict(self):
        clean = dict(thermo=[], structure=[])
        timings = [dict(system=k, version=v, gpu="Example card", stock=1., native=6., paired_ratio=6., locked_ratio=5.9,
                        complete_process_ratio=5.8, worst_cross_ratio=5.7, timing_threshold_met=True,
                        mdp_sha256="a"*64, tpr_sha256="b"*64) for k, (v, _) in audit.PRIMARY.items()]
        data = dict(source={}, draft=False, timings=timings, b50=dict(outer=clean),
                    fresh=dict(tuned=clean, outer=dict(clean, thermo=["Box-Z"])),
                    stride4=[dict(version=v, seed=i, outer=clean, tuned=clean)
                             for i, v in enumerate(audit.VERSIONS)],
                    a=[dict(version=v, seed=i, outer=clean, tuned=clean) for i, v in enumerate(audit.VERSIONS)],
                    b=[dict(ns=n, trial=i, names=["stock", "candidate"], **clean)
                       for i, n in enumerate([20, 20, 20, 50])])
        self.assertTrue(astra_report.verdict(data)["speed_and_all_primary_checks_passed"])
        for unusable in ("GPU-test", "Another example", None):
            data["timings"][0]["gpu"]=unusable
            with self.assertRaises(Invalid):
                astra_report.verdict(data)
        data["timings"][0]["gpu"]="Example card"
        data["b"][0]["structure"] = ["tail06_N_agg_w"]
        data["a"][0]["outer"] = dict(clean, thermo=["Improper Dih."])
        obj = astra_report.verdict(data)
        self.assertTrue(obj["measured_speed_at_least_5x_both"])
        self.assertEqual(obj["membrane_refresh_every_step_diagnostic"]["outer"]["thermo"], ["Box-Z"])
        self.assertFalse(obj["speed_and_all_primary_checks_passed"])
        self.assertEqual(obj["primary_ensemble_trial_passes"]["B"], [False, True, True, True])
        self.assertEqual(obj["primary_ensemble_trial_passes"]["A"], [False, True, True])
        data["b"].pop()
        with self.assertRaises(Invalid):
            astra_report.verdict(data)

    def test_refresh_only_changes_prune(self):
        source = dict(flags=dict(ntomp=8, update="cpu",
                                 native=dict(mode="graph", prune=8, ci=4, cells=1, full=1)))
        options = astra_refresh.settings(source)
        self.assertEqual(options["native"]["prune"], 4)
        self.assertEqual(source["flags"]["native"]["prune"], 8)
        with self.assertRaises(Invalid):
            astra_refresh.settings(dict(flags=options))
        options["native"]["prune"] = 8
        self.assertEqual(options, source["flags"])

    def test_contact_counts_exact_despite_cross_python_rdf_roundoff(self):
        source = dict(missing=9, g_shell=[dict(r_nm=1.091, g=1.0)])
        nearby = dict(source, g_shell=[dict(r_nm=1.091, g=1.0 - 4.e-16)])
        astra_report.check_contacts(source, nearby)
        for edited in (dict(nearby, missing=10), dict(nearby, g_shell=[dict(r_nm=1.090, g=1.0)]),
                       dict(nearby, g_shell=[dict(r_nm=1.091, g=1.0000000000001)])):
            with self.assertRaises(Invalid):
                astra_report.check_contacts(source, edited)

    def test_reject_unpaired_refresh_comparison(self):
        def make(cohort):
            row = dict(native=cohort, stock=[0.0, 1.0, 2.0])
            return dict(terms={name: dict(row) for name in (
                "Improper Dih.", "LJ (SR)", "Angle", "Density", "conserved_drift_per_bead_ns")},
                structural={"S_CG": dict(row)})
        a, b = make([3, 8, 6]), make([4, 6, 2])
        diff = astra_matched_pairs.contrast(a, b)
        self.assertEqual(diff["S_CG"]["delta"], [-1, 2, 4])
        self.assertAlmostEqual(diff["Angle"]["mean_delta"], 5/3)
        b["structural"]["S_CG"]["stock"] = [0, 2, 1]
        with self.assertRaises(Invalid):
            astra_matched_pairs.contrast(a, b)

    def test_rescore_alignment(self):
        s = astra_rescore
        steps = [0, 25_000]
        header = "".join(f'@ s{i} legend "{key}"\n' for i, key in enumerate(s.TERMS))
        text = header + "0 0 0 0 0 0 0\n500 4 4 4 4 0 16\n"
        saved = {k: np.arange(6, dtype=float) for k in s.TERMS}
        saved["Potential"] *= 4
        saved["Coulomb (SR)"][:] = 0
        vals = s.read_columns(text, steps)
        errors = s.residuals(saved, vals, steps)
        self.assertEqual(errors["Improper Dih."]["mean_error"], .5)
        self.assertEqual(errors["Angle"]["worst_step"], steps[1])
        self.assertEqual(errors["Potential"]["max_abs"], 4.)
        with self.assertRaises(Invalid):
            s.residuals(saved, vals, [0, 24_999])
        with self.assertRaises(Invalid):
            s.read_columns(text.replace("500 ", "250 "), steps)
        with self.assertRaises(Invalid):
            s.read_columns(text.replace("Bond", "Angle"), steps)
        vals["Coulomb (SR)"][1] = .1
        with self.assertRaises(Invalid):
            s.residuals(saved, vals, steps)
