#!/usr/bin/env python3
"""Build a local, self-contained release report from the original small receipts.

No new MD or reclassification is done here. The report is deliberately strict
about timing, releases and run identities, and preserves failed comparisons.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import astra_matched_pairs as pairs
import astra_pair_audit
import astra_release_audit as audit
import astra_series50
import verify_equiv as eq


def check_long_arms(key, version, label, *, refresh=None):
    """Validate the three 50 ns arms and the two comparisons for one TPR."""
    base = audit.BASE / version / key
    primary, short_label = audit.PRIMARY[key]
    if version != primary:
        short_label = key.lower() + "48cross"
    tuned_name = ("stock-port" if version == primary else "stock-f4") + ("50" if key == "B" else "")
    outer_name = "stock-outer" if key == "A" and version == primary else "stock-outer50"
    names = (tuned_name, outer_name, label)
    runs = [audit.receipt(base / name / "thermo") for name in names]
    tuned, outer, native = runs
    control = eq.read_json(base / "input/input.json")
    best = eq.read_json(base / "baseline.json")
    source = audit.source_audit()
    eq.require(tuned["flags"] == best["series"][best["best_measured_stock"]]["flags"]
               and tuned["build"] == outer["build"] == control["stock"], "Wrong stock control")
    eq.require(outer["flags"] == dict(tuned["flags"], stock_outer_control=True)
               and outer["command"] == tuned["command"]
               and outer["env"] == dict(tuned["env"], GMX_DISABLE_DYNAMICPRUNING="1"),
               "Mismatched static-list conditions")
    eq.require(all(native["build"][k] == source[k] for k in ("gmx_sha256", "lib_sha256")),
               "Wrong V70 build")
    step = audit.receipt(base / short_label / "step0")
    if refresh is not None:
        eq.require(key == "A" and ((refresh == 1 and version == primary and label == "a48fresh")
                                   or (refresh == 4 and label == "a48p4")), "Unexpected diagnostic")
        regular = step
        step = audit.receipt(base / label / "step0")
        options = dict(regular["flags"]["native"], prune=refresh)
        metrics = native["metrics"]["native"]
        expected = (native["nsteps"] // 25) * len(range(0, 25, refresh)) + 1
        eq.require(step["flags"] == dict(regular["flags"], native=options)
                   and abs(float(metrics["config"]["inner"]) - {1: 1.102, 4: 1.153}[refresh]) < 1.e-6
                   and metrics["config"]["outer"] == regular["metrics"]["native"]["config"]["outer"]
                   and metrics["counters"]["prunes"] == expected,
                   "Unexpected inner-list refresh schedule")
        for gate in ("step0", "step1", "step5", "step10", "short", "outputs", "checkpoint"):
            report = eq.read_json(base / f"{gate}_{label}.json")
            eq.require(report["ok"] and report["tpr_sha256"] == control["tpr_sha256"]
                       and Path(report["candidate"]).name == label, "Incomplete list diagnostic")
    eq.require(native["flags"] == step["flags"]
               and native["env"] == {k: v for k, v in step["env"].items() if k != "LD_PRELOAD"},
               "Different candidate settings from step zero")
    spec = eq.SYSTEMS[key]
    n = 2_500_000
    mdp = eq.snapshot(key)["mdp_sha256"]
    eq.require(len({r["sha256"]["md.xtc"] for r in runs}) == len(names), "Duplicate trajectories")
    for r in runs:
        m = r["metrics"]
        eq.check_native_selection(r, m)
        eq.require(r["nsteps"] == n and r["resetstep"] == 0 and r["kind"] == "thermo"
                   and r["device"]["uuid"] == audit.reference_device()["uuid"] and r["mdp_sha256"] == mdp
                   and r["tpr_sha256"] == control["tpr_sha256"]
                   and r["command"][3] == tuned["command"][3] and not m["nstlist_changes"],
                   "Non-matching 50 ns conditions")
        eq.require(m["energy_frames"] == len(eq.cadence(n, spec.energy_stride, True))
                   and m["xtc_frames"] == len(eq.cadence(n, spec.xtc_stride, False))
                   and m["log_steps"] == eq.cadence(n, spec.log_stride, True), "Missing 50 ns outputs")
    result = dict(version=version, seed=int(control["resolved"]["ld-seed"]), names=names)
    for gate in ("thermo", "structure"):
        data = eq.read_json(base / f"{gate}_{label}.json")
        eq.require(data["tpr_sha256"] == control["tpr_sha256"] and data["mdp_sha256"] == mdp
                   and data["device"] == tuned["device"] and Path(data["candidate"]).name == label
                   and Path(data["stock"]).name == tuned_name and data["ok"] == data[gate]["ok"],
                   f"Mismatched {gate} receipt")
        if key == "A":
            eq.require(Path(data["ensemble_reference"]).name == outer_name, "Wrong membrane reference")
            controls = (data["tuned_stock_diagnostics"][gate], data[gate])
        else:
            controls = (data[gate], data["outer_diagnostics"])
        for tag, stats in zip(("tuned", "outer"), controls):
            eq.require(stats["ok"] == (not stats["failures"]), "Inconsistent gate decision")
            if gate == "thermo":
                eq.require(stats["production_length"] and stats["duration_ns"] == 50, "Short validation")
            else:
                eq.require(len(stats["checkpoints"]) == 2
                           and all(x["step"] == n and x["ok"] for x in stats["checkpoints"]),
                           "Invalid checkpoint")
            result.setdefault(tag, {})[gate] = stats
    return result


def compact_long(row):
    names = ["Temperature", "Pressure", "Density", "Box-X", "Box-Z", "Improper Dih.",
             "Angle", "Bond", "LJ (SR)", "Potential", "T-SC_LIPID", "T-W",
             "APL", "S_CG", "conserved_drift_per_bead_ns"]
    result = {k: row[k] for k in ("version", "names", "seed")}
    for side in ("tuned", "outer"):
        t, s = [row[side][key] for key in ("thermo", "structure")]
        cols = {**t["means"], **s["checks"]}
        result[side] = {"thermo": t["failures"], "structure": s["failures"],
                        "values": {k: [cols[k]["stock"], cols[k]["candidate"],
                                       cols[k]["limit"], cols[k]["ok"]] for k in names if k in cols}}
    return result


def b_series():
    """Keep integer counts at every recorded frame, including transients."""
    astra_series50.check()
    root = audit.BASE / "main/B"
    results = []
    for length in (20, 50):
        folder = root / ("repeat20" if length == 20 else "series50")
        info = eq.read_json(folder / "summary.json")
        names = ([(p["stock"], p["candidate"]) for p in info["pairs"]] if length == 20
                 else [(astra_series50.NAMES[0], astra_series50.NAMES[-1])])
        for i, (ref, cand) in enumerate(names):
            base = folder if length == 20 else root
            t = eq.read_json(base / f"thermo_{cand}.json")["thermo"]
            s = eq.read_json(base / f"structure_{cand}.json")["structure"]
            item = dict(ns=length, trial=i + 1, names=[ref, cand], thermo=t["failures"],
                        structure=s["failures"], com=s["checks"]["rdf_com_r2_rel_l2"]["value"])
            for j, tag in enumerate((ref, cand)):
                doc = eq.read_json(folder / f"{tag}.json")
                eq.require(doc["summary"] == s["summaries"][j] and doc["nframes"] == 5*length + 1
                           and doc["times_ps"] == list(range(0, length * 1000 + 1, 200)),
                           "Changed B structural series or time axis")
                item[("stock", "native")[j]] = {k or "all": doc["series"][k + "N_clusters"]
                                                 for k in ("tail06_", "tail07_", "")}
            results.append(item)
    return results


def check_contacts(source, recorded):
    """Only the display-only RDF normalization has Python-version sum roundoff."""
    a, b = (dict(x) for x in (source, recorded))
    x, y = a.pop("g_shell"), b.pop("g_shell")
    eq.require(a == b and len(x) == len(y) and len(x) > 0, "Changed contact measurements")
    for left, right in zip(x, y):
        eq.require(left.keys() == right.keys() == {"r_nm", "g"}
                   and left["r_nm"] == right["r_nm"]
                   and math.isclose(left["g"], right["g"], rel_tol=2.e-15, abs_tol=0.0),
                   "Changed contact RDF")


PUBLIC = eq.ROOT / "results/public_v70"
PUBLIC_DEVICE = "GPU-REDACTED-RTX4070TIS"


def check_presentation(saved, expected, key, original, *, public=False):
    """Allow just the historical device label in an otherwise exact report."""
    if public:
        allowed = (PUBLIC_DEVICE,)
    else:
        allowed = (expected[key], original)
    eq.require(saved.get(key) in allowed and saved == {**expected, key: saved[key]},
               "Saved report differs from the verified measurements")


def collect(draft=False, *, check_public=False):
    source = audit.source_audit()
    data = dict(source=source, draft=draft, baselines={}, timings=[], forces={}, a=[], b=b_series())
    for key, (primary, native) in audit.PRIMARY.items():
        base = audit.BASE / primary / key
        step0 = eq.read_json(base / f"step0_{native}.json")
        eq.require(step0["ok"] and step0["device"]["uuid"] == audit.reference_device()["uuid"]
                   and step0["mdp_sha256"] == eq.snapshot(key)["mdp_sha256"], "Invalid parity gate")
        f = step0["step0"]
        com = eq.read_json(eq.ROOT / f"results/astra_ablation/{key}/stopcm_{native}_spec3.json")
        eq.require(set(com) == {native, "stock-port"} and all(
            [r["step"] for r in states] == [100, 101] and all(x["ok"] for x in states)
            and states[1]["post_stopcm"] and states[1]["v_cm_norm_nm_ps"] <= 1.e-6
            for states in com.values()), "COM check failed")
        div = eq.read_json(base / f"divergence_{native}.json")["runs"][native]["assessment"]
        eq.require(div["verdict"] == "CONSISTENT", "Early divergence diagnostic changed")
        data["forces"][key] = dict(
            relative=f["relative_force_l2"], atom=f["force_rms_atom"], virial=f["virial_relative_l2"],
            potential=f["energy"]["Potential"]["absolute_error"], com=com[native][1]["v_cm_norm_nm_ps"],
            div=div["max_ratio_to_envelope"], original=[
                k for k, val in f["energy"].items() if not val.get("within_original_limit", True)])
        for version in audit.VERSIONS:
            base = audit.BASE / version / key
            pre = eq.read_json(base / "baseline.json")
            best = pre["series"][pre["best_measured_stock"]]
            data["baselines"].setdefault(key, {})[version] = best["median_ns_day"]
            path = audit.FORK / f"timing_{key}_{version}.json"
            if draft and not path.exists():
                continue
            row = audit.audit_pair(key, version, source)
            check_presentation(eq.read_json(path), row, "gpu", audit.reference_device()["uuid"])
            if check_public:
                check_presentation(eq.read_json(PUBLIC / path.name), row, "gpu", None, public=True)
            data["timings"].append({k: v for k, v in row.items() if k != "step0"})
    for version, name, seed in pairs.A_PAIRS:
        if draft and not (audit.BASE / version / "A" / f"structure_{name}.json").exists():
            continue
        row = check_long_arms("A", version, name)
        eq.require(row["seed"] == seed, "Different A seed")
        data["a"].append(compact_long(row))
    data["fresh"] = compact_long(check_long_arms("A", audit.PRIMARY["A"][0], "a48fresh", refresh=1))
    data["stride4"] = []
    for version, _, seed in pairs.A_PAIRS:
        if draft and not (audit.BASE / version / "A/structure_a48p4.json").exists():
            continue
        row = check_long_arms("A", version, "a48p4", refresh=4)
        eq.require(row["seed"] == seed, "Different A sensitivity seed")
        data["stride4"].append(compact_long(row))
    data["b50"] = compact_long(check_long_arms("B", "main", "native48x50"))
    contacts = astra_pair_audit.analyze("m48age10")
    check_contacts(contacts, eq.read_json(eq.ROOT / "results/astra_list/contacts_m48age10.json"))
    eq.require(contacts["library_sha256"] == source["lib_sha256"]
               and contacts["tpr_sha256"] == eq.read_json(audit.BASE / "main/B/input/input.json")["tpr_sha256"],
               "Unverified or mismatched contact diagnostic")
    data["contacts"] = {k: contacts[k] for k in ("directed", "missing", "ppm", "rms_force")}
    data["contacts"]["ages"] = [[r[k] for k in ("age", "missing", "ppm", "force_rms")] for r in contacts["rows"]]
    if not draft:
        eq.require(len(data["timings"]) == 6 and len(data["a"]) == 3 and len(data["b"]) == 4,
                   "Incomplete final comparisons")
        for key in ("A", "B"):
            eq.require(pairs.analyze(key) == eq.read_json(audit.FORK / f"paired_physics_{key}.json"),
                       "Inconsistent paired physics summary")
        eq.require(pairs.analyze("A", sensitivity=True) ==
                   eq.read_json(audit.FORK / "paired_physics_A_stride4.json"),
                   "Inconsistent refresh summary")
    return data


def verdict(data):
    """Keep the speed tests and every fixed physical comparison separate."""
    eq.require(not data["draft"], "No final assessment for incomplete runs")
    devices={row.get("gpu") for row in data["timings"]}
    eq.require(len(devices)==1 and all(isinstance(v,str) and v and not v.startswith("GPU-")
                                      for v in devices), "Missing, mixed or private GPU identity")
    timings = {}
    for key, (version, _) in audit.PRIMARY.items():
        row, = [r for r in data["timings"] if r["system"] == key and r["version"] == version]
        timings[key] = {k: row[k] for k in ("version", "stock", "native", "paired_ratio",
                                            "locked_ratio", "complete_process_ratio", "worst_cross_ratio",
                                            "timing_threshold_met", "mdp_sha256", "tpr_sha256")}
    def failures(gate):
        return {name: gate[name] for name in ("thermo", "structure")}

    membrane = [dict(version=r["version"], seed=r["seed"], primary=failures(r["outer"]),
                     tuned_diagnostic=failures(r["tuned"])) for r in data["a"]]
    surfactant = [dict(ns=r["ns"], trial=r["trial"], stock=r["names"][0], candidate=r["names"][1],
                       primary=failures(r)) for r in data["b"]]
    eq.require(len(membrane) == 3 and len(surfactant) == 4, "Missing ensemble comparisons")
    eq.require(len(data["stride4"]) == 3, "Missing A refresh diagnostics")
    physics = {}
    for key, trials in (("A", membrane), ("B", surfactant)):
        physics[key] = [not any(r["primary"].values()) for r in trials]
    timing_ok = all(tmp["timing_threshold_met"] for tmp in timings.values())
    physics_ok = all(all(results) for results in physics.values())
    return dict(
        source=data["source"], device=next(iter(devices)), timings_ns_day=timings,
        measured_speed_at_least_5x_both=timing_ok, all_primary_ensemble_checks_passed=physics_ok,
        speed_and_all_primary_checks_passed=timing_ok and physics_ok,
        primary_ensemble_trial_passes=physics, membrane_50ns_failures=membrane,
        surfactant_failures=surfactant, surfactant_50ns_static_diagnostic=failures(data["b50"]["outer"]),
        membrane_refresh_every_step_diagnostic={
            arm: failures(data["fresh"][arm]) for arm in ("outer", "tuned")},
        membrane_four_step_diagnostics=[
            dict(version=row["version"], seed=row["seed"], outer=failures(row["outer"]),
                 tuned=failures(row["tuned"])) for row in data["stride4"]],
        references={"timing": "Tuned stock. The paired and earlier best baselines must both clear 5x.",
                    "A": "Static-list stock for physics. Tuned-stock differences are retained.",
                    "B": "Tuned stock for physics. Fixed-seed numerical repeats, then a separate 50 ns pair."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", action="store_true", help="Check available receipts in local scratch")
    parser.add_argument("--check", action="store_true", help="Verify records and saved report without writing")
    parser.add_argument("--check-public", action="store_true",
                        help="Also verify the sanitized timing reports, verdict and HTML against the private runs")
    args = parser.parse_args()
    if args.check_public:
        eq.require(not args.draft, "Public summaries require all measurements")
        args.check = True
    data = collect(args.draft, check_public=args.check_public)
    print(len(data["timings"]), "timing blocks,", len(data["a"]), "A pairs,", len(data["b"]), "B pairs")
    if not args.draft:
        result = verdict(data)
        dest = audit.FORK / "verdict.json"
        print("Time target", result["measured_speed_at_least_5x_both"],
              "All ensemble checks", result["all_primary_ensemble_checks_passed"])
        if dest.exists() or args.check:
            check_presentation(eq.read_json(dest), result, "device", audit.reference_device()["uuid"])
            if args.check_public:
                check_presentation(eq.read_json(PUBLIC / dest.name), result, "device", None, public=True)
        else:
            eq.write_json(dest, result)
    source = Path(__file__).with_suffix(".html").read_text()
    eq.require(source.count("__RECEIPTS__") == 1, "Missing HTML insertion point")
    dest = eq.ROOT / ".work/astra" if args.draft else audit.FORK
    output = dest / "index.html"
    def render(device=None):
        view = data if device is None else dict(data, timings=[dict(t, gpu=device) for t in data["timings"]])
        text = json.dumps(view, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
        return source.replace("__RECEIPTS__", text)

    if args.check:
        eq.require(output.read_text() in (render(), render(audit.reference_device()["uuid"])),
                   "Private HTML differs from the verified records")
        if args.check_public:
            eq.require((PUBLIC / output.name).read_text() == render(PUBLIC_DEVICE),
                       "Public HTML differs from the verified records")
    else:
        dest.mkdir(exist_ok=True, parents=True)
        if args.draft:
            output.write_text(render())
        else:
            with output.open("x") as file:
                file.write(render())
    print(output, output.stat().st_size)


if __name__ == "__main__":
    main()
