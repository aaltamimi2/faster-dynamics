#!/usr/bin/env python3
"""Check System C experimental results from a clean checkout, with Python's standard library.

Recomputes published rates and verifies consistency of the recorded gate summaries.
This cannot establish trajectory equivalence or validate private trial logs.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import math
from pathlib import Path
import re
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from astra_public_check import ROOT, VERSIONS, UPSTREAM, NS_DAY, load, need, check_rates

PUBLIC = ROOT / "results/astra_sysC/public"
TAG = "c03p10j16"
PATCH = "3010ae2f02ffeb8d776232279cb86fcfb1e588b1e2b6c68ab748ade84cdbb763"
LIB = "5262dc2ed126f1868370ecbfc9c7c6168055e9d79fce674c47b6548d9b660a14"
MDP = "8f6bc5ac68f90911ac55089fe51c11ae67228e8b89e83ab65e2b745862fce1eb"
REFERENCE = "b9af4bc524ec4750549f7965b2820bbacc09d8da9f2b0fee85c629778f86c3fa"
ANALYSIS = "263e8356e0627b9c6469c40e34a9c8c7403c93383ee1f365452692b57b52bfcb"
STOCK_CMD = ["-ntmpi", "1", "-pin", "auto"]
NATIVE_CMD = ["-ntmpi", "1", "-ntomp", "8", "-pin", "on", "-nb", "gpu",
              "-bonded", "gpu", "-update", "cpu", "-pme", "cpu", "-notunepme"]
NATIVE_ENV = dict(OMP_NUM_THREADS="8", GMX5X_NATIVE="graph", GMX5X_CI="4",
                  GMX5X_FULL="1", GMX5X_CELLS="2", GMX5X_PRUNE="10", GMX5X_EWALD_SPLITJ="16")
STRUCTURE = set("""N_agg_w N_clusters N_coord_QCL R_g_mean_nm beta_counterion f_max f_monomer n_agg
    rdf_com_r2_rel_l2 rdf_qcl_first_peak_shift_nm rdf_qcl_r2_rel_l2 rdf_tail_rel_rmse
    tail07_N_agg_w xtc_cadence xtc_finite xtc_natoms xtc_nframes xtc_step0_match xtc_steps""".split())
MEANS = {"Angle", "Bond", "Box-X", "Box-Y", "Box-Z", "Coul_tot", "Density", "Kinetic En.",
         "LJ (SR)", "Potential", "Pressure", "T-System", "Temperature", "Total Energy", "Volume",
         "conserved_drift_per_bead_ns"}
PAIRS = {"fixed_to_candidate", "fixed_to_tuned", "fixed_to_outer",
         "outer_to_candidate", "tuned_to_candidate"}
NAMES = {"fixed", "outer", "tuned", "tuned2", "tuned3", "candidate", "candidate2", "candidate3"}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_value(value, expected):
    need(math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-14), "Inconsistent numerical report")


def check_rescore(label, steps, tpr):
    """Check arithmetic at two sampled states, with the potential shift applied once."""
    d = load(PUBLIC/f"{label}-{steps}-charged.json")
    need(d["label"] == label and d["lib_sha256"] == LIB and d["mdp_sha256"] == MDP and
         d["tpr_sha256"] == tpr and d["steps"] == steps and d["tol_model"] == .05,
         "Mismatched ion energy report")
    frames = d["frames"]
    need([fr["step"] for fr in frames] == [0, steps] and frames[1]["precision"] == "cpt (full)",
         "Incomplete ion energy check")
    for fr in frames:
        check_value(fr["time_ps"], fr["step"] * .02)
        total = fr["reported_SR"] + fr["reported_recip"]
        check_value(fr["reported_total"], total)
        exact_delta = total - (fr["exact"] + fr["E_shift"])
        need(abs(exact_delta - fr["d_total_vs_exact_shifted"]) < 1e-8 and
             abs(total - fr["model_total"] - fr["d_total_vs_model"]) < 1e-8,
             "Inconsistent energy residual")
        need(fr["ok_model"] == (abs(fr["d_total_vs_model"]) <= d["tol_model"]), "Wrong residual status")
    return d


def check_profile(profile, native):
    last = 2000 if native else 15000
    need(profile["kind"] == "profile_only" and profile["ends_before"] == last and
         profile["grid_last_tuning_step"] <= profile["starts_at"] == last - 1000 and
         profile["steps"] == 1000 and profile["groups"]["LJ" if native else "PP"]["calls"] == 1000,
         "Mixed timing and profiling intervals")
    total = sum(k["us_step"] for k in profile["groups"].values())
    need(min(profile[k] for k in ("no_kernel_us", "overlapped_us", "kernel_busy_us")) >= 0,
         "Negative profile duration")
    check_value(total, profile["kernel_sum_us"])
    busy = total - profile["overlapped_us"]
    check_value(busy, profile["kernel_busy_us"])
    check_value(busy + profile["no_kernel_us"], profile["gpu_interval_us"])


def check_arm(data, steps, native):
    trials = data["runs"]
    expected = dict(edr=1+(steps+24999)//25000, xtc=1+steps//10000)
    rates = check_rates(trials, steps, 20000, expected, rf=False)
    check_value(data["median_ns_day"], rates[0])
    check_value(data["median_us_step"], NS_DAY*1.e6/rates[0])
    check_value(data["process_ns_day"], rates[1])
    for r in trials:
        need(re.fullmatch("[0-9a-f]{64}", r["log_sha256"]), "Invalid log hash")
        if native:
            c = r["graph"]
            need(c["steps"] == steps+1 and c["frames"] == expected["xtc"]
                 and c["samples"] == 1+steps//1000 and c["searches"] == 1+steps//50 and
                 c["graphs"] == 4 and c["replays"] == r["graph_replays"] > 0,
                 "Inconsistent C03 graph counters")
        else:
            need(r["last_tuning_step"] < 20000 and r["pme_after_tuning"], "PME tuning inside measurement")
    return rates


def stock_results():
    need(digest(ROOT/"patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch") == PATCH and
         digest(ROOT/"benchmarks/sp2_surf762_pme/prod.mdp") == MDP and
         digest(PUBLIC/"c03-lj-reference.json") == REFERENCE and
         digest(ROOT/"src/opus_c_metrics.py") == ANALYSIS, "Source, reference, analysis or MDP changed")
    tprs = load(PUBLIC/"c03-lj-reference.json")["tpr_sha256"]
    data = load(PUBLIC/"stock.json")
    need(data["mdp_sha256"] == MDP and data["all_same_gpu"] and data["repeats"] == 3
         and data["steps"] == 110000 and data["resetstep"] == 20000, "Unexpected stock protocol")
    rates = {}
    for version in VERSIONS:
        entry = data["all_releases"][version]
        need(entry["tpr_sha256"] == tprs[version] and entry["profile_arm"] == "default",
             "Stock TPR or profile mismatch")
        check_profile(entry["profile"], False)
        for name in ("default", "tuned"):
            rates[version, name] = check_arm(entry["arms"][name], data["steps"], False)[0]
        need(rates[version, "default"] >= rates[version, "tuned"], "Wrong release selection")
    locked = data["lock"]
    need(max(rates, key=rates.get) == (locked["version"], locked["variant"]) == ("main","default")
         and max(rates.values()) == locked["median_ns_day"] == 4148.021
         and 5*max(rates.values()) == locked["target_ns_day"], "Changed stock lock")
    return data


def check_initial(record):
    need(record["ok"], "Step-zero report marked failed")
    ref = record["continuum"]
    err = ref["charged_candidate_minus_oracle"]
    mesh = ref["charged_stock_minus_oracle"]
    need(ref["ok"] and not ref["failures"] and ref["charged_atoms"] == 1156 and
         0 <= err["max_component"] <= .01 and 0 <= err["rel_l2"] <= 1.e-4 and
         0 <= err["rms_atom"] <= min(.002, .05*mesh["rms_atom"]), "Charged force test failed")
    neutral = ref["neutral"]
    need(0 <= neutral["worst_over_component_limit"] <= 1.0 and
         0 <= neutral["rms_atom"] <= 5e-4 and 0 <= neutral["rel_l2"] <= 5e-5, "Neutral force test failed")
    # Reconstruct the force, tensor and energy tests from the published summaries.
    # The neutral max-atom limit needs the original force dump. Retain the recorded
    # value for that one test and check its absolute floor.
    expected = {
        "neutral_rel_l2": (neutral["rel_l2"], 5e-5),
        "neutral_rms_atom": (neutral["rms_atom"], 5e-4),
        "neutral_components": (neutral["worst_over_component_limit"], 1.),
        "neutral_max_atom": (neutral["max_atom"], ref["checks"]["neutral_max_atom"]["limit"]),
        "charged_electrostatic_rel_l2": (err["rel_l2"], 1e-4),
        "charged_electrostatic_rms_atom": (err["rms_atom"], .002),
        "charged_vs_mesh_error": (err["rms_atom"], .05 * mesh["rms_atom"]),
    }
    need(expected["neutral_max_atom"][1] >= .005, "Missing neutral error floor")
    for name in ("Coulomb (SR)", "Coul. recip.", "Coul_tot"):
        d = ref["energies"][name]
        error = abs(d["candidate"]-d["oracle"])
        expected[name + "_oracle"] = (error, .005+2.e-5*abs(d["oracle"]))
        if name != "Coulomb (SR)":
            expected[name + "_vs_mesh_error"] = (error, .05*abs(d["stock"]-d["oracle"]))
    tensor, delta = (ref["virial"][k] for k in ("oracle", "candidate_minus_oracle"))
    need(all(len(m) == 3 and all(len(row) == 3 for row in m) for m in (tensor, delta)),
         "Invalid virial shape")
    norm = math.hypot(*(v for row in tensor for v in row))
    candidate = [[v + d for v, d in zip(a, b)] for a, b in zip(tensor, delta)]
    asymmetry = max(abs(candidate[i][j] - candidate[j][i]) for i in range(3) for j in range(3))
    expected["virial_oracle_rel_l2"] = (math.hypot(*(v for row in delta for v in row))/norm, 1e-4)
    expected["virial_symmetry"] = (asymmetry, 2e-5*norm)
    for i, x in enumerate("XYZ"):
        for j, y in enumerate("XYZ"):
            bound = max(.1 + 5e-5 * abs(tensor[i][j]), 2e-5 * norm if i != j else 0.)
            expected[f"Vir-{x}{y}_oracle"] = (abs(delta[i][j]), bound)
    need(set(ref["checks"]) == set(expected), "Missing FP64 check")
    for k, (value, bound) in expected.items():
        check = ref["checks"][k]
        check_value(check["value"], value)
        check_value(check["limit"], bound)
        need(check["ok"] and 0 <= value <= bound, f"Invalid FP64 test {k}")
    # Direct PME parity is a separate diagnostic, even when the FP64 checks pass.
    raw = record["raw_mesh_all_force"]
    need(0 <= raw["above_component_limit"] <= 90483*3 and
         (not raw["within_original_limits"] or raw["above_component_limit"] == 0),
         "Direct mesh failures incorrectly marked as passing")
    return raw["within_original_limits"]


def check_pairs(scores, ns):
    failures = {}
    extra = ({"tuned_to_twin", "twin_to_candidate"} if ns == 20 else
             {"tuned2_to_candidate2", "tuned3_to_candidate3"})
    need(ns in (20, 50) and set(scores) == PAIRS | extra, "Changed comparison set")
    for pair, tests in scores.items():
        structural = tests["structure"]
        need(set(structural["checks"]) == STRUCTURE and len(structural["checkpoints"]) == 2 and
             structural["candidate_nframes"] == structural["stock_nframes"] == 1 + 5*ns,
             "Wrong sample count or structural checks")
        thermo = tests["thermo"]
        means = MEANS if "tuned" in pair or "twin" in pair else MEANS | {"Coulomb (SR)", "Coul. recip."}
        need(thermo["duration_ns"] == ns and thermo["samples_per_run"] == 50*ns and
             set(thermo["means"]) == means and set(thermo["std"]) == {"Pressure", "Temperature", "Volume"},
             "Changed thermo sampling or energy terms")
        expected = {
            "structure": [k for k, v in structural["checks"].items() if not v["ok"]] +
            [k + "_checkpoint" for k, v in zip(("stock", "candidate"), structural["checkpoints"]) if not v["ok"]],
            "thermo": [k for k, v in thermo["means"].items() if not v["ok"]] +
            [k + " std" for k, v in thermo["std"].items() if not v["ok"]],
        }
        for kind in ("structure", "thermo"):
            record = tests[kind]
            need(sorted(record["failures"]) == sorted(expected[kind]) and
                 record["ok"] == (not record["failures"]), "Gate and failure list differ")
            if record["failures"]:
                failures[pair, kind] = record["failures"]
    for (pair, kind), fields in failures.items():
        print(f"  {ns} ns {pair} {kind} failed", ", ".join(fields))
    return failures


def development():
    stock = stock_results()
    main = stock["all_releases"]["main"]["tpr_sha256"]
    report = load(PUBLIC/f"{TAG}-gates.json")
    check_profile(report["profile"], True)
    need(report["build"]["lib_sha256"] == LIB and report["build"]["patch_sha256"] == PATCH and
         report["build"]["upstream"] == UPSTREAM and report["tpr_sha256"] == main and
         report["mdp_sha256"] == MDP, "Wrong build or initial state")
    direct = [check_initial(report["step0"][x]) for x in ("fixed","tuned")]
    need(report["checkpoint_ok"] and set(report["short"]) == {"step1","step5","step10","short","outputs"}
         and all(r["ok"] for r in report["short"].values()) and report["divergence"]["verdict"] == "CONSISTENT",
         "Short checks incomplete")
    for reader in ("native","stock"):
        row=report["restarts"][reader]
        need(row["ok"] and row["start"] == 25000 and row["end"] == 26000,"Unexpected restart")
    print("Stock confirmation, 18 trials. Fastest median", stock["lock"]["median_ns_day"],
          "ns/day. Fivefold target",stock["lock"]["target_ns_day"])
    print("Step zero passed against FP64. Direct all-atom parity with both PME controls",all(direct))
    data = load(PUBLIC/f"{TAG}-1000000-twin.json")
    need(data["mdp_sha256"] == MDP and data["tpr_sha256"] == main and
         data["build"] == report["build"] and len(data["scores"]) == 7, "20 ns arms changed")
    check_pairs(data["scores"], 20)
    check_rescore(TAG, 1000000, main)
    return stock


def paired(stock, version):
    row=load(PUBLIC/f"{TAG}-{version}-paired.json")
    n=1000000 if version=="main" else 600000
    locked=stock["lock"]["median_ns_day"]
    release=stock["all_releases"][version]
    need(row["version"] == version and row["steps"] == n and row["resetstep"] == 20000 and
         row["locked_ns_day"] == locked and row["target_ns_day"] == 5*locked and
         row["order"] == ["stock","candidate"]*3 and row["label"] == TAG and
         row["gpu"] == stock["gpu"] and row["driver"] == stock["driver"] and
         row["patch_sha256"] == PATCH and row["upstream"] == UPSTREAM and row["mdp_sha256"] == MDP and
         row["tpr_sha256"] == release["tpr_sha256"], "Pairing or input mismatch")
    for arm in ("stock-probe", "locked-default"):
        check_initial(row["step0"][arm])
    old,new = (row["arms"][k] for k in ("stock","candidate"))
    need(old["build"]==release["arms"]["default"]["build"] and old["flags"]==release["arms"]["default"]["flags"]
         and old["mdrun"]==STOCK_CMD and old["native_environment"]=={} and new["build"]["lib_sha256"]==LIB and
         new["mdrun"]==NATIVE_CMD and new["native_environment"]==NATIVE_ENV, "Changed commands or build")
    a,b=check_arm(old,n,False),check_arm(new,n,True)
    for k,expected in dict(paired_ratio=b[0]/a[0],locked_ratio=b[0]/locked,process_ratio=b[1]/a[1],
                           worst_cross=b[2]/a[3],worst_locked=b[2]/locked).items():
        check_value(row[k],expected)
    ok=min(row["paired_ratio"],row["locked_ratio"])>=5
    need(ok == row["timing_pass"], "Timing classification changed")
    print(f'{version:8s}  stock {a[0]:9.3f}  C03 {b[0]:10.3f} ns/day'
          f'  paired {b[0]/a[0]:.4f}x  locked {b[0]/locked:.4f}x')
    return ok


def check_scalars(stock):
    """Recheck the arithmetic of the supplemental scalar audit, separate from the gates."""
    d = load(PUBLIC/f"{TAG}-step0-scalars.json")
    gates = load(PUBLIC/f"{TAG}-gates.json")
    initial = gates["step0"]["fixed"]
    fp = initial["continuum"]
    need(d["fixture"]["sha256"] == "e51b16ff651f91953630bab1d2b957ee85aed5552c4a7e072d37f9c894f2dc3b"
         and d["lib_sha256"] == LIB and d["patch_sha256"] == PATCH and d["mdp_sha256"] == MDP and
         d["oracle"] == fp["hashes"] and set(d["versions"]) == set(VERSIONS), "Initial state mismatch")
    need(0 <= d["fixture"]["max_image_residual_nm"] < 1e-5 and
         0 <= d["fixture"]["max_v_diff_nm_ps"] < 1e-6, "Initial coordinates or velocities differ")
    kinetic = d["initial"]["kinetic_tensor"]
    virial = fp["virial"]["oracle"]
    scalar = lambda key: d["versions"]["main"]["checks"][key]["reference"]
    volume = math.prod(scalar("Box-" + k) for k in "XYZ")
    ek = sum(kinetic[i][i] for i in range(3))
    check_value(ek, .5*(d["initial"]["ekin_minus"] + d["initial"]["ekin_plus"]))
    dof = 3*90483 - 3
    need(d["initial"]["nrdf"] == dof, "Unexpected degrees of freedom")
    refs = {"Temperature": 2.*ek/(dof * (1.380649e-23 * 6.02214076e23 / 1000.)),
            "Volume": volume, "Kinetic En.": ek}
    for i, x in enumerate("XYZ"):
        for j, y in enumerate("XYZ"):
            p = (2*16.605390666/volume) * (kinetic[i][j] - virial[i][j])
            check_value(d["initial"]["pressure_tensor"][i][j], p)
            refs["Pres-" + x + y] = p
    refs["Pressure"] = sum(refs["Pres-" + x + x] for x in "XYZ")/3
    refs.update({k: v["oracle"] for k, v in fp["energies"].items()})
    refs["Coul_recip_exact_beta"] = fp["beta_reciprocal_including_real_tail"]
    refs["Potential"] = sum(scalar(k) for k in ("Bond", "Angle", "LJ (SR)")) + refs["Coul_tot"]
    refs["Total Energy"] = refs["Potential"] + ek
    for v, row in d["versions"].items():
        need(row["ok"] and row["tpr_sha256"] == stock["all_releases"][v]["tpr_sha256"] and
             len(row["checks"]) == 26, "Missing initial checks")
        peak = row["charged_peak"]
        need(peak["value"] == row["charged"]["max_component"] and peak["ok"] and
             0 <= peak["value"] <= peak["limit"] == .01, "Charged peak mismatch")
        if v == "main":
            files = gates["artifacts"]["step0"]
            need(row["xvg_sha256"] == files["energy.xvg"] and row["forces_sha256"] == files["forces.f32"],
                 "Main step-zero record changed")
        for key, entry in row["checks"].items():
            check_value(entry["reference"], refs[key] if key in refs else scalar(key))
            check_value(entry["delta"], entry["value"] - entry["reference"])
            need(entry["ok"] and abs(entry["delta"]) <= entry["limit"], "Scalar audit failed")
            if v == "main" and key in initial["energy"]:
                check_value(entry["value"], initial["energy"][key]["candidate"])
    need(d["ok"], "Scalar report marked failed")
    print("Independent initial scalar checks", 26*len(d["versions"]), "passed")


def cohort(stock):
    data=load(PUBLIC/f"{TAG}-50ns-through-3.json")
    need(data["completed"] and data["through"] == 3 and data["arm_count"] == len(data["runs"]) == 8
         and len(data["comparisons"]) == 7 and data["analysis_sha256"] == ANALYSIS and data["seed"] == 810456
         and data["patch_sha256"] == PATCH and data["mdp_sha256"] == MDP and
         data["tpr_sha256"] == stock["all_releases"]["main"]["tpr_sha256"],"Cohort mismatch")
    need(set(data["runs"]) == NAMES, "Changed 50 ns cohort")
    for name, record in data["runs"].items():
        need(record["edr_frames"] == 101 and record["xtc_frames"] == 251
             and sum(x["frames"] for x in record["cluster_intervals"]) == 251, "50 ns cadence")
        start = 0
        for x in record["cluster_intervals"]:
            need(x["clusters"] > 0 and x["frames"] > 0 and x["first_step"] == start and
                 x["last_step"] == start + 10000*(x["frames"]-1), "Invalid cluster intervals")
            start = x["last_step"] + 10000
        if name.startswith("candidate"):
            need(record["build_sha256"] == LIB, "C03 engine changed")
            label = record["label"].removesuffix("-2500000")
            d = check_rescore(label, 2500000, data["tpr_sha256"])
            need(d["checkpoint_sha256"] == record["sha256"]["md.cpt"] and
                 d["energy_sha256"] == record["sha256"]["energy.xvg"], "Unbound energy record")
            check_value(record["final_ion_error_kJ_per_mol"], d["frames"][1]["d_total_vs_exact_shifted"])
    scores=data["comparisons"]
    failures = check_pairs(scores,50)
    arms=["tuned"+suffix+"_to_candidate"+suffix for suffix in ("","2","3")]
    for k in arms:
        need(k in scores,"Missing matched comparison")
    print("50 ns tuned pairs passing both gates",sum(not any(k==p for p,_ in failures) for k in arms),"of 3")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--through", choices=("development","timing","cohort"),default="cohort")
    args=p.parse_args()
    stock=development()
    if args.through != "development":
        passed = [paired(stock,v) for v in VERSIONS]
        check_scalars(stock)
        print("All three experimental throughput ratios at least 5x", all(passed))
    if args.through == "cohort":
        cohort(stock)
    print("Public C03 report consistency checks passed. Retain every failed comparison printed above.")


if __name__=="__main__":
    main()
