#!/usr/bin/env python3
"""Check consistency of the supplemental System C records with the standard library.

These checks verify identities and receipt bindings. They never promote a
measured discrepancy into a passing physics or operations gate.
"""
from pathlib import Path
import math
import struct
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from astra_c_public_check import LIB, MDP, NAMES, PAIRS, PATCH, PUBLIC, ROOT, TAG, check_initial, digest, load, need

FIELDS={
    "Bond","Angle","LJ (SR)","Coulomb (SR)","Coul. recip.","Potential","Kinetic En.",
    "Total Energy","Conserved En.","Temperature","Pressure","Box-X","Box-Y","Box-Z",
    "Volume","Density","pV","Enthalpy","#Surf*SurfTen","T-System","Lamb-System",
    *(f"{name}-{i}{j}" for name in ("Pres","Vir") for i in "XYZ" for j in "XYZ")
}
SERIES=("Total Energy","Coupling residual","Conserved En.")
ALL=FIELDS|{"Coul_tot","Coupling residual"}|{s+" rate" for s in SERIES}
STOCK="stock-probe"


def same(a,b):
    need(math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-8),"Inconsistent calculation")


def read(suffix):
    return load(PUBLIC/f"{TAG}-{suffix}.json")


def check_kick(data,gates,stock):
    need(data["mdp_sha256"]==MDP and data["patch_sha256"]==PATCH and
         data["gmx_sha256"]==stock["gmx_sha256"] and set(data["arms"])=={STOCK,TAG},
         "Different short-run inputs")
    need(data["reference_source_sha256"]==digest(ROOT/"src/astra_virial_ref.cpp"),
         "Different listed-force reference source")
    modes={0:"step0",1:"step1",5:"step5",10:"step10",100:"short",25000:"outputs"}
    for name,row in data["arms"].items():
        need(row["lib_sha256"]==(LIB if name==TAG else stock["lib_sha256"]) and
             row["tpr_sha256"]==gates["tpr_sha256"],"Different short-run build")
        records=row["records"]
        need(set(records)==set(map(str,modes)),"Incomplete short series")
        if name==TAG:
            for n,k in modes.items():
                hashes=gates["artifacts"][k]
                need(records[str(n)]["xvg_sha256"]==hashes["energy.xvg"],"Wrong energy receipt")
                if n in (1,5):
                    need(records[str(n)]["cpt_sha256"]==hashes["md.cpt"],"Wrong state receipt")
        one,five=(records[str(k)]["state"] for k in (1,5))
        need(one["thermostat"]==0 and one["barostat"]==five["barostat"] and
             one["ekin_half_dump"]>0,"Invalid half-step window")
        scale=math.sqrt(1-(five["thermostat"]-one["thermostat"])/one["ekin_half_dump"])
        same(row["scale_from_integral"],scale)
        checks={"from_integral":scale,"no_scale":1.,"reported_step1":records["1"]["scale"],
                "reported_step5":records["5"]["scale"]}
        for key,s in checks.items():
            estimate=row["estimates"][key]
            same(estimate["scale"],s)
            for k,old in (("pre",row["ekin_pre_crescale"]),("post",row["ekin_post_crescale"]),
                          ("dump",one["ekin_half_dump"])):
                same(estimate["delta_"+k],(old+estimate["after_kick"])/2-records["1"]["kinetic"])
        if records["1"]["scale"]==1:
            same(row["estimates"]["reported_step1"]["after_kick"],row["estimates"]["no_scale"]["after_kick"])
        print(name,"step 1 reported / inferred",records["1"]["scale"],scale)


def check_fields(run):
    fields=run["fields"]
    need(set(fields)==ALL and set(run["drift"])==set(SERIES),"Missing energy fields")
    for key,d in fields.items():
        order=[d[k] for k in ("min","q05","q25","q50","q75","q95","max")]
        need(order==sorted(order) and order[0]-1e-9<=d["mean"]<=order[-1]+1e-9 and d["sample_sd"]>=0,
             "Invalid order statistics")
        need(("block_accumulated_sd" in d)==(key in FIELDS) and
             ("block_accumulated_mean" in d)==(not key.endswith(" rate")) and
             d.get("block_accumulated_sd",0)>=0,"Incorrect block-moment coverage")
    for metric in ("mean","block_accumulated_mean"):
        same(fields["Coul_tot"][metric],fields["Coulomb (SR)"][metric]+fields["Coul. recip."][metric])
        same(fields[SERIES[2]][metric],fields[SERIES[1]][metric]+fields[SERIES[0]][metric])
    for k in ("ols","first_half_ols","second_half_ols","endpoint"):
        physical,residual,conserved=[run["drift"][s][k] for s in SERIES]
        same(physical+residual,conserved)
    for k in SERIES:
        same(fields[k+" rate"]["mean"],run["drift"][k]["endpoint"])
    count=run["thermostat_nonunit_frames"]
    need(0<=count<=run["post_initial_frames"] and
         (count==0)==(fields["Lamb-System"]["min"]==fields["Lamb-System"]["max"]==1),
         "Inconsistent non-unit multiplier count")


def check_campaign(c,exp,stock,ns):
    pairs=PAIRS|({"tuned_to_twin","twin_to_candidate"} if ns==20 else
                 {"tuned2_to_candidate2","tuned3_to_candidate3"})
    names={"fixed","outer","tuned","twin","candidate"} if ns==20 else NAMES
    need(c["complete"] and c["ns"]==ns and c["seed"]==810456 and c["mdp_sha256"]==MDP and
         c["tpr_sha256"]==exp["tpr_sha256"] and c["fields_measured"]==39 and
         set(c["runs"])==names==set(exp["runs"]) and set(c["comparisons"])==pairs,
         "Incomplete run coverage or different inputs")
    total={}
    for arm,r in c["runs"].items():
        a=exp["runs"][arm]
        need(a["label"]==r["label"] and set(r["sha256"])=={"energy.xvg","energy.dump","md.edr","md.log"}
             and all(a["sha256"][k]==v for k,v in r["sha256"].items()),"Changed diagnostic source")
        need(r["sampled_frames"]==2*ns+1 and r["post_initial_frames"]==2*ns and
             r["observations_in_block_sums"]==50*ns and r["steps"]==50000*ns and
             r["lib_sha256"]==(LIB if arm.startswith("candidate") else stock["lib_sha256"]),
             "Wrong cadence or library")
        check_fields(r)
        group="candidate" if arm.startswith("candidate") else "stock"
        total[group]=total.get(group,0)+r["thermostat_nonunit_frames"]
    for k,table in c["comparisons"].items():
        a,b=[c["runs"][n]["fields"] for n in k.split("_to_")]
        need(set(table)==ALL,"Absent empirical distances")
        for term,row in table.items():
            same(row["mean_delta"],b[term]["mean"]-a[term]["mean"])
            need(row["W1"]>=0 and row["W1"]>=abs(row["mean_delta"])-1e-8 and 0<=row["CDF_sup"]<=1,
                 "Impossible distribution distance")
            same(row["CDF_sup"]*2*ns,round(row["CDF_sup"]*2*ns))
    print(ns,"ns",len(names),"runs",len(pairs),"comparisons. Non-unit multipliers",total)


def work_balance(row,ns,arm):
    """Cross-check the time alignment of a pre-update checkpoint with the final EDR."""
    n=row["n"]
    need(n==90483 and row["step"]==ns*50000 and row["label"]==arm["label"],
         "Different endpoint or trial")
    for h,k in (("cpt_sha256","md.cpt"),("xvg_sha256","energy.xvg")):
        need(row[h]==arm["sha256"][k],"Different endpoint input")
    need(len(row["virial"])==len(row["pressure"])==len(row["box"])==3,"Incomplete diagonals")
    for key in ("thermostat","barostat"):
        same(row[key]/(n*ns),row[key+"_rate"])
    same((row["last_coupling_edr"]-row["initial_coupling_edr"])/(n*ns),row["coupling_edr_rate"])
    same(row["last_coupling_edr"]-row["thermostat"]-row["barostat"]-row["last_work"],row["residual"])
    # The stock routine accumulates individual products at simulation precision.
    diag=-2*(row["mu"]-1)*sum(row["virial"])
    scale=2*abs(row["mu"]-1)*sum(abs(v) for v in row["virial"])
    need(abs(diag-row["last_work"])<=1e-8+scale*2**-21,"Inconsistent final box work")


def check_integrals(report,stock,short,campaigns):
    need(report["reader_lib_sha256"]==stock["lib_sha256"] and report["patch_sha256"]==PATCH and
         report["helper_sha256"]==digest(ROOT/"src/astra_c_work.cpp") and report["mdp_sha256"]==MDP,
         "Different checkpoint calculation")
    need(set(report["isolated"])=={TAG,STOCK} and set(report["checkpoints"])=={"20","50"},
         "Missing checkpoint window")
    for arm,d in report["isolated"].items():
        for step in (1,5):
            raw=d["step"+str(step)]
            rec=short["arms"][arm]["records"][str(step)]
            need(raw["n"]==90483 and raw["step"]==step and raw["lambda_edr"]==rec["scale"] and
                 raw["cpt_sha256"]==rec["cpt_sha256"] and raw["xvg_sha256"]==rec["xvg_sha256"],
                 "Different short-run record")
        same(d["step5"]["barostat"]-d["step1"]["barostat"],d["barostat_difference"])
        lam=math.sqrt(1-(d["step5"]["thermostat"]-d["step1"]["thermostat"])/
                      math.fsum(d["step1"]["kinetic_diag"]))
        same(lam,d["inferred"])
        need(struct.unpack("f",struct.pack("f",lam))[0]==d["inferred_rounded_fp32"],"Wrong scale")
    for key,rows in report["checkpoints"].items():
        exp=campaigns[key]
        need(exp["tpr_sha256"]==report["tpr_sha256"] and set(rows)==set(exp["runs"]),
             "Different long-run inputs")
        for name,row in rows.items():
            work_balance(row,int(key),exp["runs"][name])
        print(key,"ns max |EDR minus reconstructed coupling|",max(abs(r["residual"]) for r in rows.values()))


def check_endpoints(data, stock, campaigns):
    """Bind every independent evaluation to the matching checkpoint and EDR."""
    need(data["patch_sha256"] == PATCH and set(data["windows"]) == set(campaigns)
         and data["units"] == "kJ/mol", "Missing endpoint window")
    terms = {"LJ (SR)", "Bond", "Angle"}
    inputs = data["windows"]["20"]["candidate"]["binding"]["inputs"]
    need(inputs["analysis_sha256"] == digest(ROOT/"src/astra_c_endpoint.py")
         and inputs["source_sha256"] == digest(ROOT/"src/astra_virial_ref.cpp")
         and inputs["decoder_sha256"] == stock["gmx_sha256"]
         and inputs["mdp_sha256"] == MDP, "Changed endpoint reader or inputs")
    for key, rows in data["windows"].items():
        exp = campaigns[key]
        need(set(rows) == set(exp["runs"]) and inputs["tpr_sha256"] == exp["tpr_sha256"],
             "Missing final state or different TPR")
        for arm, row in rows.items():
            b = row["binding"]
            trial = exp["runs"][arm]
            need(b["inputs"] == inputs and b["label"] == trial["label"]
                 and b["steps"] == int(key)*50000 and b["cpt_sha256"] == trial["sha256"]["md.cpt"]
                 and b["xvg_sha256"] == trial["sha256"]["energy.xvg"]
                 and b["lib_sha256"] == (LIB if arm.startswith("candidate") else stock["lib_sha256"]),
                 "Wrong checkpoint, energy or build")
            need(set(b["edr"]) == terms and set(row["modes"]) == {"float_images", "double"},
                 "Incomplete endpoint evaluation")
            for mode in row["modes"].values():
                diff = mode["edr_minus_reference"]
                need(set(mode["values"]) == set(diff) == terms and mode["pairs"] > 0
                     and mode["reference_force_norm"] > 0 and 0 <= mode["net_force_norm"] < 1e-6,
                     "Invalid force or energy calculation")
                for k in terms:
                    same(diff[k], b["edr"][k] - mode["values"][k])
        print(key, "ns", len(rows), "endpoint receipts with two image calculations each")


def check_smoke(sample, proof):
    need(sample["system"] == "C" and sample["ok"] and sample["mdp_sha256"] == MDP
         and sample["tpr_release"] == "main" and sample["tpr_sha256"] == proof["tpr_sha256"]
         and sample["reference_sha256"] == digest(PUBLIC/"c03-lj-reference.json"),
         "Changed smoke inputs")
    actual = sample["builds"]
    need(len(actual) == 2 and all(
        actual[i][k] == proof["arms"][arm]["build"][k]
        for i, arm in enumerate(("stock", "candidate")) for k in ("lib_sha256", "gmx_sha256")),
        "Different smoke build")
    mesh = check_initial(sample["step0"])
    out = sample["outputs"]
    need(out["steps"] == 25000 and out["xtc_frames"] == 3 and out["energy_frames"] == 2,
         "Incorrect smoke cadence")
    for k in ("stock_checkpoint", "c03_checkpoint"):
        cp = out[k]
        need(cp["ok"] and cp["step"] == 25000 and cp["time_ps"] == 500 and cp["natoms"] == 90483
             and len(cp["box_nm"]) == 3 and min(cp["box_nm"]) > 0, "Incorrect smoke checkpoint")
    for i, axis in enumerate("XYZ"):
        same(out["end_frame_absolute_difference"]["Box-"+axis],
             abs(out["stock_checkpoint"]["box_nm"][i]-out["c03_checkpoint"]["box_nm"][i]))
    print("Smoke direct fixed-mesh parity", mesh, "components above limit",
          sample["step0"]["raw_mesh_all_force"]["above_component_limit"])


def check_operations(report, proof, gates):
    """Check the historical observations, including failures. No new physics tolerances."""
    cases = report["cases"]
    tpr = proof["tpr_sha256"]
    need(report["patch_sha256"] == PATCH and report["lib_sha256"] == LIB
         and report["stock_lib_sha256"] == proof["arms"]["stock"]["build"]["lib_sha256"]
         and report["mdp_sha256"] == MDP and report["tpr_sha256"] == tpr, "Wrong operational build")
    refused = {"two_ranks_gpu_update", "off_boundary", "append"}
    finished = {"maxh", "stock_resume"}
    need(set(cases) == refused | finished | {"box_guard"}, "Missing operational probe")
    for name, row in cases.items():
        markers = row["markers"]
        need(row["mdp_sha256"] == MDP and (row["tpr_sha256"] == tpr) == (name != "box_guard")
             and row["exit_status"] == int(name not in finished) and markers["fatal"] == (name not in finished)
             and markers["native_complete"] == (name in finished)
             and markers["refused_start_or_rank"] == (name in refused)
             and markers["unsafe_epoch"] == (name == "box_guard"), "Inconsistent probe result")
        if name in finished:
            cp = row["final"]
            need(cp["ok"] and cp["natoms"] == 90483 and cp["step"] > 0 and
                 cp["at_energy_boundary"] == (cp["step"] % 25000 == 0), "Wrong stop phase")
            same(cp["time_ps"], cp["step"]*.02)
    for name, step in (("append", 25000), ("off_boundary", 100), ("stock_resume", 25000)):
        row = cases[name]
        need(row["source_step"] == step and row["source_cpt_sha256"] == row["raw_sha256"]["input.cpt"]
             and ("-noappend" in row["arguments"]) == (name != "append"),
             "Wrong restart input")
        if name != "stock_resume":
            artifact = gates["artifacts"]["outputs" if name == "append" else "short"]
            need(row["source_cpt_sha256"] == artifact["md.cpt"] and row["source_lib_sha256"] == LIB,
                 "Different native checkpoint")
    a = cases["append"]
    before = a["append_inputs_sha256"]
    need(set(before) == {"md.log", "md.edr", "md.gro", "md.xtc"}
         and set(a["modified_scratch_copies"]) == {k for k in before if before[k] != a["raw_sha256"][k]}
         and all(v == gates["artifacts"]["outputs"][k] for k,v in before.items()),
         "Unreported or inconsistent scratch changes")
    resume = cases["stock_resume"]
    need(resume["source_lib_sha256"] == report["stock_lib_sha256"] and
         set(resume["first_minus_last"]) == FIELDS and resume["final"]["step"] == 26000,
         "Wrong stock continuation")
    s = cases["box_guard"]
    need(s["stress"]["scale"] == .932 and s["stress"]["mdp_sha256"] == MDP and
         s["unsafe"]["ewald_range_bit"] == bool(s["unsafe"]["force"] & 0x10000),
         "Wrong stress fixture or range flag")
    print("Default append changed scratch files", sorted(a["modified_scratch_copies"]),
          "maxh final step", cases["maxh"]["final"]["step"])


def main():
    proof = read("main-paired")
    stock = proof["arms"]["stock"]["build"]
    short=read("step1-lambda")
    check_kick(short,read("gates"),stock)
    summary=read("energy-distributions")
    need(summary["patch_sha256"]==PATCH and set(summary["campaigns"])=={"20","50"} and
         summary["cadence_ps"]==dict(step=.02,observable=20.,frame=500.),"Wrong schedule")
    campaigns={"20":read("1000000-twin"),"50":read("50ns-through-3")}
    for key,exp in campaigns.items():
        check_campaign(summary["campaigns"][key],exp,stock,int(key))
    check_integrals(read("checkpoint-work"),stock,short,campaigns)
    check_endpoints(read("listed-endpoints"), stock, campaigns)
    check_smoke(read("smoke"), proof)
    check_operations(read("operational"), proof, read("gates"))


if __name__=="__main__":
    main()
