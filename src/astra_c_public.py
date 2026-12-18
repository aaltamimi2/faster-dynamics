#!/usr/bin/env python3
"""Extract host-independent numerical reports only from checked System C trials."""
from __future__ import annotations

import json

import astra_c_confirm as conf
import astra_c_timing as timing
import verify_equiv as eq

TREE = conf.TREE
OUT = TREE / "public"


def arm(data):
    rows = data["trials"]
    result = {key:data[key] for key in ("flags","median_ns_day","median_us_step","process_ns_day")}
    result["build"] = {k:data["build"][k] for k in ("gmx_sha256","lib_sha256","version","gpu_build","mpi")}
    fields = ("ns_day","actual_ntomp","seconds","process_seconds","process_ns_day","edr","xtc",
              "pinning_disabled","graph_replays","log_sha256")
    result["runs"]=[]
    for row in rows:
        trial = {k:row[k] for k in fields}
        clk = row["clocks"]
        for name in ("sm_mhz","mem_mhz","watts","temp_c"):
            trial[name+"_min_median_max"] = clk[name]
        if row.get("pme") is not None:
            trial["pme_after_tuning"] = row["pme"]["pme"]
            trial["last_tuning_step"] = row["pme"]["last_tuning_step"]
        result["runs"].append(trial)
    return result


def profile(root):
    data = eq.read_json(root / "nsys" / "window1000.json")
    log = eq.read_json(root / "nsys" / "run.json")
    eq.require(log["sha256"]["md.log"] == eq.sha256(root/"nsys/md.log") and
               data["steps"]==1000 and data["ends_before"]==log["nsteps"] and
               data["grid_last_tuning_step"] <= data["starts_at"], "Profile interval changed")
    keep = ("steps","starts_at","ends_before","kind","grid_last_tuning_step","gpu_interval_us",
            "kernel_busy_us","kernel_sum_us","overlapped_us","no_kernel_us","copy_bytes_step","groups")
    result = {k:data[k] for k in keep}
    eq.require(abs(sum(v["us_step"] for v in result["groups"].values())-result["kernel_sum_us"])<1.e-6 and
               abs(result["kernel_sum_us"]-result["overlapped_us"]-result["kernel_busy_us"])<1.e-6 and
               abs(result["kernel_busy_us"]+result["no_kernel_us"]-result["gpu_interval_us"])<1.e-6,
               "Inconsistent kernel accounting")
    result["log_sha256"] = log["sha256"]["md.log"]
    return result


def baseline():
    lock=eq.read_json(TREE/"stock-locked.json")
    device=None
    result=dict(scope="System C stock PME only",mdp_sha256=eq.SYSTEMS["C"].mdp_sha256,
                all_releases={},steps=conf.STEPS,resetstep=conf.RESET,repeats=conf.REPEATS,
                lock=lock,screen_sha256=eq.sha256(TREE/"grid.tsv"))
    configs=conf.selection()
    choices=[]
    for version in conf.VERSIONS:
        path=TREE/version
        eq.require(lock["confirm_sha256"][version]==eq.sha256(path/"stock-confirm.json"),"Modified target")
        report=timing.audit(version,("locked-default","locked-tuned"),conf.STEPS,False)
        if not device:
            device=report["device"]
        eq.require(report["device"]==device,"Mixed GPU models or multiple devices")
        arms={}
        for variant in conf.SCHEDULE:
            name="locked-"+variant
            selected=arm(report["arms"][name])
            selected["gmx_flags"]=conf.GRID[configs[version][variant]]
            choices.append((selected["median_ns_day"],version,variant))
            arms[variant]=selected
        best=max(arms,key=lambda k:arms[k]["median_ns_day"])
        result["all_releases"][version]=dict(tpr_sha256=report["tpr_sha256"],arms=arms,
                profile_arm=best,profile=profile(path/"C"/("locked-"+best)))
    eq.require(max(choices)==(lock["median_ns_day"],lock["version"],lock["variant"]) and
               lock["target_ns_day"]==5*lock["median_ns_day"] and
               lock["target_us_step"]==eq.DT*86400000/lock["target_ns_day"],"Incorrect speed target")
    result.update(gpu=device["name"],driver=device["driver"],all_same_gpu=True)
    return result


def save(name, report):
    OUT.mkdir(exist_ok=True)
    where=OUT/name
    text=json.dumps(report,allow_nan=False,sort_keys=True,indent=2)+"\n"
    for value in ("ssh", "VAST_LEASE", "CUDA_VISIBLE_DEVICES", "/home/", "/workspace/", "GPU-", "uuid", "hostname"):
        eq.require(value not in text,"Non-portable field in public report")
    if not where.exists():
        with where.open("x") as f:
            f.write(text)
    eq.require(where.read_text()==text,"Previously exported data differs")
    print(name,eq.sha256(where))


if __name__=="__main__":
    save("stock.json",baseline())
