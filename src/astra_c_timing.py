#!/usr/bin/env python3
"""Audit immutable System C clocks/logs locally. Run paired timings only on the locked device."""
from __future__ import annotations
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
from statistics import median
from astra_c_confirm import TREE, VERSIONS, RESET, STEPS, REPEATS, GRID, pme_details
from astra_release_audit import clock_stats, receipt
import astra_confirm
import astra_phase4
import verify_equiv as eq

SP=eq.SYSTEMS["C"]
MAGIC=eq.DT*86.4


def verify_arm(folder,inp,count,native):
    run=receipt(folder)
    log=(folder/"md.log").read_text(errors="replace")
    step=run["metrics"]
    args=run["command"]
    env=run["env"]
    reporter=run["build"]
    eq.require(eq.sha256(folder/"md.log")==run["sha256"]["md.log"], "Changed MD log")
    eq.require(run["kind"]=="time" and run["system"]=="C" and run["nsteps"]==count and run["resetstep"]==RESET
               and run["tpr_sha256"]==inp["tpr_sha256"] and run["mdp_sha256"]==SP.mdp_sha256 and
               inp["snapshot"]==eq.snapshot("C"),"Different production inputs or durations")
    version=folder.parents[2].name
    expected_tpr=f"/workspace/gmx5x-lab/results/astra_sysC/{version}/C/input/prod.tpr"
    eq.require(args[:8]==[reporter["gmx"],"mdrun","-s",expected_tpr,"-deffnm","md","-nsteps",str(count)]
               and args[-2:]==["-resetstep",str(RESET)] and "-ntmpi" in args and args[args.index("-ntmpi")+1]=="1"
               and not (set(args)&{"-rerun","-pforce","-multidir","-nstlist","-noconfout","-cpi","-append","-maxh"})
               and env["CUDA_VISIBLE_DEVICES"]==run["device"]["uuid"]
               and not (set(env)&{"LD_PRELOAD","GMX_CYCLE_ALL","GMX_ENABLE_GPU_TIMING","GMX5X_LIST_AUDIT",
                                  "GMX_DISABLE_DYNAMICPRUNING"}),"Invalid timing command or environment")
    eq.require(bool(run["flags"].get("native"))==native and
               (reporter["lib_sha256"]!=inp["stock"]["lib_sha256"])==native,
               "Wrong stock or native binary")
    if not native:
        eq.require(reporter==inp["stock"], "Different stock input and MD builds")
    eq.check_native_selection(run, step)
    eq.require(not step["nstlist_changes"] and step["log_steps"]==eq.cadence(count,SP.log_stride,True)
               and step["xtc_frames"]==len(eq.cadence(count,SP.xtc_stride,False))
               and step["energy_frames"]==len(eq.cadence(count,SP.energy_stride,True)), "Output cadence mismatch")
    eq.require("Finished mdrun on rank 0" in log and f"step {RESET}: resetting all time and cycle counters" in log,
               "Missing normal completion or reset")
    pme=pme_details(folder) if not native else None
    if pme:
        eq.require(pme["last_tuning_step"]<RESET,"Late PME load balancing")
    seconds,rate=step["seconds"],step["ns_day"]
    eq.require(eq.MIN_SECONDS<=seconds<=run["process_seconds"]+.1 and
               abs(seconds-(count-RESET+1)*MAGIC/rate)<.002,"Incorrect timing interval")
    clock=clock_stats(folder.parent/(folder.name+"-clocks.csv"),seconds,run["device"]["uuid"])
    metrics=dict(ns_day=rate,seconds=seconds,process_seconds=run["process_seconds"],
                 process_ns_day=count*MAGIC/run["process_seconds"],edr=step["energy_frames"],xtc=step["xtc_frames"],
                 clocks=clock,graph_replays=step.get("native",{}).get("counters",{}).get("replays"),
                 pme=pme,log_sha256=run["sha256"]["md.log"],pinning_disabled="thread pinning disabled" in log,
                 actual_ntomp=int(re.search(r"Using (\d+) OpenMP threads",log)[1]))
    return run,metrics


def audit(version,labels,count,paired):
    base=TREE/version/"C"
    inp=eq.read_json(base/"input/input.json")
    eq.require(count-RESET>=2*max(SP.energy_stride,SP.xtc_stride),"Too few I/O cycles")
    reports={label:[] for label in labels}
    first={}
    device=None
    last=None
    for i in range(REPEATS):
        for idx,label in enumerate(labels):
            meta,row=verify_arm(base/label/f"time{i+1:02d}",inp,count,paired and idx==1)
            start,end=(datetime.fromisoformat(meta[t]) for t in ("started","finished"))
            eq.require(end>start and (last is None or start>=last),"Non-interleaved timings")
            last=end
            if device is None: device=meta["device"]
            eq.require(device==meta["device"],"Changed device")
            cfg={k:meta[k] for k in ("command","flags","build","env")}
            eq.require(cfg==first.setdefault(label,cfg),"Changed configuration")
            reports[label].append(row)
    data={}
    for label,trials in reports.items():
        rate=median(t["ns_day"] for t in trials)
        data[label]=dict(median_ns_day=rate,median_us_step=MAGIC*1.e6/rate,
                         process_ns_day=median(t["process_ns_day"] for t in trials),trials=trials,**first[label])
    result=dict(version=version,labels=labels,steps=count,reset=RESET,mdp_sha256=SP.mdp_sha256,
                device=device,tpr_sha256=inp["tpr_sha256"],arms=data)
    if not paired:
        check=eq.read_json(base.parent/"stock-confirm.json")
        for label in labels:
            variant=label.removeprefix("locked-")
            eq.require(check[variant]["median_ns_day"]==data[label]["median_ns_day"] and
                       check[variant]["ns_day"]==[x["ns_day"] for x in reports[label]],"Confirmation mismatch")
    else:
        x,y=(data[k] for k in labels)
        lock=eq.read_json(TREE/"stock-locked.json")
        stock=eq.read_json(base.parent/"stock-confirm.json")
        arm=max(stock,key=lambda k:stock[k]["median_ns_day"])
        frozen=receipt(base/("locked-"+arm)/"time01")
        eq.require(x["flags"]==frozen["flags"] and x["build"]==frozen["build"],"Slower stock configuration")
        eq.require(eq.sha256(base.parent/"stock-confirm.json")==lock["confirm_sha256"][version],"Changed denominator")
        result.update(paired_ratio=y["median_ns_day"]/x["median_ns_day"],
                      process_ratio=y["process_ns_day"]/x["process_ns_day"],
                      locked_ratio=y["median_ns_day"]/lock["median_ns_day"],
                      worst_cross=min(t["ns_day"] for t in y["trials"])/max(t["ns_day"] for t in x["trials"]),
                      primary=version==lock["version"])
    return result


def paired(version,tag,steps):
    eq.require(eq.ROOT==Path("/workspace/gmx5x-lab"),"Timings only on the authorized host")
    eq.require(re.fullmatch(r"c[0-9][a-zA-Z0-9_-]{0,35}",tag) and RESET+50000<=steps<=SP.nsteps,"Invalid label or length")
    base=TREE/version/"C"
    stock=eq.read_json(base.parent/"stock-confirm.json")
    winner=max(stock,key=lambda k:stock[k]["median_ns_day"])
    cfg=stock[winner]["config"]
    labels=("pair-"+tag,tag)
    commands=[GRID[cfg]]
    if not (base/labels[0]/"step0").exists():
        astra_confirm.perform("C",version,labels[0],commands[0],"step0",1,0,0)
    roots=[eq.load_run(base/name/"step0","step0") for name in labels]
    eq.require(eq.initial(*roots).get("ok",False),"Step zero must pass before paired speed trials")
    eq.require(roots[0].meta["build"]==eq.prepared(base/"input")["stock"],"Unmatched reference")
    eq.same_configuration(roots[0],eq.load_run(base/("locked-"+winner)/"time01","time"))
    commands.append(astra_phase4.command(roots[1].meta,True)+["--pme","cpu","--no-tunepme"])
    for rep in range(1,REPEATS+1):
        for run,label,flags in zip(roots,labels,commands):
            astra_phase4.check_build(run)
            path=base/label/f"time{rep:02d}"
            if not path.exists():
                astra_confirm.perform("C",version,label,flags,"time",rep,steps,RESET,binary=Path(run.meta["build"]["gmx"]))
            measured=eq.load_run(path,"time")
            eq.same_configuration(run,measured)
            eq.require(measured.meta["nsteps"]==steps and measured.meta["resetstep"]==RESET,"Wrong timing length")
    result=audit(version,labels,steps,True)
    fresh=eq.compare("timing",*(base/label for label in labels))
    eq.require(result["paired_ratio"]==fresh["timing"]["paired_ratio"],"Inconsistent full audit")
    eq.write_json(base/("paired-"+tag+".json"),result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("version",choices=VERSIONS)
    p.add_argument("--paired",help="label of step0-verified candidate")
    p.add_argument("--steps",type=int,default=1000000)
    p.add_argument("--launch",action="store_true")
    p.add_argument("--json",type=Path)
    a=p.parse_args()
    if a.launch:
        eq.require(a.paired,"Specify a paired trial")
        report=paired(a.version,a.paired,a.steps)
    else:
        report=audit(a.version,("pair-"+a.paired,a.paired) if a.paired else ("locked-default","locked-tuned"),
                     a.steps if a.paired else STEPS,bool(a.paired))
    if a.json:
        eq.require(TREE in a.json.resolve().parents,"Use a fresh path below results/astra_sysC")
        eq.write_json(a.json,report)
    print(json.dumps({k:v["median_ns_day"] for k,v in report["arms"].items()}))
    print(json.dumps({k:v for k,v in report.items() if k.endswith("_ratio") or k=="worst_cross"}))
