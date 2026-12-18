#!/usr/bin/env python3
"""Preregistered 50 ns System C cohort. Retain every trial and failed comparison."""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path
import subprocess
import sys

import astra_c_controls
import astra_c_ensemble as ensemble
import astra_c_evidence as evidence
import astra_c_gate as gate
import astra_c_paired as proof
import astra_c_public as public
import astra_c_rescore as rescore
import astra_phase4
import opus_c_metrics as metrics
import verify_equiv as eq

N=2500000
BASE=evidence.BASE
TAG=proof.TAG
LOCKED="263e8356e0627b9c6469c40e34a9c8c7403c93383ee1f365452692b57b52bfcb"
CONTROL="locked-default"
PARENTS={"fixed":"stock-probe","tuned":CONTROL,"candidate":TAG,"outer":"stock-outer-fixed"}
JOBS=("fixed","tuned","candidate","outer","tuned2","candidate2","tuned3","candidate3")
PAIRS=(("fixed","tuned"),("fixed","candidate"),("tuned","candidate"),("fixed","outer"),
       ("outer","candidate"),("tuned2","candidate2"),("tuned3","candidate3"))


def root(name):
    eq.require(name in JOBS,"Unknown arm")
    return name.rstrip("23")


def stem(name):
    suffix=f"-r{name[-1]}" if name[-1].isdigit() else ""
    return PARENTS[root(name)]+suffix


def location(name):
    return BASE/(stem(name)+"-"+str(N))


def report_path(mode,left,right):
    eq.require((left,right) in PAIRS and mode in ("thermo","structure"), "Unexpected comparison")
    literal=left=="outer" or right=="outer" or left[-1].isdigit()
    ref=location(left).name if literal else left
    tail="-locked" if literal or mode=="structure" else ""
    return location(right)/f"{mode}-vs-{ref}{tail}.json"


def verify_arm(name):
    folder=location(name)/"thermo"
    key=root(name)
    tpr=evidence.input_state()["tpr_sha256"]
    row=evidence.checked_run(folder,"thermo",N,tpr)
    orig=PARENTS["fixed" if key=="outer" else key]
    before=evidence.checked_run(BASE/orig/"step0","step0",0,tpr)
    req=dict(before["flags"])
    env={k:v for k,v in before["env"].items() if k not in ("LD_PRELOAD","GMX5X_CAPTURE_ATOMS")}
    if key=="outer":
        req["stock_outer_control"]=True
        env["GMX_DISABLE_DYNAMICPRUNING"]="1"
    cmd=before["command"].copy()
    eq.require(cmd[-2:]==["-pforce","0"] and cmd[6:8]==["-nsteps","0"],"Unexpected setup command")
    cmd=cmd[:-2]; cmd[7]=str(N)
    eq.require(row["build"]==before["build"] and row["flags"]==req and row["device"]==before["device"]
               and row["env"]==env and row["command"]==cmd, "Controls differ from the recorded step-zero run")
    evidence.prove_build(evidence.build_id("c03") if key=="candidate" else evidence.input_state()["stock"],row)
    eq.require(row["metrics"]["xtc_frames"]==1+N//10000 and row["metrics"]["energy_frames"]==1+N//25000 and
               row["metrics"]["log_steps"]==list(range(0,N+1,50000)) and not row["metrics"]["nstlist_changes"],
               "Incorrect 50 ns cadence")
    return row


def launch(name):
    proof.roots("main")
    eq.require(eq.ROOT==Path("/workspace/gmx5x-lab"),"Use the assigned single GPU")
    base,chosen,config=ensemble.selection("main")
    eq.require(base==BASE and chosen==CONTROL and config=="default","Wrong stock control")
    key=root(name)
    if key=="outer":
        subprocess.run([sys.executable,"-B",astra_c_controls.__file__,"outer","--steps",str(N),"--launch"],check=True)
    else:
        parent=PARENTS[key]
        if key=="candidate":
            pre=eq.load_run(BASE/parent/"step0","step0")
            flags=astra_phase4.command(pre.meta,True)+["--pme","cpu","--no-tunepme"]
        else:
            flags=ensemble.conf.GRID["gg00t8" if key=="fixed" else config]
        ensemble.ensure(BASE,location(name).name,parent,flags,N,True)
    row=verify_arm(name)
    print("NPT",name,row["nsteps"],row["metrics"]["xtc_frames"],row["metrics"]["energy_frames"],flush=True)


def segment(stats):
    """Consecutive intervals of observed cluster counts, without counting them as independent samples."""
    eq.require(stats["nframes"]==len(stats["steps"])==len(stats["series"]["N_clusters"]),
               "Missing structural frames")
    events=[]
    for n,seq in itertools.groupby(enumerate(stats["series"]["N_clusters"]),key=lambda pair:pair[1]):
        idx=[i for i,_ in seq]
        eq.require(n==int(n) and n>=1,"Invalid cluster count")
        events.append(dict(clusters=int(n),frames=len(idx),first_step=stats["steps"][idx[0]],
                           last_step=stats["steps"][idx[-1]]))
    return events


def diagnose(name):
    folder=location(name)
    run=verify_arm(name)
    eq.require(eq.sha256(Path(metrics.__file__))==LOCKED,"Changed structural criteria")
    raw=eq.load_run(folder/"thermo","thermo")
    if root(name)=="candidate":
        report=rescore.verify(stem(name),N,True)
        public.save(f"{folder.name}-charged.json",report)
    out=folder/"trajectory-stats.json"
    if not out.exists():
        decoder=evidence.input_state()["stock"]
        eq.require(eq.sha256(Path(decoder["gmx"]))==decoder["gmx_sha256"] and
                   eq.sha256(Path(decoder["lib"]))==decoder["lib_sha256"],"Wrong XTC decoder")
        report=metrics.analyze_system_c(raw.path/"md.xtc",decoder["gmx"])
        eq.write_json(out,report)
    data=eq.read_json(out)
    eq.require(data["finite"] is True and data["nframes"]==251
               and data["steps"]==list(range(0,N+1,10000)),
               "Missing or invalid coordinates")
    binding=dict(label=folder.name,tpr=run["tpr_sha256"],analysis_sha256=LOCKED,
                 xtc=run["sha256"]["md.xtc"],stats=eq.sha256(out))
    gate.save(folder/"trajectory-binding.json",binding,True)
    print("Clusters",name,segment(data)[:5],flush=True)


def score(through):
    ready=JOBS[:4+2*(through-1)]
    for name in ready:
        diagnose(name)
    failures=[]
    for left,right in PAIRS:
        if right not in ready:
            continue
        for mode in ("thermo","structure"):
            path=report_path(mode,left,right)
            if not path.exists():
                report=eq.compare(mode,location(left),location(right))
                gate.save(path,report,False)
            report=evidence.comparison(path,mode,location(left).name,location(right).name,
                                       evidence.input_state()["tpr_sha256"])
            print("Score",left,right,mode,report["ok"],report.get("failures",[]),flush=True)
            if not report["ok"]:
                failures.append([left,right,mode,report.get("failures",[])])
    print("All selected controls scored, including failures",failures,flush=True)
    return failures


def export(through):
    inp=evidence.input_state()
    primary=evidence.ensemble(TAG,"c03",N)
    public.save(f"{TAG}-{N}.json",primary)
    ready=JOBS[:4+2*(through-1)]
    series={}
    for name in ready:
        data=verify_arm(name)
        folder=location(name)
        ref=eq.read_json(folder/"trajectory-binding.json")
        eq.require(ref==dict(label=folder.name,tpr=data["tpr_sha256"],analysis_sha256=LOCKED,
                             xtc=data["sha256"]["md.xtc"],stats=eq.sha256(folder/"trajectory-stats.json")),
                   "Changed structural record")
        stats=eq.read_json(folder/"trajectory-stats.json")
        eq.require(stats["steps"]==list(range(0,N+1,10000)),"Unexpected frame cadence")
        info=dict(label=folder.name,build_sha256=data["build"]["lib_sha256"],flags=data["flags"],
                  xtc_frames=data["metrics"]["xtc_frames"],edr_frames=data["metrics"]["energy_frames"],
                  sha256=data["sha256"],stats_sha256=ref["stats"],cluster_intervals=segment(stats),
                  summaries={k:stats["summary"][k] for k in ("n_agg","N_agg_w","f_max","N_clusters",
                            "N_coord_QCL","beta_counterion","R_g_mean_nm","tail07_N_agg_w")})
        if root(name)=="candidate":
            charged=rescore.verify(stem(name),N,False)
            eq.require(charged["lib_sha256"]==proof.LIB,"Ion rescore from another binary")
            info["final_ion_error_kJ_per_mol"]=charged["frames"][1]["d_total_vs_exact_shifted"]
        else:
            details=ensemble.conf.pme_details(folder/"thermo")
            info.update(pme=details["pme"],last_tuning_step=details["last_tuning_step"])
        series[name]=info
    pairs={}
    for l,r in PAIRS:
        if r not in ready: continue
        pair={}
        for mode in ("thermo","structure"):
            p=report_path(mode,l,r)
            rep=evidence.comparison(p,mode,location(l).name,location(r).name,inp["tpr_sha256"])
            if mode=="structure":
                eq.require(rep["candidate_nframes"]==rep["stock_nframes"]==251 and len(rep["checks"])==19,
                           "Wrong structural comparison")
                rep.pop("summaries",None)
            else:
                eq.require(rep["duration_ns"]==50,"Incomplete ensemble")
            pair[mode]=rep
        pairs[l+"_to_"+r]=pair
    data=dict(scope="50 ns matched execution repeats. Same TPR and seed. All completed controls retained.",
              through=through,completed=through==3,arm_count=len(ready),runs=series,comparisons=pairs,
              tpr_sha256=inp["tpr_sha256"],mdp_sha256=evidence.MDP,seed=int(inp["resolved"]["ld-seed"]),
              candidate=TAG,patch_sha256=proof.PATCH,analysis_sha256=LOCKED)
    public.save(f"{TAG}-50ns-through-{through}.json",data)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",choices=JOBS)
    p.add_argument("--diagnose",choices=JOBS)
    p.add_argument("--score",type=int,choices=(1,2,3))
    p.add_argument("--export",type=int,choices=(1,2,3))
    args=p.parse_args()
    eq.require(any(vars(args).values()),"Specify an action")
    if args.run or args.diagnose or args.score:
        eq.require(eq.ROOT==Path("/workspace/gmx5x-lab"),"Use the assigned host")
    if args.run:
        launch(args.run)
    if args.diagnose:
        diagnose(args.diagnose)
    failures=score(args.score) if args.score else []
    if args.export:
        export(args.export)
    eq.require(not failures,"Failed measurements retained in cohort outputs")


if __name__=="__main__":
    main()
