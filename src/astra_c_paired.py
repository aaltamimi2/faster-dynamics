#!/usr/bin/env python3
"""Recompute a public paired timing record from private, hash-checked receipts.

The output contains no GPU serials, host identifiers or remote paths. This
module is read-only with respect to experiment files and cannot launch MD.
"""
from __future__ import annotations

import argparse
import json
from statistics import median

import astra_c_evidence as evidence
import astra_c_public as public
import astra_c_timing as timing
import verify_equiv as eq
from astra_release_audit import receipt

TAG="c03p10j16"
LIB="5262dc2ed126f1868370ecbfc9c7c6168055e9d79fce674c47b6548d9b660a14"
PATCH="3010ae2f02ffeb8d776232279cb86fcfb1e588b1e2b6c68ab748ade84cdbb763"
UPSTREAM="05a553da8ab70cec2657bb669adbc3927ba42d64"
STEPS={"main":1000000,"v2026.4":600000,"v2025.6":600000}
MDRUN=["-ntmpi","1","-ntomp","8","-pin","on","-nb","gpu","-bonded","gpu",
       "-update","cpu","-pme","cpu","-notunepme"]
DEFAULT=["-ntmpi","1","-pin","auto"]
PARAMS=dict(GMX5X_NATIVE="graph",GMX5X_CI="4",GMX5X_FULL="1",GMX5X_CELLS="2",
            GMX5X_PRUNE="10",GMX5X_EWALD_SPLITJ="16",OMP_NUM_THREADS="8")


def selection():
    screen=eq.read_json(public.TREE/"c03-screen.json")
    chosen=screen["winner"]
    trials=screen["trials"]
    eq.require(chosen==TAG and screen["build"]==evidence.build_id("c03") and
               screen["build"]["lib_sha256"]==LIB and screen["build"]["patch_sha256"]==PATCH and
               screen["build"]["upstream"]==UPSTREAM,"Unexpected candidate build or label")
    eq.require([r["splitj"] for r in trials]==[4,8,16,8,16,4,16,4,8] and
               (screen["steps"],screen["reset"])==(100000,20000),"Altered pilot design")
    rates={str(k):median(row["ns_day"] for row in trials if row["splitj"]==k) for k in (4,8,16)}
    eq.require(rates==screen["median_ns_day"] and max(rates,key=rates.get)=="16" and
               rates["16"]<=30000,"Wrong split or duration")
    return screen


def confirm_command(row, native, count, zero=False):
    # The only diagnostic dispatch differences are -pforce and the observer.
    cmd=row["command"]
    expected=[row["build"]["gmx"],"mdrun","-s",cmd[3],"-deffnm","md","-nsteps",str(count)]
    expected+=MDRUN if native else DEFAULT
    expected+=["-pforce","0"] if zero else ["-resetstep","20000"]
    env=dict(CUDA_VISIBLE_DEVICES=row["device"]["uuid"],GMX_MAXBACKUP="0")
    if native:
        env.update(PARAMS)
    if zero:
        eq.require(bool(row["env"].get("LD_PRELOAD")),"No force observer")
        env.update(LD_PRELOAD=row["env"]["LD_PRELOAD"],GMX5X_CAPTURE_ATOMS="90483")
    eq.require(row["env"]==env and cmd==expected,"Command or environment differs from the frozen choice")


def roots(version):
    inputs=eq.read_json(public.TREE/version/"C/input/input.json")
    screen=selection()
    master=receipt(evidence.BASE/TAG/"step0")
    tpr=inputs["tpr_sha256"]
    eq.require(inputs["snapshot"]==eq.snapshot("C") and str(inputs["resolved"]["ld-seed"])=="810456"
               and screen["mdp_sha256"]==evidence.MDP and screen["tpr_sha256"]==master["tpr_sha256"],
               "Changed inputs")
    base=public.TREE/version/"C"
    for arm,native in (("locked-default",False),(TAG,True)):
        row=evidence.checked_run(base/arm/"step0","step0",0,tpr)
        verify=screen["build"] if native else inputs["stock"]
        evidence.prove_build(verify,row)
        eq.require(row["device"]==master["device"],"Device changed between releases")
        confirm_command(row,native,0,True)
    gates={}
    for suffix,ref in (("","stock-probe"),("-vs-tuned","locked-default")):
        path=base/TAG/("step0"+suffix+".json")
        d=evidence.comparison(path,"step0",ref,TAG,tpr)
        eq.require(d["ok"],"Release-specific step-zero check failed")
        gates[ref]=dict(ok=d["ok"],continuum=d["continuum"],raw_mesh_all_force=d["raw_mesh_all_force"],
                         stock_force_rel_l2=d["relative_force_l2"],report_sha256=d["receipt_sha256"])
    return gates


def export(version):
    gate=roots(version)
    count=STEPS[version]
    base=public.TREE/version/"C"
    labels=["pair-"+TAG,TAG]
    fresh=timing.audit(version,labels,count,True)
    saved=base/("paired-"+TAG+".json")
    eq.require(eq.read_json(saved)==json.loads(json.dumps(fresh,allow_nan=False)),"Paired receipt mismatch")
    fresh_arms=fresh["arms"]
    tpr=fresh["tpr_sha256"]
    safe={}
    for which,label in enumerate(labels):
        name=("stock","candidate")[which]
        initial=evidence.checked_run(base/label/"step0","step0",0,tpr)
        confirm_command(initial,which,0,True)
        regular=public.arm(fresh_arms[label])
        regular["mdrun"]=MDRUN if which else DEFAULT
        regular["native_environment"]=PARAMS if which else {}
        for i,run in enumerate(regular["runs"]):
            directory=base/label/f"time{i+1:02d}"
            d=receipt(directory)
            confirm_command(d,which,count)
            eq.require(all(d[k]==initial[k] for k in ("device","flags","tpr_sha256","mdp_sha256","build"))
                       and d["command"][3]==initial["command"][3],"Step-zero and timed runs differ")
            if which:
                eq.require(d["build"]["lib_sha256"]==LIB,"Changed native library")
                run["graph"]=d["metrics"]["native"]["counters"]
            run["outputs_sha256"]={p:d["sha256"][p] for p in ("md.cpt","md.edr","md.xtc","md.gro")}
        safe[name]=regular
    locked=eq.read_json(public.TREE/"stock-locked.json")
    rates=[r["ns_day"] for r in safe["candidate"]["runs"]]
    eq.require(locked["target_ns_day"]==5*locked["median_ns_day"]==20740.105 and
               fresh["paired_ratio"]==median(rates)/safe["stock"]["median_ns_day"],"Inconsistent threshold")
    return dict(scope="System C experimental paired throughput. Validation results are reported separately.",
                version=version,primary=fresh["primary"],gpu=fresh["device"]["name"],driver=fresh["device"]["driver"],
                mdp_sha256=evidence.MDP,tpr_sha256=tpr,patch_sha256=PATCH,upstream=UPSTREAM,
                label=TAG,steps=count,resetstep=timing.RESET,order=["stock","candidate"]*3,
                step0=gate,arms=safe,locked_ns_day=locked["median_ns_day"],target_ns_day=locked["target_ns_day"],
                paired_ratio=fresh["paired_ratio"],locked_ratio=fresh["locked_ratio"],
                worst_cross=fresh["worst_cross"],worst_locked=min(rates)/locked["median_ns_day"],
                process_ratio=fresh["process_ratio"],timing_pass=min(fresh["paired_ratio"],fresh["locked_ratio"])>=5.,
                private_report_sha256=eq.sha256(saved))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("version",choices=tuple(STEPS)+("all",))
    p.add_argument("--preflight",action="store_true")
    a=p.parse_args()
    for v in (STEPS if a.version=="all" else (a.version,)):
        if a.preflight:
            print(v, "ready" if roots(v) else "missing")
        else:
            obj=export(v)
            public.save(f"{TAG}-{v}-paired.json",obj)
            print(v,obj["paired_ratio"],obj["locked_ratio"],obj["timing_pass"])
