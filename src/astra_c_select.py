#!/usr/bin/env python3
"""Check the cached gather and screen real-space CUDA partition counts.

All measurements in this module are short pilots. They are never formal paired trials.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np
import astra_c_gate as gate
import astra_c_evidence as evidence
import astra_phase4
import astra_sweep
import neon_struct_metrics as sm
import verify_equiv as eq


BASE = evidence.BASE
SCHEDULE = ((4,8,16),(8,16,4),(16,4,8))
NSTEP = 100000
RESET = 20000


def differences(a,b):
    a=np.asarray(a)
    b=np.asarray(b)
    eq.require(a.shape==b.shape and a.dtype==b.dtype and np.isfinite(a).all() and np.isfinite(b).all(),
               "Comparing different or invalid fields")
    delta=a.astype(float)-b
    return dict(bitwise=(a.tobytes()==b.tobytes()),nonzero=int(np.count_nonzero(delta)),
                max_abs=float(np.max(np.abs(delta))),rms=float(np.sqrt(np.mean(delta**2))))


def parity():
    bench=evidence.ROOT/"bench"/"test-c03-gather"
    subprocess.run(["sha256sum","-c",bench/"input.sha256"],check=True)
    check=(bench/"checks.txt").read_text().strip()
    eq.require(check=="PASS epochs=24 remap=24 cached=1176 charges=1156 checked=1387200 "
               "slotMismatch=0 u32Mismatch=0 fracMismatch=0 invalidFlags=3/3","Missing isolated gather parity")
    path=BASE/"c03p10"/"gather-delta.json"
    old,new=[evidence.build_id(s) for s in ("c02","c03")]
    files=[eq.read_json(evidence.ROOT/"builds"/tag/"native-inputs.json") for tag in ("c02","c03")]
    eq.require(set(files[0])==set(files[1]) and
               {k for k,v in files[0].items() if files[1][k]!=v}==
               {"src/gromacs/gmx5x/"+s for s in ("neon_ewald_plan.cuh","neon_sparse_ewald.cuh")},
               "Changes other than gather")
    results={}
    for name in ("step0","step1","step5","step10","short","stopcm","outputs"):
        mode,suffix=("short","-postcm") if name=="stopcm" else (name,"")
        pair=[]
        for tag,build in (("c02p10",old),("c03p10",new)):
            root=BASE/(tag+suffix)
            run=eq.load_run(root/mode,mode)
            evidence.prove_build(build,run.meta)
            eq.require(eq.read_json(root/(name+".json"))["ok"],"Failed "+name+" gate")
            pair.append(run)
        a,b=pair
        eq.compatible(a,b)
        eq.require(a.meta["flags"]==b.meta["flags"] and
                   a.metrics["native"]["config"]==b.metrics["native"]["config"],"Changed dispatch")
        result=dict(energy={k:differences(v,b.energy[k]) for k,v in a.energy.items()})
        if name=="step0":
            result["forces"]=differences(*(eq.force_array(x.path,eq.SYSTEMS["C"]) for x in pair))
        else:
            states=[sm.read_cpt_via_gmx(x.path/"md.cpt",str(eq.ROOT/"build/main/bin/gmx")) for x in pair]
            eq.require(all(v["step"]==a.meta["nsteps"] for v in states),"Checkpoint phase mismatch")
            for key in ("x","v","box"):
                result[key]=differences(*(v[key] for v in states))
        result["all_energy_bitwise"]=all(v["bitwise"] for v in result["energy"].values())
        results[name]=result
        print(name,"EDR",result["all_energy_bitwise"],[(k,v["max_abs"]) for k,v in result.items()
                                                       if k in ("x","v","box","forces")],flush=True)
    report=dict(previous=old,updated=new,standalone=check,integrated=results,
                tpr_sha256=a.meta["tpr_sha256"],mdp_sha256=a.meta["mdp_sha256"])
    gate.save(path,report,True)
    return report


def tag(j):
    return "c03p10"+("" if j==4 else f"j{j}")


def screen():
    base=eq.load_run(BASE/tag(4)/"step0","step0")
    astra_phase4.check_build(base)
    for j in SCHEDULE[0]:
        if j!=4:
            subprocess.run([sys.executable,"-B",eq.ROOT/"src/astra_c_gate.py",tag(j),"--modes",
                            "step0,step1,step5,step10,short,stopcm,outputs","--resume","--splitj",str(j)],check=True)
        pre=eq.load_run(BASE/tag(j)/"step0","step0")
        eq.require(pre.meta["build"]==base.meta["build"] and pre.meta["device"]==base.meta["device"]
                   and pre.metrics["native"]["config"]["plan"]["splitj"]==str(j),
                   "Inconsistent sparse plan")
    runs=[]
    for idx,sequence in enumerate(SCHEDULE):
        for j in sequence:
            parent=eq.load_run(BASE/tag(j)/"step0","step0")
            label=f"c03-screen-j{j}-r{idx+1}"
            flags=astra_phase4.command(parent.meta,True)+["--pme","cpu","--no-tunepme"]
            row=astra_sweep.pilot(BASE.parent,Path(parent.meta["build"]["gmx"]),"C",
                                  label,flags,NSTEP,RESET)
            eq.require(row["ns_day"],"Failed screen "+str(row))
            trial=eq.load_run(BASE/label/"time01","time")
            eq.same_configuration(parent,trial)
            runs.append(dict(label=label,splitj=j,ns_day=row["ns_day"],us_step=row["us_step"],
                             seconds=row["seconds"],log_sha256=trial.meta["sha256"]["md.log"]))
    medians={str(j):statistics.median(r["ns_day"] for r in runs if r["splitj"]==j) for j in SCHEDULE[0]}
    winner=max(medians,key=medians.get)
    report=dict(scope="Partition screen only",build=evidence.build_id("c03"),steps=NSTEP,reset=RESET,
                tpr_sha256=base.meta["tpr_sha256"],mdp_sha256=base.meta["mdp_sha256"],
                trials=runs,median_ns_day=medians,winner=tag(int(winner)))
    gate.save(evidence.ROOT/"c03-screen.json",report,True)
    print("Pilot medians",medians,report["winner"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen",action="store_true")
    args=parser.parse_args()
    eq.require(eq.ROOT==Path("/workspace/gmx5x-lab"),"Run only on the assigned host")
    parity()
    if args.screen:
        screen()
