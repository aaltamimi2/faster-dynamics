#!/usr/bin/env python3
"""Run the four isolated C03 diagnostics on an exact System C production TPR.

Experimental diagnostic only. This is not a throughput or ensemble test.
Requires two mixed-precision CUDA builds, one GPU, a C compiler, NumPy and SciPy.
The published force reference is read only by the verifier, never by mdrun.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import astra_bench as bench
import astra_c_compact_ref as compact
import astra_rf_smoke as common
import neon_struct_metrics as sm
import verify_equiv as eq

SP = eq.SYSTEMS["C"]
N = 25000
NATIVE = dict(mode="graph",ci=4,full=1,cells=2,prune=10,splitj=16)
ENV = {"GMX5X_NATIVE":"graph", "GMX5X_CI":"4", "GMX5X_FULL":"1",
       "GMX5X_CELLS":"2","GMX5X_PRUNE":"10","GMX5X_EWALD_SPLITJ":"16"}


def verify_inputs(mdp, tpr, expected):
    eq.require(eq.sha256(mdp)==SP.mdp_sha256, "Changed System C production MDP")
    eq.require(expected in compact.TPR.values() and eq.sha256(tpr)==expected, "Different System C TPR")


def command(gmx, tpr, native, steps):
    eq.require(steps in (0,N), "Only 0 and 25,000 steps are eligible")
    task="cpu" if native else "gpu"
    return [gmx,"mdrun","-s",str(tpr),"-deffnm","md","-nsteps",str(steps),
            "-ntmpi","1","-ntomp","8","-pin","on","-nb","gpu","-bonded","gpu",
            "-update",task,"-pme",task,"-notunepme"]


def run(args, inp, native, steps):
    mode="step0" if steps==0 else "outputs"
    label="c03" if native else "stock"
    folder=args.out/label/mode
    folder.mkdir(parents=True)
    env=bench.clean_environment(folder)
    gmx=args.native if native else args.stock
    build=bench.identity(gmx,env,folder,"version.txt")
    eq.require(build["mpi"].lower().replace("-","_")=="thread_mpi","Use thread-MPI")
    if native:
        eq.require("05a553d" in build["version"], "Expected C03 on 05a553da8a")
    device=bench.device_info(args,env,folder,build)
    env["OMP_NUM_THREADS"]="8"
    task="cpu" if native else "gpu"
    flags=dict(bonded="gpu",ntomp=8,device="gpu",pin="on",update=task,pme=task,tunepme=False,
               default_offload=False,graph=False,neutral_rf=False)
    cmd=command(gmx,args.tpr,native,steps)
    if native:
        flags["native"]=NATIVE.copy()
        env.update(ENV)
    if steps==0:
        env["GMX5X_CAPTURE_ATOMS"]=str(SP.atoms)
        cmd=bench.wrap_profile(mode,cmd,folder,env)
    meta=dict(system="C",nsteps=steps,resetstep=0,kind=mode,label=label,device=device,build=build,
              flags=flags,command=cmd,tpr_sha256=args.expected,mdp_sha256=SP.mdp_sha256,
              env={k:v for k,v in env.items() if k.startswith(("GMX","OMP_","CUDA_VISIBLE_","LD_PRELOAD"))})
    eq.write_json(folder/"command.json",meta)
    verify_inputs(args.mdp,args.tpr,args.expected)
    bench.run(cmd,env,folder,"console.txt")
    verify_inputs(args.mdp,args.tpr,args.expected)
    for f in ("gmx","lib"):
        eq.require(eq.sha256(Path(build[f]))==build[f+"_sha256"],"Changed executable or shared library")
    for k in list(env):
        if k=="LD_PRELOAD" or k.startswith("GMX5X_"):
            del env[k]
    bench.extract_energy(args.stock,folder,env,SP,steps)
    metrics,energy=eq.audit_outputs(folder,inp,mode,steps)
    eq.check_native_selection(meta,metrics)
    eq.require(not metrics["nstlist_changes"],"Stock changed the neighbor search interval")
    eq.write_json(folder/"measurements.json",metrics)
    print(label,mode,"EDR",metrics["energy_frames"],"XTC",metrics["xtc_frames"],flush=True)
    return eq.Run(folder,meta,metrics,energy)


def check_start(stock, candidate):
    eq.require(stock.meta["build"]["lib_sha256"]!=candidate.meta["build"]["lib_sha256"],
               "Supply independently linked stock and C03 libraries")
    start=eq.initial(stock,candidate,compact_c=True)
    eq.require(start["ok"],f'C03 step-zero failure {start["failures"]}')
    return start


def check_end(stock, candidate, decoder):
    end=eq.short_pair(stock,candidate)
    eq.require((end["steps"],end["xtc_frames"],end["energy_frames"])==(25000,3,2),
               "Incorrect short-run duration or cadence")
    for run in (stock,candidate):
        cpt=sm.analyze_cpt("C",run.path/"md.cpt",decoder)
        eq.require(cpt["ok"] and cpt["natoms"]==SP.atoms and cpt["step"]==N and
                   abs(cpt["time_ps"]-N*eq.DT)<1e-3 and cpt["v_cm_norm_nm_ps"] is not None and
                   all(abs(cpt["box_nm"][i]-run.energy["Box-"+d][-1])<=2e-5 for i,d in enumerate("XYZ")),
                   "Checkpoint disagrees with EDR or has bad geometry")
        end[run.meta["label"]+"_checkpoint"]={k:cpt[k] for k in
            ("ok","natoms","step","time_ps","box_nm","v_cm_norm_nm_ps")}
    counters=candidate.metrics["native"]["counters"]
    eq.require(counters["steps"]==N+1 and counters["graphs"]==4 and counters["replays"]>0,
               "No C03 graph replay")
    return end


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stock",required=True,help="Independent stock gmx")
    p.add_argument("--native",required=True,help="GROMACS with the C03 patch")
    p.add_argument("--mdp",type=Path,default=eq.BENCH/SP.directory/SP.mdp)
    p.add_argument("--tpr",type=Path,required=True,help="One of the three original TPRs")
    p.add_argument("--out",type=Path,required=True,help="A new directory for this experiment")
    p.add_argument("--gpu-uuid",help="One assigned GPU on a multi-GPU host")
    args=p.parse_args()
    args.device="gpu"
    args.stock,args.native=map(bench.executable,(args.stock,args.native))
    eq.require(args.stock!=args.native,"Use separate GROMACS installations")
    args.tpr=args.tpr.resolve(strict=True)
    args.mdp=args.mdp.resolve(strict=True)
    args.expected=eq.sha256(args.tpr)
    verify_inputs(args.mdp,args.tpr,args.expected)
    compact.read(args.expected)
    args.out=args.out.resolve()
    args.out.mkdir(parents=True,exist_ok=False)
    tempfile.tempdir=str(args.out)
    inp=common.read_input("C",args.tpr,args.stock,args.out)
    first=[run(args,inp,native,0) for native in (False,True)]
    start=check_start(*first)
    last=[run(args,inp,native,N) for native in (False,True)]
    for a,b in zip(first,last):
        eq.same_configuration(a,b)
    end=check_end(*last,args.stock)
    results=dict(system="C",scope="experimental diagnostic only",ok=True,mdp_sha256=SP.mdp_sha256,
                 tpr_sha256=args.expected,reference_sha256=compact.DIGEST,
                 tpr_release=next(v for v,h in compact.TPR.items() if args.expected==h),
                 builds=[{k:r.meta["build"][k] for k in ("lib_sha256","gmx_sha256","version")} for r in first],
                 step0=start,outputs=end,engine=last[1].metrics["native"])
    encoded=json.dumps(results,allow_nan=False)
    eq.require(all(word not in encoded for word in ("GPU-","uuid","/home/","/workspace/","hostname","bus_id")),
               "Unexpected host information in summary")
    eq.write_json(args.out/"summary.json",results)
    print("C03 smoke passed. Experimental diagnostic only.",flush=True)


if __name__=="__main__":
    main()
