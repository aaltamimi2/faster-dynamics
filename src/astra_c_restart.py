#!/usr/bin/env python3
"""Exercise real, non-appending checkpoint continuation on an isolated System C run.

The original production TPR and checkpoint are checked before and after.
The output prefix is always new. This diagnoses state continuity, not throughput.
"""
import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import astra_bench as bench
import astra_phase4
import astra_c_sweep
import neon_struct_metrics as sm
import verify_equiv as eq

START=25000
LENGTH=1000
SP=eq.SYSTEMS["C"]


def single(directory,pattern):
    files=list(directory.glob(pattern))
    eq.require(len(files)==1,f"Expected one {pattern} file in {directory}")
    return files[0]


def decode(folder,gmx,env):
    edr=single(folder,"continue*.edr")
    dump=bench.run([gmx,"dump","-e",edr],env,folder,"energy.dump",stderr="energy-dump.log")
    text=dump.read_text()
    header,sep,_=text.partition("time:")
    numbers=[int(k) for k in re.findall(r"(?m)^\s*(\d+)  \S",header)]
    eq.require(sep and numbers==list(range(len(numbers))) and len(numbers)>=10,"EDR component order")
    steps=[int(s) for s in re.findall(r"time:\s+\S+\s+step:\s+(\d+)",text)]
    eq.require(steps==[START,START+LENGTH],f"Incorrect restart EDR steps {steps}")
    selection=" ".join(str(k+1) for k in numbers)+"\n0\n"
    bench.run([gmx,"energy","-f",edr,"-dp","-o","energy.xvg"],env,folder,"energy.log",stdin=selection)
    return eq.series(folder/"energy.xvg",SP,LENGTH,start_step=START)


def continuation(base,src,mode,tag):
    reference=eq.load_run(base/src/"outputs","outputs")
    eq.require(reference.meta["nsteps"]==START,"Expected 25k checkpoint")
    inp=eq.prepared(base/"input")
    cpt=reference.path/"md.cpt"
    tpr=base/"input/prod.tpr"
    inp_hashes=[eq.sha256(f) for f in (cpt,tpr)]
    native=mode!="stock"
    cfg=reference.meta["flags"].get("native")
    if native:
        eq.require(cfg is not None and cfg["mode"]=="graph","Need an original native graph checkpoint")
        astra_phase4.check_build(reference)
    decoder=inp["stock"]["gmx"]
    for name in ("lib","gmx"):
        eq.require(eq.sha256(Path(inp["stock"][name]))==inp["stock"][name+"_sha256"],"Stock decoder changed")
    folder=base/src/("restart-"+mode+"-"+tag)
    folder.mkdir()
    env=bench.clean_environment(folder)
    build=reference.meta["build"] if native else inp["stock"]
    eq.require(build["gmx"]==str(eq.ROOT/"build"/("native-c" if native else base.parent.name)/"bin/gmx"),
               "Checkpoint reader binary is not the locked build")
    device=bench.device_info(argparse.Namespace(device="gpu",gpu_uuid=None),env,folder,build)
    eq.require(device==reference.meta["device"],"Checkpoint reader device changed")
    env["OMP_NUM_THREADS"]="8"
    if native:
        env.update(GMX5X_NATIVE="graph",GMX5X_CI=str(cfg["ci"]),GMX5X_CELLS=str(cfg["cells"]),
                   GMX5X_FULL=str(cfg["full"]),GMX5X_PRUNE=str(cfg["prune"]))
        if "splitj" in cfg:
            env["GMX5X_EWALD_SPLITJ"]=str(cfg["splitj"])
    cmd=[build["gmx"],"mdrun","-s",str(tpr),"-cpi",str(cpt),"-noappend","-deffnm","continue",
         "-nsteps",str(LENGTH),"-ntmpi","1","-ntomp","8","-pin","on","-nb","gpu","-bonded","gpu",
         "-pme","cpu" if native else "gpu","-update","cpu" if native else "gpu","-notunepme"]
    meta=dict(source=src,checkpoint_sha256=inp_hashes[0],tpr_sha256=inp_hashes[1],
              mdp_sha256=inp["snapshot"]["mdp_sha256"],command=cmd,device=device,build=build,
              env={k:v for k,v in env.items() if k.startswith(("GMX","OMP_","CUDA_VISIBLE_"))})
    eq.write_json(folder/"command.json",meta)
    bench.run(cmd,env,folder,"console.txt")
    eq.require([eq.sha256(f) for f in (cpt,tpr)]==inp_hashes and eq.prepared(base/"input")==inp,
               "Restart modified original artifacts")
    log=single(folder,"continue*.log").read_text(errors="replace")
    eq.require("Finished mdrun on rank 0" in log and
               not re.search(r"fatal error:|non[- ]finite force|LINCS WARNING|pressure scaling more than 1%",log,re.I),
               "Restart reported an error")
    if native:
        # This helper is linked to vanilla main and reads the exact pre-update
        # checkpoint, including the updated volume and all solvent coordinates.
        helper=eq.ROOT/"build/list/resume_budget"
        master=eq.prepared(astra_c_sweep.TREE/"main/C/input")["stock"]
        eq.require(eq.sha256(Path(master["lib"]))==master["lib_sha256"],"Stock list estimator changed")
        link=subprocess.check_output(["ldd",helper],env=env,text=True)
        library=re.search(r"libgromacs\S*\s+=>\s+(\S+)",link)
        eq.require(library and Path(library[1]).resolve()==Path(master["lib"]),
                   "Checkpoint estimator did not link to stock GROMACS")
        budget=json.loads(subprocess.check_output([helper,tpr,cpt,str(cfg["prune"]),"1"],text=True,env=env))
        eq.require(np.allclose(budget["box"],[reference.energy["Box-"+k][-1] for k in "XYZ"],rtol=2e-6)
                   and eq.sha256(cpt)==inp_hashes[0] and eq.sha256(tpr)==inp_hashes[1],
                   "Checkpoint estimator input changed")
        meta["verifier"]=dict(budget=budget,exe_sha256=eq.sha256(helper),stock_sha256=master["lib_sha256"])
        meta["native"]=eq.native_metrics(log,"C",LENGTH,start_step=START,restart_budget=budget)
        meta["native"]["config"]["plan"]=eq.ewald_plan(
            (folder/"console.txt").read_text(errors="replace"),float(reference.energy["Box-X"][-1]))
    else:
        eq.require("GMX5X_NATIVE " not in log,"Unexpected native code in stock reader")
    series=decode(folder,decoder,env)
    out=single(folder,"continue*.cpt")
    state=sm.analyze_cpt("C",out,decoder)
    eq.require(state["step"]==START+LENGTH and abs(state["time_ps"]-(START+LENGTH)*eq.DT)<1.e-4 and
               state["natoms"]==SP.atoms and state["ok"] and state["v_cm_norm_nm_ps"] is not None,
               "Incorrect or invalid final checkpoint")
    eq.require(np.allclose(state["box_nm"],[series["Box-"+k][-1] for k in "XYZ"],rtol=2e-6),
               "Final checkpoint disagrees with EDR")
    old=reference.energy
    eq.require(set(old)==set(series),"Continuation EDR changed terms")
    deltas={k:float(v[0]-old[k][-1]) for k,v in series.items()}
    checks={}
    for k in ("Box-X","Box-Y","Box-Z","Temperature","Potential","Kinetic En.","Total Energy",
              "Conserved En.","Coulomb (SR)","Coul. recip.","Pressure"):
        # Stock can resume native coordinates using the requested 192^3 mesh,
        # so the cross-engine electrostatic delta includes mesh discretization.
        cross=bool(cfg) and not native
        limit=(1.e-5 if k.startswith("Box-") else .05 if k=="Temperature" else .5 if k=="Pressure"
               else 12. if cross and k=="Coul. recip." else .005+2.e-5*abs(float(old[k][-1])))
        checks[k]=dict(limit=limit,abs_error=abs(deltas[k]),ok=abs(deltas[k])<=limit)
    report=dict(ok=all(item["ok"] for item in checks.values()),meta=meta,start=START,end=START+LENGTH,
                checks=checks,first_minus_last=deltas,final_checkpoint=state,
                outputs={p.name:eq.sha256(p) for p in folder.iterdir() if p.is_file()})
    eq.write_json(folder/"restart.json",report)
    print(mode,src,report["ok"],[(k,round(deltas[k],7)) for k in checks],flush=True)
    return report["ok"]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("--version",choices=astra_c_sweep.VERSIONS,default="main")
    p.add_argument("--tag",default="test1")
    p.add_argument("--readers",default="stock,native")
    args=p.parse_args()
    eq.require(eq.ROOT==Path("/workspace/gmx5x-lab") and all(
        re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]{0,48}",v) for v in (args.source,args.tag)), "Invalid path or host")
    modes=args.readers.split(",")
    eq.require(set(modes)<={"stock","native"} and len(set(modes))==len(modes),"Bad restart readers")
    tempfile.tempdir=str(eq.ROOT/"results")
    folder=astra_c_sweep.TREE/args.version/"C"
    checks=[continuation(folder,args.source,reader,args.tag) for reader in modes]
    eq.require(all(checks),"Restart continuity discrepancy")
