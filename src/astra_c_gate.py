#!/usr/bin/env python3
"""Fresh, explicitly labeled PME controls and isolated CUDA diagnostics on System C."""
from __future__ import annotations
import argparse
import json
import re
import subprocess
from pathlib import Path
import astra_bench
import astra_c_sweep as sweep
import astra_phase4
import neon_struct_metrics as sm
import verify_equiv as eq

TREE=sweep.TREE
ROOT=eq.ROOT
STOCK="stock-probe"
TWIN="stock-repeat"
FLAGS=dict(sweep.grid())


def command(label, version, mode, *, stride=10, direct=False, stock=None, length=None, audit=False, splitj=None):
    eq.require(version in sweep.VERSIONS and re.fullmatch(r"[a-z][a-zA-Z0-9_-]{1,47}",label),
               "Unexpected version or label")
    binary=ROOT/"build"/(version if stock else "native-c")/"bin/gmx"
    cmd=[ROOT/"src/bench_harness.sh","run","--suite",TREE/version,"--gmx",binary,
         "--system","C","--device","gpu","--label",label,"--mode",mode]
    if stock:
        eq.require(splitj is None,"Cannot change charge partitions on stock")
        cmd+=FLAGS[stock]
    else:
        cmd+=["--ntomp","8","--pin","on","--bonded","gpu","--update","cpu","--pme","cpu","--no-tunepme",
              "--native","direct" if direct else "graph","--ci","4","--cells","2","--prune",str(stride),"--full-list"]
        if splitj is not None:
            eq.require(splitj in (1,2,4,8,16),"Unsupported charge partition count")
            cmd+=["--splitj",str(splitj)]
    if length is not None:
        cmd+=["--steps",str(length)]
    if audit:
        cmd+=["--audit-list"]
    return [str(v) for v in cmd]


def run_trial(base, label, mode, *, resume, **config):
    path = base / label / mode
    cmd = command(label,base.parent.name,mode,**config)
    if not (resume and path.exists()):
        eq.require(not path.exists(), f"Existing or partial trial: {path}")
        subprocess.run(cmd,check=True)
    trials = [eq.load_run(path/str(i),mode) for i in astra_bench.TWIN_STEPS] if mode=="twin" else [eq.load_run(path,mode)]
    for run in trials:
        astra_phase4.check_build(run)
        eq.require(run.meta["build"]["gmx"] == cmd[5], "Changed trial executable")
        if config.get("length") is not None:
            eq.require(run.meta["nsteps"]==config["length"],"Changed scheduled length")
        if config.get("stock") is None:
            opt=run.meta["flags"].get("native",{})
            eq.require(opt.get("prune")==config["stride"] and opt.get("splitj")==config.get("splitj")
                       and opt.get("mode")==("direct" if config["direct"] else "graph"),
                       "Changed native path")
    return trials[-1]


def checkpoint(base,before,after):
    decoder=ROOT/"build"/base.parent.name/"bin/gmx"
    eq.same_configuration(before,after)
    states=[sm.analyze_cpt("C",r.path/"md.cpt",str(decoder)) for r in (before,after)]
    eq.require([s["step"] for s in states]==[100,101], "Missing Stop-CM boundary")
    ok=all(s["ok"] for s in states) and states[1]["v_cm_norm_nm_ps"]<=1.e-6
    return dict(ok=ok,states=states)


def save(path,report,resume):
    if resume and path.exists():
        eq.require(eq.read_json(path)==json.loads(json.dumps(report,allow_nan=False)),f"Changed report {path}")
    else:
        eq.write_json(path,report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("label")
    p.add_argument("--version",choices=sweep.VERSIONS,default="main")
    p.add_argument("--stride",type=int,choices=sorted(eq.native_strides("C")),default=10)
    p.add_argument("--direct",action="store_true")
    p.add_argument("--splitj",type=int,choices=(1,2,4,8,16))
    p.add_argument("--modes",default="step0,step1,step5,step10,short,stopcm,outputs,cycles,nsys")
    p.add_argument("--thermo-steps",default=1000000,type=int)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--controls-only",action="store_true")
    p.add_argument("--collect-failures",action="store_true",help="report every failed comparison and exit nonzero")
    a=p.parse_args()
    eq.require(ROOT==Path("/workspace/gmx5x-lab"),"Run on the reserved host")
    base=TREE/a.version/"C"
    tag=a.label
    eq.require(tag not in (STOCK,TWIN) and re.fullmatch(r"c[0-9][a-zA-Z0-9_-]{0,36}",tag),"Need a fresh build tag")
    native=dict(stride=a.stride,direct=a.direct,resume=a.resume,splitj=a.splitj)
    control=dict(stock="gg00t8",resume=True)
    failures=[]
    for action in a.modes.split(","):
        eq.require(action in ("step0","step1","step5","step10","short","stopcm","outputs","cycles","audit",
                              "nsys","twin","thermo","checkpoint"),"Unknown gate")
        mode="short" if action=="stopcm" else ("cycles" if action=="audit" else action)
        length={"stopcm":101,"thermo":a.thermo_steps,"audit":5000}.get(action)
        suffix={"stopcm":"-postcm","audit":"-audit","thermo":f"-{length}"}.get(action,"")
        cur,ref=tag+suffix,STOCK+suffix
        if action not in ("cycles","audit","nsys","checkpoint"):
            stock=run_trial(base,ref,mode,length=length,**control)
            if action=="twin":
                run_trial(base,TWIN,mode,length=length,**control)
        if a.controls_only:
            continue
        if action!="checkpoint":
            trial=run_trial(base,cur,mode,length=length,audit=action=="audit",**native)
            if (base/tag/"step0/run.json").is_file() and action not in ("step0","audit"):
                eq.same_configuration(eq.load_run(base/tag/"step0","step0"),trial)
        if action=="twin":
            out=base/tag/"divergence.json"
            cmd=["python3","-B",ROOT/"src/opus_divergence.py","analyze","--ref","stock="+str(base/STOCK),
                 "--env","repeat="+str(base/TWIN),"--cand",tag+"="+str(base/tag),"--gro",
                 eq.BENCH/eq.SYSTEMS["C"].directory/"prod.gro","--gmx",ROOT/"build"/a.version/"bin/gmx","--json",out]
            if not (a.resume and out.exists()):
                eq.require(not out.exists(),"Existing divergence record")
                subprocess.run(cmd,check=True)
            twin=eq.read_json(out)
            assessment=twin["runs"][tag]["assessment"]
            if (twin["missing"] or twin.get("step_mismatch") or
                    assessment["verdict"] not in ("CONSISTENT","IDENTICAL","CONSISTENT_ABS")):
                failures.append(action)
                if not a.collect_failures:
                    break
            continue
        if action in ("cycles","audit","nsys"):
            continue
        if action=="stopcm":
            controls=checkpoint(base,eq.load_run(base/STOCK/"short","short"),stock)
            candidate=checkpoint(base,eq.load_run(base/tag/"short","short"),trial)
            report=dict(ok=controls["ok"] and candidate["ok"],stock=controls,candidate=candidate)
        else:
            report=eq.compare(action,base/ref,base/cur)
        save(base/cur/(action+".json"),report,a.resume)
        print("GATE",a.version,cur,action,report["ok"],report.get(action,{}).get("failures",[]),flush=True)
        if not report["ok"]:
            failures.append(action)
            if not a.collect_failures:
                break
    eq.require(not failures,f"Failed comparisons {failures}")

if __name__=="__main__":
    main()
