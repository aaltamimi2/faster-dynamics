#!/usr/bin/env python3
"""Recompute listed and LJ energies on stored System C endpoint states. No mdrun.

Uses the unmodified System C topology export and the independent linked-cell
reader. Checkpoint trajectories, ion identities and forces remain private.
"""
from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0,str(Path.cwd()/"src"))
import astra_c_distributions as dist
import astra_c_evidence as ev
import astra_c_paired as proof
import astra_c_public as public
import astra_c_scalar as scalar
import neon_struct_metrics as sm
import verify_equiv as eq

N=dist.SP.atoms
TERMS={"LJ (SR)":"lj","Angle":"angle","Bond":"bond"}
REF=eq.ROOT/"build/c-ref/ref"
CGL=eq.ROOT/"build/c-ref/main.cgl"
CACHE=ev.ROOT/"c-endpoints"
VIEWS=("double","float_images")


def replace_state(cpt,buf):
    """Use CGL5 layout only after checking its complete digest and inventory."""
    box=cpt["box"]
    eq.require(cpt["x"].shape==cpt["v"].shape==(N,3) and box.shape==(3,3) and
               np.isfinite(box).all() and (np.diag(box)>0).all() and
               np.array_equal(box,np.diag(np.diag(box))),"Invalid checkpoint geometry")
    start=9*4+4*4+9248*88
    np.frombuffer(buf,dtype="<f8",count=3,offset=start)[:]=np.diag(box)
    start+=24
    for key in ("x","v"):
        eq.require(np.isfinite(cpt[key]).all(),"Nonfinite system data")
        data=np.frombuffer(buf,dtype="<f4",count=N*4,offset=start).reshape(N,4)
        data[:,:3]=cpt[key]
        eq.require(np.array_equal(data[:,:3],cpt[key]),"Unexpected coordinate conversion")
        start+=N*16


def solve(cpt):
    buf=bytearray(CGL.read_bytes())
    replace_state(cpt,buf)
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/"frame.cgl"
        base=Path(tmp)/"evaluation"
        f.write_bytes(buf)
        out=subprocess.run([REF,f,base],capture_output=True,text=True,check=True)
        reports=list(csv.DictReader(io.StringIO(out.stdout),delimiter="\t"))
        eq.require(tuple(r["mode"] for r in reports)==VIEWS,"Missing evaluator mode")
        data={}
        for r in reports:
            force=np.fromfile(base.with_suffix("."+r["mode"]),dtype="<f8").reshape(N,3)
            net=float(np.linalg.norm(force.sum(axis=0)))
            eq.require(np.isfinite(force).all() and net<1e-6,"Invalid evaluation")
            data[r["mode"]]=dict(values={k:float(r[t]) for k,t in TERMS.items()},
                                 pairs=int(r["pairs"]),near_rc2=int(r["near_rc2"]),
                                 reference_force_norm=float(np.linalg.norm(force)),net_force_norm=net)
    return data


def process(arm,ns,stock,shared,write):
    label=dist.LABELS_20[arm] if ns==20 else dist.cohort.stem(arm)
    tag=label+"-"+str(50000*ns)
    run=eq.load_run(ev.BASE/tag/"thermo","thermo")
    ev.prove_build(ev.build_id("c03") if arm.startswith("candidate") else stock,run.meta)
    eq.require(run.meta["nsteps"]==50000*ns and run.meta["tpr_sha256"]==shared["tpr_sha256"],
               "Mixed trajectories")
    bind=dict(label=tag,steps=run.meta["nsteps"],cpt_sha256=run.meta["sha256"]["md.cpt"],
              xvg_sha256=run.meta["sha256"]["energy.xvg"],lib_sha256=run.meta["build"]["lib_sha256"],
              inputs=shared,edr={k:float(run.energy[k][-1]) for k in TERMS})
    target=CACHE/(tag+".json")
    if target.is_file():
        audit=eq.read_json(target)
        eq.require(audit["binding"]==bind,"Different endpoint receipt")
    else:
        cpt=sm.read_cpt_via_gmx(run.path/"md.cpt",stock["gmx"])
        eq.require(cpt["step"]==run.meta["nsteps"] and
                   np.allclose(np.diag(cpt["box"]),[run.energy["Box-"+k][-1] for k in "XYZ"],
                               rtol=0,atol=2e-5),"Wrong EDR checkpoint")
        modes=solve(cpt)
        for d in modes.values():
            d["edr_minus_reference"]={k:bind["edr"][k]-d["values"][k] for k in TERMS}
        audit=dict(binding=bind,modes=modes)
        if write:
            CACHE.mkdir(exist_ok=True)
            eq.write_json(target,audit)
    eq.require(set(audit["modes"])==set(VIEWS),"Missing image calculation")
    for d in audit["modes"].values():
        eq.require(d["pairs"]>0 and 0<=d["net_force_norm"]<1e-6 and
                   d["edr_minus_reference"]=={k:bind["edr"][k]-d["values"][k] for k in TERMS},
                   "Inconsistent reference calculation")
    print(ns,arm,*(round(audit["modes"]["float_images"]["edr_minus_reference"][k],6) for k in TERMS),
          flush=True)
    return audit


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--through",type=int,required=True,choices=range(4,9),help="Completed 50 ns arms in order")
    ap.add_argument("--save",action="store_true",help="Cache individual reports and emit the complete set at 8")
    args=ap.parse_args()
    inp=eq.prepared(ev.BASE/"input")
    stock=inp["stock"]
    eq.require(all(eq.sha256(Path(stock[k]))==stock[k+"_sha256"] for k in ("gmx","lib")),
               "Different stock decoder")
    scalar.checked_initial(CGL)
    files={"tpr_sha256":inp["tpr_sha256"],"mdp_sha256":dist.SP.mdp_sha256,"fixture_sha256":eq.sha256(CGL),
           "evaluator_sha256":eq.sha256(REF),"source_sha256":eq.sha256(eq.ROOT/"src/astra_virial_ref.cpp"),
           "analysis_sha256":eq.sha256(Path(__file__)),"decoder_sha256":stock["gmx_sha256"]}
    kick=eq.read_json(public.OUT/(proof.TAG+"-step1-lambda.json"))
    eq.require(files["evaluator_sha256"]==kick["reference_executable_sha256"] and
               files["source_sha256"]==kick["reference_source_sha256"],"Reference changed")
    result=dict(scope="Same-state EDR minus FP64 listed and LJ energies at final checkpoints. No electrostatics.",
                units="kJ/mol",patch_sha256=proof.PATCH,windows={})
    for ns,names in ((20,dist.LABELS_20),(50,dist.cohort.JOBS[:args.through])):
        result["windows"][str(ns)]={k:process(k,ns,stock,files,args.save) for k in names}
    if args.save and args.through==8:
        public.save(proof.TAG+"-listed-endpoints.json",result)


if __name__=="__main__":
    main()
