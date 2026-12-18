#!/usr/bin/env python3
"""Diagnose System C thermostat output using existing short runs. No MD launch."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import numpy as np

# Run from the experiment root, with the original private run directories.
sys.path.insert(0,str(Path.cwd()/"src"))
import astra_c_scalar as scalar
import astra_c_oracle as oracle
import astra_c_evidence as evidence
import astra_c_paired as proof
import opus_ewald_ref as ref
import neon_struct_metrics as sm
import verify_equiv as eq

SP=eq.SYSTEMS["C"]
N=SP.atoms

def state_values(decoder, run):
    out=subprocess.run([decoder,"dump","-cp",run.path/"md.cpt"],stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE,check=True,text=True).stdout
    step=int(re.search(r"^step = (\d+)",out,re.M)[1])
    eq.require(step==run.meta["nsteps"],"Checkpoint step mismatch")
    fields={}
    for name in ("thermostat","barostat"):
        fields[name]=float(re.search(r"^\s*"+name+r"-integral\[0\]\s*=\s*(\S+)",out,re.M)[1])
    rows=re.findall(r"^\s*Ekinh\[\s*(\d+)\]=\{([^}]+)\}",out,re.M)
    eq.require([int(i) for i,_ in rows]==[0,1,2],"Missing half-step kinetic tensor")
    fields["ekin_half_dump"]=sum(float(r.split(",")[int(i)]) for i,r in rows)
    return fields

def force_reference(tmp, reference, fixture, cpt, ids, charges):
    # Copy the exported topology into an isolated temporary fixture. Replace
    # the box, x and v fields only. The original TPR and fixture are read-only.
    buf=bytearray(fixture.read_bytes())
    box=np.diag(cpt["box"]).astype(float)
    offset=9*4+4*4+9248*88
    np.frombuffer(buf,dtype="<f8",count=3,offset=offset)[:]=box
    offset+=24
    for key in ("x","v"):
        np.frombuffer(buf,dtype="<f4",count=N*4,offset=offset).reshape(N,4)[:,:3]=cpt[key]
        offset+=N*16
    temp=tmp/"frame.cgl"
    temp.write_bytes(buf)
    base=tmp/"forces"
    subprocess.run([reference,temp,base],check=True,capture_output=True)
    force=np.fromfile(str(base)+".float_images",dtype="<f8").reshape(N,3)
    sysm=ref.Sys(cpt["x"][ids].astype(float),np.diag(box),charges,
                 np.empty((0,2),dtype=int),9.2623634338378906)
    def solve(a):
        return sysm.total(a,.4995*box.min(),sysm.kset(a*math.sqrt(math.log(1e18))/math.pi))
    x,y=solve(.50),solve(.56)
    residual=float(np.linalg.norm(x["F"]-y["F"])/np.linalg.norm(x["F"]))
    eq.require(residual<1.e-6,"Unconverged electrostatic reference")
    force[ids]+=x["F"]
    eq.require(np.isfinite(force).all(),"Nonfinite force")
    return force,residual

def infer_scale(t1,t5):
    """At step 5 the integral includes exactly the update on step 1."""
    eq.require(t1["thermostat"]==0. and t5["barostat"]==t1["barostat"],"Wrong TC/PC window")
    old=t1["ekin_half_dump"]
    delta=t5["thermostat"]-t1["thermostat"]
    eq.require(math.isfinite(old) and old>0 and math.isfinite(delta) and old>delta,
               "Invalid kinetic energy or thermostat integral")
    return math.sqrt(1.-delta/old)


def analyze(gmx, reference, fixture, name, inp):
    _,_,mass,meta=scalar.checked_initial(fixture)
    table=np.loadtxt(oracle.FILES["charged"],skiprows=1)
    records={}
    by_step={}
    for k in ("step0","step1","step5","step10","short","outputs"):
        run=eq.load_run(evidence.BASE/name/k,k)
        evidence.prove_build(inp["stock"] if name=="stock-probe" else evidence.build_id("c03"),run.meta)
        step=int(run.meta["nsteps"])
        eq.require(step==evidence.RUNS[k] and run.meta["tpr_sha256"]==inp["tpr_sha256"],
                   "Incompatible short trajectory")
        by_step[step]=run
        row=dict(scale=float(run.energy["Lamb-System"][-1]),kinetic=float(run.energy["Kinetic En."][-1]),
                 xvg_sha256=run.meta["sha256"]["energy.xvg"])
        if step in (1,5):
            row["state"]=state_values(gmx,run)
            row["cpt_sha256"]=run.meta["sha256"]["md.cpt"]
        records[step]=row
    eq.require(set(records)=={0,1,5,10,100,25000},"Missing short runs")
    t1,t5=(records[step]["state"] for step in (1,5))
    lam=infer_scale(t1,t5)
    cpt=sm.read_cpt_via_gmx(by_step[1].path/"md.cpt",str(gmx))
    eq.require(cpt["step"]==1 and cpt["v"] is not None and cpt["x"].shape==(N,3),"Need complete state")
    with tempfile.TemporaryDirectory() as folder:
        f,err=force_reference(Path(folder),reference,fixture,cpt,table[:,0].astype(int),table[:,1])
    v=cpt["v"].astype(float)
    def ke(vel):
        return float(np.trace(scalar.kinetic(vel,mass)))
    mu=np.diag(cpt["box"])/[by_step[0].energy["Box-"+a][0] for a in "XYZ"]
    k_half_pre=ke(v*mu)
    k_half_post=ke(v)
    estimates={}
    for label,l in (("from_integral",lam),("reported_step1",records[1]["scale"]),
                    ("reported_step5",records[5]["scale"]),("no_scale",1.)):
        k=ke(l*v+eq.DT*f/mass[:,None])
        measured=records[1]["kinetic"]
        estimates[label]=dict(scale=l,after_kick=k,delta_pre=.5*(k_half_pre+k)-measured,
                              delta_post=.5*(k_half_post+k)-measured,
                              delta_dump=.5*(t1["ekin_half_dump"]+k)-measured)
    return dict(records=records,scale_from_integral=lam,ekin_pre_crescale=k_half_pre,ekin_post_crescale=k_half_post,
                force_convergence=err,estimates=estimates,tpr_sha256=by_step[1].meta["tpr_sha256"],
                lib_sha256=by_step[1].meta["build"]["lib_sha256"],fixture_sha256=meta["sha256"])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gmx",type=Path,default=Path("build/main/bin/gmx"))
    parser.add_argument("--ref",type=Path,default=Path("build/c-ref/ref"))
    parser.add_argument("--fixture",type=Path,default=Path("build/c-ref/main.cgl"))
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    inp=evidence.input_state()
    eq.require(eq.sha256(args.gmx)==inp["stock"]["gmx_sha256"],"Wrong main gmx")
    build=evidence.build_id("c03")
    eq.require(build["lib_sha256"]==proof.LIB and build["patch_sha256"]==proof.PATCH,
               "Expected the frozen build")
    eq.require(tuple(int(inp["resolved"][k]) for k in ("nsttcouple","nstpcouple"))==(10,5),
               "Wrong coupling periods")
    oracle.read_reference(SP,eq.require,eq.sha256)
    result=dict(mdp_sha256=SP.mdp_sha256,patch_sha256=proof.PATCH,
                gmx_sha256=eq.sha256(args.gmx),reference_executable_sha256=eq.sha256(args.ref),
                reference_source_sha256=eq.sha256(Path("src/astra_virial_ref.cpp")),
                scope="Pre-update states from separate short runs. Step-one scale diagnostic only.",
                precision="The integral and kinetic tensor are rounded by gmx dump.",
                deltas="Estimated minus recorded kinetic energy, kJ/mol. Pre/post refers to step-zero box rescaling.",
                arms={})
    for name in ("stock-probe",proof.TAG):
        row=analyze(args.gmx.resolve(),args.ref.resolve(),args.fixture,name,inp)
        result["arms"][name]=row
        print(name,"pre",row["ekin_pre_crescale"],"post",row["ekin_post_crescale"],"lambda",row["scale_from_integral"])
        for k,v in row["estimates"].items(): print(k,v,flush=True)
    if args.out:
        eq.write_json(args.out,result)

if __name__=="__main__":
    main()
