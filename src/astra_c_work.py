#!/usr/bin/env python3
"""Read full stored thermostat and barostat integrals on the original C03 experiment.

The auxiliary CPU reader includes the unmodified stock checkpoint source.
No MD is launched. The last C-rescale work is a reconstruction using saved
pressure and virial diagonals, not an exact internal-state replay.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys
import numpy as np

sys.path.insert(0,str(Path.cwd()/"src"))
import astra_c_distributions as dist
import astra_c_evidence as evidence
import astra_c_paired as proof
import verify_equiv as eq

ROOT=eq.ROOT
EXE=ROOT/"build/c-ref/checkpoint-work"
CPP=Path(__file__).resolve().with_suffix(".cpp")
READER="src/gromacs/fileio/checkpoint.cpp"


def build():
    """Compile with the same headers and configuration as stock main."""
    b=ROOT/"build/main"
    eq.require(ROOT==Path("/workspace/gmx5x-lab") and not EXE.exists(),"Need a fresh private build path")
    entry,=[x for x in json.loads((b/"compile_commands.json").read_bytes())
            if x["file"]==str(ROOT/"upstream/main"/READER)]
    flags=shlex.split(entry["command"])
    cmd=[*flags[:flags.index("-o")],"-O1","-fvisibility=hidden","-ffunction-sections","-fdata-sections",
         CPP,"-o",EXE,f"-L{b}/lib",f"-Wl,-rpath,{b}/lib","-Wl,--gc-sections","-lgromacs"]
    subprocess.run(cmd,cwd=entry["directory"],check=True)


def decode(run,args):
    cpt=run.path/"md.cpt"
    tpr=evidence.BASE/"input/prod.tpr"
    proc=subprocess.run([EXE,tpr,cpt,*map(str,args)],capture_output=True,text=True,check=True)
    row=json.loads(proc.stdout)
    eq.require(row["step"]==run.meta["nsteps"] and row["n"]==dist.SP.atoms and
               eq.sha256(cpt)==run.meta["sha256"]["md.cpt"] and eq.sha256(tpr)==run.meta["tpr_sha256"],
               "Inconsistent state or input")
    row.update(cpt_sha256=run.meta["sha256"]["md.cpt"],xvg_sha256=run.meta["sha256"]["energy.xvg"])
    return row


def isolated(tag,expected):
    series={}
    for k in ("step1","step5"):
        run=eq.load_run(evidence.BASE/tag/k,k)
        evidence.prove_build(expected,run.meta)
        series[k]=decode(run,[])
        series[k]["lambda_edr"]=float(run.energy["Lamb-System"][-1])
    one,five=series.values()
    k=math.fsum(one["kinetic_diag"])
    diff=five["thermostat"]-one["thermostat"]
    eq.require(k>diff and k>0 and one["thermostat"]==0,"Invalid thermostat window")
    inferred=math.sqrt(1.-diff/k)
    series["inferred"]=inferred
    series["inferred_rounded_fp32"]=float(np.float32(inferred))
    series["barostat_difference"]=five["barostat"]-one["barostat"]
    return series


def endpoint(name,ns):
    label=dist.LABELS_20[name] if ns==20 else dist.cohort.stem(name)
    run=eq.load_run(evidence.BASE/(label+"-"+str(ns*50000))/"thermo","thermo")
    evidence.prove_build(evidence.build_id("c03") if name.startswith("candidate")
                         else evidence.input_state()["stock"],run.meta)
    e=run.energy
    diag=[[float(e[k+"-"+a+a][-1]) for a in "XYZ"] for k in ("Pres","Vir")]
    row=decode(run,diag[0]+diag[1])
    eq.require(row["step"]==ns*50000 and
               np.allclose(row["box"],[e["Box-"+a][-1] for a in "XYZ"],atol=2e-5,rtol=0),
               "Wrong endpoint")
    coupling=e["Conserved En."]-e["Total Energy"]
    scale=ns*row["n"]
    row.update(label=run.meta["label"],pressure=diag[0],virial=diag[1],
               initial_coupling_edr=float(coupling[0]),last_coupling_edr=float(coupling[-1]),
               residual=float(coupling[-1]-row["thermostat"]-row["barostat"]-row["last_work"]),
               thermostat_rate=row["thermostat"]/scale,barostat_rate=row["barostat"]/scale,
               coupling_edr_rate=float((coupling[-1]-coupling[0])/scale))
    return row


def collect(partial):
    inp=eq.prepared(evidence.BASE/"input")
    stock=inp["stock"]
    frozen=evidence.build_id("c03")
    eq.require(frozen["lib_sha256"]==proof.LIB and frozen["patch_sha256"]==proof.PATCH,
               "Wrong patch or library")
    linked=subprocess.check_output(["ldd",EXE],text=True)
    lib=Path(re.search(r"libgromacs[^ ]*\s+=>\s+(\S+)",linked)[1]).resolve(strict=True)
    eq.require(eq.sha256(lib)==stock["lib_sha256"],"Wrong GROMACS reader")
    out=dict(scope="Pre-update checkpoint integrals. Endpoint rates per bead per ns from zero initial work.",
             precision="Last pressure work uses the stock C-rescale routine on the final EDR diagonals.",
             tpr_sha256=inp["tpr_sha256"],mdp_sha256=dist.SP.mdp_sha256,patch_sha256=proof.PATCH,
             reader_lib_sha256=stock["lib_sha256"],reader_sha256=eq.sha256(EXE),helper_sha256=eq.sha256(CPP),
             checkpoints={},isolated={})
    for tag,expected in (("stock-probe",stock),(proof.TAG,frozen)):
        row=isolated(tag,expected)
        out["isolated"][tag]=row
        print(tag,"thermostat inferred",row["inferred_rounded_fp32"],"delta I_p",row["barostat_difference"])
    for ns in (20,50):
        runs={}
        for name in dist.LABELS_20 if ns==20 else dist.cohort.JOBS:
            if partial and ns==50 and not (dist.cohort.location(name)/"thermo/run.json").exists():
                continue
            row=endpoint(name,ns)
            runs[name]=row
            print(ns,name,"rates",*(round(row[k],6) for k in ("thermostat_rate","barostat_rate")),
                  "kJ/mol unaccounted",round(row["residual"],5),flush=True)
        out["checkpoints"][str(ns)]=runs
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build",action="store_true",help="Compile the stock CPU reader once")
    ap.add_argument("--preview",action="store_true")
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    eq.require(not(args.preview and args.out),"Cannot publish an incomplete set")
    if args.build:
        build()
    report=collect(args.preview)
    if args.out:
        eq.write_json(args.out,report)


if __name__=="__main__":
    main()
