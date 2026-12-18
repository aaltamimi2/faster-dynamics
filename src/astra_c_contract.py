#!/usr/bin/env python3
"""Bounded, isolated C03 restart and refusal observations on the original private run tree.

The six cases are intentionally excluded from the benchmarks and timings.
Only the last case uses a changed coordinate fixture. All use the locked MDP.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys

sys.path.insert(0,str(Path.cwd()/"src"))
import astra_bench as bench
import astra_c_evidence as evidence
import astra_c_paired as proof
import astra_c_restart as restart
import neon_struct_metrics as sm
import verify_equiv as eq

SP = eq.SYSTEMS["C"]
BASE = evidence.BASE
CASES = ("off_boundary","maxh","stock_resume","append","two_ranks_gpu_update","box_guard")
REASONS = {
    "refused_start_or_rank":"one CUDA simulation on one PP rank with supported initial or checkpoint state required",
    "native_failed":"gmx5x native path failed",
    "unsafe_epoch":"gmx5x unsafe epoch",
    "append_input_mismatch":"cannot be appended",
    "invalid_input":"inconsistency in user input",
    "fatal":"fatal error:",
    "native_complete":"GMX5X_NATIVE complete",
    "finished":"Finished mdrun on rank 0",
    "segfault":"segmentation fault",
    "cuda_illegal":"illegal memory access",
    "time_limit":"maximum allowed",
}
SCALE = .932
STRESS_GRO = "911db08311906622c66ce3cecb3890296c30c8103f43a92f796914d2e0fc8208"
DRIVER = "build/native-c/bin/gmx"


def scaled_gro(path):
    """Uniformly compress the box and all bead positions. Leave velocities unchanged."""
    lines=path.read_bytes().decode("ascii").splitlines()
    count=int(lines[1])
    eq.require(count==SP.atoms and len(lines)==count+3, "Wrong System C size")
    for j in range(2,len(lines)-1):
        row=lines[j]
        eq.require(len(row)>=68,"Expected GRO coordinates and velocities")
        pos="".join(f"{float(row[d:d+8])*SCALE:8.3f}" for d in (20,28,36))
        eq.require(len(pos)==24, "GRO overflow")
        lines[j]=row[:20]+pos+row[44:]
    box=[float(t) for t in lines[-1].split()]
    eq.require(len(box)==3 and min(box)>21. and max(box)==min(box),"Expected original cubic box")
    lines[-1]="".join(f"{b*SCALE:10.5f}" for b in box)
    return ("\n".join(lines)+"\n").encode("ascii")


def box_copy(d, decoder, env, inp):
    stage=d/"staging"
    stage.mkdir()
    here=stage/SP.directory
    shutil.copytree(eq.BENCH/SP.directory,here)
    eq.require(eq.snapshot("C",stage)==inp["snapshot"],"Bad stress fixture copy")
    gro=here/SP.gro
    eq.require(gro.resolve().parent==here and not gro.samefile(eq.BENCH/SP.directory/SP.gro),
               "Expected an independent scratch copy")
    gro.write_bytes(scaled_gro(gro))
    eq.require(eq.sha256(gro)==STRESS_GRO,"Stress input failed the preflight digest")
    target=d/"stress.tpr"
    command=[decoder,"grompp","-f",SP.mdp,"-c",SP.gro,"-p","system.top","-n","index.ndx",
             "-o",str(target),"-po",str(d/"stress-out.mdp")]
    bench.run(command,env,here,d/"grompp.log")
    for name,h in inp["snapshot"]["files"].items():
        eq.require((eq.sha256(here/name)!=h)==(name==SP.gro),"Unexpected scratch input change")
    return target,dict(scale=SCALE,gro_sha256=eq.sha256(gro),mdp_sha256=eq.sha256(here/SP.mdp))


def config(case):
    eq.require(case in CASES,"Unknown diagnostic")
    resume=case in ("off_boundary","stock_resume","append")
    # One short epoch spanning steps 0 and 1 allows inspection of the reciprocal
    # guard after C-rescale. Step 2 requests a status flush, even on rejection.
    steps={"maxh":100000,"box_guard":50,"two_ranks_gpu_update":0}.get(case,1000)
    flags=proof.MDRUN.copy()
    if case=="two_ranks_gpu_update":
        for key,val in (("-ntmpi","2"),("-ntomp","4"),("-update","gpu")):
            flags[flags.index(key)+1]=val
    if resume:
        flags+=["-cpi","input.cpt"]
        if case!="append":
            flags+=["-noappend"]
    if case=="maxh":
        flags+=["-maxh","0.0005"]
    if case=="box_guard":
        flags+=["-resetstep","2"]
    prefix="continue" if resume and case!="append" else "md"
    return ["-deffnm",prefix,"-nsteps",str(steps),*flags]


def classify(text):
    text=" ".join(text.split())
    flags={k:s.lower() in text.lower() for k,s in REASONS.items()}
    m=re.search(r"list flags (\d+) force/LINCS flags (\d+) pressure warnings (\d+) RNG misses (\d+)",text)
    out=dict(markers=flags)
    if m:
        out["unsafe"]=dict(zip(("list","force","pressure_warnings","rng_misses"),map(int,m.groups())))
        out["unsafe"]["ewald_range_bit"]=bool(out["unsafe"]["force"] & 0x10000)
    return out


def source_for(case):
    if case=="off_boundary":
        return eq.load_run(BASE/proof.TAG/"short","short")
    if case in ("stock_resume","append"):
        return eq.load_run(BASE/("stock-probe" if case=="stock_resume" else proof.TAG)/"outputs","outputs")
    return None


def prepared_input():
    inp=eq.prepared(BASE/"input")
    build=evidence.build_id("c03")
    eq.require(build["lib_sha256"]==proof.LIB and build["patch_sha256"]==proof.PATCH and
               build["upstream"]==proof.UPSTREAM, "Expected C03")
    eq.require(eq.sha256(Path(inp["stock"]["gmx"]))==inp["stock"]["gmx_sha256"] and
               eq.sha256(Path(inp["stock"]["lib"]))==inp["stock"]["lib_sha256"],"Stock changed")
    return inp,build


def collect(case,d,inp,build):
    d.mkdir()
    env=bench.clean_environment(d)
    gmx=str((eq.ROOT/DRIVER).resolve(strict=True))
    decoder=inp["stock"]["gmx"]
    ident=bench.identity(gmx,env,d,"version.txt")
    evidence.prove_build(build,{"build":ident})
    device=bench.device_info(argparse.Namespace(device="gpu",gpu_uuid=None),env,d,ident)
    reference=source_for(case)
    args=config(case)
    result=dict(arguments=args,environment=proof.PARAMS.copy(),mdp_sha256=SP.mdp_sha256)
    result["environment"]["OMP_NUM_THREADS"]=args[args.index("-ntomp")+1]
    tpr=BASE/"input/prod.tpr"
    if case=="box_guard":
        tpr,result["stress"]=box_copy(d,decoder,env,inp)
    if reference:
        eq.require(reference.meta["device"]==device and
                   reference.meta["nsteps"]==(100 if case=="off_boundary" else restart.START),
                   "Invalid checkpoint source")
        evidence.prove_build(inp["stock"] if case=="stock_resume" else build,reference.meta)
        shutil.copyfile(reference.path/"md.cpt",d/"input.cpt")
        result["source_step"]=reference.meta["nsteps"]
        result["source_lib_sha256"]=reference.meta["build"]["lib_sha256"]
        result["source_cpt_sha256"]=eq.sha256(d/"input.cpt")
        eq.require(result["source_cpt_sha256"]==reference.meta["sha256"]["md.cpt"],
                   "Checkpoint copy differs")
        if case=="append":
            # Let GROMACS find the correct input files and checksums. Truncation,
            # backups and any appends must touch only these non-linked copies.
            originals={}
            for name in ("md.log","md.xtc","md.edr","md.gro"):
                shutil.copyfile(reference.path/name,d/name)
                eq.require(not (reference.path/name).samefile(d/name),"Linked append input")
                originals[name]=eq.sha256(d/name)
                eq.require(originals[name]==eq.sha256(reference.path/name),"Inexact append file copy")
            result["append_inputs_sha256"]=originals
    result["tpr_sha256"]=eq.sha256(tpr)
    eq.require((result["tpr_sha256"]!=inp["tpr_sha256"])==(case=="box_guard"),"Incorrect negative input")
    env.update(result["environment"])
    cmd=[gmx,"mdrun","-s",str(tpr),*args]
    eq.write_json(d/"command.json",dict(command=cmd,inputs=result,device=device,build=ident))
    with (d/"console.txt").open("x") as log:
        rc=subprocess.run(cmd,env=env,cwd=d,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                          timeout=35).returncode
    result["exit_status"]=rc
    eq.require(prepared_input()==(inp,build) and eq.sha256(tpr)==result["tpr_sha256"],"Input changed")
    eq.require(all(eq.sha256(Path(ident[k]))==ident[k+"_sha256"] for k in ("gmx","lib")),
               "Reader executable or library changed")
    if reference:
        eq.require(source_for(case).meta==reference.meta and
                   eq.sha256(d/"input.cpt")==result["source_cpt_sha256"],"Checkpoint source changed")
    text=(d/"console.txt").read_text(errors="replace")
    for p in [*d.glob("md*.log"),*d.glob("continue*.log")]:
        log=p.read_text(errors="replace")
        # The original copied append log contains a completed simulation.
        # Keep any old success markers out of the current case.
        if case!="append":
            text+="\n"+log
    result.update(classify(text))
    if case=="append":
        result["modified_scratch_copies"]=[k for k,h in originals.items()
                                            if not (d/k).is_file() or eq.sha256(d/k)!=h]
    if rc==0:
        cpt=restart.single(d,("continue" if case in ("off_boundary","stock_resume") else "md")+"*.cpt")
        state=sm.analyze_cpt("C",cpt,decoder)
        result["final"]={k:state[k] for k in ("ok","step","time_ps","natoms","box_nm","v_cm_norm_nm_ps")}
        result["final"]["at_energy_boundary"]=state["step"]%SP.energy_stride==0
        if case=="stock_resume":
            clean=env.copy()
            for k in list(clean):
                if k.startswith("GMX5X_"):
                    del clean[k]
            energies=restart.decode(d,decoder,clean)
            eq.require(set(energies)==set(reference.energy),"Missing restart terms")
            result["first_minus_last"]={k:float(v[0]-reference.energy[k][-1]) for k,v in energies.items()}
            result["box_minus_final_edr_nm"]=[float(state["box_nm"][i]-energies["Box-"+a][-1])
                                              for i,a in enumerate("XYZ")]
    result["raw_sha256"]={f.name:eq.sha256(f) for f in d.iterdir()
                          if f.is_file() and f.suffix in (".log",".cpt",".edr",".xtc",".gro",".xvg",".txt",".json")}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",action="store_true")
    args=parser.parse_args()
    if not args.run:
        for name in CASES:
            print(name,*config(name))
        return
    eq.require(eq.ROOT==Path("/workspace/gmx5x-lab") and eq.ROOT==Path.cwd(),
               "Use the assigned experiment host")
    eq.require((evidence.ROOT/"public/c03p10j16-50ns-through-3.json").is_file() and
               eq.read_json(evidence.ROOT/"c-smoke/test1/summary.json")["ok"],"Unfinished prerequisites")
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    root=evidence.ROOT/"c-contract/test1"
    root.mkdir(parents=True)
    inp,build=prepared_input()
    report=dict(scope="Six untimed operational probes. The stress input has modified coordinates and box.",
                patch_sha256=proof.PATCH,lib_sha256=proof.LIB,mdp_sha256=SP.mdp_sha256,
                tpr_sha256=inp["tpr_sha256"],stock_lib_sha256=inp["stock"]["lib_sha256"],cases={})
    for name in CASES:
        row=collect(name,root/name,inp,build)
        report["cases"][name]=row
        eq.write_json(root/name/"observation.json",row)
        print(name,row["exit_status"],row.get("unsafe"),row.get("final",{}).get("step"),
              [k for k,v in row["markers"].items() if v],flush=True)
    eq.require(prepared_input()==(inp,build),"Mutation of original input")
    encoded=json.dumps(report,allow_nan=False)
    eq.require(all(word not in encoded for word in ("GPU-","uuid","/home/","/workspace/","hostname","bus_id")),
               "Unexpected host information")
    eq.write_json(evidence.ROOT/"public/c03p10j16-operational.json",report)


if __name__=="__main__":
    main()
