#!/usr/bin/env python3
"""Compare frozen V70 to an independent stock build on an existing RF benchmark TPR.

Requires Linux x86-64, mixed-precision shared CUDA builds, cc, NumPy, SciPy,
and one visible GPU. Uses only the supplied binaries and local input files.
All runs are diagnostics. No throughput or long-run ensemble verdict is issued.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import tempfile

import astra_bench as bench
import neon_struct_metrics as sm
import verify_equiv as eq

TPR = {
    "A": "6b62795f4f4fcc5c989c2b717f80f056d8f3217a834199f5a55e8c87a4adc7ec",
    "B": "025a9ae7afe12c72318f524e1f68152f039250638cb9da25049ee66cb99580ba",
}
SCHEDULE = (0, 1, 5, 10, 100, 101, 25000)


def check_input(key, mdp, tpr, expected):
    sp = eq.SYSTEMS[key]
    eq.require(eq.sha256(mdp) == sp.mdp_sha256, "MDP differs from the locked RF benchmark")
    eq.require(re.fullmatch("[a-f0-9]{64}", expected) and eq.sha256(tpr) == expected,
               "TPR digest mismatch. Use the verified SHA-256 of a locally regenerated TPR if needed.")


def read_input(key, tpr, stock, out):
    folder = out / "input"
    folder.mkdir()
    env = bench.clean_environment(folder)
    dump = bench.run([stock, "dump", "-s", tpr], env, folder, "tpr.dump", stderr="dump.log")
    with dump.open() as src, (folder / "inputrec.txt").open("x") as dst:
        for line in src:
            dst.write(line)
            if re.match(r"\s*atnr\s*=", line):
                break
    dump.unlink()
    params = eq.parameters((folder / "inputrec.txt").read_text())
    eq.check_parameters(key, params)
    eq.require(int(params["natoms"]) == eq.SYSTEMS[key].atoms and int(params["atnr"]) > 0,
               "Wrong atom count or missing topology")
    return dict(system=key, resolved=params)


def execute(args, inp, out, native, steps):
    key = args.system
    sp = eq.SYSTEMS[key]
    kind = "step0" if not steps else ("outputs" if steps == 25000 else "short" if steps >= 100 else f"step{steps}")
    label = "v70" if native else "stock"
    folder = out / label / str(steps)
    folder.mkdir(parents=True)
    env = bench.clean_environment(folder)
    exe = args.native if native else args.stock
    build = bench.identity(exe, env, folder, "version.txt")
    eq.require(build["mpi"].lower().replace("-", "_") == "thread_mpi", "Use a thread-MPI build")
    if native:
        eq.require("05a553d" in build["version"], "Expected a patched 05a553da8a checkout")
    gpu = bench.device_info(args, env, folder, build)
    update = "cpu" if native or key == "A" else "gpu"
    threads = 8 if native else (6 if key == "A" else 16)
    env["OMP_NUM_THREADS"] = str(threads)
    flags = dict(device="gpu", update=update, ntomp=threads, bonded="gpu", pin="on")
    cmd = [exe, "mdrun", "-s", str(args.tpr), "-deffnm", "md", "-nsteps", str(steps),
           "-ntmpi", "1", "-ntomp", str(threads), "-pin", "on", "-nb", "gpu",
           "-bonded", "gpu", "-update", update]
    if native:
        flags["native"] = dict(mode="graph",ci=4,full=1,cells=1 if key=="A" else 2,prune=8 if key=="A" else 10)
        for field, value in flags["native"].items():
            env["GMX5X_"+("NATIVE" if field=="mode" else field.upper())] = str(value)
    if not steps:
        env["GMX5X_CAPTURE_ATOMS"] = str(sp.atoms)
        cmd = bench.wrap_profile(kind, cmd, folder, env)
    meta = dict(system=key, kind=kind, label=label, nsteps=steps, resetstep=0, build=build, device=gpu,
                command=cmd, flags=flags, mdp_sha256=sp.mdp_sha256, tpr_sha256=args.expected,
                env={k:v for k,v in env.items() if k.startswith(("GMX", "OMP_", "CUDA_VISIBLE_", "LD_PRELOAD"))})
    eq.write_json(folder/"command.json",meta)
    check_input(key,args.mdp,args.tpr,args.expected)
    bench.run(cmd,env,folder,"console.txt")
    check_input(key,args.mdp,args.tpr,args.expected)
    for k in list(env):
        if k == "LD_PRELOAD" or k.startswith("GMX5X_"):
            del env[k]
    bench.extract_energy(args.stock,folder,env,sp,steps)
    metrics, energy = eq.audit_outputs(folder,inp,kind,steps)
    eq.check_native_selection(meta,metrics)
    eq.write_json(folder/"measurements.json",metrics)
    return eq.Run(folder,meta,metrics,energy)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--system",required=True,choices=tuple(TPR))
    p.add_argument("--stock",required=True,help="Independent unpatched gmx")
    p.add_argument("--native",required=True,help="Patched V70 gmx")
    p.add_argument("--mdp",type=Path,required=True)
    p.add_argument("--tpr",type=Path,required=True,help="One input for every simulation")
    p.add_argument("--tpr-sha256",help="Pin a regenerated benchmark TPR instead of the archived digest")
    p.add_argument("--out",type=Path,required=True,help="A new directory")
    p.add_argument("--gpu-uuid",help="Select one GPU explicitly on a multi-GPU host")
    args = p.parse_args()
    args.stock,args.native = map(bench.executable,(args.stock,args.native))
    eq.require(args.stock!=args.native, "Supply a separate unmodified stock executable")
    args.tpr,args.mdp = args.tpr.resolve(strict=True),args.mdp.resolve(strict=True)
    args.expected = args.tpr_sha256 or TPR[args.system]
    check_input(args.system,args.mdp,args.tpr,args.expected)
    args.device = "gpu"
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    tempfile.tempdir = str(out)
    inp = read_input(args.system,args.tpr,args.stock,out)
    result = dict(system=args.system,mdp_sha256=eq.sha256(args.mdp),tpr_sha256=args.expected,
                  archived_tpr=args.expected==TPR[args.system],resolved_seed=inp["resolved"]["ld-seed"],
                  scope="short RF diagnostics only",steps={})
    initial = None
    for step in SCHEDULE:
        pair = [execute(args,inp,out,native,step) for native in (False,True)]
        if not step:
            initial = pair
            a,b = [r.meta["build"] for r in pair]
            eq.require(a["lib_sha256"] != b["lib_sha256"],"Stock points to the patched library")
            result["builds"] = [dict(version=v["version"],lib_sha256=v["lib_sha256"]) for v in (a,b)]
            check = eq.initial(*pair)
        else:
            for first, run in zip(initial,pair):
                eq.same_configuration(first,run)
            check = eq.short_pair(*pair)
        if step in (100,101,25000):
            states = [sm.analyze_cpt(args.system,r.path/"md.cpt",args.stock) for r in pair]
            for run,state in zip(pair,states):
                eq.require(state["ok"] and state["natoms"]==eq.SYSTEMS[args.system].atoms and
                           state["step"]==step and abs(state["time_ps"]-step*eq.DT)<.001 and
                           state["v_cm_norm_nm_ps"] is not None and
                           (step!=101 or state["v_cm_norm_nm_ps"]<=1e-6),
                           f"Checkpoint gate failed in {run.path}")
                eq.require(all(abs(state["box_nm"][i]-run.energy["Box-"+axis][-1])<2e-5
                               for i,axis in enumerate("XYZ")), "EDR and checkpoint box disagree")
            check["checkpoints"] = states
        check["native"] = pair[1].metrics["native"]
        result["steps"][step] = check
        print(args.system,step,"PASS",check["native"]["counters"],flush=True)
    result["ok"] = True
    eq.write_json(out/"summary.json",result)
    print("RF smoke checks passed. See",out/"summary.json")


if __name__ == "__main__":
    main()
