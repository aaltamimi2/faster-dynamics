#!/usr/bin/env python3
"""Verify and publish end-state sparse energy checks from the independent FP64 code."""
import argparse
from pathlib import Path
import re
import subprocess
import sys
import os

import astra_c_evidence as evidence
import astra_c_public as public
import verify_equiv as eq


def verify(label,steps,launch):
    eq.require(re.fullmatch(r"c[0-9][a-zA-Z0-9_-]{0,32}",label) and steps in (1000000,2500000),
               "Invalid ensemble")
    base=evidence.BASE / (label+"-"+str(steps))
    folder=base/"thermo"
    inp=evidence.input_state()
    run=evidence.checked_run(folder,"thermo",steps,inp["tpr_sha256"])
    eq.require(bool(run["flags"].get("native")),"Only compare sparse Ewald ensembles")
    scorer=eq.ROOT/"src/opus_ewald_score.py"
    out=base/"charged-rescore.json"
    md=eq.BENCH/eq.SYSTEMS["C"].directory
    xvg=folder/"energy.xvg"
    cpt=folder/"md.cpt"
    if launch:
        eq.require(eq.ROOT==Path("/workspace/gmx5x-lab"),"Run only on the assigned host")
        eq.require(eq.sha256(cpt)==run["sha256"]["md.cpt"],"Incorrect checkpoint")
        if not out.exists():
            subprocess.run([sys.executable,"-B",scorer,"--gmx",inp["stock"]["gmx"],"--state",
                            md/"prod.gro",cpt,"--xvg",xvg,"--out",out],cwd=eq.ROOT,
                           env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1"),check=True)
        eq.require(eq.sha256(cpt)==run["sha256"]["md.cpt"],"Checkpoint modified")
    report=eq.read_json(out)
    bound=report["inputs"]
    eq.require(bound["mdp_sha256"]==evidence.MDP and bound["top_sha256"]==eq.sha256(md/"system.top") and
               bound["xvg_sha256"]==eq.sha256(xvg)==run["sha256"]["energy.xvg"] and
               report["tol_model"]==0.05 and report["ok"],"Unexpected reference data")
    series=eq.series(xvg,eq.SYSTEMS["C"],steps)
    frames=report["frames"]
    eq.require([f["step"] for f in frames]==[0,steps] and frames[1]["precision"]=="cpt (full)"
               and frames[1]["source"].endswith("/"+base.name+"/thermo/md.cpt")
               and Path(frames[0]["source"]).name=="prod.gro","Different electrostatics states")
    fields=("precision","time_ps","step","exact","E_shift","model_total","reported_SR","reported_recip",
            "reported_total","d_total_vs_exact_shifted","d_total_vs_model","d_SR","d_recip","box_nm","ok_model")
    for i,fr in zip((0,-1),frames):
        eq.require(fr["time_ps"]==eq.DT*fr["step"] and fr["ok_model"] and
                   abs(fr["reported_SR"]-series["Coulomb (SR)"][i])<1e-6 and
                   abs(fr["reported_recip"]-series["Coul. recip."][i])<1e-6 and
                   all(abs(fr["box_nm"][d]-series["Box-"+axis][i])<1e-5 for d,axis in enumerate("XYZ")),
                   "Different EDR row")
        # The scorer writes exact before the potential shift and model_total after it.
        total=fr["reported_SR"]+fr["reported_recip"]
        eq.require(abs(total-fr["reported_total"])<1e-8 and
                   abs(total-fr["exact"]-fr["E_shift"]-fr["d_total_vs_exact_shifted"])<1e-8 and
                   abs(total-fr["model_total"]-fr["d_total_vs_model"])<1e-8 and
                   abs(fr["d_total_vs_model"])<=report["tol_model"],"Inconsistent energy residuals")
    return dict(scope="Electrostatic energy at two saved states. No force or ensemble inference.",
                label=label,steps=steps,mdp_sha256=evidence.MDP,tpr_sha256=run["tpr_sha256"],
                lib_sha256=run["build"]["lib_sha256"],checkpoint_sha256=run["sha256"]["md.cpt"],
                energy_sha256=bound["xvg_sha256"],top_sha256=bound["top_sha256"],
                scorer_sha256=eq.sha256(scorer),score_sha256=eq.sha256(out),
                conventions=report["conventions"],tol_model=report["tol_model"],
                frames=[{k:f[k] for k in fields} for f in frames])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("label")
    p.add_argument("--steps",type=int,choices=(1000000,2500000),default=1000000)
    p.add_argument("--launch",action="store_true")
    a=p.parse_args()
    public.save(f"{a.label}-{a.steps}-charged.json",verify(a.label,a.steps,a.launch))
