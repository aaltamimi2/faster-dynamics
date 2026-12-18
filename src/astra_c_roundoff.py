#!/usr/bin/env python3
"""Same-binary control for comparing gather changes under non-deterministic force reductions."""
from pathlib import Path
import numpy as np
import astra_c_evidence as evidence
import astra_c_public as public
import astra_c_gate as gate
import neon_struct_metrics as sm
import verify_equiv as eq


def norms(a,b):
    x,y=np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    eq.require(x.shape==y.shape and x.ndim==2 and x.shape[1]==3,"Unexpected vector shape")
    d=x-y
    return dict(n=len(d),changed_components=int(np.count_nonzero(d)),max_abs=float(np.max(np.abs(d))),
                rms_atom=float(np.linalg.norm(d)/np.sqrt(len(d))),
                rel_l2=float(np.linalg.norm(d)/np.linalg.norm(x)))


def compare():
    base=evidence.BASE
    inputs=evidence.input_state()
    names=("c03p10","c02p10","c03same4")
    charges=np.loadtxt(public.TREE/"reference/charges.tsv",skiprows=1)
    charged=charges[:,0].astype(int)
    eq.require(len(charged)==1156 and len(set(charged))==len(charged),"Unexpected charge mapping")
    n=eq.SYSTEMS["C"].atoms
    noncharged=np.ones(n,dtype=bool)
    noncharged[charged]=False
    groups=dict(all=np.arange(n),ions=charged,neutral=noncharged)
    comparisons={key:{} for key in names[1:]}
    for mode in ("step0","step1","step5","step10","short","stopcm","outputs"):
        kind="short" if mode=="stopcm" else mode
        suffix="-postcm" if mode=="stopcm" else ""
        runs=[eq.load_run(base/(name+suffix)/kind,kind) for name in names]
        eq.same_configuration(runs[0],runs[2])
        ref=runs[0]
        for run in runs[1:]:
            eq.compatible(ref,run)
            eq.require(ref.meta["flags"]==run.meta["flags"] and
                       ref.metrics["native"]["config"]==run.metrics["native"]["config"],"Different offload")
        if mode=="step0":
            vectors=[eq.force_array(r.path,eq.SYSTEMS["C"]) for r in runs]
        else:
            states=[sm.read_cpt_via_gmx(r.path/"md.cpt",inputs["stock"]["gmx"]) for r in runs]
            eq.require(all(s["step"]==ref.meta["nsteps"] for s in states),"Mismatched checkpoint")
        for i,name in enumerate(names[1:],1):
            target=runs[i]
            row=dict(steps=ref.meta["nsteps"],edr_same_values=all(
                np.array_equal(ref.energy[k],target.energy[k]) for k in ref.energy))
            if mode=="step0":
                row["forces"]={k:norms(vectors[0][ids],vectors[i][ids]) for k,ids in groups.items()}
            else:
                a,b=states[0],states[i]
                la,lb=np.diag(a["box"]),np.diag(b["box"])
                u=a["x"]/la-b["x"]/lb
                dx=(u-np.rint(u))*la
                row["rms_position_nm"]=float(np.linalg.norm(dx)/np.sqrt(n))
                row["velocity"]=norms(a["v"],b["v"])
                row["max_box_error_nm"]=float(np.max(np.abs(la-lb)))
            comparisons[name][mode]=row
    return dict(scope="Roundoff diagnostics. Cached gather was checked separately on individual charged records.",
                reference=names[0],same_binary=names[2],previous=names[1],comparisons=comparisons,
                mdp_sha256=ref.meta["mdp_sha256"],tpr_sha256=ref.meta["tpr_sha256"],
                libraries={k:r.meta["build"]["lib_sha256"] for k,r in zip(names,runs)})


if __name__=="__main__":
    eq.require(eq.ROOT==Path("/workspace/gmx5x-lab"),"Read full checkpoints on the allowed CUDA host")
    result=compare()
    for name,d in result["comparisons"].items():
        print(name,d["step0"]["forces"]["all"],d["short"]["rms_position_nm"])
    gate.save(evidence.BASE/"c03p10"/"roundoff.json",result,True)
    public.save("c03-roundoff.json",result)
