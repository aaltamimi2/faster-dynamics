#!/usr/bin/env python3
"""Compare three measured fixed-mesh force captures to the same frozen continuum reference."""
import json
import numpy as np
import astra_c_oracle as oracle
from astra_c_sweep import TREE, VERSIONS
import verify_equiv as eq

def controls():
    sp=eq.SYSTEMS["C"]
    o=oracle.read_reference(sp, eq.require, eq.sha256)
    ids=o["ids"]
    neutral=np.ones(sp.atoms,dtype=bool)
    neutral[ids]=False
    report={"scope":"stock-only step-0 numerical controls", "reference":o["sha256"], "stock":{}}
    for v in VERSIONS:
        base=TREE/v/"C"
        folder=base/"stock-probe/step0"
        metadata=eq.read_json(folder/"run.json")
        inp=eq.read_json(base/"input/input.json")
        eq.require(metadata["tpr_sha256"]==inp["tpr_sha256"] and metadata["mdp_sha256"]==sp.mdp_sha256
                   and metadata["build"]==inp["stock"] and metadata["nsteps"]==0 and
                   metadata["flags"]["tunepme"] is False and metadata["flags"]["pme"]=="gpu",
                   "Incorrect stock control")
        for artifact in ("energy.xvg","forces.f32","md.log"):
            eq.require(metadata["sha256"][artifact]==eq.sha256(folder/artifact),"Mismatched control")
        f=np.fromfile(folder/"forces.f32","<f4").astype(float).reshape(sp.atoms,3)
        e=eq.series(folder/"energy.xvg",sp,0)
        coul=f[ids]-o["lj"][ids]
        delta=f-o["lj"]
        exceed=np.flatnonzero(neutral & np.any(np.abs(delta)>.01+2.e-4*np.abs(f),axis=1))
        vir=np.array([e[k][0] for k in oracle.VIR]).reshape(3,3)
        neutral_delta=delta[neutral]
        charges={oracle.SR:float(e[oracle.SR][0]),oracle.REC:float(e[oracle.REC][0])}
        charges[oracle.TOTAL]=sum(charges.values())
        details=dict(tpr_sha256=inp["tpr_sha256"],lib_sha256=inp["stock"]["lib_sha256"],
                     charged_elec=oracle.force_metrics(coul,o["force"]),
                     neutral=oracle.force_metrics(f[neutral],o["lj"][neutral]),
                     neutral_exceedances=[dict(id=int(i),delta=delta[i].tolist()) for i in exceed],
                     virial_rel_l2=float(np.linalg.norm(vir-o["vir"])/np.linalg.norm(o["vir"])),
                     virial_delta=(vir-o["vir"]).tolist(),
                     coul_shifted=charges,coul_minus_continuum={k:x-o["terms"][k] for k,x in charges.items()})
        report["stock"][v]=details
    return report

if __name__=="__main__":
    report=controls()
    path=oracle.REF/"stock_controls.json"
    if path.exists():
        eq.require(eq.read_json(path)==report,"Changed stock reference or evaluation")
    else:
        eq.write_json(path,report)
    for version,row in report["stock"].items():
        print(version,row["charged_elec"]["rms_atom"],row["coul_minus_continuum"]["Coul_tot"],
              [(e["id"],max(map(abs,e["delta"]))) for e in row["neutral_exceedances"]])
