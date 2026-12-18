#!/usr/bin/env python3
"""Build and read the small, force-only C03 smoke reference for the three frozen TPRs.

The ordinary validation path always reads the complete dual reference. This
diagnostic covers every atom. Neutral force checks need only the two measured
arrays. LJ/listed forces are needed for 1,156 ions and six close-cutoff records.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import astra_c_oracle as oracle
import verify_equiv as eq

FILE = eq.ROOT / "results/astra_sysC/public/c03-lj-reference.json"
DIGEST = "b9af4bc524ec4750549f7965b2820bbacc09d8da9f2b0fee85c629778f86c3fa"
TPR = {
    "main": "be7cff486d915a9bab5b3d3ca8605f1c6257900d7665b8f03616d7f2afe6f435",
    "v2026.4": "d8fce6914c892cbd639163c6a176e93eb5575d557ee0e2c6d6f661b90ac72a5d",
    "v2025.6": "5534ad2ac499e04203d58b7cfbff12d60eee245932b6612f34b7830a1591ac11",
}
SP = eq.SYSTEMS["C"]


def encode(ref):
    """Keep derived forces only. Never serialize positions or velocities."""
    rows = ref["lj"]
    edges = [{k:edge[k] for k in ("i","j","d2_minus_rc2")} for edge in ref["edges"]]
    ids = list(map(int,ref["ids"]))
    for e in edges:
        ids.extend([int(e["i"]),int(e["j"])])
    eq.require(len(ids)==len(set(ids))==1162, "Unexpected number of listed-force rows")
    data = {k:ref[k] for k in ("sha256","convergence","terms","stock_analytic","mesh")}
    data.update(scope="Initial-state forces only. Columns are zero-based atom index, Fx, Fy, Fz in kJ/(mol nm).",
                system="C",mdp_sha256=SP.mdp_sha256,tpr_sha256=TPR,edges=edges,
                vir=ref["vir"].tolist(),
                lj_bond_angle=[[i,*rows[i].tolist()] for i in sorted(ids)])
    content=json.dumps(data,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n"
    eq.require(all(x not in content for x in ("GPU-","uuid","/home/","/workspace/","hostname")),
               "Nonportable record")
    return content.encode("ascii")


def read(tpr_sha256):
    eq.require(tpr_sha256 in TPR.values() and eq.sha256(FILE)==DIGEST, "Unrecognized C03 TPR or reference")
    d=eq.read_json(FILE)
    eq.require(d["system"]=="C" and d["tpr_sha256"]==TPR and d["mdp_sha256"]==SP.mdp_sha256 and
               eq.sha256(oracle.FILES["forces"])==d["sha256"]["forces"],"Wrong electrostatic reference")
    ions=np.loadtxt(oracle.FILES["forces"],skiprows=1)
    lj=np.array(d["lj_bond_angle"],dtype=np.float64)
    eq.require(lj.shape==(1162,4) and ions.shape==(1156,5) and np.isfinite(lj).all()
               and np.isfinite(ions).all() and np.all(np.abs(ions[:,1])==1) and ions[:,1].sum()==0,
               "Invalid force tables")
    ids=ions[:,0].astype(np.int64)
    extra=np.array([[int(e["i"]),int(e["j"])] for e in d["edges"]],dtype=np.int64)
    eq.require(extra.shape==(3,2) and np.all(ids==ions[:,0]) and np.all(np.diff(ids)>0)
               and np.array_equal(lj[:,0],np.sort(np.concatenate([ids,extra.ravel()])))
               and np.all(np.diff(lj[:,0])>0) and lj[0,0]>=0 and lj[-1,0]<SP.atoms,
               "Invalid charge or edge mapping")
    # Poison unneeded rows. A future access to them must not silently use zero.
    complete=np.full((SP.atoms,3),np.nan)
    complete[lj[:,0].astype(np.int64)]=lj[:,1:]
    meta={k:d[k] for k in ("sha256","convergence","terms","stock_analytic","mesh","edges")}
    return dict(**meta,ids=ids,lj=complete,force=ions[:,2:],vir=np.asarray(d["vir"],dtype=np.float64))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-full",action="store_true",
                   help="Check compact file against the complete private reference or recreate it if absent")
    a=p.parse_args()
    if a.from_full:
        import hashlib
        data=encode(oracle.read_reference(SP,eq.require,eq.sha256))
        eq.require(hashlib.sha256(data).hexdigest()==DIGEST,"Full and public references differ")
        if not FILE.exists():
            with FILE.open("xb") as f:
                f.write(data)
        eq.require(FILE.read_bytes()==data,"Inconsistent existing file")
    ref=read(TPR["main"])
    print(FILE.name,eq.sha256(FILE),len(ref["ids"]),"ions",len(ref["edges"]),"cutoff pairs")
