"""Read-only check for the deposited A1 and the proposed production A2.
Only tests GRO geometry and ordered site names. It cannot validate a TPR or an engine.
"""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

SITES = {
    "XCER": "COH OH1 AM2 T1A C2A C3A C4A C1B C2B C3B C4B C5B C6B".split(),
    "CHOL": "ROH R1 R2 R3 R4 R5 R6 C1 C2".split(),
    "LGA": "COOH C1A C2A C3A C4A C5A C6A".split(),
    "W": ["W"],
}


def number(x):
    if not math.isfinite(x):
        raise ValueError("Nonfinite input")
    return x


def inspect_box(path, role, outer=None):
    raw = path.read_bytes()
    lines = raw.decode("utf-8").splitlines()
    count = int(lines[1])
    if count != len(lines)-3 or count < 1:
        raise ValueError("Expected one complete GRO frame")
    dims = [number(float(x)) for x in lines[-1].split()]
    if len(dims) not in (3,9) or any(x<=0 for x in dims[:3]):
        raise ValueError("Unexpected cell")
    box = np.array(dims[:3])
    failures = []
    diagonal = not any(dims[3:])
    if not diagonal:
        failures.append("Non-orthorhombic cell")
    mol, sites = Counter(), Counter()
    atoms, coords, vels, names = [], [], [], []
    for line in lines[2:-1]:
        key = (line[:5],line[5:10].strip())
        name = line[10:15].strip()
        # GRO atom fields end at column 20, and decimal spacing encodes precision.
        width = line.index(".",line.index(".",20)+1)-line.index(".",20)
        fields = line[20:].rstrip()
        if len(fields) not in (3*width,6*width):
            raise ValueError("Unsupported coordinate format")
        values = [number(float(fields[k:k+width])) for k in range(0,len(fields),width)]
        coords.append(values[:3])
        if len(values)==6:
            vels.append(values[3:])
        atoms.append(key)
        names.append(name)
        sites[key[1]]+=1
    for (_, res), group in itertools.groupby(zip(atoms,names),key=lambda x:x[0]):
        seq = [v for _,v in group]
        mol[res]+=1
        if SITES.get(res)!=seq and "Residue or bead order differs" not in failures:
            failures.append("Residue or bead order differs")
    if len(vels) not in (0,count):
        failures.append("Incomplete velocities")
    scale = 1 if role=="A1" else 2
    expected = {name:(2475 if name=="W" else 96)*scale for name in SITES}
    if count!=5259*scale or dict(mol)!=expected:
        failures.append("Composition differs from exact tile")
    out=dict(role=role, sites=count, box_entries_nm=dims, residues=dict(mol),
             site_counts=dict(sites), sha256=hashlib.sha256(raw).hexdigest(),
             has_all_velocities=len(vels)==count, flags=failures,
             scope="GRO only. Production identity, force field, leaflet counts, equilibration and dispatch unverified.")
    if diagonal:
        out["projected_area_nm2"]=round(float(box[0]*box[1]),6)
        ratios=box[:2]/box[1::-1]
        out["xy_ratio"]=float(ratios[0])
        if outer is not None:
            if number(outer)<=0:
                raise ValueError("Outer radius must be positive")
            cells=[int(1.05*x/outer) for x in box]
            out["example_grid_for_one_cell_per_radius"]=cells
            out["example_eight_bit_key_possible"]=min(cells)>0 and math.prod(cells)<=256
        if role=="A2":
            # This detects literal copying, not thermal independence. Use only as a warning.
            xyz=np.array(coords)%box
            lipid=np.array([a[1]!="W" for a in atoms])
            if lipid.any():
                xyz=xyz[lipid]
                tree=cKDTree(xyz,boxsize=box)
                ids=np.flatnonzero(lipid)
                for j,axis in enumerate("xy"):
                    delta=np.zeros(3)
                    delta[j]=box[j]/2
                    dist,near=tree.query((xyz+delta)%box)
                    copied=[(i,ids[k]) for i,k,d in zip(ids,near,dist)
                            if d<=.005 and i!=ids[k] and atoms[i][1]==atoms[ids[k]][1]
                            and names[i]==names[ids[k]]]
                    frac=len(copied)/len(ids)
                    out["half_"+axis+"_same_site_fraction_within_0.005nm"]=round(frac,6)
                    if frac>.9:
                        failures.append("Near-exact duplicated coordinates along "+axis)
                    if copied and len(vels)==count:
                        eq=sum(vels[a]==vels[b] for a,b in copied)
                        out["half_"+axis+"_exact_velocity_matches"]=eq
    out["slim_particle_limit_obeyed"]=count<=8192
    out["result"]="REVIEW" if failures else "GRO_COUNTS_AND_NAMES_MATCH"
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("gro",type=Path)
    p.add_argument("--role",choices=["A1","A2"],required=True)
    p.add_argument("--outer-nm",type=float,help="optional illustrative grid using a logged radius")
    args=p.parse_args()
    report=inspect_box(args.gro,args.role,args.outer_nm)
    print(json.dumps(report,indent=2))
    return 2 if report["flags"] else 0


if __name__=="__main__":
    raise SystemExit(main())

