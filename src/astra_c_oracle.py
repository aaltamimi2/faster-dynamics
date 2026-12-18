"""System C only. Report mesh and continuum errors side by side on one TPR.

The FP64 reference is never an input to the MD engine. The charged-particle
error includes any LJ and bonded rounding on those atoms. No fitted offsets,
per-particle exemptions or force rescaling are used.
"""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REF = RESULTS / "astra_sysC/reference"
VIR = ["Vir-" + i + j for i in "XYZ" for j in "XYZ"]
SR, REC, TOTAL = "Coulomb (SR)", "Coul. recip.", "Coul_tot"
FILES = {
    "lj": REF / "lj_bond_angle.f64.float_images",
    "listed": REF / "lj_bond_angle.tsv",
    "edges": REF / "lj_bond_angle.f64.float_images.edges.tsv",
    "charged": REF / "charges.tsv",
    "ewald": RESULTS / "opus_sysC_ewald_ref.json",
    "forces": RESULTS / "opus_sysC/coul_forces_exact.tsv",
    "mesh": RESULTS / "neon_sysC_pme_control_20261217.json",
}


def read_reference(sp, require, sha256):
    manifest = json.loads((REF/"dual_reference.json").read_text())
    require(manifest == {name:sha256(path) for name,path in FILES.items()},
            "System C oracle records have changed")
    pme = json.loads(FILES["mesh"].read_text())
    data = json.loads(FILES["ewald"].read_text())
    inputs = data["inputs"]
    eq = data["exact"]
    conv = eq["convergence_between_splittings"]
    require(inputs["mdp_sha256"] == sp.mdp_sha256 and inputs["N"] == sp.atoms and
            inputs["M"] == inputs["sum_q2"] == 1156 and inputs["sum_q"] == 0 and
            inputs["n_charged_excl_pairs"] == 0 and inputs["gro_top_name_mismatches"]==0 and
            inputs["gro_sha256"] == sha256(ROOT/"benchmarks"/sp.directory/sp.gro) and
            inputs["top_sha256"] == sha256(ROOT/"benchmarks"/sp.directory/"system.top"),
            "Oracle benchmark, topology or charge mismatch")
    require(len(eq["settings"])>=2 and abs(conv["dE"])<1.e-4 and conv["dF_rel_rms"]<1.e-6 and
            conv["dVir_abs_max"]<1.e-3, "Unconverged Ewald reference")
    require(data["force_files"]["exact"]["tsv_sha256"]==manifest["forces"],
            "Force file differs from the Ewald reference")
    ions = np.loadtxt(FILES["charged"],skiprows=1)
    force = np.loadtxt(FILES["forces"],skiprows=1)
    ids = ions[:,0].astype(int)
    require(force.shape==(inputs["M"],5) and np.isfinite(force).all() and
            np.array_equal(ions[:,:2],force[:,:2]) and np.array_equal(ids, data["charged_orig_index"]) and
            np.all(np.diff(ids)>0) and ids[0]>=0 and ids[-1]<sp.atoms,
            "Unordered or inconsistent charged atom table")
    lj = np.fromfile(FILES["lj"],"<f8").reshape(-1,3)
    require(lj.shape==(sp.atoms,3) and np.isfinite(lj).all(), "Incomplete listed-force reference")
    with FILES["listed"].open() as f:
        row, = [r for r in csv.DictReader(f,delimiter="\t") if r["mode"]=="float_images"]
    with FILES["edges"].open() as f:
        edges = list(csv.DictReader(f,delimiter="\t"))
    require(len(edges)==int(row["near_rc2"]) and int(row["pairs"])>0, "Missing cutoff diagnostics")
    vir = np.array([float(row[k]) for k in VIR]).reshape(3,3)+np.array(eq["virial_tensor"])
    stock = data["stock_convention"]
    total = eq["E_total"] + stock["SR_shift_term"]
    # The native energy writer reports the complementary reciprocal term so
    # the sum includes the original potential shift exactly once. The
    # beta-split tail beyond rc is recorded independently below.
    terms = {SR:stock["Coulomb_SR_pred"], REC:total-stock["Coulomb_SR_pred"], TOTAL:total}
    require(np.isfinite(vir).all() and np.isfinite(list(terms.values())).all(), "Nonfinite oracle")
    return dict(ids=ids, lj=lj, force=force[:,2:], vir=vir, terms=terms,
                stock_analytic=stock["Coul_recip_exact_beta"], convergence=conv, sha256=manifest,
                mesh=pme["comparisons"]["pme144_bisect_vs_pme192"], edges=edges)


def force_metrics(test, ref):
    d = test-ref
    a = np.abs(d)
    bound = .01+2.e-4*np.abs(ref)
    i,k = np.unravel_index(np.argmax(a/bound),a.shape)
    norms = np.linalg.norm(d,axis=1)
    return dict(rel_l2=float(np.linalg.norm(d)/np.linalg.norm(ref)),
                rms_atom=float(np.sqrt(np.mean(norms**2))), max_atom=float(norms.max()),
                max_component=float(a.max()), worst_index=int(i), worst_axis="xyz"[k],
                worst_over_component_limit=float((a/bound).max()), mean_xyz=d.mean(axis=0).tolist())


def charged_peak_check(metrics):
    """Apply the registered absolute peak limit to the stored three-axis error."""
    value=float(metrics["max_component"])
    return dict(value=value,limit=.01,ok=bool(0. <= value <= .01))


def evaluate(o, stock, cand, stock_energy, cand_energy):
    checks, failures = {}, []
    def check(label,value,limit):
        ok = bool(value<=limit)
        checks[label] = dict(value=float(value),limit=float(limit),ok=ok)
        if not ok:
            failures.append(label)
    ions = o["ids"]
    neutral = np.ones(len(stock),dtype=bool)
    neutral[ions] = False
    ref = o["force"]
    a, b = (f[ions]-o["lj"][ions] for f in (stock,cand))
    neutral_err = force_metrics(cand[neutral],stock[neutral])
    neutral_err["worst_orig_id"] = int(np.flatnonzero(neutral)[neutral_err["worst_index"]])
    check("neutral_rel_l2",neutral_err["rel_l2"],5e-5)
    check("neutral_rms_atom",neutral_err["rms_atom"],5e-4)
    check("neutral_components",neutral_err["worst_over_component_limit"],1.)
    check("neutral_max_atom",neutral_err["max_atom"],max(.005,.001*np.linalg.norm(stock[neutral],axis=1).max()))
    f_a, f_b = force_metrics(a,ref), force_metrics(b,ref)
    check("charged_electrostatic_rel_l2",f_b["rel_l2"],1e-4)
    check("charged_electrostatic_rms_atom",f_b["rms_atom"],.002)
    # The original schema already records max_component in full precision.
    # Keep successful receipts reproducible and include the bound on failure.
    peak=charged_peak_check(f_b)
    if not peak["ok"]:
        failures.append("charged_electrostatic_max_component")
        checks[failures[-1]]=peak
    check("charged_vs_mesh_error",f_b["rms_atom"],.05*f_a["rms_atom"])
    energies = {}
    for key,oracle in o["terms"].items():
        def value(energy):
            return float(energy[SR][0]+energy[REC][0] if key==TOTAL else energy[key][0])
        x,y = value(stock_energy),value(cand_energy)
        energies[key] = {"oracle":oracle,"stock":x,"candidate":y,"stock_minus_oracle":x-oracle,
                         "candidate_minus_stock":y-x,"candidate_minus_oracle":y-oracle}
        check(key+"_oracle",abs(y-oracle),.005+2e-5*abs(oracle))
        if key != SR:
            check(key+"_vs_mesh_error",abs(y-oracle),.05*abs(x-oracle))
    vref = o["vir"]
    norm = np.linalg.norm(vref)
    va,vb = [np.array([float(e[k][0]) for k in VIR]).reshape(3,3) for e in (stock_energy,cand_energy)]
    check("virial_oracle_rel_l2",np.linalg.norm(vb-vref)/norm,1e-4)
    check("virial_symmetry",np.max(np.abs(vb-vb.T)),2e-5*norm)
    for k,x,y in zip(VIR,vref.ravel(),vb.ravel()):
        check(k+"_oracle",abs(y-x),max(.1+5e-5*abs(x),2e-5*norm if k[-1]!=k[-2] else 0.))
    edge_data=[]
    for edge in o["edges"]:
        i,j = int(edge["i"]),int(edge["j"])
        edge_data.append(dict(edge=edge, stock_minus_reference=(stock[[i,j]]-o["lj"][[i,j]]).tolist(),
                              candidate_minus_stock=(cand[[i,j]]-stock[[i,j]]).tolist()))
    return dict(ok=not failures, failures=failures, checks=checks, hashes=o["sha256"],
                convergence=o["convergence"], mesh_144_minus_192=o["mesh"], charged_atoms=len(ions),
                beta_reciprocal_including_real_tail=o["stock_analytic"], energies=energies,
                neutral=neutral_err, charged_stock_minus_oracle=f_a, charged_candidate_minus_oracle=f_b,
                charged_candidate_minus_stock=force_metrics(b,a), cutoff_edges=edge_data,
                virial=dict(oracle=vref.tolist(),candidate_minus_stock=(vb-va).tolist(),
                            stock_minus_oracle=(va-vref).tolist(),candidate_minus_oracle=(vb-vref).tolist()))
