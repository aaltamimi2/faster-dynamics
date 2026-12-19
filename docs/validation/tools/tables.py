"""Read summary evidence kept separate from the A/B/C sample time series."""
import csv
import json
import numpy as np
from evidence import ROOT, save, check

R = ROOT / "results"


def screen():
    path = R / "public_val_s5_20261219"
    d = json.loads((path/"summary.json").read_text())
    trials = {r["run_id"]: r for k in ("v713_archive","v714_root") for r in d[k]["runs"]}
    same = d["v714_root"]["input_identity_vs_v713_failed_receipts"]
    check(len(trials)==20 and len(same)==3 and all(all(x.values()) for x in same.values()),"S5 records")
    rows = []
    with (path/"runs.tsv").open() as f:
        for src in csv.DictReader(f,delimiter="\t"):
            key = src["run_id"]
            run = trials[key]
            t = run["thermo"]
            drift = float(src["drift_kJ/mol/ns/atom"])
            check(drift==t["conserved_drift_kJmol_per_ns_per_atom"] and
                  int(src["ns"])==run["total_ns"] and not t["nonfinite_values"] and
                  src["receipt_sha16"]==run["receipt_sha256"][:16], key)
            note = "matched" if key in same else "smoke" if "SURF2138" in key else "none"
            rows.append(dict(surf=key.split("_")[1], build=src["root"].replace("v71","V71."),
                             beads=run["log"]["native_active"]["n"], ns=src["ns"], frames=t["nframes"],
                             temperature_K=src["T_mean"], pressure_bar=src["P_mean"],
                             density_kg_m3=t["density"]["mean"], ols_per_bead=f"{drift:.6f}",
                             log_ns_day=src["ns_day_log"], prior_overflow=note, receipt=src["receipt_sha16"]))
    check(len(set(x["surf"] for x in rows))==20 and sum(int(x["ns"]) for x in rows)==12350,"coverage")
    rows.sort(key=lambda x:float(x["ols_per_bead"]))
    save("screen.csv",rows)
    return rows


def control():
    d = json.loads((R/"astra_s2/public/v72d_slim_a_20261218/v72d-slim-p9.json").read_text())
    rows = []
    def item(th,role,name,num,speed=""):
        temp = th["means"]["Temperature"]
        inc = th["means"]["conserved_drift_per_bead_ns"]
        ols = th["conserved_drift_kj_mol_ns_bead"]
        return dict(arm=name, pair=num, ns_day=speed, temperature_K=temp[role],
                    conserved_ols_per_bead=ols[role], mean_increment_per_bead=inc[role],
                    increment_limit_vs_dynamic=inc["limit"] if role=="candidate" else "",
                    temperature_limit_vs_dynamic=temp["limit"] if role=="candidate" else "")
    ratios = []
    for i,pair in enumerate(d["dynamic"]):
        t = pair["thermo"]
        values = []
        for role,name in [("stock","Dynamic stock"),("candidate","V72D-slim")]:
            speed = d["timing"]["arms"][role]["ns_day"]["values"][i]
            values.append(speed)
            rows.append(item(t,role,name,i+1,speed))
        ratios.append(values[1]/values[0])
        check(not t["means"]["Temperature"]["ok"] and not t["means"]["conserved_drift_per_bead_ns"]["ok"],
              "unexpected verdict")
    check(abs(np.median(ratios)-10.89214602643523)<1e-8,"paired speedup")
    static = [item(r["thermo"],"stock","Static stock","shared") for r in d["static"]["comparisons"]]
    check(all(x==static[0] for x in static) and len(static)==6,"shared static reference")
    rows.append(static[0])
    save("bilayer-control.csv",rows)
    return rows


if __name__=="__main__":
    screen()
    control()

