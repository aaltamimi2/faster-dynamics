"""Public timing, early matched windows and late structure estimates for the pilot figures."""

import csv
from dataclasses import dataclass
import json
from math import isclose, isfinite
from statistics import mean

from evidence import ROOT, check, verify_manifest
from measurements import long_rates, LONG
import stock_screen

PURE = ROOT / "results/public_val_s5_20261219"
BINARY = ROOT / "results/astra_s2/public/binary2_pilot_20261219"
STOCK = ROOT / "results/public_binary2_stock_20261219"
MIXES = {"SURF1345 / SURF1369": "SP2B_SURF1345__SURF1369_v1", "DTAB / SDS": "SP2B_DTAB__SDS_v1"}
STRUCTURE = ("L_eq_final_nm", "N_agg_mean", "N_agg_max", "Rg_nm", "X_A_agg", "f_monomer", "n_clusters")


@dataclass(frozen=True)
class Observation:
    name: str
    build: str
    ns: int
    end: int
    stock: float
    patch: float
    ratio: float
    failed: frozenset
    # Values are signed, patch minus stock. Percentages use |stock| as denominator.
    dt: float
    dp: float
    rho: float
    pot: float
    lj: float
    bond: float
    angle: float
    drift: float
    box: float
    prior: float
    rel_box: float
    prior_abort: str = "none"
    structure: dict | None = None
    coulomb: float | None = None

    @property
    def short(self):
        return {"SURF1345 / SURF1369": "1345 / 1369", "DTAB / SDS": "DTAB / SDS"}.get(
            self.name, self.name
        )


def table(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", strict=True))


def physics():
    verify_manifest(LONG)
    a = json.loads((LONG / "score_long_A.json").read_text())["comparisons"]
    rows = table(LONG / "rows_A.tsv")
    for arm, fails in (("v713_p4", {"BoxX", "BoxZ", "ULJ"}), ("v713_p8", {"Angle", "SCG", "ULJ"})):
        check(
            a[arm]["verdict"] == "FAIL"
            and set(a[arm]["fails"])
            == fails
            == {
                row["observable"]
                for row in rows
                if row["candidate"] == arm and row["family"] == "primary" and row["category"] == "FAIL"
            },
            "long bilayer verdict",
        )
    b = json.loads((LONG / "score_long_B_PRELIMINARY_no_stock_static.json").read_text())["comparisons"][
        "v713_p10"
    ]
    check(
        len(b["gated"]) == 15
        and not b["fails"]
        and all(b["categories"][k] == "PASS" for k in b["gated"])
        and sum(v == "INCONCLUSIVE" for v in b["screened"].values()) == 6,
        "preliminary B verdict",
    )
    return long_rates()


def differences(series):
    for name, (stock, patch, delta, pct) in series.items():
        check(
            all(isfinite(v) for v in (stock, patch, delta, pct))
            and isclose(patch - stock, delta, rel_tol=1e-8, abs_tol=1e-8)
            and isclose(pct, 100 * delta / abs(stock), rel_tol=1e-8, abs_tol=1e-8),
            name,
        )
    return dict(
        dt=series["Temperature"][2],
        dp=series["Pressure"][2],
        rho=series["Density"][3],
        pot=series["Potential"][3],
        lj=series["LJ (SR)"][3],
        bond=series["Bond"][3],
        angle=series["G96Angle" if "G96Angle" in series else "Angle"][3],
    )


def pure(screen, path=stock_screen.DEFAULT):
    verify_manifest(PURE)
    raw = json.loads((PURE / "summary.json").read_text())
    original = {x["run_id"]: x for g in ("v713_archive", "v714_root") for x in raw[g]["runs"]}
    runs = table(PURE / "runs.tsv")
    rows, controls = screen
    if controls is None:
        controls = stock_screen.read(path, rows)
    packet = stock_screen.packet(path)
    systems = {v["run_id"]: v for v in json.loads(packet["summary.json"])["systems"]}
    check(
        len(runs) == len(systems) == len(original) == 20
        and systems.keys() == original.keys() == {x["run_id"] for x in runs},
        "pure input set",
    )
    data = []
    for r in runs:
        key = r["run_id"]
        code = key.split("_")[1]
        obs = original[key]
        old = obs["thermo"]
        control = controls[code]
        item = systems[key]
        box, prior, relative = (float(r[k]) for k in ("box_mean_nm", "L_eq_nm", "box_rel"))
        check(
            old["box_x"]["mean"] == box
            and old["L_eq_nm"] == prior
            and old["box_mean_rel_to_L_eq"] == relative
            and abs((box / prior - 1) - relative) < 1e-6
            and abs(relative) <= 0.000153,
            "pure box",
        )
        check(
            obs["engine_label"] == r["label"] == item["engine_label"]
            and obs["total_ns"] == int(r["ns"])
            and obs["ns_day_log"] == float(r["ns_day_log"])
            and int(r["nonfinite"]) == old["nonfinite_values"] == 0
            and float(r["drift_kJ/mol/ns/atom"])
            == old["conserved_drift_kJmol_per_ns_per_atom"]
            == float(rows[code]["ols_per_bead"]),
            "pure receipts",
        )
        failed = frozenset("Bond" if "Bond" in x else "Angle" for x in item["failed_at_final_lyra"])
        check(bool(failed) != control.stable, "stabilization flags")
        series = {
            v["term"]: (v["stock_mean"], v["patched_mean"], v["delta"], v["rel_pct"])
            for v in item["terms"]
            if v["term"]
            in ("Temperature", "Pressure", "Density", "Potential", "LJ (SR)", "Bond", "Angle")
        }
        data.append(
            Observation(
                code,
                rows[code]["build"],
                int(r["ns"]),
                control.end,
                control.stock,
                float(rows[code]["log_ns_day"]) / 1000,
                control.ratio,
                failed,
                **differences(series),
                drift=float(rows[code]["ols_per_bead"]),
                box=box,
                prior=prior,
                rel_box=100 * relative,
                prior_abort=rows[code]["prior_overflow"]
            )
        )
    check(
        sum(v.ns for v in data) == 12350
        and sum(v.end for v in data) == 335
        and sum(bool(v.failed) for v in data) == 9
        and sum(v.prior_abort != "none" for v in data) == 4,
        "20-system totals",
    )
    return sorted(data, key=lambda r: (r.build, r.name))


def mixtures():
    for source in (BINARY, STOCK):
        verify_manifest(source)
    before = json.loads((BINARY / "summary.json").read_text())
    check(
        before["window_ns"] == [250, 350]
        and before["structure_samples_per_pair"] == 26
        and not before["equilibrium_claim"]
        and before["schedule"]["mdp_files_unchanged"],
        "late window",
    )
    audit = json.loads((STOCK / "audit.json").read_text())
    sensitivity = json.loads((STOCK / "sensitivity.json").read_text())
    rates = {r["pair"]: r for r in table(STOCK / "rates.tsv")}
    matched = table(STOCK / "paired.tsv")
    gates = table(STOCK / "gate_checks.tsv")
    initial = table(STOCK / "step0.tsv")
    check(
        set(rates) == set(MIXES.values())
        and len(gates) == 96
        and len(matched) == 156
        and len(initial) == 78
        and audit["verified"]
        and audit["members"] == 124,
        "binary packet",
    )
    data = []
    for name, key in MIXES.items():
        r = rates[key]
        v = before["pilots"][name]
        q = audit["pairs"][key]
        ion = name == "DTAB / SDS"
        check(
            v["engine"] == ("C04-C" if ion else "V71.3")
            and (v["beads"], v["charged_beads"]) == ((88603, 576) if ion else (89194, 0))
            and v["duration_ns"] == 350
            and v["process_return_code"] == 0
            and r["mdp"] == v["mdp_sha256"]
            and r["tpr"] == v["tpr_sha256"]
            and r["stock"] == "v2026.4"
            and r["choice"] == ("default" if ion else "gpu"),
            "binary build or trajectory",
        )
        steps = int(r["stock_primary_steps"])
        a, b, z = (float(r[k]) for k in ("stock_primary_ns_day", "pilot_350ns_ns_day", "ratio"))
        check(
            steps == (250000 if ion else 490000)
            and isclose(b / a, z)
            and isclose(steps * 1.728 / float(r["stock_primary_wall_s"]), a, rel_tol=1e-4)
            and b == v["throughput"]["log_ns_day"]
            and q["flights"][2]["counter"] == 500000 - steps,
            "binary timing",
        )
        if ion:
            check(
                q["pmeload"][0]["last_timing"] < 250000
                and all(f["selected"] == [["144", "144", "144", "1.402"]] for f in q["pmeload"]),
                "PME tuning",
            )
        for end in ("10", "15", "20"):
            subset = [f for f in gates if f["pair"] == key and f["end_ns"] == end]
            failed = {f["test"] for f in subset if f["passed"] == "False"}
            decision = sensitivity[key][end]
            check(
                len(subset) == 16
                and failed == set(decision["stock_decision"]) == set(decision["stock_truncated_final"]),
                "binary gate replay",
            )
        check(
            failed
            == {"Bond relative", ("G96Angle" if ion else "Angle") + " relative"}
            == set(decision["pilot_same_duration_observable_failures"])
            and not q["passed"]
            and r["stock_stabilized"] == "False",
            "14/16 binary verdict",
        )
        terms = {f["term"]: f for f in matched if f["start_ns"] == "2" and f["pair"] == key}
        check(
            all(f["n"] == "37" and f["end_ns"] == "20" for f in terms.values()), "binary matched window"
        )
        series = {
            k: tuple(
                float(f[j]) for j in ("stock", "patched", "patched_minus_stock", "pct_of_abs_stock")
            )
            for k, f in terms.items()
            if k
            in (
                "Temperature",
                "Pressure",
                "Potential",
                "Density",
                "Bond",
                "LJ (SR)",
                "Angle",
                "G96Angle",
                "Total Energy",
            )
        }
        st = v["structure_060_nm"]
        check(
            set(st) == set(STRUCTURE)
            and all(
                isclose(mean([m["first13"], m["last13"]]), m["mean"], abs_tol=1e-12)
                for m in st.values()
            ),
            "late half means",
        )
        cuts = v["cutoff_nm_sensitivity"]
        check(
            set(cuts) == {"0.55", "0.60", "0.65"}
            and isclose(cuts["0.60"]["N_agg_mean"], st["N_agg_mean"]["mean"])
            and [round(cuts[k]["N_agg_mean"], 2) for k in sorted(cuts)]
            == ([123.01] * 3 if ion else [73.93, 74.15, 74.19]),
            "cutoff check",
        )
        eq = st["L_eq_final_nm"]
        coulomb = None
        if ion:
            coulomb = float(terms["Coulomb (SR) + Coul. recip."]["patched_minus_stock"])
            check(
                isclose(
                    coulomb,
                    sum(
                        float(terms[t]["patched_minus_stock"]) for t in ("Coulomb (SR)", "Coul. recip.")
                    ),
                    abs_tol=1e-7,
                ),
                "electrostatic sum",
            )
        data.append(
            Observation(
                name,
                v["engine"],
                350,
                20,
                a / 1000,
                b / 1000,
                z,
                frozenset(("Bond", "Angle")),
                **differences(series),
                drift=v["thermal_window"]["conserved_drift_kj_mol_bead_ns"],
                box=eq["mean"],
                prior=eq["external_reference"],
                rel_box=100 * (eq["mean"] / eq["external_reference"] - 1),
                structure=st,
                coulomb=coulomb
            )
        )
    return data
