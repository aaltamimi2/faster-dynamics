#!/usr/bin/env python3
"""CG-V79: every input of the stress suite through gmx mdrun (ORION; the suite and its tags are from opus56-blitz:0.1)

  orion_v79_stress_test.py GMX SUITE OUT [CASE ...]      CASE: beginning of a name, "T13" or "T13_pull_general/umbrella_angle"; all of them if none is given

SUITE     the folder with MANIFEST_SHA256.json and CASE/tpr/RUN.tpr
accept    exit code 0, no flag, no steps repeated because of a fault, the energies of step 0 as stock has them (from the manifest), numbers and a sane temperature at the end, all rows of COLVAR
refuse    exit code 1, a code word, and no file; an energy minimization runs with stock's code

STEPS: steps of a run, default 1e10 / beads, but 2,000 to 50,000, with PLUMED 1,000. JOBS: runs at the same time, default 1. LARGEST: most beads.
DT10: folder with inputs from orion_v79_stress_dt10.py, for cases that are unstable at 20 fs. The suite's own input then runs 200 steps, the long run has 10 fs.
"""
import concurrent.futures as cf, json, math, os, pathlib, re, shutil, subprocess, sys, threading, time

WIDTH = 15  # of a column in the energy table of a .log file
PLAIN = (2e-5, 0.05)  # relative and absolute limit: stock adds up large numbers in single precision
LIMITS = {"Pressure (bar)": (3e-4, 0.6), "Pres. DC (bar)": (2e-5, 1e-3), "Conserved En.": (2e-5, 0.5)}
SUMS = ("Potential", "Total Energy", "Conserved En.")
# Stock adds up in single precision, with an error that depends on its number of threads: T16 has 4110760 with 1 thread, 4112343 with 2. These sums are in FP64: the kinetic energy from
# stock's own velocities of both half steps, the charges with LYRA's judge from the positions of the .tpr (T10/nvt_rf also pair by pair by ATLAS). Stock is up to 58 kJ/mol off.
EXACT = {
    "T15_scale_500k": ("Kinetic En.", 2055959.1), "T16_scale_1M": ("Kinetic En.", 4113207.0),
    **{run: ("Coulomb (SR)", value) for run, value in {
        "T03_types_512/nvt_pme_pshift": -9894.65, "T03_types_512/npt_pme_fswitch_enerpres": -9894.65, "T03_types_512/npt_pme_none_rc12_vdw10": -8166.49,
        "T10_charges_25k_dense/nvt_rf": -312026.92, "T10_charges_25k_dense/nvt_pme": -404750.10, "T10_charges_25k_dense/npt_pme": -404750.10,
        "T10_charges_25k_dense/npt_pme_rc12": -382659.07, "T10_charges_25k_dense/nvt_pme_aggregate_only": -112646.77,
        "T15_scale_500k/nvt_rf": -82646.04, "T15_scale_500k/nvt_pme_256": -178859.28, "T15_scale_500k/npt_rf": -82646.04,
        "T16_scale_1M/nvt_rf": -155933.56, "T16_scale_1M/nvt_pme": -341392.53, "T16_scale_1M/npt_rf": -155933.56}.items()},
}
# The manifest has stock's numbers of T17 without the bias, which has a virial. These are from stock 05a553da8a with -plumed: pressure, conserved and total energy.
WITH_PLUMED = {
    "nvt_static": (-61.9253, -166245, -166245), "npt_static": (-61.9253, -166219, -166245), "nvt_stride_4": (-102.305, -166246, -166246), "npt_pme_mlcv": (-41.7243, -165870, -165862),
    "npt_wtmetad_walkers": (-75.9664, -166197, -166245), "nvt_metad_2d": (-37.8425, -166245, -166245), "nvt_opes": (-37.8425, -166245, -166245),
}
# Here a constant force drives two pull groups apart, a layer that spans the box walks along itself, or two free particles drift apart (umbrella_angle holds only the angle), until 0.49 of the box
# are reached: from there on the distance has no defined image, and the run stops with flag 0x4, as with stock. In the first card run that was after 17,200, 15,100, 19,800, 100 and 100 steps;
# umbrella_angle stopped in 12 of 16 runs with other velocities, the first one after 4,402 steps. (The stop itself is a case of orion_v79_mdrun_test.py.)
MOST = {"T13_pull_general/" + run: steps for run, steps in (("constant_force_distance_z", 10000), ("two_coordinates", 10000), ("umbrella_angle_axis", 10000), ("umbrella_angle", 2000), ("constant_force_direction_npt", 100),
                                                          ("umbrella_dihedral", 100))}
# T04 with all its terms at 10 fs: now and then the inner angle under an improper becomes straight, where its force has no limit, and the box blows up, with V78, V79.0 and V79.1 alike (7 of 24 runs
# over 300,000 steps with V79.0, 7 of 24 with V79.1; stock in double precision has the same forces in the frames in front of a stop). About 1 of 100 runs stops within these steps.
MOST_DT10 = {"T04_reb_angle10/nvt_all_terms": 10000, "T04_reb_angle10/npt_all_terms": 10000}
# The manifest says "refuse", as V79.0 and V79.1 do. V79.2 runs them
TAKEN = ("T24_control_v78/must_refuse_energy_groups", "T24_control_v78/must_refuse_intermolecular")


def energies(log):
    """All energy tables of a .log file, each as {name: value}"""
    tables, lines = [], log.read_text(errors="replace").split("A V E R A G E S")[0].splitlines()
    for at, line in enumerate(lines):
        if "Energies (kJ/mol)" not in line:
            continue
        table, k = {}, at + 1
        while k + 1 < len(lines) and lines[k].strip():
            names = [lines[k][i:i + WIDTH].strip() for i in range(0, len(lines[k].rstrip()), WIDTH)]
            values = [lines[k + 1][i:i + WIDTH].strip() for i in range(0, len(lines[k + 1].rstrip()), WIDTH)]
            table.update((n, float(v)) for n, v in zip(names, values))
            k += 2
        tables.append(table)
    return tables


def mesh_error(log, stock, box):
    """How far stock's mesh can be off, in kJ/mol. Its error with splines of order 4 is X (beta spacing)^4 of the reciprocal energy. Ours has none that counts here, so the difference
    shows X: 0.034 to 0.044 in eight systems, 0.060, 0.069 and 0.080 in three others (beta spacing 0.40 to 0.83). The limit is 0.14. The error of the pressure is 4 to 5 / (3 V) of it."""
    value = lambda key: float(re.search(rf"(?m)^ +{key} += (\S+)", log).group(1))
    if "Coul. recip." not in stock:
        return 0.0
    beta = 1.0  # erfc(beta rc) = ewald-rtol
    while math.erfc(beta * value("rcoulomb")) > value("ewald-rtol"):
        beta += 1e-3
    return 0.14 * max((beta * edge / value(f"fourier-n{d}")) ** 4 for edge, d in zip(box, "xyz")) * abs(stock["Coul. recip."])


def corrected(name, stock):
    """Stock's energies with the sum of EXACT, also in the sums that contain it"""
    for of, (term, value) in EXACT.items():
        if stock and of in (name, name.split("/")[0]):
            more = value - stock[term]
            stock = {**stock, term: value, **{k: stock[k] + more for k in SUMS if k in stock and (term, k) != ("Kinetic En.", "Potential")}}
            if term == "Kinetic En.":
                stock["Temperature"] *= value / (value - more)
    return stock


def compare(ours, stock, slack, volume):
    """The worst difference in units of its limit, and its text. slack: error of stock's mesh"""
    worst = (0.0, "")
    for name, want in stock.items():
        if name == "Constr. rmsd":
            continue
        if name not in ours:
            return math.inf, f"{name} is missing"
        relative, absolute = LIMITS.get(name, PLAIN)
        limit = relative * abs(want) + absolute + (slack if name in ("Coul. recip.", *SUMS) else 5 * slack * 16.6054 / (3 * volume) if name == "Pressure (bar)" else 0.0)
        if name in SUMS:
            limit += PLAIN[0] * max(abs(stock.get(k, 0.0)) for k in ("LJ (SR)", "Kinetic En.", "Position Rest."))
        d = abs(ours[name] - want) / limit if math.isfinite(ours[name]) else math.inf
        worst = max(worst, (d, f"{name} {ours[name]:g} instead of {want:g}"))
    return worst


def one(gmx, suite, root, case, run, info, beads, box):
    slow = pathlib.Path(os.environ.get("DT10", "/none")) / case / f"{run}.tpr"
    if info["expected_v79"] == "refuse" or not slow.exists():
        return single(gmx, suite, root / case / run, case, run, info, beads, box, suite / case / "tpr" / f"{run}.tpr", MOST.get(f"{case}/{run}", 10**9), True)
    start = single(gmx, suite, root / case / run, case, run, info, beads, box, suite / case / "tpr" / f"{run}.tpr", 200, True)
    rest = single(gmx, suite, root / case / f"{run}_dt10", case, run, info, beads, box, slow, MOST_DT10.get(f"{case}/{run}", 10**9), False)
    return start[0] and rest[0], f"{start[1]}\n{'':5}{'':58s} 10 fs: {rest[1]}"


def single(gmx, suite, out, case, run, info, beads, box, tpr, most, numbers):
    """One run in the folder `out` with at most `most` steps. numbers: compare step 0 with stock"""
    if out.exists():
        out.rename(out.with_name(f"{out.name}.old{time.time_ns()}"))
    out.mkdir(parents=True)
    plumed, more = info.get("plumed_input"), []
    steps = min(most, int(os.environ.get("STEPS", 0)) or (1000 if plumed else min(50000, max(2000, int(1e10 / beads)))))
    if plumed:
        for f in (suite / case).iterdir():
            if f.name.startswith("plumed") or f.suffix in (".dat", ".ptc") or f.name == "walkers":
                shutil.copytree(f, out / f.name) if f.is_dir() else shutil.copyfile(f, out / f.name)
        more = ["-plumed", plumed]
    before = sorted(p.name for p in out.iterdir())
    env = {k: v for k, v in os.environ.items() if not k.startswith("GMX5X") and k != "GMXLIB"}
    env.update({"GMX5X_NATIVE": "graph", "GMX5X_LOOP": os.environ.get("GMX5X_LOOP", "universal"), "OMP_NUM_THREADS": "1"}, **{k: v for k, v in os.environ.items() if k.startswith("GMX5X_") and k != "GMX5X_NATIVE"})
    began = time.time()
    try:
        r = subprocess.run([str(gmx), "-quiet", "-nobackup", "mdrun", "-s", str(tpr), "-deffnm", "md", "-nsteps", str(steps), "-ntmpi", "1", "-ntomp", "1", "-noconfout", *more],
                           cwd=out, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=float(os.environ.get("TIMEOUT", 900)))
        code, text = r.returncode, r.stdout.decode(errors="replace")
    except subprocess.TimeoutExpired as e:
        code, text = -9, (e.stdout or b"").decode(errors="replace")
    (out / "stdout.txt").write_text(text)
    seconds = time.time() - began
    word = re.search(r"GMX5X_V79 REFUSE code=(.*)", text)
    if (out / "md.log").exists() and re.search(r"(?m)^ +integrator += (steep|cg|l-bfgs)$", (out / "md.log").read_text(errors="replace")):
        return code == 0 and "Maximum force" in text, f"energy minimization with stock's code, exit code {code}"
    if info["expected_v79"] == "refuse":
        files = sorted(set(p.name for p in out.iterdir()) - {"stdout.txt", *before})
        return code == 1 and word is not None and not files, f"refused: {word.group(1)[:110] if word else 'no'}{'; files: ' + ' '.join(files) if files else ''}"
    said = [s for s in (word and word.group(0), *re.findall(r"GMX5X_V79 STOP.*|The run can't go on.*|Fatal error:\n.*", text)) if s]
    if code or "failure_flags=0x0" not in text:
        return False, f"exit code {code} after {seconds:.0f} s: {' | '.join(said)[:300] or text.strip()[-200:]}"
    tables, log = energies(out / "md.log"), (out / "md.log").read_text(errors="replace")
    faults = re.search(r"GMX5X_PATH_END .*\bcard_faults=(\d+)", log)
    if not faults or faults.group(1) != "0":  # the numbers are right again, but either our kernels don't wait for each other or this card is bad
        return False, " | ".join(re.findall(r"GMX5X_V79 (?:step \d+: .* the same steps once more.*|CARD FAULT.*)", log))[:400] or "GMX5X_PATH_END has no card_faults="
    stock = corrected(f"{case}/{run}", ((info.get("stock_run") or {}).get("energies_step_0")) or {}) if numbers else {}
    if plumed and numbers:
        stock = {**stock, **dict(zip(("Pressure (bar)", "Conserved En.", "Total Energy"), WITH_PLUMED[run]))}
    if plumed:
        rows = [line.split() for line in (out / "COLVAR").read_text().splitlines() if line.strip() and line[0] != "#"]
        if len(rows) != steps // 20 + 1 or not all(math.isfinite(float(x)) for row in rows for x in row):
            return False, f"COLVAR has {len(rows)} rows after {steps} steps, or a number that isn't one"
    d, what = compare(tables[0], stock, mesh_error(log, stock, box), box[0] * box[1] * box[2]) if stock else (0.0, "no numbers from stock" if numbers else "not compared")
    last = tables[-1]
    sane = all(math.isfinite(v) for v in last.values()) and last.get("Temperature", 0.0) < 1.3 * tables[0].get("Temperature", 0.0) + 60.0
    path, plans, speed = (re.search(w, log) for w in (r"GMX5X_PATH loop=\S+ (.*)", r"new_plans=(\d+)", r"Performance:\s+(\S+)"))
    return d <= 1.0 and sane, (f"{d:5.2f} of the limit ({what}); {steps} steps, T {tables[0].get('Temperature', 0):.1f} -> {last.get('Temperature', 0):.1f} K, P {last.get('Pressure (bar)', 0):.0f} bar, "
                               f"{plans.group(1) if plans else '?'} new plans, {speed.group(1) if speed else '-'} ns/day, {seconds:.0f} s, {path.group(1)[:90] if path else ''}")


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    gmx, suite, root, wanted = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve(), pathlib.Path(sys.argv[3]).resolve(), sys.argv[4:]
    manifest, todo = json.loads((suite / "MANIFEST_SHA256.json").read_text()), []
    for case, c in manifest["cases"].items():
        for run, info in c["runs"].items():
            if f"{case}/{run}" in TAKEN:
                info = {**info, "expected_v79": "accept"}
            if (suite / case / "tpr" / f"{run}.tpr").exists() and c["facts"]["beads"] <= int(os.environ.get("LARGEST", 1 << 30)) and (not wanted or any(f"{case}/{run}".startswith(w) for w in wanted)):
                todo.append((case, run, info, c["facts"]["beads"], c["relaxed_box"][:3]))
    bad, lock = 0, threading.Lock()

    def job(t):
        nonlocal bad
        try:
            good, text = one(gmx, suite, root, *t)
        except Exception as e:  # a missing file or table is a failure of this run only
            good, text = False, f"{type(e).__name__}: {e}"
        with lock:
            bad += not good
            print(f"{'ok  ' if good else 'FAIL'} {t[0] + '/' + t[1]:58s} {text}", flush=True)

    with cf.ThreadPoolExecutor(int(os.environ.get("JOBS", 1))) as pool:
        list(pool.map(job, todo))
    print(f"{'FAIL' if bad else 'PASS'}: {len(todo) - bad} of {len(todo)}")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
