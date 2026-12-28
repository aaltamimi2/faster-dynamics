#!/usr/bin/env python3
"""CG-V79: does the universal loop keep its promises? (ORION; contract sections 6 and 8)

  orion_v79_loop_test.py PROGRAM OUT [PART...]      parts: bulk tilted rahman shrink race; all without a name

PROGRAM   tests/v79/orion_v79_md.cu, CPU or card. Other periods for lists are only checked with the plain stand-in for the pairs.
Same bits: graphs or every launch by itself; a run that goes on after a checkpoint and one that restarts from it.
Same results: a list that was full in between; other periods for lists; threads in random order (CPU only).
GMX5X_TWICE=1 does every step twice and finds errors of the card that no flag shows.
MDP="coulombtype=PME" in front of the command changes all run inputs, GMX5X_EWALD=mesh GMX5X_CHARGES=bricks then takes the mesh and lists for the charges in these small boxes, too.
Also: a box that shrinks gets new plans, one that changes very fast is looked at more often, a flag of the physics stops the run with the reason. Short faults of the card are noticed and cured, at most two in one run.
"""
import concurrent.futures as cf, os, pathlib, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from orion_v79_stock_parity import BOXES, ENV, REPEATED, SEMI, grompp, make_system, read_trr, run

STEPS = 300
AGAIN = REPEATED + ", to see whether it comes again"
TABLES = "; the same steps with all tables copied to the card anew"
FULL = {8: "the Lennard-Jones lists are full", 9: "the charge lists are full", 10: "the box has become too small or too large for the lists or the mesh", 11: "a buffer is full"}
RUN = {"nsteps": str(STEPS), "nstlist": "10", "nsttcouple": "10", "nstpcouple": "10", "nstcomm": "10", "nstcalcenergy": "10", "nstenergy": "50", "nstlog": "100",
       "nstxout": "70", "nstvout": "70", "nstfout": "140", "tc-grps": "NET_1 POLY_1 ION_1 ION_2", "tau-t": "0.5 0.2 1 2", "ref-t": "300 300 300 300",
       **dict(line.split("=") for line in os.environ.get("MDP", "").split())}
# The waves of a direct sum are right for a box that grows by 2.5 %. The box of `rahman` grows by more than that between two looks, unless its barostat is slower. (`shrink` is there for fast boxes)
DIRECT = "PME" in os.environ.get("MDP", "") and os.environ.get("GMX5X_EWALD") != "mesh"
SYSTEMS = {
    "bulk": ("cube", {}),
    "tilted": ("dodecahedron", {"nstcalcenergy": "7", "nstenergy": "49", "nsttcouple": "5"}),
    "rahman": ("skewed", {**SEMI, "pcoupl": "Parrinello-Rahman", "tau-p": "20" if DIRECT else "5", "nstpcouple": "5", "nstcomm": "25"}),
}


repeated = []  # runs that went back although no flag was planted


def frames(path):
    return np.concatenate([np.concatenate([f[k].ravel() for k in ("x", "v", "f") if k in f]) for f in read_trr(path)])


def go(program, out, name, *options, env=None, ok=True, again=False):
    old = dict(ENV)
    ENV.update(env or {})
    try:
        code = run(out, name, program, "-s", "md.tpr", "-deffnm", name, *options, ok=ok)
    finally:
        ENV.clear(), ENV.update(old)
    text = (out / f"{name}.txt").read_text()
    if AGAIN in text and not again and not {"-fail", "-fault"} & set(options):
        repeated.append(f"{out.name}/{name}")
    return code, text


def excused(code, text, name):
    """A direct sum takes the longest cutoff that the box allows, so a box that shrinks this fast is too small for it before anybody looks. Then the loop goes back once and looks more often"""
    if code == 0 and text.count(AGAIN) == 1 and FULL[10] in text and "ewald=direct" in text and "a look at the box every" in text:
        repeated.remove(name)
        return True
    return False


def system(program, root, name):
    shape, change = SYSTEMS[name]
    out, lines = root / name, []
    out.mkdir(parents=True, exist_ok=True)
    make_system(out, shape, True)
    grompp(out, {**RUN, **change})
    _, text = go(program, out, "ref")
    ref, steps, moved = frames(out / "ref.trr"), [f["step"] for f in read_trr(out / "ref.trr")], []

    def check(what, good, more=""):
        lines.append((bool(good), f"{name:8s} {what:62s} {more}"))

    def same(other, to="ref"):
        return all((out / f"{to}.{e}").read_bytes() == (out / f"{other}.{e}").read_bytes() for e in ("trr", "edr"))

    def close(other, to="ref", limit=5e-5):  # largest difference in x up to step 70, any image. A rounding error grows by a factor of 100 in 70 steps.
        d = 0.0
        for f, g in zip(read_trr(out / f"{to}.trr"), read_trr(out / f"{other}.trr")):
            e = f["x"] - g["x"]
            for k in (2, 1, 0):
                e -= np.rint(e[:, k] / g["box"][k, k])[:, None] * g["box"][k]
            d = max(d, float(abs(e).max()) if f["step"] <= 70 else 0.0)
        return d < limit, f"{d:.1e} nm"

    def follows(other, to, at, exact):  # the same bits up to step `at`; behind it, too, or (not exact) nearly the same
        if exact:
            return all((out / f"{to}.{e}").read_bytes() == (out / f"{other}.{e}").read_bytes() for e in ("trr", "edr"))
        both = list(zip(read_trr(out / f"{to}.trr"), read_trr(out / f"{other}.trr")))
        later = next((f, g) for f, g in both if f["step"] > at)
        e = later[0]["x"] - later[1]["x"]
        for k in (2, 1, 0):
            e -= np.rint(e[:, k] / later[1]["box"][k, k])[:, None] * later[1]["box"][k]
        return all(np.array_equal(f[k], g[k]) for f, g in both if f["step"] <= at for k in ("x", "v") if k in f) and abs(e).max() < 2e-4

    graphs = int(re.search(r"(\d+) graphs", text).group(1))
    check("the reference used graphs", graphs > 0, f"{graphs} graphs, {len(ref)} numbers")
    _, text = go(program, out, "nograph", "-nograph")
    check("every launch by itself: same bits", same("nograph") and text.count("0 graphs"))
    for at in (50, 77, 201):
        code, text = go(program, out, f"restart{at}", "-restart", str(at), ok=False)
        kept = [int(s) for s in re.findall(r"goes on with the plans of step (\d+)", text)]  # not 0 if the box has changed much
        check(f"restart in front of step {at}: same bits as the run that goes on", code == 0 and "same bits" in text and len(kept) == 1 and kept[0] <= at,
              f"with the plans of step {kept[:1]}" if code == 0 else text.strip().splitlines()[-1][:120])
    code, text = go(program, out, "restart_new", "-restart", "77", env={"GMX5X_PLAN_LIFE": "0"}, ok=False)
    check("restart with new plans at every checkpoint: same bits", code == 0 and "same bits" in text and "goes on with the plans of step 77" in text, "" if code == 0 else text.strip().splitlines()[-1][:120])
    code, text = go(program, out, "restart_room", "-restart", "77", "-fail", "60", "8", ok=False)
    check("restart with plans that got more room at step 60: same bits", code == 0 and "same bits" in text and re.search("goes on with the plans of step [1-9]", text) and text.count("back to this step") in (1, 2),
          "" if code == 0 else text.strip().splitlines()[-1][:120])
    if name == "bulk":  # the other boxes soon change by more than 2 %, and then new plans have to be found
        stay = r"^step 77: the plans of step 0 stay, because there are no new ones: a test: no plan number (\d+)"
        short = ("-nsteps", "120", "-restart", "77")  # this one needs some from step 140 on
        go(program, out, "stay_ref", *short)
        code, text = go(program, out, "stay", *short, "-noplans", "2", "9", env={"GMX5X_PLAN_LIFE": "0"}, ok=False)
        check("no new plans at a checkpoint and at the restart from it: the old ones stay, same bits", code == 0 and "same bits" in text and same("stay", "stay_ref") and re.findall(stay, text, re.M) == ["2", "3"],
              f"plans {re.findall(stay, text, re.M)}" if code == 0 else text.strip().splitlines()[0][:120])
        code, text = go(program, out, "stay_once", "-restart", "77", "-noplans", "2", "2", env={"GMX5X_PLAN_LIFE": "0"}, ok=False)
        last = text.strip().splitlines()[-1][:120]  # other plans may have another cutoff for the Ewald sum, and then the last bits differ
        check("no new plans at a checkpoint, but at the restart: it runs", code in (0, 1) and last.startswith("restart at step 77: ") and re.findall(stay, text, re.M) == ["2"], "" if code == 0 else last)
        code, text = go(program, out, "none", "-fail", "60", "8", "-noplans", "2", "9", ok=False)
        check("a full list and no new plan: stops with the reason", code == 4 and re.search(r"stopped: the Lennard-Jones lists are full.* in step 60, and no new plan fits this card: a test", text),
              text.strip().splitlines()[-1][:120])
    for bit, at in ((8, 0), (8, 160), (9, 160), (10, 90), (11, 170), (8, 300)):
        code, text = go(program, out, f"full{bit}_{at}", "-fail", str(at), str(bit), ok=False)
        good, size = close(f"full{bit}_{at}") if code == 0 else (False, text.strip().splitlines()[-1][:120])
        # The planted flag comes until there is more room. The first new plan is the usual one for the positions of now. Then the same step fails again, unless this plan is the one of before: that asks for more room at once.
        # The second time it is asked whether the flag comes again only if there was a search in between
        news, again = text.count("back to this step with new plans"), text.count(AGAIN)
        check(f"flag {bit} at step {at}: back, new plans, same results", good and 1 <= again == text.count(TABLES) <= news <= (1 if at == 0 else 2) and "CARD" not in text, size)
        only = [re.search(rf"^step \d+: {start}in step {at}:? {FULL[bit]}[^;]*; {end}", text, re.M) for start, end in (("it has come again ", TABLES[2:]), ("", "back to this step with new plans"))]
        check("  and the repeat knows the step, and no other reason", all(only), "" if all(only) else next((l for l in text.splitlines() if TABLES in l), "")[:160])
        if code == 0:
            moved.append([f["step"] for f in read_trr(out / f"full{bit}_{at}.trr")] == steps and (out / f"full{bit}_{at}.edr").stat().st_size == (out / "ref.edr").stat().st_size)
    check("  no frame lost or written twice", moved and all(moved))
    code, text = go(program, out, "stop", "-fail", "160", "0", ok=False)
    check("flag 0: the run stops with the reason, after two repeats", code == 4 and "stopped: a position, force or energy is no number" in text and text.count(AGAIN) == text.count(TABLES) == 1
          and "CARD" not in text,
          text.strip().splitlines()[-1][:110])
    kept = read_trr(out / "stop_stop.trr")
    go(program, out, "upto", "-nsteps", str(kept[0]["step"]))
    there, real = read_trr(out / "upto.trr")[-1], kept[0]["v"].any(axis=1)  # virtual sites have no velocities there
    check("  and leaves its last good state: same bits as a run that ends there", len(kept) == 1 and 60 <= kept[0]["step"] <= 160 and all(np.array_equal(kept[0][k], there[k]) for k in ("step", "box", "x"))
          and np.array_equal(kept[0]["v"][real], there["v"][real]) and real.mean() > 0.5,
          f"step {kept[0]['step']}")
    after = next(f for f in read_trr(out / "ref.trr") if f["step"] > kept[0]["step"])
    code, text = go(program, out, "from", "-t", "stop_stop.trr", "-frames", "1", "-nsteps", str(after["step"] - kept[0]["step"]), ok=False)
    path = read_trr(out / "from.trr") if code == 0 else []
    apart = abs((path[-1]["x"] - after["x"] + np.diag(after["box"]) / 2) % np.diag(after["box"]) - np.diag(after["box"]) / 2).max() if path and shape == "cube" else 0.0
    # Rounding alone (other searches, another cutoff of the charges) grows tenfold in 15 to 20 steps, to 5e-5 nm here. A state that is one step off would be 5e-3 nm away at once
    check("  a run from there, a frame in every step, follows the first run", len(path) == after["step"] - kept[0]["step"] + 1 and path[-1]["step"] == after["step"] and apart < 1e-3,
          f"{len(path)} frames, {apart:.1e} nm away at the end" if code == 0 else text.strip().splitlines()[-1][:110])
    for at, bit, times, every in ((60, 8, 2, 100), (0, 0, 1, 100), (140, 9, 2, 160)):  # the last one hits the last step, too
        code, text = go(program, out, f"fault{bit}", "-fault", str(at), str(bit), str(times), str(every), "0", ok=False)
        check(f"short faults of the card, {times} from step {at} on, flag {bit}: same bits", code == 0 and same(f"fault{bit}") and text.count(AGAIN) == text.count("CARD FAULT") == times
              and "back to this step" not in text, "" if code == 0 else text.strip().splitlines()[-1][:110])
    for bit in (8, 0):  # twice at the same step, then not any more
        code, text = go(program, out, f"tables{bit}", "-fault", "140", str(bit), "2", "0", "0", ok=False)
        check(f"flag {bit} comes again, but not with new tables on the card: same bits, and the log says so", code == 0 and same(f"tables{bit}") and text.count(AGAIN) == text.count(TABLES) == 1
              and len(re.findall("CARD FAULT 1 .* one of them was damaged, at an unknown time after step 0", text)) == 1 and "back to this step" not in text, "" if code == 0 else text.strip().splitlines()[-1][:110])
    code, text = go(program, out, "order", "-fault", "130", "5", "2", "77", "0", ok=False)
    check("two slots with the same bead, twice: the next search finds it, same bits", code == 0 and same("order") and text.count(AGAIN) == len(re.findall("the order of the beads or charges on the card is damaged.*; the same", text)) == 2
          == text.count("CARD FAULT") and TABLES not in text, "" if code == 0 else text.strip().splitlines()[-1][:110])
    keep = {"GMX5X_OUTPUT_KEEPS_LISTS": "1"}
    go(program, out, "keep", env=keep)
    code, text = go(program, out, "keepfault", "-fault", "140", "8", "1", "100", "0", env=keep, ok=False)
    check("a short fault in a step that is written, with old lists: same bits", code == 0 and text.count(AGAIN) == text.count("CARD FAULT") == 1
          and all((out / f"keep.{e}").read_bytes() == (out / f"keepfault.{e}").read_bytes() for e in ("trr", "edr")), "" if code == 0 else text.strip().splitlines()[-1][:110])
    code, text = go(program, out, "restart_fault", "-restart", "77", "-fault", "60", "8", "1", "100", "0", ok=False)
    check("a short fault, then a restart: same bits", code == 0 and "same bits" in text and text.count("CARD FAULT") == 1, "" if code == 0 else text.strip().splitlines()[-1][:120])
    code, text = go(program, out, "badcard", "-fault", "20", "8", "3", "100", "0", ok=False)
    check("three short faults: the run stops because of the card", code == 4 and re.search("stopped: this card makes errors: 3 times.*another card", text) and text.count("CARD FAULT") == 2,
          text.strip().splitlines()[-1][:110])
    apart = "a block has waited in vain for others of the same launch"
    alone = {"GMX5X_MESH_ADDS": "0"}  # with it the mesh has the same bits in launches of its own. The direct sum hasn't: its kernels round in two ways
    go(program, out, "alone", env=alone)
    code, text = go(program, out, "wait", "-fault", "140", "12", "1", "0", "0", env=alone, ok=False)
    check("a block has waited in vain (flag 12): the same steps with separate launches, and no fault of the card", code == 0 and text.count(apart) == 1 and "separate launches from here on" in text
          and not any(w in text for w in ("CARD FAULT", AGAIN, "back to this step")) and follows("wait", "alone", 140, "ewald=direct" not in text), "" if code == 0 else text.strip().splitlines()[-1][:110])
    code, text = go(program, out, "waits", "-fault", "140", "12", "2", "60", "0", ok=False)
    check("  once more, although no launch needs it any more: the run stops", code == 4 and re.search("stopped: .*" + apart + ".*separate launches already", text), text.strip().splitlines()[-1][:110])
    twice, last = {"GMX5X_TWICE": "1"}, lambda c, t: "" if c == 0 else t.strip().splitlines()[-1][:110]
    code, text = go(program, out, "twice", env=twice, ok=False)
    check("every step twice (GMX5X_TWICE=1): the same bits both times, and as in the run that does it once", code == 0 and same("twice") and f"{STEPS - len(steps) + 1} steps twice with the same bits" in text
          and "CARD" not in text, last(code, text))
    silent = ("-fault", "60", "none", "2", "100", "0")
    code, text = go(program, out, "silent", *silent, ok=False)
    check("two errors of the card without a flag: nobody sees them, and the numbers are wrong", code == 0 and not same("silent") and "CARD" not in text, last(code, text))
    code, text = go(program, out, "silent_twice", *silent, env=twice, ok=False)
    check("  but with every step twice: found and cured, same bits", code == 0 and same("silent_twice") and len(re.findall("CARD FAULT .* have run twice, with different numbers .* same as the second", text)) == 2
          and AGAIN not in text, last(code, text))
    code, text = go(program, out, "silent_always", "-fault", "60", "none", "3", "0", "0", env=twice, ok=False)
    check("  three times three results: the run stops because of the card", code == 4 and re.search("stopped: this card makes errors: steps .* yet another result", text), text.strip().splitlines()[-1][:110])
    code, text = go(program, out, "loud_twice", "-fault", "60", "8", "1", "100", "0", env=twice, ok=False)
    check("  a short fault with a flag, every step twice: same bits", code == 0 and same("loud_twice") and text.count(AGAIN) == text.count("CARD FAULT") == 1, last(code, text))
    # Each of the four new plans needs more room than any lists have, and the planner finds that out by up to 25 sizes of bricks: seconds on a card, an hour on the CPU. There with all pairs from the start.
    quick = {"GMX5X_PAIRS": "all", "GMX5X_CHARGES": "all"} if b"CUDA_ON_CPU_SCATTER" in pathlib.Path(program).read_bytes() else None  # the emulator is in the program
    code, text = go(program, out, "blown", "-fail", "160", "0+8", env=quick, ok=False)
    check("flags 0 and 8 in every attempt: the physics is the reason", code == 4 and re.search(r"stopped: a position, force or energy is no number.*the lists were full then, too, also with more room", text)
          and text.count("back to this step with new plans") == 4, text.strip().splitlines()[-1][:110])
    go(program, out, "short", "-nsteps", "25")
    for n in (5, 20):
        code, text = go(program, out, f"search{n}", "-search", str(n), "-nsteps", "25", ok=False)
        good, size = close(f"search{n}", "short") if code == 0 else (False, text.strip().splitlines()[-1][:120])  # one pair that crosses the cutoff a step earlier moves a bead by 2e-6 nm per step
        orders = int(re.search(r"(\d+) searches", text).group(1)) if code == 0 else 0
        check(f"new order every {n} steps or a little later: same results after 25 steps", good and orders > 1, f"{orders} searches, {size}")
    if "CUDA_ON_CPU" in ENV.get("KIND", "CUDA_ON_CPU"):
        go(program, out, "scatter", env={"CUDA_ON_CPU_SCATTER": "3"})
        good, size = close("scatter")
        check("threads in random order: same results", good, size)
    return lines


def shrinking(program, root):
    out = root / "shrinking"
    out.mkdir(parents=True, exist_ok=True)
    make_system(out, "cube", True)
    grompp(out, {**RUN, "pcoupl": "Berendsen", "tau-p": "2", "ref-p": "2500", "compressibility": "3e-4", "nsttcouple": "1"})
    anew = {"GMX5X_PLAN_HOLDS": "0"}  # new plans whenever the box has left its range, also if those of before are still right
    code, text = go(program, out, "us", env=anew, ok=False)
    late = excused(code, text, "shrinking/us")
    f = read_trr(out / "us.trr") if code == 0 else [{"box": np.eye(3)}, {"box": np.eye(3)}]
    n, change = text.count("new plans for a box"), f[-1]["box"][0, 0] / f[0]["box"][0, 0]
    lines = [(code == 0 and n > 1 and change < 0.97, f"{'shrink':8s} {'a box that shrinks gets new plans':62s} {n} times, edge x {change:.3f}" + (", after one flag for the box" if late else "") + ("" if code == 0 else " " + text.strip().splitlines()[-1][:150]))]
    # Plans that are right for the box of now go on. A restart decides the same, and so does a run with a short fault of the card. The stand-in for the pairs can't tell, so it always makes new plans
    code, text = go(program, out, "hold", ok=False)
    excused(code, text, "shrinking/hold")
    kept, fresh = text.count("the plans are right for it, too"), text.count("new plans for a box")
    if code == 0 and "bricks=" in text + (out / "hold.txt").read_text() or kept:
        d = max((float(abs((lambda e: e - np.rint(e / g["box"].diagonal()) * g["box"].diagonal())(a["x"] - g["x"])).max()) for a, g in zip(f, read_trr(out / "hold.trr")) if a["step"] <= 70), default=9.0) if code == 0 else 9.0
        lines.append((code == 0 and kept > 0 and fresh < n and d < 5e-5, f"{'shrink':8s} {'  those that are right for it go on':62s} {kept} times, {fresh} new ones, {d:.1e} nm"))
        for name, what, options in (("hold_restart", "  the same after a restart", ["-restart", "150"]), ("hold_fault", "  the same with a short fault of the card", ["-fault", "145", "8", "1", "100", "0"])):
            code, text = go(program, out, name, *options, ok=False)
            if name == "hold_restart":
                excused(code, text, "shrinking/hold_restart")
            lines.append((code == 0 and all((out / f"hold.{e}").read_bytes() == (out / f"{name}.{e}").read_bytes() for e in ("trr", "edr")), f"{'shrink':8s} {what:62s} same bits" if code == 0
                          else f"{'shrink':8s} {what:62s} {text.strip().splitlines()[-1][:150]}"))
    # As LYRA's judge runs: every step is written with the lists as they are. A flag then goes back over many written steps, and a repeat has to keep the plans although the box has changed.
    planted = {"every": [], "every_full": ["-fail", "145", "8"], "every_fault": ["-fault", "145", "8", "1", "100", "0"]}
    logs = {name: go(program, out, name, "-frames", "1", *options, env={"GMX5X_OUTPUT_KEEPS_LISTS": "1", **anew}, ok=False) for name, options in planted.items()}
    for name, what, good in (("every", "every step written: new plans, too", lambda t: AGAIN not in t and t.count("new plans for a box") > 1),
                             ("every_full", "  a list is full: no fault of the card", lambda t: t.count(AGAIN) == t.count(TABLES) == t.count("back to this step with new plans") in (1, 2) and "CARD FAULT" not in t),
                             ("every_fault", "  a short fault of the card: same bits", lambda t: t.count(AGAIN) == t.count("CARD FAULT") == 1 and "back to this step" not in t
                              and all((out / f"every.{e}").read_bytes() == (out / f"every_fault.{e}").read_bytes() for e in ("trr", "edr")))):
        code, text = logs[name]
        lines.append((code == 0 and good(text), f"{'shrink':8s} {what:62s} {text.count('new plans for a box')} new boxes" if code == 0 else f"{'shrink':8s} {what:62s} {text.strip().splitlines()[-1][:150]}"))
    # With all pairs nothing on the card notices that a pair has two images within the cutoff. The box has to be noticed before it is 2 % smaller, which would ask for new plans anyway
    thin = root / "shrinking_thin"
    thin.mkdir(parents=True, exist_ok=True)
    edge = 3.1875  # the longest cutoff that the loop takes is 1.6 nm
    BOXES["thin"] = ((edge,) * 3, (0, 0, 0))
    make_system(thin, "thin", True)
    cut = f"{0.4985 * edge:.3f}"
    grompp(thin, {**RUN, "pcoupl": "Berendsen", "tau-p": "2", "ref-p": "500", "compressibility": "3e-5", "nsttcouple": "1", "rvdw": cut, "rcoulomb": cut, "rlist": cut})
    code, text = go(program, thin, "us", env={"GMX5X_PAIRS": "all"}, ok=False)
    why = re.search(r"no plan for a box of ([\d.]+) .*narrower than twice the cutoff", text)
    lines.append((code != 0 and why is not None and 0.98 * edge < float(why[1]) < 2 * float(cut), f"{'shrink':8s} {'a box a little thinner than twice the cutoff: the run stops':62s} {(why[0] if why else text.strip().splitlines()[-1])[:200]}"))
    return lines


# A box that grows by more than a tenth within one epoch, which no plan can take: the loop goes back once and looks at it more often from then on
def racing(program, root):
    out = root / "racing"
    out.mkdir(parents=True, exist_ok=True)
    make_system(out, "cube", True)
    never = {k: "0" for k in ("nstxout", "nstvout", "nstfout", "nstenergy", "nstlog")}
    grompp(out, {**RUN, **never, "coulombtype": "PME", "pcoupl": "Berendsen", "compressibility": "3e-4", "tau-p": "1", "ref-p": "-1500", "nsttcouple": "1", "nsteps": "60"})
    code, text = go(program, out, "us", ok=False, again=True)
    change, back, n = read_trr(out / "us.trr")[-1]["box"][0, 0] / BOXES["cube"][0][0] if code == 0 else 0.0, len(re.findall(r"a look at the box (?:every \d+ steps|after every step)", text)), text.count("new plans for a box")
    lines = [(code == 0 and change > 1.1 and back == text.count(AGAIN) == 1 and n >= 2 and "CARD FAULT" not in text,
              f"{'race':8s} {'a box that grows very fast: the run gets through it':62s} edge x {change:.3f}, {n} new boxes" + ("" if code == 0 else " " + text.strip().splitlines()[-1][:150]))]
    # The first flag comes in step 11, and the steps up to the end of the run then go one by one. A second flag in the middle of an epoch has to be looked for in the step where it was (LYRA's box `stretch`). The planted fault comes twice, since the first time these steps run for nothing
    grompp(out, {**RUN, **never, "coulombtype": "PME", "pcoupl": "Berendsen", "compressibility": "3e-4", "tau-p": "1", "ref-p": "-900", "nsttcouple": "10", "nsteps": "60"})
    go(program, out, "slower", ok=False, again=True)
    for name, planted, what, good in (("full", ("-fail", "28", "8"), "a list is full soon after another flag: no fault of the card", lambda t: t.count(AGAIN) == t.count(TABLES) == t.count("back to this step with new plans") == 2
                                       and "CARD FAULT" not in t and "it has come again in step 28: " + FULL[8] in t),
                                      ("fault", ("-fault", "28", "8", "2", "0", "0"), "a short fault of the card soon after another flag: same bits", lambda t: t.count("CARD FAULT") == 1 and t.count(AGAIN) == 2
                                       and t.count(TABLES) == t.count("back to this step") == 1 and (out / "fault.trr").read_bytes() == (out / "slower.trr").read_bytes())):
        code, text = go(program, out, name, *planted, ok=False, again=True)
        lines.append((code == 0 and good(text), f"{'race':8s} {what:62s} " + ("" if code == 0 else text.strip().splitlines()[-1][:150])))
    return lines


def main():
    parts = {**{n: lambda p, r, n=n: system(p, r, n) for n in SYSTEMS}, "shrink": shrinking, "race": racing}
    if len(sys.argv) < 3 or not set(sys.argv[3:]) <= set(parts):
        raise SystemExit(__doc__)
    program, root = (pathlib.Path(a).resolve() for a in sys.argv[1:3])
    bad = total = 0
    with cf.ThreadPoolExecutor(1) as pool:  # ENV is shared
        for job in [pool.submit(parts[n], program, root) for n in sys.argv[3:] or parts]:
            for good, line in job.result():
                print("ok  " if good else "FAIL", line, flush=True)
                bad, total = bad + (not good), total + 1
    print("FAIL" if repeated else "ok  ", f"{'all':8s} {'no steps repeated without a planted flag':62s} {' '.join(repeated)}")
    bad, total = bad + bool(repeated), total + 1
    print(f"{'FAIL' if bad else 'PASS'}: {total - bad} of {total}")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
