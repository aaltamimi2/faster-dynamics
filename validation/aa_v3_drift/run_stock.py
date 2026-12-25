#!/usr/bin/env python3
"""Stock GROMACS runs that the averages of dhfr, dhfr4, crambin and gbp are compared with. NEON starts it.
Stock dynamics needs the PI's signature (standing rule of 2026-12-19): without the signed file nothing starts.

  run_stock.py SIGNED ENGINE_OUT STOCK_OUT [--only dhfr,gbp] [--dry]
    SIGNED      the PI's signed permission: a file in the lab's inbox that names run_stock.py. Its checksum goes into every run.json
    ENGINE_OUT  results of run.py: every run starts from the last frame of the engine's eq stage, with the settings and the length of the engine's npt stage and a seed of its own
    STOCK_OUT   results: score.py ENGINE_OUT --stock STOCK_OUT
Pinned stock GROMACS 2026.4 on the card, PME tuning off; it takes the card's lock for parts of ten minutes, can be stopped and started again. Runs in the work folder like run.py. About 60 minutes for all four."""
import argparse, json, os, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit, run, tpr

GMX = kit.AA / ".work/vera/aa_v2/tools/stock_gmx.sh"; SYSTEMS = {"dhfr": 680, "dhfr4": 350, "crambin": 750, "gbp": 230}; SEED = 50           # ns/day to expect: DDAO's 762 scaled with the number of atoms; dhfr4 updates on the CPU


def main():
    p = argparse.ArgumentParser(); p.add_argument("signed", type=Path); p.add_argument("engine_out", type=Path); p.add_argument("out", type=Path); p.add_argument("--only", default=""); p.add_argument("--work", type=Path, default=kit.AA / ".work/aa_v3/opus/work"); p.add_argument("--dry", action="store_true"); a = p.parse_args(); bad = 0; run.stop_with_children()
    inbox = kit.AA.parent / "gmx5x-lab/inbox"
    if inbox not in a.signed.resolve().parents or "run_stock.py" not in a.signed.read_text(errors="replace"): raise SystemExit(f"{a.signed}: not a permission from the lab's inbox that names run_stock.py. Nothing started.")
    out = a.out.resolve(); out.mkdir(parents=True, exist_ok=True); signed = run.sha(a.signed)
    for system in a.only.split(",") if a.only else SYSTEMS:
        final = out / system / "npt"; d = a.work.resolve() / f"stock_{system}"; start = a.engine_out.resolve() / system / "eq"; ns = kit.length(system, "npt") / 1000; say = lambda s: run.say(out, f"stock {system}: {s}")
        if run.finished(final): continue
        if (final / "run.json").exists(): say("failed before, left alone: look at it first"); bad += 1; continue
        if not run.finished(start): say("skipped, the engine's eq stage isn't complete"); bad += 1; continue
        d.mkdir(parents=True, exist_ok=True); mark = d / "owner.txt"; owner = f"{out} {start}"
        if mark.exists() and mark.read_text() != owner: raise SystemExit(f"{d} holds an unfinished run of another folder: {mark.read_text()}")
        if not mark.exists(): kit.make_input(system, "npt", start / "md.trr", d / "in.tpr", seed=SEED); mark.write_text(owner)
        t = tpr.read(d / "in.tpr"); update = "cpu" if any("VSITE3" in m.ilist for m in t.moltypes) else "gpu"                       # stock can't update virtual sites on the card
        args = ["mdrun", "-s", "in.tpr", "-deffnm", "md", "-cpi", "md.cpt", "-ntmpi", "1", "-ntomp", "4", "-nb", "gpu", "-pme", "gpu", "-pmefft", "gpu", "-bonded", "gpu", "-update", update, "-notunepme", "-maxh", str(run.CHUNK_H)]
        if a.dry: say(f"{ns:.0f} ns, about {ns / SYSTEMS[system] * 1440:.0f} min, seed {t.ir.ld_seed}: gmx {' '.join(args)}"); continue
        if not run.room(d, 6e7): say("stopped, less than 10.5 GiB would stay free on the local disk"); raise SystemExit(3)
        begin = time.time(); done = False; name = f"gmx5x_aa_v3_stock_{os.getpid()}"
        for part in range(60):
            code = run.guarded(d, [str(GMX), "gpu", str(d)] + args, name, 3600 * run.CHUNK_H + 180, dict(os.environ, STOCK_NAME=name))
            if code == run.BUSY: say("the card was in use for an hour, stopped"); raise SystemExit(4)
            log = (d / "md.log").read_text(errors="replace") if (d / "md.log").exists() else ""; done = code == 0 and (d / "md.gro").exists()                 # the final structure is only written after the last step
            if done or code: break
        speed = re.findall(r"Performance:\s+([\d.]+)", log); info = dict(system=system, stage="npt", exit=0 if done else (code or 1), seconds=round(time.time() - begin, 1), steps=int(t.ir.nsteps), dt=t.ir.dt, seed=int(t.ir.ld_seed), npme=1, engine="stock GROMACS 2026.4", input_sha256=run.sha(d / "in.tpr"), signed_sha256=signed, finished=run.now(), ns_per_day=float(speed[-1]) if speed else None, lincs_warnings=log.count("LINCS WARNING"))
        (d / "run.json").write_text(json.dumps(info, indent=1)); run.move(d, final); say(f"{'complete' if done else f'EXIT {code}'}, {info['seconds']:.0f} s, {info['ns_per_day']} ns/day"); bad += not done
    return bool(bad)


if __name__ == "__main__": sys.exit(main())
