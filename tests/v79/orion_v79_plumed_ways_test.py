#!/usr/bin/env python3
"""CG-V79: variables of PLUMED on the card, with steps of every kind: with energies, with a pressure, with neither: the same bits in every way (ORION)

  orion_v79_plumed_ways_test.py PROGRAM OUT [CASE ...]

PROGRAM         tests/v79/orion_v79_md.cu, built with -DWITH_PLUMED tests/v79/orion_v79_plumed.cpp
PLUMED_KERNEL   a PLUMED with our patch for the card
Each script runs with bricks and with all pairs. Every way has to write the same .trr, .edr and COLVAR, byte for byte.
"""
import os, pathlib, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orion_v79_plumed_test as base
from orion_v79_plumed_card_test import CENTRES, GROUPS, LONG
from orion_v79_stock_parity import ENV, SEMI, run

STEPS = {**LONG, "nstlog": "20", "nstpcouple": "5", "tau-p": "100"}

PULL    = "r: RESTRAINT ARG=v.x,v.y,v.z AT=0,0,0 SLOPE=300,-200,500\n"
CONTACT = "c: COORDINATION GROUPA=A GROUPB=B R_0=0.6 NN=6 MM=12 NLIST NL_CUTOFF=1.5 NL_STRIDE=10\n"
SCRIPTS = {  # name: (lines, form of the box, pressure coupling)
    "centres": (CENTRES + "v: DISTANCE ATOMS=a,b COMPONENTS\n" + PULL + "PRINT ARG=* FILE=COLVAR FMT=%.9g\n", "cube", SEMI),
    "contacts": (CONTACT + "s: RESTRAINT ARG=c AT=0 SLOPE=40\nPRINT ARG=* FILE=COLVAR FMT=%.9g\n", "cube", SEMI),
    "isotropic": (CENTRES + "v: DISTANCE ATOMS=a,b COMPONENTS\n" + PULL + CONTACT + "s: RESTRAINT ARG=c AT=0 SLOPE=40\nPRINT ARG=* FILE=COLVAR FMT=%.9g\n", "cube", {}),
    "sometimes": (CENTRES + "v: DISTANCE ATOMS=a,b COMPONENTS\n" + PULL + CONTACT + "s: RESTRAINT ARG=c AT=0 SLOPE=40 STRIDE=10\nPRINT ARG=v.x,v.y,v.z FILE=COLVAR FMT=%.9g\n", "cube", SEMI),
    "everything": (CENTRES + "v: DISTANCE ATOMS=a,b COMPONENTS\n" + PULL + CONTACT + "g: GYRATION TYPE=RADIUS ATOMS=A\nh: COORDINATION GROUPA=C GROUPB=C R_0=0.55 NLIST NL_CUTOFF=1.2 NL_STRIDE=7\n"
                   "z: DISTANCE ATOMS=5,400 COMPONENTS\ns: RESTRAINT ARG=c,g,h,z.z AT=0,0,0,0 SLOPE=40,900,20,300\nPRINT ARG=* FILE=COLVAR FMT=%.9g\n", "cube", SEMI),
    "positions": ("v: DISTANCE ATOMS=5,400 COMPONENTS\n" + PULL + "PRINT ARG=* FILE=COLVAR FMT=%.9g\n", "cube", SEMI),
    "tilted": ("v: DISTANCE ATOMS=5,400 COMPONENTS\n" + PULL + "PRINT ARG=* FILE=COLVAR FMT=%.9g\n", "skewed", SEMI),  # only positions: there the sums stay with PLUMED
}
# The card's number of the step in every step instead of late; all launches as late as they may come; the forces in launches of their own; each block sends its numbers to the host by itself;
# the sums in a launch of their own instead of the first blocks of the pair forces; all blocks and threads in random order, and that as late as it may come;
# all pair forces in one launch, where the sums have no place in front;
# the sums in a stream of their own: also as late as they may come, in front of all that the other stream may leave for later, behind all that it can do before, and in turns by chance
WAYS = {"number": {"GMX5X_STEP_NUMBER": "now"}, "late": {"CUDA_ON_CPU_ORDER": "latest"}, "back": {"GMX5X_PLUMED_BACK": "apart"}, "send": {"GMX5X_PLUMED_SEND": "apart"},
        "sums": {"GMX5X_PLUMED_SUMS": "apart"}, "together": {"GMX5X_TOGETHER": "1"}, "scattered": {"CUDA_ON_CPU_SCATTER": "3"}, "scattered_late": {"CUDA_ON_CPU_SCATTER": "5", "CUDA_ON_CPU_ORDER": "latest"},
        **{f"own{n}": {"GMX5X_PLUMED_STREAM": "own", **({"CUDA_ON_CPU_ORDER": order} if order else {})}
           for n, order in {"": "", "_late": "latest", "_first": "main-last", "_last": "side-last", "_random": "random:7"}.items()}}


def go(program, out, way, env):
    (out / way).mkdir(exist_ok=True)
    (out / way / "plumed.dat").write_text((out / "us/plumed.dat").read_text())
    for f in ("COLVAR", "md.trr", "md.edr"):
        if (out / way / f).exists():
            (out / way / f).replace(out / way / f"old_{f}")
    env = {"GMX5X_TOGETHER": "0", "GMX5X_WAVES_PIECES": "0", **env}  # small boxes would have all pair forces in one launch, and other kernels for a direct sum give other bits
    ENV.update(env)
    code = run(out / way, "log", program, "-s", "../md.tpr", "-deffnm", "md", "-plumed", "plumed.dat", ok=False)
    for k in env:
        del ENV[k]
    return code, (out / way / "log.txt").read_text()


def carried(text):  # steps with the sums in front of the pair forces
    m = re.search(r"(\d+) times the sums in front of the pair forces", text)
    return int(m.group(1)) if m else 0


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    program, root = (pathlib.Path(a).resolve() for a in sys.argv[1:3])
    failed = count = 0

    def check(what, good, more):
        nonlocal failed, count
        print("ok  " if good else "FAIL", f"{what:58s} {more}", flush=True)
        failed += not good
        count += 1

    for name in sys.argv[3:] or list(SCRIPTS):
        lines, shape, coupling = SCRIPTS[name]
        for pairs in ("bricks", "all"):
            out  = base.prepare(root, f"{name}_{pairs}", GROUPS + lines, shape, {**coupling, **STEPS})
            many = {"GMX5X_PAIRS": pairs}
            code, text = go(program, out, "us", many)
            path = re.search(r"pairs=\S+ bricks=(\w+)", text)
            card = name not in ("positions", "tilted")
            check(f"{name}, {pairs}: runs", code == 0 and path is not None and (path.group(1) == "none") == (pairs == "all") and ("PLUMED leaves to the card" in text) == card and (carried(text) > 0) == card,
                  f"exit {code}, sums in front {carried(text)} times, {text.strip().splitlines()[-1][:110]}")
            if code:
                continue
            for way, env in WAYS.items():
                code, text = go(program, out, way, {**many, **env})
                other = [f for f in ("md.trr", "md.edr", "COLVAR") if not (out / way / f).exists() or (out / way / f).read_bytes() != (out / "us" / f).read_bytes()]
                rides = card and way not in ("send", "sums", "together") and not way.startswith("own")
                check(f"  {way}: the same bytes", code == 0 and not other and ((carried(text) > 0) == rides or way == "together"), f"exit {code}, sums in front {carried(text)} times" + (f", other bytes: {' '.join(other)}" if other else "") + ("" if code == 0 else ": " + text.strip().splitlines()[-1][:160]))
    print(f"{'FAIL' if failed else 'PASS'}: {count - failed} of {count}")
    return failed != 0


if __name__ == "__main__":
    sys.exit(main())
