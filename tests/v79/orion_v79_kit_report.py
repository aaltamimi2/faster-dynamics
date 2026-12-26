"""orion_v79_kit_report.py RESULTS.txt: what the V79.1 kit has found on one card, in a few lines (ORION)

Tests: good and failed ones, exit codes. Speeds: PL-8 on the lab's boxes against PLUMED on the CPU, both loops in small boxes, restraints and terms in launches of their own."""
import pathlib, re, sys
from collections import defaultdict
text = open(sys.argv[1]).read(); lines = text.splitlines()
start = [k for k, l in enumerate(lines) if l.startswith("=== ") and "sm_" in l]
print("\n".join(lines[k] for k in start[:1]), f"({len(start)} calls of run.sh)" if len(start) > 1 else "")
bad = [l for l in lines if re.search(r"FAIL|exit code [1-9]|: exit [1-9]|card_faults=[1-9]|flags=0x0*[1-9a-f]|stopped", l) and "expected" not in l]
print("\nTests")
for l in lines:
    m = re.match(r"(\S+): exit code (\d+), (\d+) s, (\d+) good, (\d+) not", l)
    if m: print(f"  {m[1]:26s} {m[4]:>4s} good, {m[5]} not, exit {m[2]}, {m[3]} s")
for l in lines:
    if re.match(r"(plumedlib|gmx|small|held)\b.*exit code", l) or re.match(r"engine sm_\d+: ", l): print("  " + l[:150])
runs = defaultdict(lambda: defaultdict(list))
for l in lines:
    m = re.match(r"bias (\S+) run, PLUMED (\w+) \(.*\), (\d+) threads: exit (\d+), (\S+) ns/day, (\S+) us per step", l)
    if m and m[4] == "0": runs[m[1]][f"{m[2]}:{m[3]}"].append(float(m[6]))
NAMES = {"none:1": "without PLUMED", "restraints:1": "  the same, restraints in a launch of their own", "terms:1": "  the same, all bonded terms in a launch of their own", "numbers:1": "  the same, random numbers in every coupling launch",
         "little:1": "PLUMED with one position",
         "0:1": "all of PLUMED on the CPU, 1 thread", "0:8": "all of PLUMED on the CPU, 8 threads", "1:1": "PL-8: sums on the card, 1 thread", "1:8": "PL-8, 8 threads", "back:1": "PL-8, its forces in launches of their own",
         "torch:1": "PL-8, the network by LibTorch"}
for lab, r in runs.items():
    best = lambda k: min(r[k]) if r.get(k) else None
    print(f"\n{lab}: us per step (each run)")
    for k in NAMES:
        if r.get(k): print(f"  {NAMES[k]:52s} {'  '.join(f'{v:8.1f}' for v in r[k])}")
    today = pathlib.Path(sys.argv[1]).parent / "lab" / lab / "today.txt"  # NUMBER us per step, then how: what the lab gets with its present programs
    if today.exists():
        number, how = today.read_text().strip().split(" ", 1)
        print(f"  {'the lab today, ' + how:52s} {float(number):8.1f}" + (f"  -> PL-8 is {float(number) / best('1:1'):.0f} times as fast" if best("1:1") else ""))
    cpu, card, free = min((best(k) for k in ("0:1", "0:8") if best(k)), default=None), best("1:1"), best("none:1")
    if cpu and card: print(f"  -> PL-8 is {cpu / card:.1f} times as fast as PLUMED on the CPU" + (f"; PLUMED costs {card - free:.1f} us per step instead of {cpu - free:.1f}" if free else ""))
    for k, what in (("restraints:1", "restraints in the update save"), ("terms:1", "bonded terms in the update save"), ("numbers:1", "random numbers of the coupling from a table save")):
        if best(k) and free: print(f"  -> {what} {best(k) - free:.2f} us per step")
    if best("back:1") and card: print(f"  -> the way back in one launch saves {best('back:1') - card:.1f} us per step")
    if best("torch:1") and card: print(f"  -> the network without LibTorch saves {best('torch:1') - card:.1f} us per step")
for l in lines:
    m = re.match(r"walkers (\S+), four at once, PLUMED (\d): exit ([\d ]+)ns/day ([\d. ]*)hills ([\d ]*)read from others (\d+)", l)
    if not m: continue
    speeds = [float(x) for x in m[4].split()]
    print(f"\n{m[1]}, four walkers at once on this card, {'sums on the card' if m[2] == '1' else 'all of PLUMED on the CPU'}: {' '.join(m[4].split())} ns/day, together {sum(speeds):.0f}; exit {m[3].strip()}; hills {m[5].strip()}, {m[6]} read from others")
    if len(speeds) != 4 or m[3].split() != ["0"] * 4 or len(set(m[5].split())) != 1 or int(m[6]) == 0: bad.append(l)
field = [l[8:].strip() for l in lines if l.startswith("  field ")]
if field: print("\nReaction field, few charges in the launch of the bonded terms, and where the terms go (KIRA)"); print("\n".join("  " + ("" if l.endswith(" beads") else "  ") + l[:170] for l in field))
virial = [l[9:].strip() for l in lines if l.startswith("  virial ")]
if virial: print("\nDirect Ewald sum on steps with virial: the new kernel (1) and the old one (0), in turns (SOLIS)"); print("\n".join("  " + ("" if l.endswith(" beads") else "  ") + l[:170] for l in virial))
turns = [l for l in lines if re.match(r"turns \S+: exit|TURNS ", l)]
if turns: print("\nA step without PLUMED, with one position, with the whole script, and other ways for its launches, in turns inside one program (us per step)"); print("\n".join(("  " if l.startswith("turns") else "    ") + re.sub("^TURNS ", "", l)[:220] for l in turns))
where = [k for k, l in enumerate(lines) if l.startswith("TIMELINE ")]
if where: print("\nWhere the time of a step goes, by the card's clock"); print("\n".join("  " + l[:360] for k in where for l in lines[max(k - 1, 0):k + 15] if k - 1 <= 0 or l.startswith(("timeline ", "TIMELINE ", "  "))))
several = [l for l in lines if re.match(r"mps \S+", l)]
if several: print("\nWalkers at once on this card, each a process: plain, and with NVIDIA's MPS"); print("\n".join("  " + l[:200] for l in several))
alone = [l for l in lines if re.match(r"bias \S+ alone|  .* median ", l)]
if alone: print("\nPLUMED and the sums alone"); print("\n".join("  " + l.strip()[:150] for l in alone))
small = [l for l in lines if re.match(r"\S+ +\S+ beads: V78 i16|\S+ +V79 with (?:the direct sum|random numbers)", l)]
if small:
    print("\nSmall boxes, ns/day (best of two)")
    num = lambda *v: max((float(x) for x in v if re.fullmatch(r"[\d.]+", x)), default=0)
    for l in small:
        m = re.match(r"(\S+) +(\S+) beads: V78 i16 +(\S+) +(\S+) \| V78 bricks +(\S+) +(\S+) \| V79 +(\S+) +(\S+) ns/day(.*)", l)
        if m:
            i16, bricks, new = num(m[3], m[4]), num(m[5], m[6]), num(m[7], m[8]); old = max(i16, bricks)
            route = re.search(r"loop=(\w+)(?: .*code=(\S+))?", m[9])
            print(f"  {m[1]:14s} {m[2]:>6s} beads  i16 {i16:8.0f}  bricks {bricks:8.0f}  V79 {new:8.0f}  V79/best of V78 {new / old if old else 0:5.2f}   auto takes {route[1] + (' ' + route[2] if route[2] else '') if route else '?'}")
        else: print("  " + l[:200])
print(f"\nNot as it should be: {len(bad)} lines"); print("\n".join("  " + l[:240] for l in bad[:40]))
