#!/usr/bin/env python3
"""results.py OUT: what run_on_card.sh has found, in short: kernels that are not clean, the variants, the tests, the times beside those of V78."""
import collections, pathlib, re, subprocess, sys

out = pathlib.Path(sys.argv[1])
ARCH = [70, 75, 80, 86, 89, 90]


def kernels(text):  # mangled name -> registers, spill bytes, stack bytes
    found, name, spill, stack = {}, None, 0, 0
    for l in text.splitlines():
        if m := re.search(r"Compiling entry function '([^']+)'", l): name, spill, stack = m[1], 0, 0
        elif m := re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", l): stack, spill = int(m[1]), int(m[2]) + int(m[3])
        elif (m := re.search(r"Used (\d+) registers", l)) and name: found[name] = (int(m[1]), spill, stack); name = None
    return found


def readable(names):
    names = list(names)
    text = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True).stdout.split("\n")
    short = lambda t: re.sub(r"\((bool|int)\)", "", re.sub(r"gmx5x::v79::|\bvoid ", "", t)).split("(")[0]
    return {n: short(t) for n, t in zip(names, text)}


def messages(text):
    return [l.strip()[:160] for l in text.splitlines() if re.search(r"warning|error", l, re.I)]


if (out / "card.txt").exists(): print((out / "card.txt").read_text().strip(), "\n")
print("== kernels: registers / spill bytes / stack bytes, only those that are not clean")
table = collections.defaultdict(dict)
for a in ARCH:
    f = out / f"kernels_{a}.txt"
    if not f.exists(): continue
    t = f.read_text(); k = kernels(t)
    print(f"sm_{a}: {len(k)} kernels, {sum(v[1] > 0 for v in k.values())} spill, {sum(v[2] > 0 for v in k.values())} with a stack, {len(messages(t))} messages, {t.strip().splitlines()[-1]}")
    for m in messages(t)[:3]: print("   ", m)
    for n, v in k.items(): table[n][a] = v
names = readable(table)
for n in sorted(table, key=names.get):
    if any(v[1] or v[2] for v in table[n].values()):
        print(f"  {names[n]:30s}", "  ".join(f"{a}: {'/'.join(map(str, table[n][a]))}" for a in ARCH if a in table[n]))
flags = {}
rows = collections.defaultdict(dict)
for f in sorted(out.glob("var_*_*.txt")):
    a, i = map(int, re.findall(r"\d+", f.stem)); t = f.read_text(); flags[i] = t.strip().splitlines()[-1].split("flags", 1)[-1].strip()
    if messages(t): print("variant", i, a, messages(t)[0])
    for n, v in kernels(t).items(): rows[n].setdefault(i, {})[a] = v
if flags:
    print("== variants: spill + stack bytes on sm_" + ", ".join(map(str, ARCH)))
    names = readable(rows)
    for n in sorted(rows, key=names.get):
        print(f"  {names[n]}")
        for i in sorted(rows[n]): print(f"    {flags[i]:22s}", " ".join(f"{sum(rows[n][i][a][1:]):5d}" if a in rows[n][i] else "    -" for a in ARCH), "  registers", " ".join(f"{rows[n][i][a][0]:3d}" if a in rows[n][i] else "  -" for a in ARCH))
    print("  sum of all kernels")
    for i in sorted(flags): print(f"    {flags[i]:22s}", " ".join(f"{sum(sum(r[i][a][1:]) for r in rows.values() if i in r and a in r[i]):5d}" for a in ARCH))
print("== tests")
for f in ["lists.txt", "pairs.txt", *sorted(p.name for p in out.glob("ways_*.txt")), "big.txt", "tpr.txt"]:
    if not (out / f).exists(): continue
    t = (out / f).read_text(); lines = t.strip().splitlines()
    force = [float(x) for x in re.findall(r"force error ([\d.e+-]+) rms", t)]; most = [float(x) for x in re.findall(r"rms, ([\d.e+-]+) at most", t)]; bar = [float(x) for x in re.findall(r"virial ([\d.]+) bar", t)]
    print(f"  {f:28s} {lines[-1] if lines else 'empty':34s} FAIL lines {t.count('FAIL')}", f"| rms {max(force):.1e}, one bead {max(most):.1e}, virial {max(bar):.4f} bar" if force else "")
    for i, l in enumerate(lines):
        if "FAIL" in l: print("     ", l.strip()[:200])
if (out / "times.txt").exists():
    t = (out / "times.txt").read_text().rstrip(); wrong = [l.split()[0] for l in t.splitlines() if re.search(r"FAIL|FLAGS|error", l)]
    print(f"== times, us: {sum(l.count(' | ') > 1 and 'us;' not in l for l in t.splitlines())} systems, wrong flags or errors in {len(wrong)}", *wrong[:12]); print(t)
if (out / "times78.txt").exists(): print("== V78 on the same systems"); print((out / "times78.txt").read_text().rstrip())
for f in sorted(out.glob("build_*.txt")):
    t = f.read_text()
    if "exit 0" not in t: print("== did not compile:", f.name, *[l[:200] for l in t.splitlines() if "error" in l][:4], sep="\n   ")
sets = {re.findall(r"\d+", f.stem)[0]: f.read_text().strip().splitlines()[-1].split("flags", 1)[-1].strip() for f in out.glob("build_t_time_*.txt")}
if sets: print("== whole programs with variants of the kernels")
for i in sorted(sets):
    for name in ("varpairs", "vartimes"):
        f = out / f"{name}_{i}.txt"
        if not f.exists(): print(f"  {sets[i]}: no {name}"); continue
        lines = f.read_text().rstrip().splitlines()
        if name == "varpairs": print(f"  {sets[i]:28s} {lines[-1] if lines else 'empty'}", *[l.strip()[:200] for l in lines if "FAIL" in l][:4], sep="\n     " if any("FAIL" in l for l in lines) else "")
        else: print(*["    " + l[:150] for l in lines[2 if i != min(sets) else 1:]], sep="\n")
