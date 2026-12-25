# One line per kernel of a compiler log with -Xptxas -v and a last line "exit code N": registers, spills, shared memory. Exit code 1 if anything spills or the
# compiler said anything.        usage: python3 solis_spill_table.py LOG TITLE
import re, sys
from subprocess import run
rows, other, name, spill, memory, code = [], [], None, None, "", "?"
for l in open(sys.argv[1], errors="replace"):
    if m := re.search(r"Compiling entry function '([^']+)'", l): name = m[1]
    elif m := re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", l): spill = int(m[1]) + int(m[2])
    elif m := re.search(r"Used (\d+) registers.*", l):
        if name: rows.append((name, int(m[1]), spill, *(int(n[1]) if (n := re.search(r"(\d+) bytes " + k, l)) else 0 for k in ("smem", "cmem\\[0\\]")))); name = None
    elif m := re.search(r"compiler memory (.*)", l): memory = m[1]
    elif m := re.search(r"^exit code (\d+)", l): code = m[1]
    elif l.strip() and not re.search(r"^ptxas info\s*: \(C|^ptxas info\s*:\s*0 bytes gmem|bytes gmem|Function properties|stack frame", l): other.append(l.strip())
names = run(["c++filt"], input="\n".join(r[0] for r in rows), capture_output=True, text=True).stdout.split("\n")
spilled = [r for r in rows if r[2]]
print(f"{sys.argv[2]}: {len(rows)} kernels, {len(spilled)} with spills, {len(other)} messages, exit code {code}" + (f", compiler {memory}" if memory else ""))
for r, n in zip(rows, names):
    n = re.sub(r"gmx5x::v79::|\(anonymous namespace\)::|\bvoid ", "", n); n = re.sub(r"\((bool|int)\)", "", n); depth, short = 0, ""
    for c in n:
        depth += (c == "<") - (c == ">" and depth > 0)
        if c == "(" and depth == 0: break
        short += c
    print(f"    {r[1]:4d} registers {r[2]:5d} spill bytes {r[3]:6d} shared {r[4]:5d} arguments  {short[:110]}")
for l in other[:12]: print("    " + l[:200])
sys.exit(1 if spilled or other or not rows or code != "0" else 0)
