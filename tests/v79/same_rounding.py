#!/usr/bin/env python3
# same_rounding.py ENGINE.ptx [-v]: do kernels that compute the same numbers also round them alike? (ORION)
# "a a + b b" becomes fma(a, a, b b) or fma(b, b, a a), as the compiler likes, and it decides for every kernel anew. The bonded forces, the sites, the excluded pairs and the
# lines of the mesh exist in several kernels, with and without virial and energies. If two of them fuse such a sum in another order, a step that is written ends with
# other last bits than the same step without output. That isn't an error of the physics, but the contract promises the same bits. Cure: write the sum with fmaf().
# PTX: nvcc ... -ptx, or cuobjdump -ptx ENGINE.o > ENGINE.ptx. Not seen here: "a b - c d" and "x - a b", which ptxas may fuse later; only fmaf() is safe there.
# Exit code: 0 all alike, 1 not, 2 a kernel is missing.
import collections, itertools, re, subprocess, sys, zlib
sys.setrecursionlimit(100000)
text = open(sys.argv[1]).read()
starts = [(m.start(), m.group(1)) for m in re.finditer(r"\.entry ([A-Za-z0-9_$]+)\(", text)]
names = subprocess.run(["c++filt"], input="\n".join(n for _, n in starts), capture_output=True, text=True, check=True).stdout.split("\n")
body = {name.replace("gmx5x::v79::", "").split("(")[0].replace("void ", ""): text[at:(starts[k + 1][0] if k + 1 < len(starts) else len(text))] for k, ((at, _), name) in enumerate(zip(starts, names))}
COMMUTE = ("add", "mul", "min", "max", "and", "or", "xor")


def sums(code):  # {(type, the two products): which of them is fused}
    writes = collections.defaultdict(list)
    for line in code.split("\n"):
        m = re.match(r"\s*(?:@!?%p\d+\s+)?([a-z][a-z0-9_.]*)\s+(.*?);?\s*$", line)
        if not m or m.group(1).startswith(("st.", "bra", "call", "ret", "bar", "membar", "param", "prefetch")): continue
        part = [p.strip() for p in re.split(r",(?![^\[{]*[\]}])", m.group(2))]
        for r in re.findall(r"%[a-z]+\d+", part[0]): writes[r].append((m.group(1), part[1:]))
    memo, busy = {}, set()

    def value(r):  # the expression that a register holds
        if not re.fullmatch(r"%[a-z]+\d+", r): return r
        if r in memo: return memo[r]
        w = writes.get(r, [])
        if len(w) != 1 or r in busy: return "phi"
        busy.add(r)
        op, a = w[0]
        if op.startswith("ld.param"):
            m = re.search(r"_param_0\+(\d+)", a[0])  # the first argument is the State everywhere, so its members have the same names
            e = f"State+{m.group(1)}" if m else "argument"
        elif op.startswith(("ld", "atom")): e = "memory"
        elif op.startswith(("mov", "cvta")): e = value(a[0])
        else:
            a = [value(x) for x in a]
            if op.split(".")[0] in COMMUTE: a.sort()
            if op.split(".")[0] in ("fma", "mad"): a[:2] = sorted(a[:2])
            e = f"{op}({','.join(a)})"
            if len(e) > 4000: e = f"{op}#{zlib.crc32(e.encode())}"
        busy.discard(r)
        memo[r] = e
        return e

    out = collections.defaultdict(set)
    for w in list(writes.values()):
        if len(w) != 1 or w[0][0] not in ("fma.rn.f32", "fma.rn.f64"): continue
        a = w[0][1]
        t = writes.get(a[2], [])
        if len(t) != 1 or not re.match(r"mul\.(rn\.)?f", t[0][0]): continue
        one, two = tuple(sorted(map(value, a[:2]))), tuple(sorted(map(value, t[0][1])))
        if one != two and "phi" not in one + two: out[w[0][0][-3:], frozenset([one, two])].add(one)
    return out


GROUPS = [(f"bonded terms, tilted={t}", rf"kira::(termsKernel<{t}, |termsAndKernel<{t}, |updateKernel<\w+, {t}, 2>)") for t in ("true", "false")]
GROUPS += [("sites, tilted=true", r"kira::(buildSitesKernel<true, |updateKernel<\w+, true, [12]>)"), ("sites, tilted=false", r"kira::(buildSitesKernel<false, |updateKernel<\w+, false, [12]>)")]
GROUPS += [("spread forces of sites", r"kira::(spreadSitesKernel|updateKernel<\w+, \w+, [12]>)")]
GROUPS += [(f"excluded pairs, form {k}", rf"nb::excludedKernel<\d, {k}>") for k in (4, 5)]
GROUPS += [(f"lines of the mesh, tilted={t}", rf"ewald::linesKernel<\w+, {t}>") for t in ("true", "false")]
bad = missing = 0
cache = {}
for what, pattern in GROUPS:
    kernels = [n for n in body if re.match(pattern, n)]
    for n in kernels: cache[n] = cache.get(n) or sums(body[n])
    if len(kernels) < 2:
        print(f"--   {what:34s} fewer than two kernels: {kernels}")
        missing += 1
        continue
    common, wrong = set(), {}
    for a, b in itertools.combinations(kernels, 2):
        both = set(cache[a]) & set(cache[b])
        common |= both
        for s in both:
            if cache[a][s] != cache[b][s]: wrong.setdefault(s, (a, b))
    print(f"{'FAIL' if wrong else 'ok  '} {what:34s} {len(kernels)} kernels, {len(common)} sums of two products in more than one of them, {len(wrong)} fused in another order"
          + (f" ({sum(s[0] == 'f32' for s in wrong)} single, {sum(s[0] == 'f64' for s in wrong)} double precision)" if wrong else ""))
    bad += bool(wrong)
    if "-v" in sys.argv:
        for s, (a, b) in wrong.items():
            print(f"       {s[0]} in {a} and {b}:")
            for p in s[1]: print("          ", " * ".join(x if len(x) < 100 else x[:100] + "..." for x in p))
sys.exit(1 if bad else 2 if missing else 0)
