#!/usr/bin/env python3
"""CG-V79: what the card does in a step, from a trace of all its kernels by its own clock (ORION; the trace is made by SOLIS's libsolis_cupti.so)

  orion_v79_timeline.py TRACE [FIRST [COUNT]]     the mean of COUNT steps (default: the last quarter), then one step as it was

A step ends with the update. "between" is the time without any kernel: gaps between launches, copies, and waiting for the host.
"""
import ctypes, re, shutil, statistics, subprocess, sys


def readable(names):
    """C++ names as in the source, with c++filt or, where there is none, with the C++ library itself"""
    if shutil.which("c++filt"):
        return subprocess.run(["c++filt"], input="\n".join(names), text=True, capture_output=True).stdout.splitlines()
    try:
        demangle = ctypes.CDLL("libstdc++.so.6").__cxa_demangle
    except OSError:
        return names
    demangle.restype, demangle.argtypes = ctypes.c_char_p, [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    return [(demangle(n.encode(), None, None, None) or n.encode()).decode() for n in names]


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    rows  = [line.split("\t") for line in open(sys.argv[1]).read().splitlines()[1:-1]]
    rows  = [r for r in rows if r[0] == "K" and len(r) > 14]
    names = sorted({r[14] for r in rows})
    clear = dict(zip(names, readable(names)))

    def short(n):
        n = clear.get(n, n).replace("gmx5x::v79::", "").replace("gmx5x::", "").replace("(anonymous namespace)::", "").replace("void ", "")
        return re.sub(r"\((?!anonymous).*$", "", n)[:100]

    kernels = sorted((int(r[1]) / 1e3, int(r[2]) / 1e3, short(r[14])) for r in rows)
    ends    = [k for k, (_, _, n) in enumerate(kernels) if re.search(r"updateKernel|update.*Kernel|stepKernel", n)]
    if len(ends) < 9:
        raise SystemExit(f"only {len(ends)} steps in this trace")
    first = int(sys.argv[2]) if len(sys.argv) > 2 else len(ends) * 3 // 4
    count = min(int(sys.argv[3]) if len(sys.argv) > 3 else len(ends), len(ends) - 1 - first)
    if count < 1:
        raise SystemExit("not so many steps")
    window, total = kernels[ends[first] + 1:ends[first + count] + 1], kernels[ends[first + count]][1] - kernels[ends[first]][1]
    kinds = {}
    for s, e, n in window:
        kinds.setdefault(n, []).append(e - s)
    busy = sum(sum(v) for v in kinds.values())
    lengths = [kernels[b][1] - kernels[a][1] for a, b in zip(ends[first:first + count], ends[first + 1:first + count + 1])]
    print(f"TIMELINE {count} steps: {total / count:.2f} us per step (median {statistics.median(lengths):.2f}), kernels {busy / count:.2f}, between {(total - busy) / count:.2f}, {len(window) / count:.2f} launches")
    order = sorted(kinds.items(), key=lambda z: -sum(z[1]))
    for n, v in order[:12]:
        print(f"  {sum(v) / count:7.2f} us per step  {len(v) / count:5.2f} times  {statistics.median(v):7.2f} us each  {n}")
    if order[12:]:
        print(f"  {sum(sum(v) for _, v in order[12:]) / count:7.2f} us per step  {sum(len(v) for _, v in order[12:]) / count:5.2f} times  in {len(order) - 12} other kernels")
    k = min(range(count), key=lambda i: abs(lengths[i] - statistics.median(lengths)))
    start = kernels[ends[first + k]][1]
    print("  one step: " + ", ".join(f"{n.split('<')[0]} {s - start:.1f} to {e - start:.1f}" for s, e, n in kernels[ends[first + k] + 1:ends[first + k + 1] + 1]))


if __name__ == "__main__":
    main()
