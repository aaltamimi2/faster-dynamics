#!/usr/bin/env python3
"""Evidence that card runs of one candidate count for the next (gate_spec.json: carry; the rule is in cg_v79_release_qual_gate.py). No card needed.

    carry.py kernels FROM TO RELEASE            FROM, TO: folders with sm_70.txt ... sm_90.txt, lines "checksum instructions name" as in v792_libgromacs_sm89_sums.txt, and libgromacs.sha256.
                                                Writes RELEASE/carry/kernels.json
    carry.py notes NAME CANDIDATE RELEASE RAW... -- RECEIPT... [LOG=RECEIPT:CASE ...]
                                                looks for the note in all files of the folders or archives RAW, from which the receipts of the candidate (judge/v100.a.lyra) were made. Writes RELEASE/notes/NAME.json.
                                                A log with the note is CASE/RUN/file for the case CASE-RUN or CASE; if no receipt has a case of that name, say which one it is. LYRA's receipts leave out runs that
                                                stop because they have to: for those say LOG=stop:FOLDER, the folder where the same run is with the new image (environment: IMAGE_SHA256)
    carry.py bits CARD.PART BEFORE NOW RELEASE  the same runs with both images (folders of LYRA's kit). Writes RELEASE/proof/CARD.PART.json. Environment: IMAGE_BEFORE, IMAGE_SHA256
    carry.py spot CARD RECEIPT RELEASE          keeps the boxes spot:* of a receipt of v78_boxes.py, made with the new image. Writes RELEASE/proof/CARD.spot.json

A folder RAW with SHA256SUMS has to be complete: every file in the list is read and compared. .tar.gz, .tar.zst and plain files are read; what is in them stays there."""
import collections
import hashlib
import io
import json
import os
import pathlib
import subprocess
import sys
import tarfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from cg_v79_release_qual_gate import images, path_line, places, sha256  # noqa: E402

SPEC = json.loads((pathlib.Path(__file__).resolve().parent / "gate_spec.json").read_text())
NOTE, END, STOP = SPEC["carry"]["note"].encode(), b"GMX5X_PATH_END ", b"GMX5X_V79 STOP "
NUMBERS = (".trr", ".xtc", ".edr", ".gro")                      # positions, velocities, forces and energies. Logs and checkpoints have times and names of machines in them
PACKED = (".tar.gz", ".tgz", ".tar.zst", ".tar")


def write(release, name, content):
    f = pathlib.Path(release) / name
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(content, indent=1) + "\n")
    print(f"wrote {f}")


class Counted(io.RawIOBase):
    """A file that calculates its checksum while it is read, so that nothing has to come over the network twice."""

    def __init__(self, path):
        self.f, self.sum = open(path, "rb"), hashlib.sha256()

    def readable(self):
        return True

    def readinto(self, b):
        n = self.f.readinto(b)
        self.sum.update(memoryview(b)[:n])
        return n

    def rest(self):
        while self.read(1 << 20):
            pass
        return self.sum.hexdigest()


def inside(path):
    """(name, content as a stream) of everything in a file or archive, and at last (None, checksum of the file)."""
    src = Counted(path)
    if not path.name.endswith(PACKED):
        yield path.name, src
    elif path.name.endswith(".zst"):
        p = subprocess.Popen(["zstd", "-dcq", str(path)], stdout=subprocess.PIPE)
        with tarfile.open(fileobj=p.stdout, mode="r|") as tar:
            yield from ((m.name, tar.extractfile(m)) for m in tar if m.isfile())
        p.stdout.read()
        if p.wait():
            sys.exit(f"{path}: zstd can't read it")
    else:
        with tarfile.open(fileobj=io.BufferedReader(src, 1 << 20), mode="r|*") as tar:
            yield from ((m.name, tar.extractfile(m)) for m in tar if m.isfile())
    yield None, src.rest()


def files(raw):
    """{path: checksum in the list, or None} of a folder or a single file."""
    raw = pathlib.Path(raw)
    if raw.is_file():
        return {raw: None}
    if not raw.is_dir():
        sys.exit(f"{raw}: not there")
    there = {f: None for f in sorted(raw.rglob("*")) if f.is_file() and f.name != "SHA256SUMS"}
    if (raw / "SHA256SUMS").is_file():
        listed = {raw / n.strip().lstrip("*"): h for h, n in (line.split(None, 1) for line in (raw / "SHA256SUMS").read_text().splitlines() if line.strip())}
        if set(listed) - set(there):
            sys.exit(f"{raw}: listed, but missing: {', '.join(sorted(q.name for q in set(listed) - set(there))[:5])}")
        there.update(listed)
    return there


def count(stream):
    """How often the note and the engine's closing line are in a file."""
    notes, ends, tail = 0, 0, b""
    while b := stream.read(1 << 22):
        text = tail + b
        cut = text.rfind(b"\n") + 1 if len(text) < 1 << 26 else len(text)            # whole lines only, so that nothing is lost between two pieces
        notes, ends, tail = notes + text.count(NOTE, 0, cut), ends + text.count(END, 0, cut), text[cut:]
    return notes + tail.count(NOTE), ends + tail.count(END)


def stop(raw, log):
    """The line with which a run stopped."""
    there, case = files(raw), log.removeprefix("./").split("/")[0]
    for f, want in sorted(there.items(), key=lambda q: not q[0].name.startswith(case + ".")):          # its own archive first
        for member, stream in inside(f):
            if member is not None and member.removeprefix("./") == log.removeprefix("./"):
                return next((q.decode() for q in reversed(stream.read().splitlines()) if q.startswith(STOP)), None)
    return None


def notes(name, candidate, release, *rest):
    raws, names = rest[:rest.index("--")], rest[rest.index("--") + 1:]
    candidate, said = pathlib.Path(candidate), dict(q.split("=", 1) for q in names if "=" in q)
    names = [q for q in names if "=" not in q]
    receipts = {n: json.loads((candidate / f"{n}.json").read_text()) for n in names}
    cases = {n: set(places(r)) for n, r in receipts.items()}
    out, noted, unnamed, logs, ends, stops = [], collections.defaultdict(dict), [], 0, 0, {}
    for raw in raws:
        there, scanned = files(raw), 0
        for f, want in there.items():
            for member, stream in inside(f):
                if member is None:
                    if want not in (None, stream):
                        sys.exit(f"{f}: other checksum than in the list")
                    scanned += 1
                    continue
                if member.endswith((".trr", ".xtc", ".tpr", ".cpt", ".edr", ".gro")):
                    continue
                n, e = count(stream)
                logs, ends = logs + bool(n or e), ends + e
                if n:
                    way = [q for q in pathlib.PurePosixPath(member).parts if q != "."][:-1]
                    guess = {f"{'-'.join(way[i:j])}" for i in range(len(way)) for j in range(i + 1, len(way) + 1)}
                    hits = [tuple(said[member].split(":", 1))] if member in said else [(r, c) for r in names for c in guess & cases[r] if c.count("-") == max(q.count("-") for q in guess & cases[r])]
                    if not {"-".join(way), *guess} & set().union(*cases.values()) and said.get(member, "").startswith("stop:"):
                        stops[member] = {"before": stop(raw, member), "again": stop(said[member][5:], member), "image_sha256": os.environ["IMAGE_SHA256"]}
                        continue
                    if len(hits) != 1 or hits[0][1] not in cases.get(hits[0][0], ()):
                        unnamed.append(member)
                    for r, c in hits:
                        noted[r][c] = noted[r].get(c, 0) + 1
        out.append({"from": str(raw), "files": len(there), "scanned": scanned})
    write(release, f"notes/{name}.json", {"note": NOTE.decode(), "receipts": {n: sha256(candidate / f"{n}.json") for n in names}, "raw": out, "logs": logs, "ends": ends, "noted": noted, "stops": stops, "unnamed": sorted(set(unnamed))})
    print(f"{logs} logs, {ends} closing lines, with the note: " + (", ".join(f"{r}: {c}" for r, q in noted.items() for c in q) or "none") + "".join(f"\n{k}: {q['before']} | again: {q['again']}" for k, q in stops.items())
          + (f"\nno case for {', '.join(sorted(set(unnamed)))}: say LOG=RECEIPT:CASE or LOG=stop:FOLDER" if unnamed else ""))
    return bool(unnamed)


def kernels(one, two, release):
    def read(folder):
        folder = pathlib.Path(folder)
        lists = {a: [[h, int(n), k] for h, n, k in (line.split(None, 2) for line in (folder / f"{a}.txt").read_text().splitlines() if line.strip())] for a in SPEC["compiler"]["arches"]}
        return {"libgromacs_sha256": (folder / "libgromacs.sha256").read_text().split()[0], "kernels": lists}
    r = {"from": read(one), "to": read(two)}
    write(release, "carry/kernels.json", r)
    other = {a: {tuple(k) for k in r["from"]["kernels"][a]} ^ {tuple(k) for k in r["to"]["kernels"][a]} for a in SPEC["compiler"]["arches"]}
    print("\n".join(f"{a}: {len(r['to']['kernels'][a])} kernels, {len({k[-1] for k in q})} different" for a, q in other.items()))
    return any(other.values())


def bits(name, before, now, release):
    here = {"image_sha256": os.environ["IMAGE_SHA256"], "before_image_sha256": os.environ["IMAGE_BEFORE"]}

    def read(folder):
        runs = collections.defaultdict(lambda: {"sums": {}, "end": None})
        for f, want in files(folder).items():
            for member, stream in inside(f):
                if member is None:
                    if want not in (None, stream):
                        sys.exit(f"{f}: other checksum than in the list")
                    continue
                way = [q for q in pathlib.PurePosixPath(member).parts if q != "."]
                if len(way) < 3:
                    continue
                run = runs["-".join(way[-3:-1])]
                if member.endswith(NUMBERS):
                    run["sums"][way[-1]] = hashlib.sha256(stream.read()).hexdigest()
                elif member.endswith(".log"):
                    run["end"] = next((q for q in reversed(stream.read().decode(errors="replace").splitlines()) if q.startswith(END.decode())), run["end"])
        return {n: (hashlib.sha256(json.dumps(q["sums"], sort_keys=True).encode()).hexdigest() if q["sums"] else None, q["end"]) for n, q in runs.items()}
    one, two = read(before), read(now)
    table = {n: {"bits": two.get(n, (None, None))[0], "bits_before": one.get(n, (None, None))[0], "path_end": two.get(n, (None, None))[1]} for n in sorted({*one, *two}) if any(q.get(n, (None,))[0] for q in (one, two))}
    write(release, f"proof/{name}.json", {**here, "cases": table})
    other = [n for n, c in table.items() if c["bits"] != c["bits_before"]]
    print(f"{len(table) - len(other)} of {len(table)} runs with the same bits" + (f", not {', '.join(other)}" if other else ""))
    return bool(other) or not table


def spot(card, receipt, release):
    r = json.loads(pathlib.Path(receipt).read_text())
    table = {n: {"bits": c.get("bits")} for n, c in r["cases"].items() if n.startswith("spot:")}
    write(release, f"proof/{card}.spot.json", {**{k: v for k, v in r.items() if k != "cases"}, "cases": table})
    print(f"{len(table)} boxes, images {sorted(q[:12] for q in images(r))}")
    return len(table) != SPEC["carry"]["spot"]


if __name__ == "__main__":
    todo = {"kernels": (kernels, 3), "notes": (notes, 6), "bits": (bits, 4), "spot": (spot, 3)}
    what, *args = sys.argv[1:] or [""]
    if what not in todo or len(args) < todo[what][1] or (what == "notes") != ("--" in args) or (what != "notes" and len(args) != todo[what][1]):
        sys.exit(__doc__)
    sys.exit(todo[what][0](*args))
