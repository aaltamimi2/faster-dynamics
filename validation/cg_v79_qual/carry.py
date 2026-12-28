#!/usr/bin/env python3
"""Evidence that card runs of one candidate count for the next (gate_spec.json: carry; the rule is in cg_v79_release_qual_gate.py). No card needed.

    carry.py kernels FROM TO RELEASE            FROM, TO: folders with sm_70.txt ... sm_90.txt, lines "checksum instructions name" as in v792_libgromacs_sm89_sums.txt, and libgromacs.sha256.
                                                Writes RELEASE/carry/kernels.json
    carry.py notes NAME CANDIDATE RELEASE RAW... -- RECEIPT... [LOG=RECEIPT:CASE ...]
                                                looks for the traces in all logs of the folders or archives RAW, from which the receipts of the candidate (judge/v100.a.lyra) were made. Writes RELEASE/notes/NAME.json.
                                                A log with a trace is CASE/RUN/file for the case CASE-RUN or CASE; if no receipt has a case of that name, say which one it is. For runs that stop because they have
                                                to and are in no receipt say LOG=stop:FOLDER, the folder where the same run is with the new image (environment: IMAGE_SHA256)
    carry.py bits CARD.PART BEFORE NOW RELEASE  the same runs with both images (folders of LYRA's kit, with program.txt). Writes RELEASE/proof/CARD.PART.json. Environment: IMAGE_BEFORE, IMAGE_SHA256
    carry.py spot CARD RECEIPT BEFORE NOW RELEASE
                                                keeps the boxes spot:* of a receipt of v78_boxes.py, made with the new image. BEFORE and NOW: LYRA's folders of both runs, whose program.txt says on which card.
                                                Writes RELEASE/proof/CARD.spot.json

A folder RAW with SHA256SUMS has to be complete: every file in the list is read and compared. .tar.gz, .tar.zst and plain files are read; what is in them stays there. A log that is there twice, packed and unpacked, counts once."""
import collections
import hashlib
import io
import json
import os
import pathlib
import re
import subprocess
import sys
import tarfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from cg_v79_release_qual_gate import case_of, images, path_line, places, sha256  # noqa: E402

SPEC = json.loads((pathlib.Path(__file__).resolve().parent / "gate_spec.json").read_text())
TRACES, START, END, STOP = [[w.encode() for w in q] for q in SPEC["carry"]["traces"]], SPEC["carry"]["starts"].encode(), b"GMX5X_PATH_END ", b"GMX5X_V79 STOP "
SAID = re.compile(rb"^GMX5X_[^\n]*", re.M)                      # the lines of the engine. GROMACS has the word PLUMED in the head of every log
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


def unpacked(tar, path):
    """(name, content) of everything in an open archive, and of the archives in it, too: the old tests have one for each input in refused24.tar.zst. An inner name stays as it is."""
    for m in tar:
        if not m.isfile():
            continue
        stream = tar.extractfile(m)
        if not m.name.endswith(PACKED):
            yield m.name, stream
        elif m.name.endswith(".zst"):
            sys.exit(f"{path}: {m.name} is packed with zstd inside another archive, unpack it first")
        else:
            with tarfile.open(fileobj=stream, mode="r|*") as inner:
                yield from unpacked(inner, path)


def inside(path, root=None):
    """(name, content as a stream) of everything in a file or archive, and at last (None, checksum of the file). root: the folder that the name of a plain file starts from."""
    src = Counted(path)
    if not path.name.endswith(PACKED):
        yield str(path.relative_to(root)) if root and root.is_dir() else path.name, src
    elif path.name.endswith(".zst"):
        p = subprocess.Popen(["zstd", "-dcq", str(path)], stdout=subprocess.PIPE)
        with tarfile.open(fileobj=p.stdout, mode="r|") as tar:
            yield from unpacked(tar, path)
        p.stdout.read()
        if p.wait():
            sys.exit(f"{path}: zstd can't read it")
    else:
        with tarfile.open(fileobj=io.BufferedReader(src, 1 << 20), mode="r|*") as tar:
            yield from unpacked(tar, path)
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
    """Whether one of the traces is in a log, how often V79's own loop has started in it, and the checksum of the log. mdrun cuts the closing line off when a run goes on, but never the line of the start."""
    seen, starts, tail, digest = set(), 0, b"", hashlib.sha256()
    while b := stream.read(1 << 22):
        digest.update(b)
        text = tail + b
        cut = text.rfind(b"\n") + 1 if len(text) < 1 << 26 else len(text)            # whole lines only, so that nothing is lost between two pieces
        for line in SAID.findall(text, 0, cut):
            starts += line.startswith(START)
            seen.update(w for q in TRACES for w in q if w in line)
        tail = text[cut:]
    for line in SAID.findall(tail):
        starts += line.startswith(START)
        seen.update(w for q in TRACES for w in q if w in line)
    return any(seen.issuperset(q) for q in TRACES), starts, digest.hexdigest()


def model(folder):
    """The card on which LYRA's kit ran, from program.txt, without the version of the driver."""
    f = pathlib.Path(folder) / "program.txt"
    if not f.is_file():
        sys.exit(f"{f}: not there, so nobody knows the card")
    if files(folder).get(f) not in (None, sha256(f)):
        sys.exit(f"{f}: other checksum than in the list")
    return next((q[5:].split(",")[0].strip() for q in f.read_text().splitlines() if q.startswith("card ")), None)


def stop(raw, log):
    """The line with which a run stopped."""
    there, case = files(raw), log.removeprefix("./").split("/")[0]
    for f, want in sorted(there.items(), key=lambda q: not q[0].name.startswith(case + ".")):          # its own archive first
        for member, stream in inside(f, pathlib.Path(raw)):
            if member is not None and member.removeprefix("./") == log.removeprefix("./"):
                return next((q.decode() for q in reversed(stream.read().splitlines()) if q.startswith(STOP)), None)
    return None


def notes(name, candidate, release, *rest):
    raws, names = rest[:rest.index("--")], rest[rest.index("--") + 1:]
    candidate, said = pathlib.Path(candidate), dict(q.split("=", 1) for q in names if "=" in q)
    names = [q for q in names if "=" not in q]
    receipts = {n: json.loads((candidate / f"{n}.json").read_text()) for n in names}
    cases = {n: set(places(r)) for n, r in receipts.items()}
    out, noted, unnamed, logs, starts, stops, twice = [], collections.defaultdict(dict), [], 0, 0, {}, set()
    for raw in raws:
        there, scanned = files(raw), 0
        for f, want in there.items():
            for member, stream in inside(f, pathlib.Path(raw)):
                if member is None:
                    if want not in (None, stream):
                        sys.exit(f"{f}: other checksum than in the list")
                    scanned += 1
                    continue
                if not member.endswith(".log"):            # both traces are in mdrun's own log
                    continue
                member = member.removeprefix("./")
                found, n, digest = count(stream)
                if (member, digest) in twice:
                    continue
                twice.add((member, digest))
                logs, starts = logs + bool(n), starts + n
                if found:
                    hits = [tuple(said[member].split(":", 1))] if member in said else [(r, c) for r in names for c in case_of(member, receipts[r])]
                    if said.get(member, "").startswith("stop:") and not any(case_of(member, r) for r in receipts.values()):
                        stops[member] = {"before": stop(raw, member), "again": stop(said[member][5:], member), "image_sha256": os.environ["IMAGE_SHA256"]}
                        continue
                    if len(hits) != 1 or hits[0][1] not in cases.get(hits[0][0], ()):
                        unnamed.append(member)
                    for r, c in hits:
                        noted[r][c] = noted[r].get(c, 0) + 1
        out.append({"from": str(raw), "files": len(there), "scanned": scanned})
    write(release, f"notes/{name}.json", {"traces": SPEC["carry"]["traces"], "receipts": {n: sha256(candidate / f"{n}.json") for n in names}, "raw": out, "logs": logs, "starts": starts, "noted": noted, "stops": stops, "unnamed": sorted(set(unnamed))})
    print(f"{logs} logs of V79's own loop, {starts} starts, with a trace: " + (", ".join(f"{r}: {c}" for r, q in noted.items() for c in q) or "none") + "".join(f"\n{k}: {q['before']} | again: {q['again']}" for k, q in stops.items())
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
    here = {"image_sha256": os.environ["IMAGE_SHA256"], "before_image_sha256": os.environ["IMAGE_BEFORE"], "card": model(now), "card_before": model(before)}

    def read(folder):
        runs = collections.defaultdict(lambda: {"sums": {}, "end": None})
        for f, want in files(folder).items():
            for member, stream in inside(f, pathlib.Path(folder)):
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
    table = {n: {"bits": two.get(n, (None, None))[0], "bits_before": one.get(n, (None, None))[0], "path_end": two.get(n, (None, None))[1], "path_end_before": one.get(n, (None, None))[1]} for n in sorted({*one, *two}) if any(q.get(n, (None,))[0] for q in (one, two))}
    write(release, f"proof/{name}.json", {**here, "cases": table})
    outside = [n for n, c in table.items() if n in SPEC["carry"]["own_loop"]["outside"] and not c["path_end"] and not c["path_end_before"]]       # GROMACS's own code, which doesn't repeat its bits
    other = [n for n, c in table.items() if c["bits"] != c["bits_before"] and n not in outside]
    print(f"{len(table) - len(other) - len(outside)} of {len(table) - len(outside)} runs with the same bits" + (f", not {', '.join(other)}" if other else "") + (f"; not compared, because GROMACS's own code ran them: {', '.join(outside)}" if outside else ""))
    print(f"cards: {here['card_before']} before, {here['card']} now")
    return bool(other) or not table or here["card"] != here["card_before"]


def spot(card, receipt, before, now, release):
    r, rare = json.loads(pathlib.Path(receipt).read_text()), SPEC["carry"]["never_repeat"]
    table = {n: c if n in rare else {"bits": c.get("bits")} for n, c in r["cases"].items() if n.startswith("spot:")}
    write(release, f"proof/{card}.spot.json", {**{k: v for k, v in r.items() if k != "cases"}, "card": model(now), "card_before": model(before), "cases": table})
    print(f"{len(table)} boxes, {sum(n in rare for n in table)} of them judged in full, images {sorted(q[:12] for q in images(r))}, cards: {model(before)} before, {model(now)} now")
    return len(table) != SPEC["carry"]["spot"] or not set(rare) <= set(table) or model(before) != model(now)


if __name__ == "__main__":
    todo = {"kernels": (kernels, 3), "notes": (notes, 6), "bits": (bits, 4), "spot": (spot, 5)}
    what, *args = sys.argv[1:] or [""]
    if what not in todo or len(args) < todo[what][1] or (what == "notes") != ("--" in args) or (what != "notes" and len(args) != todo[what][1]):
        sys.exit(__doc__)
    sys.exit(todo[what][0](*args))
