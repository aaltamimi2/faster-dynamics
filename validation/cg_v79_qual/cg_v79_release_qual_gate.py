#!/usr/bin/env python3
"""Release gate of CG-V79: reads the receipts of all lanes, calculates every verdict again, and says PASS or FAIL.

    cg_v79_release_qual_gate.py RELEASE --previous LAST_RELEASE [--carried CANDIDATE] [--json OUT]        exit code 0 = PASS, 1 = FAIL, 2 = can't read

RELEASE is a folder:
    release.json              {"engine": "v79", "patch": FILE, "patch_sha256", "image_sha256", "gmx_sha256", "libgromacs_sha256", "rulings": [...]}
    SHA256SUMS.txt            of everything below
    compiler/*.json           report of the compiler gate (six architectures)
    census/*.json             census.py --json of every run input that was used as a test
    judge/CARD.json           double-precision judge: cases with "tpr_sha256" and "checks" {name: {"value", "limit"}}
    judge/CARD.NAME.json      more receipts of the same card. If gate_spec.json lists NAME under "whole_program", every case also needs "path_end", the line with which the engine ends
    judge/CARD.PART.lyra.json LYRA's card kit for V79, one receipt for each part of it (gate_spec.json: parts)
    judge/CARD.boxes.json     v78_boxes.py: LYRA's checks B to D of V78's loop, cases with "bits", a checksum over the results
    drift/CARD.json           energy drift, rows with mean and limit, and "paths" {field: {value: how often}} over all starts: "loop" from the GMX5X_ROUTE lines, "flags", "fallbacks" and "card_faults"
                              from the GMX5X_PATH_END lines
    long/CARD.json            long_runs.py: runs that only look for rare faults, cases with "tpr_sha256", "stops", and the lines GMX5X_PATH, GMX5X_PATH_END and
                              GMX5X_NATIVE complete of all starts as "path", "path_end" and "complete"
    crowd/CARD.json           crowd.py: V78's loop with 1,734 charges in one droplet, cases with "tpr_sha256", "exit_code", "steps", "path_end" and "control", the same input with the last release
                              ("exit_code", "steps", "path_end"); "control_image_sha256"
    speed/CARD.json           paired timing against the last release
    speed/CARD.repeats.json   boxes timed again because the rounds of one engine differed by more than 1 %
    workflow/CARD.json        qualify.py: whole workflows of all archetypes
    plumed/CARD.json          plumed_kit.py check: "plumed" {"version", "libtorch"}, cases with "script_sha256", "path_end" (one line per start) and "checks" {name: {"value", "limit"}}
                              "variables" is what the engine says about PLUMED, one line per start; the numbers on_card and network come from it and from PLUMED's own log
    refusals/*.json           inputs that the engine has to refuse: "tpr_sha256", "exit_code", "reason", "files_written"
    taken/CARD.json           refusals.py take: inputs that the last release refused and this one takes, started with the launcher: "tpr_sha256", "exit_code", "path_end", "facts"
    mutations/*.json          planted errors: {name: {"detected": true}}
    release.json              "ran_on" {KIND/NAME: model}: the card, where a receipt doesn't say it itself ("card") and gate_spec.json allows more than one (models)
  only if card runs of an earlier candidate count for this image (--carried, rule at the end; carry.py writes these receipts):
    release.json              "carries": {"image_sha256", "receipts_sha256" = checksum of the candidate's SHA256SUMS.txt}; BUILD_MANIFEST.txt in both folders
    carry/kernels.json        "from" and "to": {"libgromacs_sha256", "kernels": {architecture: [[checksum, instructions, name], ...]}}
    notes/*.json              who has a trace in the log: "traces", "receipts" {KIND/NAME: checksum}, "noted" {KIND/NAME: {case: logs}}, "raw" [{"files", "scanned"}], "logs", "starts" (of V79's own loop), "unnamed",
                              "stops" {log: {"before", "again", "image_sha256"}}: runs that stop because they have to and are in no receipt. The flags have to be the same, and a stop at the start stays one
    proof/CARD.spot.json      the boxes spot:* of judge/CARD.boxes.json with this image: cases with "bits", those that never repeat with everything; "card" and "card_before", the models
    proof/CARD.PART.json      part PART of LYRA's kit with both images: cases with "bits", "bits_before"; "card" and "card_before"

Rules
  - A verdict in a receipt is never believed: value and limit are compared again, and a receipt that disagrees with its own numbers fails.
  - Limits may not be wider than those in gate_spec.json.
  - What a test covers is read from the run input or the PLUMED script itself (census), not from its name. Every feature in support.json needs evidence.
  - Whatever the last release was tested with has to be there again on the same card (--previous), LYRA's parts on the same or another card of its architecture. An input that it had to refuse is refused again, or it is judged now, under its old name.
    Another input will do instead if the census finds the reason in both: a feature that is still refused, and was tested, or one of those that this release takes for the first time (gate_spec.json: taken),
    and was judged. For V79.2 LYRA's part h has a new list of refused inputs, which replaces the one in part a.
  - Features that are taken for the first time also run through the launcher, on two cards. It gives mdrun more than the input: -nb gpu alone stopped several energy groups before the engine saw them (ORION, 2026-12-27).
  - V78's lists of charges stopped with flag 0x80000 when four parts of a brick weren't enough. V79.2 makes up to 32. In real boxes this happens once in some ten million lists, so a run without a stop would
    prove nothing. In the box of crowd.py it is one in some hundred, and the last release has to stop there, on the same card from the same start (crowd): only then does this release's run count.
  - A case without numbers, but with "bits", keeps the verdict of the last release if it has the same bits there, on the same card (NEON, 2026-12-25). The gate then compares the numbers of then with their limits.
  - Every part of LYRA's card kit has to be there from at least two cards. No other rule notices a part that never ran: part d has no feature of its own, but it is the only one with spots so dense that the
    lists of V79 once lost pairs there without a flag (2026-12-25).
  - All receipts have to name this image or its libgromacs.
  - A run without the engine's closing line fails: if mdrun quietly fell back to GROMACS's own loop, all numbers would be right. Runs that stop because they have to have no such line. LYRA's receipts list them
    in "stopped", with the checks of everything until then. They count like the other cases, also where the last release went through (NEON, 2026-12-27), and the verdict names each of them.
  - Kernels that run side by side could overtake each other. The engine looks at every graph it records and stops if it isn't one chain ("the captured graph is not one chain"). That is the proof, and it is in no receipt:
    in V79's own loop all_serial is a fixed word and graph_edges is calculated from graph_nodes, so comparing them here only shows that the line is complete.
  - Two models of one card may count as one (gate_spec.json: models). Every receipt has to say which one it was, and the verdict tells.
  - After a flag the universal loop repeats the same steps. If the flag doesn't come again, the loop goes on and counts a fault of the card (card_faults); the flags stay 0x0. A race between our own kernels
    looks the same, so a test with such a fault fails. Two kinds of repeats V79.1 only notes in the log: with forces above 8,192 kJ/(mol nm), and before the mesh goes over to
    separate launches. V79.2 RC2 notes a third one: the flag came up in a step that had to begin again anyway, because the box had left the range of the plans. My kit counts these notes itself, as uncounted_repeats
    behind the closing line, so such a run fails until somebody has looked at it. If it comes again on another card, the program is wrong. V78's loop repeats nothing and doesn't have this field.
  - From V79.1 on PLUMED leaves centres, gyration tensors and contacts to the card, and it calculates simple networks without LibTorch. All numbers would be right, too, if it had done neither. So every PLUMED case
    says who calculated its variables (on_card, network), and those with something on the card are there a second time as NAME.cpu, run as V79.0 did.
  - Rare faults only show up in long runs. gate_spec.json says how many searches they need in boxes like those in which V77's charge lists failed (long_run). Only runs count in which the universal
    loop used the mesh and lists of charges: V78's loop, the direct sum and all pairs without lists (up to 384 charges) would test something else. A stop fails the release wherever it happens.
    If a flag comes back even with fresh tables, the loop makes new lists with more room and goes on with flags=0x0 card_faults=0. A sort that fails each time from the same state would end like that,
    and a mix-up that fills no list shows at most as a warning. So the long runs may have neither warnings nor new lists of this kind (new_plans). Those for a box that has changed its size (new_boxes) are harmless.
    Charges that crowd together after the start fill a list, too (HELD_22, 2026-12-25). Then NEON may accept the new lists of this one run by a ruling, if a count of the partners from the positions alone
    shows the crowding. The searches of such a run don't count.
  - GMX5X_LOOP=auto leaves V78's loop where its lists could run full, or it takes V78's older lists (i16) in a small box that is too low for V78's bricks. The floor of the speed counts there, too. V79.0 had an
    exception for W3_POPG_pme, which ended with V79.1 (NEON, 2026-12-26). In the mean of a card a box that ran other code than in V78 counts as 1.00 at most: a gain there must not hide a loss in the others.
  - V78's loop counts its older lists as a fallback. That is no fault if the engine has chosen them and says so (GMX5X_ROUTE ... code=low-box GMX5X_NB=i16). Without this line it's a silent fallback and fails.
  - If a box was timed again, all rounds of both timings count, by their median. Which boxes are timed again depends on the scatter of either engine, never on who was faster.
  - A failed number may be accepted by a ruling in release.json: {"check": exact name, "by": who, "why": reason}. It stays visible in the verdict.
  - Card runs of one candidate may count for the next (NEON, 2026-12-27, before RC2 of V79.2 existed; gate_spec.json: carry). The two may only differ in the lines of the host code that the spec names, and these
    do the same as before until the engine has written one of two traces into its log. So: (1) every kernel of all six architectures is the same; (2) the patches differ in nothing but those lines, and all other
    programs have the same checksum; (3) somebody has looked for the traces in all logs, and a case that has one ran again with this image, which counts whatever it says. Where the logs are gone, all cases of the
    receipt ran again, and both results count; (4) every other case counts as it is, a FAIL like a PASS: if it ran again all the same, both count; (5) on every card the boxes spot:* give the same bits with both
    images, and on two cards a part that runs in V79's own loop does, too, each on the same model of the card. The two boxes with cholesterol never repeat and are judged in full with this image, by at least the same checks as before;
    (6) the verdict names every receipt that comes from the candidate. And what the candidate got wrong has to be right with this image itself, on two cards (again). If one of these fails, the release fails, and no ruling helps:
    then everything has to run again.
"""
import argparse
import collections
import copy
import difflib
import hashlib
import json
import math
import pathlib
import re
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
RULED = re.compile(r"(judge|drift|speed|plumed)/|long/[^:]*: lists$")  # what a ruling can accept: measured numbers, and new lists of a long run, but never its stops, faults or warnings
HASHES = ("image_sha256", "sif_sha256", "binary_sha256", "libgromacs_sha256")
VERDICTS = ("pass", "passed", "verdict", "status", "ok", "all_pass", "gate_pass", "complete", "detected")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def walk(tree, path=()):
    """All dictionaries of a receipt with their place in it."""
    if isinstance(tree, dict):
        yield path, tree
        for k, v in tree.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(tree, list):
        for i, v in enumerate(tree):
            yield from walk(v, path + (str(v.get("id", i)) if isinstance(v, dict) else str(i),))


def said(node):
    """What a receipt itself says about a node: True, False or None."""
    out = [v if isinstance(v, bool) else v.upper().startswith(("PASS", "OK")) for k, v in node.items() if k in VERDICTS and (isinstance(v, bool) or (isinstance(v, str) and v))]
    return all(out) if out else None


def cases(receipt):
    """Test cases of a judge or workflow receipt, whichever of the known forms it has."""
    if "cases" in receipt:
        return receipt["cases"]
    if "items" in receipt.get("body", {}):
        return {i["id"]: i for i in receipt["body"]["items"]}
    if "runs" in receipt:
        return receipt["runs"]
    return {k: v for k, v in receipt.items() if isinstance(v, dict) and "checks" in v}


def must_be_refused(case):
    """An input that has to end with an error. LYRA's SCHED receipts don't name the kind of a case, but only those inputs have a check for the reason in the log."""
    return case.get("kind") == "refusal" or "token_in_log" in case.get("checks", {})


def path_line(text):
    return dict(re.findall(r"(\w+)=(\S+)", text or ""))


def older_lists(route):
    """Whether the engine says that it chose V78's loop with V78's older lists (i16), because the box is too low for V78's bricks: GMX5X_ROUTE asked=auto loop=classic code=low-box GMX5X_NB=i16, ..."""
    q = path_line(route)
    return (q.get("loop"), q.get("code"), q.get("GMX5X_NB", "").rstrip(",")) == ("classic", "low-box", "i16")


def lists_used(variants):
    """What calculated the pairs in all legs of some timings: universal (V79's own loop), bricks (V78's default) or i16 (V78's older lists)."""
    ends = [path_line(leg["path_end"]) for v in variants for leg in v["leg_metas"]]
    return {"universal" if q.get("loop") == "universal" else "i16" if q.get("bricks_max") == "0" else "bricks" for q in ends} or {"bricks"}


def crowded(line):
    """One line GMX5X_NEW_PLAN, which V79.1 writes for each list that was full. Beads or charges have really crowded together, and the card hasn't just miscounted, if the planner would give the old lists more room today
    (asks), without any extra (room=1), and the host counts more partners from the positions alone than when the old plan was made. What the new plan has (new) says nothing: a shorter cutoff needs fewer rows, and
    slots, groups and columns are what one block of the card holds. If a number is missing (no memory for the trial, charge_other), a ruling has to decide."""
    q = path_line(line)
    try:
        return float(q["room"]) == 1 and min(int(q["used"]), int(q["asks"])) > int(q["old"]) and int(q["partners"]) > int(q["partners_old"]) > 0
    except (KeyError, ValueError):
        return False


def explained(case):
    """Whether every full list of a long run has such lines, and all of them are fine. False if no list was full, and for RC1, which doesn't write them."""
    lines, ends = case.get("new_plans", []), [path_line(q).get("new_plans", "") for q in case["path_end"]]
    steps = {path_line(q).get("step") for q in lines}
    return bool(lines) and all(q.isdigit() for q in ends) and len(steps) == max(len(case.get("full_lists", [])), sum(map(int, ends))) and all(crowded(q) for q in lines)


def counted_searches(case, box, want):
    """Searches of a long run that count: V79's own loop with mesh and lists of charges, in a box like those in which V77's lists failed."""
    starts = [path_line(q) for q in case.get("path", [])]
    lists = starts and all(p.get("loop") == "universal" and p.get("ewald", "").startswith("mesh(") and p.get("chargebricks", "none") != "none" for p in starts)
    if not lists or not box.get("charged_constraints", 0) > 0 or box["charged"] < want["charges"]:
        return 0
    if case.get("full_lists") or any(path_line(q).get("new_plans") != "0" for q in case["path_end"]):              # the new plan may have no lists of charges, and the log doesn't say how many searches came after it
        return 0
    return sum(int(path_line(q).get("searches", 0)) for q in case["path_end"])


def images(receipt):
    """All images and libraries that a receipt names."""
    return {n[k] for _, n in walk(receipt) for k in HASHES if k in n}


def table_of(receipt):
    """Where the cases of a receipt stand, in all known forms: a list, or a dictionary by name. In the last form this is the receipt itself."""
    table = next((receipt[k] for k in ("cases", "runs", "rows") if k in receipt), None)
    return table if table is not None else receipt["body"]["items"] if "items" in receipt.get("body", {}) else receipt


def places(receipt):
    """{case: (table, key)}, so that a case can be replaced where it stands. LYRA's receipts keep runs that stopped as they have to apart from the others (stopped). One that should have stopped and did it in another way
    is called "stops NAME" and is the same case."""
    table = table_of(receipt)
    out = {q["id"]: (table, i) for i, q in enumerate(table)} if isinstance(table, list) else {k.removeprefix("stops "): (table, k) for k, v in table.items() if table is not receipt or isinstance(v, dict) and "checks" in v}
    return {**out, **{k: (receipt["stopped"], k) for k in receipt.get("stopped", {})}}


def take_over(receipt, place, again, case, more=""):
    """Puts a case of the receipt again into this one: instead of the old one at this place, or beside it with something more in its name."""
    table, key = places(again)[case]
    mine = table_of(receipt)
    if isinstance(mine, list):
        value = {**table[key], "id": case + more}
        if place:
            place[0][place[1]] = value
        else:
            mine.append(value)
        return
    if place:
        del place[0][place[1]]
    (receipt.setdefault("stopped", {}) if table is again.get("stopped") else mine)[key + more] = table[key]


def closing_lines(tree):
    return [q for _, n in walk(tree) if "path_end" in n for q in (n["path_end"] if isinstance(n["path_end"], list) else [n["path_end"]]) if q]


def loops(case):
    """How many runs of a case ended in which loop. V78's closing line doesn't name one. Drift rows only have the numbers."""
    out = collections.Counter(path_line(q).get("loop", "classic") for q in closing_lines(case))
    out.update(case.get("paths", {}).get("loop", {}))
    return out


def without_own_loop(receipt):
    """Whether every case says where it ran, and none ran in V79's own loop, the only one that repeats steps."""
    table = [t[k] for t, k in places(receipt).values()]
    return bool(table) and all(set(loops(c)) == {"classic"} for c in table)


def case_of(log, receipt):
    """The cases of a receipt to which a log belongs: CASE/RUN/file is CASE-RUN or CASE, whatever stands before it, in the path (part_a/runs/CASE) or in the name of the case (W2B:CASE)."""
    way = [q for q in log.split("/") if q != "."][:-1]
    names = {"-".join(way[i:j]) for i in range(len(way)) for j in range(i + 1, len(way) + 1)}
    found = [c for c in places(receipt) if c.split(":")[-1] in names]
    return [c for c in found if c.count("-") == max(q.count("-") for q in found)]


def patched(path):
    """{file: its lines in the patch}, without the lines that only say where something stands."""
    lines, out, name = path.read_text(errors="surrogateescape").split("\n"), {}, None
    for line, after in zip(lines, [*lines[1:], ""]):
        if line.startswith("--- a/") and after.startswith("+++ b/"):
            name = after[6:].split("\t")[0]
            if name in out:
                raise ValueError(f"{path.name}: {name} is there twice")
            out[name] = []
        elif line.startswith("diff "):
            name = None
        elif name and not line.startswith(("+++ b/", "@@")):
            out[name].append(line)
    return out


def manifest(root):
    return dict(line.split("=", 1) for line in (root / "BUILD_MANIFEST.txt").read_text().splitlines() if "=" in line)


class Gate:
    def __init__(self, new, old, spec, support, candidate=None):
        self.new, self.old, self.spec, self.candidate = new, old, spec, candidate
        self.loaded, self.noted, self.carried, self.mixed = {}, {}, {}, set()      # receipts by kind; {receipt: {case with a trace: logs}}; {receipt of the candidate: cases that ran again}; those with cases of both
        self.ran_on, self.anew = collections.defaultdict(set), []                  # {receipt: models of the card}; receipts of the candidate without logs, of which every case ran again
        self.release = json.loads((new / "release.json").read_text())
        self.engine = self.release["engine"]
        self.support = support["engines"][self.engine]
        self.bad, self.good, self.lines = [], 0, []
        self.features = {}                                 # tpr sha256 -> features
        self.covered = collections.defaultdict(set)        # feature -> cards with a judged case
        self.refused, self.n_refusals = set(), 0

    def tell(self, name, ok, why=""):
        if ok:
            self.good += 1
        else:
            self.bad.append((name, why))
        return bool(ok)

    def receipts(self, kind, root=None):
        """All receipts of a kind. Without root: those of this release, together with what it carries over from the candidate."""
        if root is None:
            if kind not in self.loaded:
                self.loaded[kind] = self.joined(kind, self.receipts(kind, self.new))
            return self.loaded[kind]
        out = {}
        for f in sorted((root / kind).glob("*.json")):
            try:
                out[f.stem] = json.loads(f.read_text())
            except ValueError as e:
                self.tell(f"{kind}/{f.stem}", False, f"unreadable: {e}")
        return out

    def image(self, name, receipt):
        """A receipt has to name this image, and no other."""
        mine = {self.release["image_sha256"], self.release["libgromacs_sha256"]} if name not in self.carried or name in self.mixed else set()
        if name in self.carried:                           # joined() has looked at the two parts
            mine |= {self.before["image_sha256"], self.before["libgromacs_sha256"]}
        if "sifs" in receipt:                              # a timing receipt names several images
            found = {receipt["sifs"].get(self.engine, {}).get("sha256")}
        else:
            found = images(receipt)
        return self.tell(f"{name}: image", bool(found) and found <= mine, f"names {sorted(str(f)[:12] for f in found) or 'no image'}, not {self.release['image_sha256'][:12]}")

    def chain(self, name, lines, route=None):
        """No failure flag, no fallback, no repeated steps, and a complete line. (That the graph is one chain of kernels: see the rules.) lines: the last words of the engine, a list if there were several starts.
        route: what it said about its loop. V78 counts each plan with its older lists as a fallback. It's none if the engine has chosen them and says so."""
        for line in lines if isinstance(lines, list) and lines else [lines]:
            p = path_line(line)
            if not p:
                self.tell(f"{name}: path", False, "no GMX5X_PATH_END line")
                continue
            faults = p.get("card_faults", "not counted" if p.get("loop") == "universal" else "0")
            chosen, more = older_lists(route) and p.get("bricks_max") == "0", p.get("uncounted_repeats", "0")
            ok = p.get("flags") == "0x0" and (chosen or p.get("fallbacks", "0") == "0") and p.get("all_serial", "1") == "1" and faults == more == "0"
            nodes, edges = int(p.get("graph_nodes", 0)), int(p.get("graph_edges", 0))
            self.tell(f"{name}: path", ok and (nodes == 0 or edges + 1 == nodes),
                      f"flags {p.get('flags')}, fallbacks {p.get('fallbacks')}, card faults {faults}{f' and {more} more in the log' if more != '0' else ''}, serial {p.get('all_serial')}, {nodes} nodes and {edges} edges")

    # what comes from the candidate before

    def joined(self, kind, mine):
        if not self.candidate or kind not in self.spec["carry"]["kinds"] + self.spec["carry"]["kinds_without_image"]:
            return mine
        out = dict(mine)
        for stem, r in self.receipts(kind, self.candidate).items():
            name, again = f"{kind}/{stem}", mine.get(stem)
            if kind in self.spec["carry"]["kinds_without_image"]:                  # what inputs contain, planted errors of the judge: no matter of the image, so all of it counts
                out[stem if again in (None, r) else f"{stem}.carried"] = r
                continue
            self.carried[name] = []
            whole = again and name not in self.noted and set(places(r)) <= set(places(again))              # no logs, but nothing that didn't run again
            if whole and kind != "refusals" and not without_own_loop(r):
                self.anew.append(name)
            if kind == "refusals" or name in self.noted or self.tell(f"carry: {name}: logs", without_own_loop(r) or whole, "nobody has looked for the traces in the logs of these runs"):
                out[stem] = self.renewed(name, kind, r, again, self.noted.get(name, {}))
            else:
                out[stem] = r
        if kind == "speed":                                # the candidate's timing counts, whatever a second one would say
            twice = sorted({k.split(".")[0] for k in mine} & {n.split("/")[1].split(".")[0] for n in self.carried if n.startswith("speed/")})
            self.tell("carry: speed: timed once", not twice, f"both images were timed on {', '.join(twice)}")
        return out

    def renewed(self, name, kind, r, again, noted):
        """A receipt of the candidate, in which the cases with the note are replaced by those of this image. Whatever else ran again counts beside the first result, never instead of it."""
        r = copy.deepcopy(r)
        old, new = places(r), places(again) if again else {}
        if again:
            self.mixed.add(name)
            ids = {again["sifs"].get(self.engine, {}).get("sha256")} if "sifs" in again else images(again)
            self.tell(f"carry: {name}: image of the runs made again", ids and ids <= {self.release["image_sha256"], self.release["libgromacs_sha256"]}, f"names {sorted(str(q)[:12] for q in ids) or 'no image'}")
            self.ran_on[name] |= {again.get("card")}
        for case in noted:
            if self.tell(f"carry: {name}/{case}: known", case in old, "the trace was found in a run that this receipt doesn't have") and \
                    self.tell(f"carry: {name}/{case}: ran again", case in new, "its log has a trace, and there is no run with this image"):
                take_over(r, old[case], again, case)
                self.carried[name].append(case)
        for case in sorted(set(new) - set(noted)):
            take_over(r, None, again, case, " (again)" if case in old else "")
        return r

    def carry(self):
        """The six conditions under which card runs of the candidate count for this image. None of them can be ruled away."""
        says, want = self.release.get("carries"), self.spec.get("carry", {})
        if not says and not self.candidate:
            return
        if not self.tell("carry: both folders", says and self.candidate and want, "release.json has to say it (carries), --carried has to name the folder, and gate_spec.json has to allow it"):
            self.candidate = None
            return
        root = self.candidate
        self.before = b = json.loads((root / "release.json").read_text())
        self.tell("carry: allowed for this image", want["from"] == b["image_sha256"] == says.get("image_sha256") != self.release["image_sha256"] and b["engine"] == self.engine, f"{b['image_sha256'][:12]}, the rule is for {want['from'][:12]}")
        sums = root / "SHA256SUMS.txt"
        listed = {n: h for h, n in (line.split(None, 1) for line in sums.read_text().splitlines() if line.strip())}
        self.tell("carry: receipts as they were", sha256(sums) == says.get("receipts_sha256"), "another list of receipts than the one in release.json")
        there = {str(f.relative_to(root)): sha256(f) for f in root.glob("*/*.json")}
        self.tell("carry: every receipt of the candidate", there == listed, f"changed, missing or not listed: {', '.join(sorted(n for n in {*there, *listed} if there.get(n) != listed.get(n))[:6])}")

        lists = json.loads((self.new / "carry/kernels.json").read_text()) if (self.new / "carry/kernels.json").is_file() else {"from": {}, "to": {}}            # 1: the machine code
        for side, r in (("from", b), ("to", self.release)):
            self.tell(f"carry: kernels {side}: library", lists[side].get("libgromacs_sha256") == r["libgromacs_sha256"], "no list of kernels, or of another library")
        for arch in self.spec["compiler"]["arches"]:
            one, two = (sorted(map(tuple, lists[side].get("kernels", {}).get(arch, []))) for side in ("from", "to"))
            other = sorted({k[-1] for k in set(one) ^ set(two)})
            self.tell(f"carry: kernels {arch}", len(one) >= want["kernels"] and one == two, f"{len(one)} and {len(two)} kernels, at least {want['kernels']} expected; different: {', '.join(other[:4]) or 'none'}")

        files = [patched(q / r["patch"]) for q, r in ((root, b), (self.new, self.release))]                                                                     # 2: the source and the other programs
        self.tell("carry: patch of the candidate", sha256(root / b["patch"]) == b["patch_sha256"], "another file than in its release.json")
        other = sorted(n for n in {*files[0], *files[1]} if files[0].get(n) != files[1].get(n))
        self.tell("carry: source: the patch of the rule", self.release["patch_sha256"] == want["source"]["patch_sha256"], f"{self.release['patch_sha256'][:12]}, NEON's yes is for {want['source']['patch_sha256'][:12]}")
        self.tell("carry: source files", [n.rsplit("/", 1)[-1] for n in other] == [want["source"]["file"]], f"different: {', '.join(other[:6]) or 'none'}, allowed: {want['source']['file']}")
        lines = [q for n in other for q in difflib.unified_diff(files[0].get(n, []), files[1].get(n, []), n=0, lineterm="") if not q.startswith(("--- ", "+++ ", "@@"))]
        gone, came = ([q[1:].lstrip("+").strip() for q in lines if q[0] == sign] for sign in "-+")
        self.tell("carry: source lines", gone == want["source"]["old"] and came == want["source"]["new"], f"{len(gone)} lines gone, {len(came)} new; the rule knows {len(want['source']['old'])} and {len(want['source']['new'])}, word by word")
        for q, r in ((root, b), (self.new, self.release)):
            m = manifest(q)
            self.tell(f"carry: manifest of {r['image_sha256'][:12]}", (m.get("PATCH_SHA256"), m.get("LIBGROMACS_SHA256"), m.get("GMX_BIN_SHA256")) == (r["patch_sha256"], r["libgromacs_sha256"], r["gmx_sha256"]), "says something else than release.json")
        one, two = manifest(root), manifest(self.new)
        other = sorted(k for k in {*one, *two} - set(want["may_differ"]) if one.get(k) != two.get(k))
        missing = sorted(set(want["programs"]) - {k for k in one if one[k]})
        self.tell("carry: other programs", not other and not missing, f"different: {', '.join(other) or 'none'}; not named: {', '.join(missing) or 'none'}")

        seen = {}                                                                                                                                              # 3: who has a trace
        for k, r in self.receipts("notes", self.new).items():
            names, raw = r.get("receipts", {}), r.get("raw", [])
            whole = raw and all(q.get("files", 0) == q.get("scanned") > 0 for q in raw)
            self.tell(f"carry: notes/{k}: all logs", whole and r.get("traces") == want["traces"] and not r.get("unnamed") and set(r.get("noted", {})) <= set(names),
                      f"files and those read: {[(q.get('files'), q.get('scanned')) for q in raw]}; runs with a trace that belong to no case: {r.get('unnamed')}")
            for n, h in names.items():
                self.tell(f"carry: notes/{k}: {n}", listed.get(n + ".json") == h and n not in seen, "the logs belong to another receipt, or two lists name it")
                seen[n] = k
                self.noted[n] = r.get("noted", {}).get(n, {})
            for log, c in r.get("stops", {}).items():
                known = any(case_of(log, json.loads((root / f"{n}.json").read_text())) for n in names if (root / f"{n}.json").is_file())
                one, two = (re.fullmatch(r"GMX5X_V79 STOP step=(\d+) failure_flags=(0x0*[1-9a-f][0-9a-f]*)", str(c.get(q))) for q in ("before", "again"))
                same = one and two and one[2] == two[2] and (int(one[1]) == 0) == (int(two[1]) == 0)      # the reason counts; after the start every run takes its own way, so the step is chance (LYRA: 571 to 2,599)
                if self.tell(f"carry: notes/{k}: stop of {log}", not known and c.get("image_sha256") == self.release["image_sha256"] and same,
                             f"{c.get('before')}; again: {c.get('again')}; its receipt {'has' if known else 'does not have'} it"):
                    self.lines.append(f"STOPS      {k}: {log}: flags {one[2]} in step {one[1]}, again in step {two[1]}")
            runs = sum(loops(t[c])["universal"] for n in names if (root / f"{n}.json").is_file() for t, c in places(json.loads((root / f"{n}.json").read_text())).values())
            self.tell(f"carry: notes/{k}: as many runs as in the receipts", r.get("logs", 0) > 0 and r.get("starts", 0) >= runs, f"{r.get('starts')} starts of V79's own loop in the logs, the receipts have {runs} runs")

        proof = self.receipts("proof", self.new)                                                                                                               # 5: the same bits
        rare, ceilings = set(want["never_repeat"]), list(self.spec["judge"]["ceilings"].items())
        for card in self.spec["cards"]:
            where, r, was = f"carry: proof/{card}.spot", proof.get(f"{card}.spot", {}), self.receipts("judge", root).get(f"{card}.boxes", {"cases": {}})["cases"]
            now = {n: c for n, c in r.get("cases", {}).items() if n.startswith("spot:")}
            one, two = ({n: c.get("bits") for n, c in q.items() if n.startswith("spot:")} for q in (was, now))
            same = {n for n, h in one.items() if h and two.get(n) == h} - rare
            self.tell(f"{where}: image", images(r) and images(r) <= {self.release["image_sha256"], self.release["libgromacs_sha256"]}, "none, or of another image")
            self.tell(f"{where}: card", r.get("card") and r["card"] == r.get("card_before"), f"{r.get('card')} now, {r.get('card_before')} before")
            self.tell(f"{where}: same bits", len(one) == want["spot"] and set(one) == set(two) and same == set(one) - rare, f"{len(same)} of {want['spot'] - len(rare)} boxes, not {', '.join(sorted((set(one) | set(two)) - same - rare)[:4]) or 'any'}")
            for n in sorted(rare):                         # cholesterol: other bits in every run, so this image is judged by itself
                c, before = now.get(n, {}), {p for p, q in walk(was.get(n, {}).get("checks", {})) if "limit" in q}
                self.numbers(f"{where}/{n}", c, ceilings)
                self.chain(f"{where}/{n}", c.get("path_end"))
                self.tell(f"{where}/{n}: judged in full", before and before <= {p for p, q in walk(c.get("checks", {})) if number(q.get("value")) and number(q.get("limit"))} and said(c) is True, "a check of the candidate's receipt is missing, or no PASS")
        for card in want["own_loop"]["cards"]:
            part = want["own_loop"]["part"]
            r, was = proof.get(f"{card}.{part}", {}), self.receipts("judge", root).get(f"{card}.{part}.lyra", {"cases": {}})["cases"]
            runs, need = r.get("cases", {}), {n for n, c in was.items() if not must_be_refused(c)}
            self.tell(f"carry: proof/{card}.{part}: images", (r.get("image_sha256"), r.get("before_image_sha256")) == (self.release["image_sha256"], b["image_sha256"]), "none, or of other images")
            model = str(self.receipts("judge", root).get(f"{card}.{part}.lyra", {}).get("card") or r.get("card_before")).split(",")[0]
            self.tell(f"carry: proof/{card}.{part}: card", r.get("card") and r["card"] == r.get("card_before") == model, f"{r.get('card')} now, {r.get('card_before')} before, {model} in the receipt")
            good = {n for n, c in runs.items() if c.get("bits") and c["bits"] == c.get("bits_before") and path_line(c.get("path_end")).get("loop") == "universal"}
            outside = {n for n in set(want["own_loop"]["outside"]) & set(runs) - need if runs[n].get("bits") and runs[n].get("bits_before") and runs[n].get("path_end", "") is None and runs[n].get("path_end_before", "") is None}
            every = (need | set(runs)) - outside               # outside: an energy minimisation that GROMACS's own code runs, which has other bits with one and the same image, too
            self.tell(f"carry: proof/{card}.{part}: same bits", need and every == good, f"{len(good)} of {len(every)} runs, in V79's own loop: not {', '.join(sorted(every - good)[:4]) or 'any'}")
            self.lines += [f"OUTSIDE    proof/{card}.{part}: {n}: run by GROMACS's own code with both images, its bits don't count" for n in sorted(outside)]

        for card in want["again"]["cards"]:                                                                                                                    # what the candidate got wrong
            mine = [(k, n, t is r.get("stopped")) for k, r in self.receipts("judge", self.new).items() if k.split(".")[0] == card for n, (t, _) in places(r).items()]
            was = {f"{k}/{n}" for k, r in self.receipts("judge", root).items() if k.split(".")[0] == card for n in places(r) if n.split("-")[0] in want["again"]["inputs"]}
            part = want["again"]["part"]
            for what, need, have in ((f"part {part}", set(want["again"]["runs"]), {n for k, n, halted in mine if k == f"{card}.{part}.lyra" and not halted}),
                                     ("inputs", was, {f"{k}/{n}" for k, n, _ in mine}), ("stops", set(want["again"]["stopped"]), {n for _, n, halted in mine if halted})):
                self.tell(f"carry: again on {card}: {what}", need and need <= have, f"not there with this image: {', '.join(sorted(need - have)[:6]) or 'nothing was asked for'}")

    def tell_carried(self):                                                                                                                                    # 6: nothing of this is hidden
        if self.carried:
            again = sum(map(len, self.carried.values()))
            self.lines.append(f"CARRIED    {len(self.carried)} receipts are from runs with the image {self.before['image_sha256'][:12]} (libgromacs {self.before['libgromacs_sha256'][:12]}), which has the same kernels as "
                              f"{self.release['image_sha256'][:12]} (libgromacs {self.release['libgromacs_sha256'][:12]}); {again} cases of them ran again. Rule: {self.spec['carry']['by']}")
            for name, cases_again in sorted(self.carried.items()):
                self.lines.append(f"CARRIED    {name}" + (f", again with this image: {', '.join(cases_again)}" if cases_again else "") + ", without logs, so all of it ran again and both results count" * (name in self.anew))

    def models(self):
        """Which card it was, where two models count as one."""
        by, says = collections.defaultdict(list), [self.release.get("ran_on", {}), self.before.get("ran_on", {}) if self.carried else {}]
        for kind in self.spec["carry"]["kinds"]:
            for stem, r in self.receipts(kind).items() if kind != "refusals" else ():                    # a refusal is a matter of the host alone
                card, name = stem.split(".")[0], f"{kind}/{stem}"
                allowed = self.spec["models"].get(card)
                if not isinstance(allowed, list):
                    continue
                found = {str(q).split(",")[0] for q in (r.get("card"), *self.ran_on.get(name, ())) if q and q != card} | {q[name] for q in says if name in q}
                self.tell(f"{name}: card", found and found <= set(allowed), f"{', '.join(sorted(found)) or 'nobody says which one it was'}; {card} may be {' or '.join(allowed)}")
                for q in found:
                    by[q].append(name)
        self.lines += [f"CARD       {q}: {', '.join(sorted(n))}" for q, n in sorted(by.items())]

    # the parts

    def provenance(self):
        r = self.release
        for k in ("patch_sha256", "image_sha256", "gmx_sha256", "libgromacs_sha256"):
            self.tell(f"release: {k}", bool(re.fullmatch(r"[0-9a-f]{64}", str(r.get(k)))), f"{r.get(k)}")
        patch = self.new / r.get("patch", "")
        self.tell("release: patch file", patch.is_file() and sha256(patch) == r.get("patch_sha256"), f"{patch.name} is missing or has another checksum")
        listed = {}
        sums = self.new / "SHA256SUMS.txt"
        if self.tell("release: SHA256SUMS.txt", sums.is_file(), "missing"):
            listed = {n.strip().lstrip("*"): h for h, n in (line.split(None, 1) for line in sums.read_text().splitlines() if line.strip())}
        for f in sorted(self.new.glob("*/*.json")):
            n = str(f.relative_to(self.new))
            self.tell(f"release: checksum of {n}", listed.get(n) == sha256(f), "not listed" if n not in listed else "changed after it was listed")
        for n in listed:
            self.tell(f"release: {n} is there", (self.new / n).is_file(), "listed, but missing")

    def compiler(self):
        want, found = self.spec["compiler"], self.receipts("compiler")
        if not self.tell("compiler: report", len(found) == 1, f"{len(found)} reports"):
            return
        r = next(iter(found.values()))
        self.tell("compiler: patch", r.get("patch_sha256") == self.release["patch_sha256"], "report of another patch")
        self.tell("compiler: fast math", r.get("fast_math") == "OFF", f"{r.get('fast_math')}")
        self.tell("compiler: patch applies without fuzz", r.get("fuzz0_clean") is True, f"{r.get('fuzz0_clean')}")
        kernels = {}
        for arch in want["arches"]:
            for source, by in r.get("targets", {}).items():
                t = by.get(arch, {})
                self.tell(f"compiler: {source} {arch}", t.get("spills") == 0 and t.get("warnings") == 0 and t.get("kernels", 0) > 0, f"{t.get('kernels', 'no')} kernels, {t.get('spills')} spills, {t.get('warnings')} warnings")
                kernels[arch] = kernels.get(arch, 0) + t.get("kernels", 0)
        self.tell("compiler: same kernels for all", len(set(kernels.values())) == 1 and len(kernels) == len(want["arches"]), f"{kernels}")
        self.lines.append(f"compiler   {len(kernels)} architectures, {max(kernels.values(), default=0)} kernels each")

    def numbers(self, name, tree, ceilings=()):
        """Compares every value of a receipt with its limit. Returns (number of checks, closest approach to a limit)."""
        n, top = 0, 0.0
        for path, node in walk(tree):
            where = "/".join((name,) + path)
            value, limit = node.get("value", node.get("mean")), node.get("limit")
            if value is None or limit is None:
                continue
            n += 1
            sound = number(value) and number(limit) and math.isfinite(value) and math.isfinite(limit) and limit >= 0
            ok = sound and abs(value) <= limit
            for key, most in ceilings:
                if path and path[-1] == key and sound and limit > most * (1 + 1e-9):
                    self.tell(f"{where}: limit", False, f"{limit} is wider than {most}")
            own = said(node)
            self.tell(where, ok, f"{value} against {limit}")
            if own is not None and own != ok:
                self.tell(f"{where}: own verdict", False, f"the receipt says {'PASS' if own else 'FAIL'}, its numbers say {'PASS' if ok else 'FAIL'}")
            if ok and limit > 0:
                top = max(top, abs(value) / limit)
        return n, top

    def judge(self):
        for f in self.receipts("census").values():
            for c in f.values():
                self.features[c["sha256"]] = c
        got = self.receipts("judge")
        ceilings, last = list(self.spec["judge"]["ceilings"].items()), collections.defaultdict(dict)
        for k, r in self.receipts("judge", self.old).items() if self.old else ():
            last[k.split(".")[0]].update(cases(r))
        for card in self.spec["cards"]:
            mine = {k: r for k, r in got.items() if k.split(".")[0] == card}
            self.tell(f"judge/{card}: receipts", mine, "none")
            total, n_cases, top, same = 0, 0, 0.0, 0
            for k, r in mine.items():
                self.image(f"judge/{k}", r)
                whole = k.split(".")[-1] in self.spec["judge"]["whole_program"]
                for name, c in cases(r).items():
                    if must_be_refused(c):
                        self.refusal(f"judge/{k}/{name}", c)
                        continue
                    before = len(self.bad)
                    if "bits" in c and not c.get("checks"):
                        old = last[card].get(name.removesuffix(" (again)"), {})
                        if self.tell(f"judge/{k}/{name}: bits of the last release", c["bits"] and c["bits"] == old.get("bits"), "other bits, or not known from then: has to be judged again"):
                            c, same = {**{q: v for q, v in old.items() if q != "path_end"}, **c, "checks": old.get("checks", {})}, same + 1
                    n, t = self.numbers(f"judge/{k}/{name}", c, ceilings)
                    self.tell(f"judge/{k}/{name}: has numbers", n > 0, "no value with a limit")
                    if whole or "path_end" in c:
                        self.chain(f"judge/{k}/{name}", c.get("path_end"))
                    if said(c) is False and len(self.bad) == before:
                        self.tell(f"judge/{k}/{name}: own verdict", False, "the receipt says FAIL, no number shows why")
                    total, n_cases, top = total + n, n_cases + 1, max(top, t)
                    if len(self.bad) == before:
                        for feature in self.features.get(c.get("tpr_sha256"), {}).get("features", []):
                            self.covered[feature].add(card)
            halted = []
            for k, r in mine.items():                      # no closing line: they had to stop, and everything until then was judged
                for name, c in r.get("stopped", {}).items():
                    n, t = self.numbers(f"judge/{k}/{name}", c, ceilings)
                    self.tell(f"judge/{k}/{name}: stopped as it has to", n > 0 and said(c) is True and any("stop" in q for q in c.get("checks", {})), f"{n} numbers, verdict {c.get('verdict')}")
                    total, top = total + n, max(top, t)
                    halted.append(name + " (the last release went through)" * bool(last[card].get(name.removesuffix(" (again)"), {}).get("path_end")))
            if halted:
                self.lines.append(f"stopped    {card:9s} {len(halted)} runs, as they have to: {', '.join(sorted(halted))}")
            self.lines.append(f"judge      {card:9s} {n_cases} cases, {total} checks, closest to a limit {top:.0%}" + (f", {same} with the bits of the last release" if same else ""))
        want = self.spec["judge"]["parts"]
        for part in want["names"]:
            on = {k.split(".")[0] for k, r in got.items() if k.split(".")[1:] == [part, "lyra"] and cases(r)} & set(self.spec["cards"])
            self.tell(f"judge: part {part} of LYRA's card kit", len(on) >= want["cards"], f"from {len(on)} cards, {want['cards']} needed")
        self.known("judge", got, lambda r: {n for n, (t, k) in places(r).items() if not must_be_refused(t[k])})

    def refused_before(self):
        """Inputs that the last release had to refuse. If this one takes them, they are cases of any judge receipt of the same card: LYRA's judge for V79 calls W1B:no_charge_5 no_charge_5-energies.
        A refusal is a matter of the host alone, so those that are receipts of their own (refusals/) may come from any card."""
        if not self.old:
            return
        now = collections.defaultdict(set)
        for k, r in [*self.receipts("judge").items(), *self.receipts("refusals").items()]:
            for n in cases(r):
                n = n.split(":")[-1]
                for card in (k.split(".")[0], "any"):
                    now[card] |= {n, n.split("-")[0]}
        features = {**{c["sha256"]: c for f in self.receipts("census", self.old).values() for c in f.values()}, **self.features}
        new, need = set(self.spec["taken"]["features"]), self.spec["coverage"]["cards"]

        def instead(c):
            has = set(features.get(c.get("tpr_sha256"), {}).get("features", []))
            return any(set(f.split("+")) <= has for f in self.refused) or (has & new and all(len(self.covered[f]) >= need for f in has & new))
        for kind in ("judge", "refusals"):
            for k, r in self.receipts(kind, self.old).items():
                there = now[k.split(".")[0] if kind == "judge" else "any"]
                missing = sorted(n.split(":")[-1] for n, c in cases(r).items() if (kind == "refusals" or must_be_refused(c)) and n.split(":")[-1] not in there and not instead(c))
                self.tell(f"{kind}/{k}: all inputs that the last release refused", not missing, f"neither refused nor judged: {', '.join(missing)}")

    def known(self, kind, got, names):
        """Everything that the last release was tested with has to be there again on the same card, in whichever receipt. If one of two cards is enough (A|B), they count as one here, too.
        A drift row that ran in V79's own loop has to run in it again, even if auto takes V78's there now: a receipt drift/CARD.universal.json does that.
        The parts of LYRA's card kit may move to another card of the same architecture, which runs the same machine code. That card needs all cases of the part by itself."""
        if not self.old:
            return
        one = {c: pair for pair in self.spec[kind].get("cards", []) for c in pair.split("|")}
        now = collections.defaultdict(set)
        for k, r in got.items():
            now[one.get(k.split(".")[0], k.split(".")[0])] |= names(r)
        cards, moves = self.spec["cards"], self.spec[kind].get("parts", {}).get("may_move", [])
        for k, r in self.receipts(kind, self.old).items():
            card, *part = k.split(".")
            alike = [c for c in cards if c != card and cards[c] == cards.get(card)] if part[1:] == ["lyra"] and part[0] in moves else []
            missing = min((sorted(names(r) - now[c]) for c in [one.get(card, card), *alike]), key=len)
            self.tell(f"{kind}/{k}: all cases of the last release", not missing, f"missing: {', '.join(missing[:6])}{f' and {len(missing) - 6} more' if len(missing) > 6 else ''}")

    def drift(self):
        want, got = self.spec["drift"], self.receipts("drift")
        for card in want["cards"]:
            self.tell(f"drift/{card}: receipt", card in got, "none")
        for card, r in got.items():
            self.image(f"drift/{card}", r)
            far = 0.0
            for name, row in r["rows"].items():
                where = f"drift/{card}/{name}"
                row = {k: v for k, v in row.items() if not re.fullmatch(r"v\d+(_\w+)?", k)}          # values of older engines for comparison
                per_kilo = [k for k in row if k.endswith("drift_per_1000_beads") or k == "drift_without_barostat_work_per_1000_beads"]
                if per_kilo:                               # one number; next to a stock run that drifts upwards at most 15 more than that
                    value, limit, stock = row[per_kilo[0]], row["limit"], row.get("stock_last_log_value")
                    most = want["constant_volume"] if stock is None else stock + want["above_stock"]
                    sound = (stock is None or stock > 0) and not row.get("problems") and all(row.get("checks", {}).values())
                    ok = self.tell(where, sound and abs(value) <= limit <= most + 0.051, f"{value} against {limit}, stock {stock}, problems {row.get('problems')}")
                    top = abs(value) / limit
                else:
                    n, top = self.numbers(where, row)
                    ok = self.tell(f"{where}: both ensembles", n == 2, f"{n} of 2 numbers")
                    for key, most in (("nvt_drift", "constant_volume"), ("npt_minus_nvt", "added_by_pressure")):
                        limit, most = row.get(key, {}).get("limit", math.inf), want[most] * row["beads"] / 1000
                        self.tell(f"{where}/{key}: limit", limit <= most + 0.051, f"{limit} is wider than {most:.1f}")
                far = max(far, top)
                if row.get("verdict") != "PASS" and ok:
                    self.tell(f"{where}: own verdict", False, f"the receipt says {row.get('verdict')}")
                used = row.get("paths", {})
                self.tell(f"{where}: path", set(used.get("flags", {})) == {"0x0"} and set(used.get("fallbacks", {})) == {"0"}, f"flags {list(used.get('flags', {}))}, fallbacks {list(used.get('fallbacks', {}))}")
                loops, faults = set(used.get("loop", {})), set(used.get("card_faults", {}))
                if self.engine in want["names_loop"]:
                    self.tell(f"{where}: repeated steps", loops and faults == ({"0"} if "universal" in loops else set()), f"loops {sorted(loops) or 'not counted'}, card faults {sorted(faults) or 'not counted'}")
            self.lines.append(f"drift      {card:9s} {len(r['rows'])} systems, closest to a limit {far:.0%}")
        self.known("drift", got, lambda r: set(r["rows"]) | {f"{n} in V79's own loop" for n, row in r["rows"].items() if "universal" in row.get("paths", {}).get("loop", {})})

    def long_runs(self):
        want, got, total = self.spec["long_run"], self.receipts("long"), 0
        for card, r in got.items():
            self.image(f"long/{card}", r)
            searches = 0
            for name, c in r["cases"].items():
                self.chain(f"long/{card}/{name}", c.get("path_end"))
                self.tell(f"long/{card}/{name}: stops", c.get("stops") == 0, f"{c.get('stops')} stops")
                plans, warnings = ([path_line(q).get(k) for q in c.get(part) or []] for part, k in (("path_end", "new_plans"), ("complete", "warnings")))
                full = c.get("full_lists", [])                                                          # also those of an earlier part of the run, whose closing lines a restart has cut off
                fine = explained(c)
                self.tell(f"long/{card}/{name}: lists", (set(plans) == {"0"} and not full and not c.get("new_plans")) or fine, f"new lists {plans}" + "".join(f"; {q}" for q in (*full, *c.get("new_plans", []))))
                if fine:
                    self.lines.append(f"long runs  {card}/{name}: beads or charges had crowded together, new plans in step " + ", ".join(
                        f"{q['step']} ({q['partners_old']} -> {q['partners']} partners)" for q in map(path_line, c["new_plans"])))
                self.tell(f"long/{card}/{name}: warnings", len(plans) == len(warnings) and set(warnings) == {"0"}, f"warnings {warnings}")
                searches += counted_searches(c, self.features.get(c.get("tpr_sha256"), {}), want)
            total += searches
            self.lines.append(f"long runs  {card:9s} {len(r['cases'])} runs, {searches / 1e6:.1f} million searches with mesh and charge lists")
        if self.engine in want["engines"]:
            self.tell("long runs: searches", total >= want["searches"], f"{total} of {want['searches']} with mesh and charge lists, in boxes with {want['charges']} charges or more and constraints between two of them")

    def crowd(self):
        """This release has to get through where the last one stops. The control's steps until its stop say how many the run needs."""
        want, got, total, cards = self.spec["crowd"], self.receipts("crowd"), 0, set()
        if self.engine not in want["engines"]:
            return
        last = json.loads((self.old / "release.json").read_text())["image_sha256"] if self.old else None
        for card, r in got.items():
            before, steps, stops = len(self.bad), 0, []
            self.image(f"crowd/{card}", r)
            self.tell(f"crowd/{card}: control", r.get("control_image_sha256") == last, f"ran {str(r.get('control_image_sha256'))[:12]}, the last release is {str(last)[:12]}")
            for name, c in cases(r).items():
                where, p, box, old = f"crowd/{card}/{name}", path_line(c.get("path_end")), self.features.get(c.get("tpr_sha256"), {}), c.get("control", {})
                self.chain(where, c.get("path_end"))
                self.tell(f"{where}: loop", p.get("loop") != "universal" and int(p.get("charge_bricks", 0)) > 0 and int(p.get("bricks_max", 0)) > 0, "not V78's loop with its lists of charges")
                self.tell(f"{where}: end", c.get("exit_code") == 0, f"exit code {c.get('exit_code')}")
                self.tell(f"{where}: charges", box.get("charged", 0) >= want["charges"], f"{box.get('charged', 'unknown number of')} charges, {want['charges']} needed")
                stopped = old.get("exit_code") and int(path_line(old.get("path_end")).get("flags", "0x0"), 16) & int(want["flag"], 16)
                self.tell(f"{where}: the last release stops", stopped and old.get("steps", 0) > 0, f"exit code {old.get('exit_code')}, {old.get('path_end') or 'no closing line'}")
                steps, stops = steps + c.get("steps", 0), stops + [old.get("steps", 0)]
            mean = sum(stops) / len(stops) if stops else 0
            self.tell(f"crowd/{card}: length", mean > 0 and steps >= want["times"] * mean, f"{steps} steps, {want['times']} times the {mean:.0f} until the last release stops are needed")
            total += steps
            if len(self.bad) == before:
                cards.add(card)
            self.lines.append(f"crowd      {card:9s} {len(cases(r))} starts, the last release stops after {mean:,.0f} steps, this one ran {steps:,d}")
        self.tell("crowd: cards", len(cards) >= want["on_cards"], f"{len(cards)} without a fault, {want['on_cards']} needed")
        self.tell("crowd: steps", total >= want["steps"], f"{total} of {want['steps']}")
        self.known("crowd", got, lambda r: set(cases(r)))

    def taken(self):
        want, got = self.spec["taken"], self.receipts("taken")
        if self.engine not in want["engines"]:
            return
        self.cards("taken", got)
        for card, r in got.items():
            self.image(f"taken/{card}", r)
            seen = set()
            for name, c in cases(r).items():
                before = len(self.bad)
                self.tell(f"taken/{card}/{name}", c.get("exit_code") == 0 and c.get("facts") and all(c["facts"].values()), f"exit code {c.get('exit_code')}, not true: {[k for k, v in c.get('facts', {'facts': 0}).items() if not v]}")
                self.chain(f"taken/{card}/{name}", c.get("path_end"), c.get("route"))
                if len(self.bad) == before:
                    seen |= set(self.features.get(c.get("tpr_sha256"), {}).get("features", []))
            missing = sorted(set(want["features"]) - seen)
            self.tell(f"taken/{card}: all features", not missing, f"not through the launcher: {', '.join(missing)}")
            self.lines.append(f"taken      {card:9s} {len(cases(r))} inputs through the launcher")
        self.known("taken", got, lambda r: set(cases(r)))

    def timed(self, got, receipt, name, last):
        """How many times as fast as the last release this engine is in one box, and whether both ran the same code there: V78's loop with the same lists. None: nothing to compare."""
        news, olds = [], []
        for part in (receipt, f"{receipt}.repeats"):
            where, row = f"speed/{part}/{name}", next((q for q in got.get(part, {"rows": []})["rows"] if q["id"] == name), None)
            if row is None and part != receipt:                # not timed again
                break
            new, old = (row["variants"].get(e) if row else None for e in (self.engine, last))
            if not self.tell(f"{where}: measured", new and (old or part == receipt), "no measurement"):          # the last release may not know a new box, but a repeat is one of both
                return None
            for leg in new["leg_metas"]:
                self.chain(f"{where}/{leg['round']}-{leg['leg']}", leg["path_end"], leg.get("route_line"))
            if self.engine in self.spec["speed"]["names_loop"]:
                said = sorted({path_line(leg.get("route_line")).get("asked", "nothing") for leg in new["leg_metas"]})
                self.tell(f"{where}: GMX5X_LOOP", said == ["auto"], f"asked for {' and '.join(said) or 'nothing'}, it has to be auto")
            if not old or not row.get("compare", True):
                return None
            news.append(new)
            olds.append(old)
        ours, theirs = lists_used(news), lists_used(olds)
        low = {path_line(leg.get("route_line")).get("code") for v in news for leg in v["leg_metas"]} <= {"low-box", "box-height"}
        self.tell(f"speed/{receipt}/{name}: lists of {last}", "i16" not in theirs or low, f"timed with i16, but {self.engine} doesn't say that this box is too low for the bricks")
        us = [q[0]["us_per_step_med"] if len(q) == 1 else statistics.median(u for v in q for u in v["us_per_step_legs"]) for q in (olds, news)]
        return us[0] / us[1], self.engine in self.spec["speed"]["names_loop"] and ours == theirs and "universal" not in ours

    def speed(self):
        want, got, last = self.spec["speed"], self.receipts("speed"), self.release.get("previous_engine")
        for card in self.spec["cards"]:
            self.tell(f"speed/{card}: receipt", card in got, "none")
        for card, r in got.items():
            self.image(f"speed/{card}", r)
            if "." in card:                                    # read together with the main receipt of the card
                self.tell(f"speed/{card}: name", card.split(".", 1)[1] == "repeats" and card.split(".")[0] in got, "nothing reads a receipt with this name")
                continue
            ratios, other, twice = {}, set(), {row["id"] for row in got.get(f"{card}.repeats", {"rows": []})["rows"]}
            for row in r["rows"]:
                name, where = row["id"], f"speed/{card}/{row['id']}"
                compared = self.timed(got, card, name, last)
                if compared:
                    ratio, same = compared
                    ratios[name] = ratio
                    self.tell(where, ratio >= want["each_row"], f"{ratio:.3f} times the speed of {last}, at least {want['each_row']}")
                    if not same:
                        other.add(name)
                    else:                                      # it can't be much faster either. That is noise, and noise can also hide a loss
                        self.tell(f"{where}: noise", ratio <= 1 / want["each_row"], f"{ratio:.3f} times the speed of the same loop in {last}, at most {1 / want['each_row']:.3f}: too noisy, time it again")
            if self.tell(f"speed/{card}: rows compared", len(ratios) >= want["rows"], f"{len(ratios)} of {want['rows']}"):
                mean = math.exp(sum(math.log(min(q, 1) if name in other else q) for name, q in ratios.items()) / len(ratios))
                self.tell(f"speed/{card}: mean", mean >= want["card_mean"], f"{mean:.3f}, at least {want['card_mean']}")
                self.tell(f"speed/{card}: mean, noise", mean <= 1 / want["card_mean"], f"{mean:.3f}, at most {1 / want['card_mean']:.3f}: too noisy, time it again")
                beside = f", other code than {last}, at most 1 in the mean: {', '.join(f'{q} {ratios[q]:.3f}' for q in sorted(other))}" if other else ""
                beside += f", timed again: {', '.join(sorted(twice))}" if twice else ""
                self.lines.append(f"speed      {card:9s} {len(ratios)} systems, {mean:.3f} times {last} (slowest {min(ratios.values()):.3f}){beside}")
        self.known("speed", got, lambda r: {row["id"] for row in r["rows"]})

    def cards(self, kind, got):
        """Receipts that have to be there. A|B: one of the two cards is enough."""
        for card in self.spec[kind]["cards"]:
            self.tell(f"{kind}/{card}: receipt", set(card.split("|")) & set(got), "none")

    def workflow(self):
        want, got = self.spec["workflow"], self.receipts("workflow")
        self.cards("workflow", got)
        for card, r in got.items():
            self.image(f"workflow/{card}", r)
            steps = 0
            for name, c in cases(r).items():
                self.tell(f"workflow/{card}/{name}: stages", c.get("stages"), "no stages")
                for stage in c.get("stages", []):
                    where = f"workflow/{card}/{name}/{stage['name']}"
                    self.tell(where, stage.get("exit_code") == stage.get("expected_exit_code", 0) and all(stage.get("facts", {"none": False}).values()),
                              f"exit code {stage.get('exit_code')}, not true: {[k for k, v in stage.get('facts', {}).items() if not v]}")
                    if stage.get("engine", True):
                        self.chain(where, stage.get("path_end"), stage.get("route"))
                    steps += stage.get("steps", 0)
            self.lines.append(f"workflow   {card:9s} {len(cases(r))} archetypes, {steps / 1e6:.1f} million steps")
            missing = sorted(set(want["archetypes"]) - set(cases(r)))
            self.tell(f"workflow/{card}: all archetypes", not missing, f"missing: {', '.join(missing)}")
        self.known("workflow", got, lambda r: set(cases(r)))

    def plumed(self):
        want, got = self.spec["plumed"], self.receipts("plumed")
        if self.engine not in want.get("engines", [self.engine]):
            return
        seen = set()
        self.cards("plumed", got)
        for card, r in got.items():
            self.image(f"plumed/{card}", r)
            build = r.get("plumed", {})
            version = [int(q) for q in re.findall(r"\d+", str(build.get("version", "")))[:2]]
            self.tell(f"plumed/{card}: build", version >= want["version"] and build.get("libtorch") is True, f"PLUMED {build.get('version')}, libtorch {build.get('libtorch')}")
            total, top = 0, 0.0
            for name, c in cases(r).items():
                where, before = f"plumed/{card}/{name}", len(self.bad)
                n, t = self.numbers(where, c, list(want["ceilings"].items()))
                total, top = total + n, max(top, t)
                missing = sorted(q for q in want["cases"].get(name, []) if not {"value", "limit"} <= set(c.get("checks", {}).get(q, {})))
                self.tell(f"{where}: complete", n > 0 and not missing, f"no number for {', '.join(missing) or 'anything'}")
                self.chain(where, c.get("path_end"))
                if len(self.bad) == before:
                    seen |= set(self.features.get(c.get("script_sha256"), {}).get("features", []))
            missing = sorted(set(want["cases"]) - set(cases(r)))
            self.tell(f"plumed/{card}: all cases", not missing, f"missing: {', '.join(missing)}")
            self.lines.append(f"plumed     {card:9s} {len(cases(r))} cases, {total} checks, closest to a limit {top:.0%}")
        for f in want["features"]:
            self.tell(f"coverage: {f}", f in seen, "in no script that passed")
        self.known("plumed", got, lambda r: set(cases(r)))

    def refusal(self, where, c):
        """An input that has to be refused: with a reason, with an exit code, and before any file is written."""
        if "checks" in c:                                  # the judge's form: one verdict per question, some with a number
            self.numbers(where, c)
            ok, text = bool(c["checks"]) and all(said(q) for q in c["checks"].values()), f"not true: {[k for k, q in c['checks'].items() if not said(q)]}"
        else:
            ok, text = c.get("exit_code") not in (0, None) and c.get("reason") and c.get("files_written") == 0, f"exit code {c.get('exit_code')}, reason {c.get('reason')!r}, {c.get('files_written')} files written"
        self.n_refusals += 1
        if self.tell(where, ok, text):
            has = self.features.get(c.get("tpr_sha256"), {}).get("features", [])
            out = [f for f in has if f not in self.support["accept"]] + ["+".join(g) for g in self.support["not_together"] if set(g) <= set(has)]
            if len(out) == 1:                              # only then the test shows that this one is noticed
                self.refused.add(out[0])

    def refusals(self):
        for k, r in self.receipts("refusals").items():
            self.image(f"refusals/{k}", r)
            for name, c in cases(r).items():
                self.refusal(f"refusals/{k}/{name}", c)
        self.lines.append(f"refusals   {self.n_refusals} inputs")

    def mutations(self):
        found = [(k, name, c) for k, r in self.receipts("mutations").items() for name, c in cases(r).items()] or \
                [(k, name, c) for k, r in self.receipts("mutations").items() for name, c in r.items() if isinstance(c, dict) and "detected" in c]
        self.tell("mutations: receipts", found, "none")
        for k, name, c in found:
            self.tell(f"mutations/{k}/{name}", c.get("detected") is True, "the planted error was not found")
        self.lines.append(f"mutations  {len(found)} planted errors")

    def coverage(self):
        need = self.spec["coverage"]["cards"]
        for f in self.support["accept"]:
            self.tell(f"coverage: {f}", len(self.covered[f]) >= need, f"judged on {len(self.covered[f])} cards, {need} needed")
        refuse = [*self.support["refuse"], *map("+".join, self.support["not_together"])]
        for f in refuse:
            self.tell(f"coverage: {f} is refused", f in self.refused, "no test")
        done = sum(len(self.covered[f]) >= need for f in self.support["accept"])
        self.lines.append(f"coverage   {done} of {len(self.support['accept'])} features judged on {need} or more cards, {len(self.refused & set(refuse))} of {len(refuse)} refusals tested")

    def run(self):
        for part in (self.provenance, self.carry, self.compiler, self.judge, self.drift, self.long_runs, self.crowd, self.speed, self.workflow, self.taken, self.plumed, self.refusals, self.mutations, self.coverage, self.refused_before, self.models, self.tell_carried):
            part()
        rulings, open_, ruled = {r["check"]: r for r in self.release.get("rulings", [])}, [], []
        for name, why in self.bad:
            r = rulings.pop(name, None)
            (ruled if r and RULED.match(name) and r.get("by") and r.get("why") else open_).append((name, why, r))
        open_ += [(f"ruling: {name}", "nothing failed there, or the check can't be ruled", None) for name in rulings]
        return open_, ruled


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("release", type=pathlib.Path)
    ap.add_argument("--previous", type=pathlib.Path, help="folder of the last release in the same form")
    ap.add_argument("--carried", type=pathlib.Path, help="folder of the candidate whose card runs count for this image, too")
    ap.add_argument("--spec", type=pathlib.Path, default=HERE / "gate_spec.json")
    ap.add_argument("--support", type=pathlib.Path, default=HERE / "support.json")
    ap.add_argument("--json", type=pathlib.Path)
    ap.add_argument("--all", action="store_true", help="print every failed check, not the first 40")
    a = ap.parse_args(argv)
    try:
        g = Gate(a.release, a.previous, json.loads(a.spec.read_text()), json.loads(a.support.read_text()), a.carried)
        open_, ruled = g.run()
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        print(f"RELEASE_QUAL_GATE_ERROR {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    if not a.previous:
        open_.append(("release: compared with the last one", "no --previous folder", None))
    print("\n".join(g.lines))
    for name, why, r in ruled:
        print(f"RULED  {name}: {why}. Accepted by {r['by']}: {r['why']}")
    for name, why, _ in open_ if a.all else open_[:40]:
        print(f"FAIL   {name}: {why}")
    if len(open_) > 40 and not a.all:
        print(f"       and {len(open_) - 40} more, see --all")
    verdict = f"{'FAIL' if open_ else 'PASS'} {g.engine} {g.release['image_sha256'][:12]}: {g.good} checks passed, {len(open_)} failed, {len(ruled)} accepted by a ruling; rules {sha256(a.spec)[:8]} {sha256(a.support)[:8]}"
    print(f"RELEASE_QUAL_GATE_{verdict}")
    if a.json:
        a.json.write_text(json.dumps({"verdict": verdict, "summary": g.lines, "failed": [x[:2] for x in open_], "carried": g.carried, "ruled": [(n, w, r["by"], r["why"]) for n, w, r in ruled]}, indent=1) + "\n")
    return 1 if open_ else 0


if __name__ == "__main__":
    sys.exit(main())
