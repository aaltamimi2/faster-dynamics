#!/usr/bin/env python3
"""Hydrogen mass repartitioning (HMR) of a GROMACS topology for the 4 fs mode of gmx5x-AA.

    aa_hmr_top.py --top TOPOL.top --out-dir NEW_DIR [--factor 3 | --h-mass 3.0] [--no-hmr-water] [-D NAME] [-I DIR]

Every hydrogen gets the target mass; the same amount is taken from the one heavy atom it is bonded to, so the mass of
each molecule stays exactly the same (decimal arithmetic, no rounding). The default gives the masses of stock's
mass-repartition-factor = 3: three times the smallest mass, 3.024 amu, in the solute and in the rigid water. Water stays
rigid with the same geometry; at 4 fs with its normal masses its fast rotation would shift energy and pressure.
Everything else stays byte for byte: ions, charges, bonded terms, geometry, comments and spacing.

The complete set of files is written under the same names into NEW_DIR, with hmr_receipt.json next to them. The result is
an ordinary topology: grompp reads it as well. Do not combine it with grompp's own mass-repartition-factor.

Hydrogens are found as stock finds them (atom name H... or digit + H..., pdbio.cpp is_hydrogen) and must also have a
hydrogen's mass. Anything unclear is refused: exit code 2 and no output. Standard library only.
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
from decimal import Decimal, InvalidOperation

VERSION = "1.1"
H_MASS = (Decimal("0.9"), Decimal("1.2"))  # mass range of an ordinary hydrogen
MIN_HEAVY = Decimal("6")                   # lightest partner before repartitioning; between the two: refuse
MIN_PARTNER_AFTER = Decimal("2")           # lightest partner allowed afterwards


class HmrError(Exception):
    pass


def is_hydrogen_name(name):
    return name[:1] == "H" or (name[:1].isdigit() and name[1:2] == "H")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


class Topology:
    """Active lines of a .top with its includes, and the molecule types they define."""

    def __init__(self, top, defines=(), include_dirs=()):
        self.top = os.path.abspath(top)
        self.root = os.path.dirname(self.top)
        self.defines = {d.split("=", 1)[0]: (d.split("=", 1) + [""])[1] for d in defines}
        self.include_dirs = [os.path.abspath(d) for d in include_dirs]
        self.files = {}     # path -> list of lines with their line ends (files inside the topology folder)
        self.external = {}  # path -> sha256 of files found through -I
        self.atomtype_mass = {}
        self.molecules = []  # [(name, count)]
        self.types = {}      # name -> dict
        self.order = []
        self._section = None
        self._current = None
        self._read(self.top, inside=True, depth=0)
        if not self.molecules:
            raise HmrError("no [ molecules ] in " + self.top)
        for name, _ in self.molecules:
            if name not in self.types:
                raise HmrError(f"molecule type {name} is used but not defined")

    def _find(self, name, here):
        for base, inside in [(os.path.dirname(here), True)] + [(d, False) for d in self.include_dirs]:
            path = os.path.abspath(os.path.join(base, name))
            if os.path.isfile(path):
                return path, inside
        raise HmrError(f"include file not found: {name} (in {here}); add its folder with -I")

    def _read(self, path, inside, depth):
        if depth > 32:
            raise HmrError("includes nested too deeply (a file that includes itself?): " + path)
        with open(path, "rb") as fh:
            raw = fh.read()
        try:
            lines = raw.decode("utf-8").splitlines(keepends=True)
        except UnicodeDecodeError:
            raise HmrError("not a UTF-8 text file: " + path) from None
        if inside:
            if os.path.commonpath([self.root, path]) != self.root:
                raise HmrError(f"{path} lies outside the folder of the .top; please put the files into one folder")
            self.files[path] = lines
        else:
            self.external[path] = sha256(raw)
        stack = []  # one [this branch active, an #else was seen] per open #ifdef
        n = 0
        while n < len(lines):
            first, text = n, lines[n].rstrip("\r\n")
            while text.endswith("\\") and n + 1 < len(lines):
                n += 1
                text = text[:-1] + " " + lines[n].rstrip("\r\n")
            n += 1
            body = text.split(";", 1)[0].strip()
            if not body:
                continue
            active = all(a for a, _ in stack)
            if body.startswith("#"):
                m = re.match(r"#\s*(\w+)\s*(.*)$", body)
                word, arg = (m.group(1), m.group(2).strip()) if m else ("?", "")
                if word in ("ifdef", "ifndef"):
                    stack.append([(arg.split() or [""])[0] in self.defines, False])
                    if word == "ifndef":
                        stack[-1][0] = not stack[-1][0]
                elif word == "else":
                    if not stack or stack[-1][1]:
                        raise HmrError(f"{path}:{first + 1}: #else without #ifdef")
                    stack[-1] = [not stack[-1][0], True]
                elif word == "endif":
                    if not stack:
                        raise HmrError(f"{path}:{first + 1}: #endif without #ifdef")
                    stack.pop()
                elif not active:
                    pass
                elif word == "include":
                    q = re.match(r"[\"<]([^\">]+)[\">]$", arg)
                    if not q:
                        raise HmrError(f"{path}:{first + 1}: cannot read this #include")
                    sub, near = self._find(q.group(1), path)
                    self._read(sub, inside and near, depth + 1)
                elif word == "define":
                    key, _, val = arg.partition(" ")
                    self.defines[key] = val.strip()
                elif word == "undef":
                    self.defines.pop(arg, None)
                else:
                    raise HmrError(f"{path}:{first + 1}: unknown directive #{word}")
                continue
            if body.startswith("["):
                m = re.match(r"\[\s*([\w-]+)\s*\]$", body)
                if not m:
                    raise HmrError(f"{path}:{first + 1}: cannot read section header {body!r}")
                if active:
                    self._section = m.group(1).lower()
                continue
            where = (path, first, n - first, inside)
            if active:
                self._entry(body.split(), where)
            elif self._section == "atoms" and self._current is not None:
                self._current["conditional_atoms"] = f"{path}:{first + 1}"
        if stack:
            raise HmrError(path + ": #ifdef without #endif")

    def _entry(self, tok, where):
        at = f"{where[0]}:{where[1] + 1}"
        sec = self._section
        if sec == "atomtypes":
            kinds = [k for k in range(3, len(tok) - 1) if tok[k] in ("A", "S", "V", "D")]
            if kinds:
                self.atomtype_mass[tok[0]] = tok[kinds[0] - 2]
        elif sec == "moleculetype":
            if tok[0] in self.types:
                raise HmrError(f"{at}: molecule type {tok[0]} is defined twice")
            self._current = {"name": tok[0], "atoms": [], "bonds": [], "settles": [], "vsites": 0,
                             "conditional_atoms": None}
            self.types[tok[0]] = self._current
            self.order.append(tok[0])
        elif sec == "molecules":
            if len(tok) < 2 or not tok[1].isdigit():
                raise HmrError(f"{at}: cannot read [ molecules ] line")
            self.molecules.append((tok[0], int(tok[1])))
        elif sec in ("atoms", "bonds", "constraints", "settles") or (sec or "").startswith("virtual_sites"):
            cur = self._current
            if cur is None:
                raise HmrError(f"{at}: [ {sec} ] before any [ moleculetype ]")
            if sec == "atoms":
                if len(tok) < 7 or tok[0] != str(len(cur["atoms"]) + 1):
                    raise HmrError(f"{at}: atom lines must be numbered 1, 2, 3, ... and have a charge")
                text = tok[7] if len(tok) > 7 else self.atomtype_mass.get(tok[1])
                try:
                    mass = Decimal(text)
                except (InvalidOperation, TypeError):
                    raise HmrError(f"{at}: atom {tok[4]} has no readable mass") from None
                cur["atoms"].append({"nr": len(cur["atoms"]) + 1, "type": tok[1], "name": tok[4], "mass": mass,
                                     "explicit": len(tok) > 7, "bstate": len(tok) > 8, "where": where})
            elif sec in ("bonds", "constraints"):
                if len(tok) < 3 or not (tok[0].isdigit() and tok[1].isdigit()):
                    raise HmrError(f"{at}: cannot read [ {sec} ] line")
                cur["bonds"].append((int(tok[0]), int(tok[1]), sec, tok[2:], at))
            elif sec == "settles":
                if len(tok) < 4 or not tok[0].isdigit():
                    raise HmrError(f"{at}: cannot read [ settles ] line")
                cur["settles"].append((int(tok[0]), tok[2], tok[3]))
            else:
                cur["vsites"] += 1


def kind_of(mt):
    if mt["settles"]:
        return "rigid water"
    if len(mt["atoms"]) == 1:
        return "single atom"
    masses = sorted(a["mass"] for a in mt["atoms"])
    if len(masses) == 3 and masses[1] < H_MASS[1] and masses[2] > 15 and masses[2] < 17:
        raise HmrError(f"{mt['name']} looks like water without [ settles ]: a 4 fs step needs rigid water")
    return "solute"


def repartition(mt, target):
    """New masses {atom number: Decimal} of one solute molecule type, and what was done."""
    name, atoms = mt["name"], mt["atoms"]
    if mt["vsites"]:
        raise HmrError(f"{name} has virtual sites: not supported")
    if mt["conditional_atoms"]:
        raise HmrError(f"{name}: atoms inside an inactive #ifdef ({mt['conditional_atoms']}) would keep their old mass")
    partners = {a["nr"]: set() for a in atoms}
    bonds = [(i, j, at) for i, j, _, _, at in mt["bonds"]]
    if mt["settles"]:  # rigid water: atom i is the oxygen, i + 1 and i + 2 its hydrogens, as in stock
        if len(atoms) != 3 or len(mt["settles"]) != 1 or mt["settles"][0][0] != 1:
            raise HmrError(f"{name}: only 3-site rigid water with one [ settles ] line is supported")
        bonds = [(1, 2, name), (1, 3, name)]
    for i, j, at in bonds:
        if i not in partners or j not in partners or i == j:
            raise HmrError(f"{at}: bond between atoms that do not exist")
        partners[i].add(j)
        partners[j].add(i)
    new, taken, n_h = {}, {}, 0
    for a in atoms:
        label = f"{name} atom {a['nr']} ({a['name']}, {a['mass']} amu)"
        light = H_MASS[0] < a["mass"] < H_MASS[1]
        if light != is_hydrogen_name(a["name"]):
            raise HmrError(f"{label}: name and mass disagree about being a hydrogen "
                           "(already repartitioned? grompp and the engine constrain by name)")
        if not light:
            if a["mass"] < MIN_HEAVY:
                raise HmrError(f"{label}: neither a hydrogen nor a heavy atom")
            continue
        if len(partners[a["nr"]]) != 1:
            raise HmrError(f"{label}: needs exactly one bond, has {len(partners[a['nr']])}")
        p = atoms[next(iter(partners[a["nr"]])) - 1]
        if is_hydrogen_name(p["name"]):
            raise HmrError(f"{label}: is bonded to another hydrogen")
        if target <= a["mass"]:
            raise HmrError(f"{label}: target {target} amu does not raise its mass")
        n_h += 1
        new[a["nr"]] = target
        taken.setdefault(p["nr"], []).append(target - a["mass"])
    heavy, warnings = [], []
    for nr, parts in sorted(taken.items()):
        a = atoms[nr - 1]
        m = a["mass"] - sum(parts)
        if m < MIN_PARTNER_AFTER:
            raise HmrError(f"{name} atom {nr} ({a['name']}) would keep only {m} amu")
        if m < target:
            warnings.append(f"{name} atom {nr} ({a['name']}) ends at {m} amu, lighter than its {len(parts)} hydrogens of "
                            f"{target} amu (grompp's own mass-repartition-factor refuses this)")
        new[nr] = m
        heavy.append({"atom": nr, "name": a["name"], "hydrogens": len(parts), "before": str(a["mass"]), "after": str(m)})
    for a in atoms:
        if a["nr"] in new and a["bstate"]:
            raise HmrError(f"{name} atom {a['nr']} has B-state columns: perturbed masses are not supported")
    before, after = sum(a["mass"] for a in atoms), sum(new.get(a["nr"], a["mass"]) for a in atoms)
    if before != after:
        raise HmrError(f"{name}: total mass changed from {before} to {after}")
    return new, {"hydrogens": n_h, "total_mass": str(before), "heavy_atoms": heavy}, warnings


def fastest_bond(mt, new):
    """Shortest harmonic heavy-atom bond period in fs with the new masses, as grompp estimates it (or None)."""
    best = None
    for i, j, sec, par, _ in mt["bonds"]:
        a, b = mt["atoms"][i - 1], mt["atoms"][j - 1]
        if sec != "bonds" or par[0] != "1" or len(par) < 3 or is_hydrogen_name(a["name"]) or is_hydrogen_name(b["name"]):
            continue
        m1, m2, k = float(new.get(i, a["mass"])), float(new.get(j, b["mass"])), float(par[2])
        if k > 0:
            t = 2.0 * math.pi * math.sqrt(m1 * m2 / ((m1 + m2) * k)) * 1000.0
            if best is None or t < best[0]:
                best = (t, f"{a['name']}-{b['name']}")
    return best


def edit_line(line, atom, mass):
    """Put the new mass into field 8 of an [ atoms ] line and keep everything else."""
    head, sep, comment = line.partition(";")
    spans = [m.span() for m in re.finditer(r"\S+", head)]
    old = spans[7] if atom["explicit"] else None
    digits = max(5, -mass.as_tuple().exponent, len(head[old[0]:old[1]].partition(".")[2]) if old else 0)
    text = f"{mass:.{digits}f}"
    if old is None:
        end = spans[6][1]
        return head[:end] + "  " + text + head[end:] + sep + comment
    pad = head[spans[6][1]:old[0]]
    grow = len(text) - (old[1] - old[0])
    if grow > 0 and len(pad) > grow:
        pad = pad[grow:]
    elif grow < 0:
        pad += " " * -grow
    return head[:spans[6][1]] + pad + text + head[old[1]:] + sep + comment


def run(args):
    top = Topology(args.top, args.define, args.include_dir)
    used = {name for name, n in top.molecules if n > 0}
    try:
        if args.h_mass is not None:
            target, rule = Decimal(args.h_mass), "h-mass"
        else:  # stock: factor times the smallest mass above zero of the whole system
            smallest = min(a["mass"] for t in used for a in top.types[t]["atoms"] if a["mass"] > 0)
            target, rule = Decimal(args.factor) * smallest, f"factor {args.factor} x {smallest}"
    except InvalidOperation:
        raise HmrError("--h-mass / --factor: not a number") from None
    if not Decimal("1.5") <= target <= Decimal("4.5"):
        raise HmrError(f"hydrogens of {target} amu: must lie between 1.5 and 4.5 amu (usual: 3.024)")
    out_dir = os.path.abspath(args.out_dir)
    if os.path.commonpath([out_dir, top.root]) == top.root and out_dir == top.root:
        raise HmrError("--out-dir must not be the folder of the input")
    if os.path.exists(out_dir) and os.listdir(out_dir):
        raise HmrError(f"{out_dir} is not empty")
    counts = {}
    for name, n in top.molecules:
        counts[name] = counts.get(name, 0) + n
    out = {p: list(lines) for p, lines in top.files.items()}
    molecules, warnings, changed = [], [], {}
    for name in top.order:
        mt = top.types[name]
        if name not in counts:
            continue
        kind = kind_of(mt)
        entry = {"name": name, "kind": kind, "count": counts[name], "atoms": len(mt["atoms"])}
        if kind == "solute" or (kind == "rigid water" and args.hmr_water):
            new, info, warn = repartition(mt, target)
            entry.update(info)
            warnings += warn
            fast = fastest_bond(mt, new)
            if fast:
                entry["fastest_heavy_bond"] = {"bond": fast[1], "period_fs": round(fast[0], 2),
                                               "steps_at_4fs": round(fast[0] / 4.0, 2)}
            for nr, mass in new.items():
                atom = mt["atoms"][nr - 1]
                path, line, span, inside = atom["where"]
                if not inside or span != 1:
                    raise HmrError(f"{path}:{line + 1}: cannot edit this line (outside the topology folder, or continued)")
                if (path, line) in changed:
                    raise HmrError(f"{path}:{line + 1}: the same line defines two atoms")
                changed[(path, line)] = (name, nr, mass)
                out[path][line] = edit_line(out[path][line], atom, mass)
        molecules.append(entry)
    if not changed:
        raise HmrError("no hydrogen found: nothing to repartition")

    files = {}
    for path, lines in out.items():
        rel = os.path.relpath(path, top.root)
        dst = os.path.join(out_dir, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        old, data = "".join(top.files[path]).encode(), "".join(lines).encode()
        with open(dst, "xb") as fh:
            fh.write(data)
        files[rel] = {"sha256_in": sha256(old), "sha256_out": sha256(data),
                      "changed_lines": sum(1 for p, _ in changed if p == path)}

    # read the result back: only the intended masses may differ, everything else must be the same
    new_top = Topology(os.path.join(out_dir, os.path.basename(top.top)), args.define, args.include_dir)
    want = {(n, nr): m for n, nr, m in changed.values()}
    if new_top.molecules != top.molecules or new_top.order != top.order:
        raise HmrError("self-check: molecule list changed")
    for name in top.order:
        a_old, a_new = top.types[name]["atoms"], new_top.types[name]["atoms"]
        same = len(a_old) == len(a_new) and [b[:4] for b in top.types[name]["bonds"]] == \
            [b[:4] for b in new_top.types[name]["bonds"]]
        for x, y in zip(a_old, a_new):
            same = same and (x["name"], x["type"]) == (y["name"], y["type"]) and \
                y["mass"] == want.get((name, x["nr"]), x["mass"])
        if not same or sum(x["mass"] for x in a_old) != sum(y["mass"] for y in a_new):
            raise HmrError(f"self-check: {name} differs in more than the intended masses")

    receipt = {"tool": "aa_hmr_top.py", "version": VERSION, "h_mass": str(target), "rule": rule,
               "water": "repartitioned" if args.hmr_water else "unchanged", "top": os.path.basename(top.top),
               "defines": list(args.define), "molecules": molecules, "warnings": warnings, "files": files,
               "external_files": {os.path.basename(p): h for p, h in top.external.items()}}
    with open(os.path.join(out_dir, "hmr_receipt.json"), "x", encoding="utf-8") as fh:
        json.dump(receipt, fh, indent=2)
        fh.write("\n")
    return receipt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top", required=True, help="topology to read (stays unchanged)")
    ap.add_argument("--out-dir", required=True, help="new folder for the complete set of files")
    ap.add_argument("--factor", default="3", help="hydrogen mass = factor x smallest mass, as stock (default 3: 3.024 amu)")
    ap.add_argument("--h-mass", default=None, help="hydrogen mass in amu instead of --factor")
    ap.add_argument("--hmr-water", dest="hmr_water", action="store_true", default=True,
                    help="repartition rigid water too (default)")
    ap.add_argument("--no-hmr-water", dest="hmr_water", action="store_false", help="leave water at its normal masses")
    ap.add_argument("-D", dest="define", action="append", default=[], metavar="NAME", help="as define = -DNAME in the .mdp")
    ap.add_argument("-I", dest="include_dir", action="append", default=[], metavar="DIR", help="extra include folder")
    args = ap.parse_args(argv)
    try:
        r = run(args)
    except (HmrError, OSError) as e:
        print(f"aa_hmr_top.py: refused: {e}", file=sys.stderr)
        return 2
    for m in r["molecules"]:
        text = f"{m['name']}: {m['kind']}, {m['count']} x {m['atoms']} atoms"
        if "hydrogens" in m:
            text += f", {m['hydrogens']} H at {r['h_mass']} amu, molecule mass {m['total_mass']} amu as before"
            if m["kind"] == "rigid water":
                text += f", oxygen {m['heavy_atoms'][0]['after']} amu, geometry unchanged"
            if "fastest_heavy_bond" in m:
                f = m["fastest_heavy_bond"]
                text += f"; fastest heavy bond {f['bond']} {f['period_fs']} fs = {f['steps_at_4fs']} steps of 4 fs"
        else:
            text += ", unchanged"
        print(text)
    for w in r["warnings"]:
        print("warning: " + w)
    print("start from velocities made for these masses: those of a run with the old masses are far too hot")
    print(f"written to {os.path.abspath(args.out_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
