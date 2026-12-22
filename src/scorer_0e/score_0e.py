#!/usr/bin/env python3
"""Scorer for Phase 0E: the sealed scorer v1.8, unchanged, plus the rows of three more phases.

  0E1  SURF1149  neutral bulk with rigid rings       5 rows
  0E2  SURF102   charged bulk with rigid rings      13 rows
  0E3  SURF103   charged bulk without constraints   11 rows

None of the three has proper dihedrals, type 2 angles or virtual sites. Each phase passes or fails on its own.

This file loads ../scorer_v18/opus_v73_scorer_v18.py only if its checksum is the sealed one. Nothing in it is replaced. Two tables get new entries:
  PHASES    the three phases below
  TIER_OF   "neutral": the drift rule of section 8.11.2 for a system without charges (the engine then prints tier=none)
Every receipt names this file and its checksum under "overrides". Command line and manifests are those of v1.8.
"""
import hashlib
import importlib.util
import sys
from pathlib import Path

V18 = "868219e6eb8731ef5db550dade686bb936d40d23b1fefd4c2c4b5238ad7267c5"
HERE = Path(__file__).resolve().parent


def _phase(g0: tuple, restart: tuple, drift: dict) -> dict:
    return {"census": False, "g0": g0, "g1": g0, "binding": (), "g2": (restart,), "g2_census": False,
            "zero": (), "drift_v15": (), "drift_v2": drift, "g3_census": False}


def _charged(i: str) -> tuple:
    return ((i, "rf", "rf"), (i, "pme", "direct"), (i, "pme", "spme"))


PHASES_0E = {
    "0E1": _phase((("SURF1149", "rf", "none"),), ("SURF1149", "rf", 50, True), {"SURF1149": ("neutral",)}),
    "0E2": _phase(_charged("SURF102"), ("SURF102", "pme", 50, True), {"SURF102": ("rf", "pme-direct", "pme-spme")}),
    "0E3": _phase(_charged("SURF103"), ("SURF103", "pme", 50, True), {"SURF103": ("rf", "pme-direct")}),
}


def extend(v):
    """The only change to the loaded module: new entries in two tables, and a note for the receipts."""
    if set(PHASES_0E) & set(v.PHASES) or "neutral" in v.TIER_OF:
        raise SystemExit("this scorer already has an entry of Phase 0E")
    v.PHASES.update(PHASES_0E)
    v.TIER_OF["neutral"] = "none"
    v.OVERRIDES["phase_0E"] = f"{Path(__file__).name} {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}"
    return v


def load(path: Path = HERE.parent / "scorer_v18" / "opus_v73_scorer_v18.py"):
    got = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if got != V18:
        raise SystemExit(f"{path.name}: sha256 {got} is not the sealed scorer v1.8")
    spec = importlib.util.spec_from_file_location("opus_v73_scorer_v18", path)
    v = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = v
    spec.loader.exec_module(v)
    return extend(v)


if __name__ == "__main__":
    sys.exit(load().main())
