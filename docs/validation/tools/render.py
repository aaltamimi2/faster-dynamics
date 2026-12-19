"""Reproduce both validation layouts on CPU. Publish only after a full readback."""

from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

import boxes
import charts
from editorial import arguments
from evidence import ROOT, FIG, DATA, check, energy_rows, rate_rows, verify_inputs
from PIL import Image, ImageChops
from systems import gallery, load_systems
from tables import control, screen
from measurements import timings
from verify_figures import verify, CHARTS, PLATES


def render(args):
    check(
        args.mode == "editorial" or args.out.resolve() != FIG.resolve(),
        "print output needs its own directory",
    )
    if args.check:
        for table in (
            "paired-timing",
            "neutral-kernels",
            "ionic-profile",
            "micelle-criteria",
            "bilayer-control",
            "closeup-selection",
            "drift",
            "drift-windows",
            "energy-samples",
            "long-runs",
            "rates",
            "screen",
            "views",
        ):
            check((DATA / (table + ".csv")).is_file(), f"missing {table}.csv")
    counts = verify_inputs()
    print(f"Verified {sum(counts.values())} files in {len(counts)} public manifests.")
    # A changed table stops the run, preserving the existing file.
    energy_rows()
    rate_rows()
    timings()  # Keep the historical timing table independently reproducible.
    control()
    screen()
    sets = load_systems()
    with TemporaryDirectory(prefix="validation-") as work:
        staging = Path(work)
        opts = Namespace(**vars(args))
        opts.out = staging / "figures"
        opts.masters = True
        if opts.fixtures is None:
            opts.fixtures = staging / "input"
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    ROOT / "validation/inputs/build_cg_fixtures.py",
                    "--fixtures",
                    "W32768",
                    "M",
                    "Y",
                    "--seeds",
                    "317101",
                    "--out",
                    opts.fixtures,
                ],
                check=True,
            )
        for narrow in (False, True):
            charts.charts(opts, narrow)
            gallery(opts, narrow, sets)
            boxes.panels(opts, narrow, sets)
        verify(opts)
        if args.check:
            for file in opts.out.glob("*.png"):
                with Image.open(file) as a, Image.open(args.out / file.name) as b:
                    check(
                        b.mode == "RGB"
                        and a.size == b.size
                        and a.info["dpi"] == b.info.get("dpi")
                        and ImageChops.difference(a, b).getbbox() is None,
                        f"{file.name} changed",
                    )
            print(
                f"All {2*(len(CHARTS)+len(PLATES))} PNGs match the regenerated pixels, size and resolution."
            )
            return
        args.out.mkdir(parents=True, exist_ok=True)
        for file in sorted(opts.out.iterdir()):
            vector = file.suffix == ".svg" and file.stem.removesuffix("-narrow") in CHARTS
            target = args.out / file.name
            if args.masters or file.suffix == ".png" or vector or target.exists():
                if not target.is_file() or file.read_bytes() != target.read_bytes():
                    target.write_bytes(file.read_bytes())


if __name__ == "__main__":
    render(arguments(__doc__, fixtures=True, charts=True, verify=True))
