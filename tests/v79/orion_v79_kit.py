#!/usr/bin/env python3
"""Packs everything that orion_v79_kit_run.sh needs on a rented card into one file, without copies on the local disk (ORION)

  orion_v79_kit.py OUT.tar.zst PATCH      PATCH: from src/v79/make_patch.sh

In the package: src/v79, tests/v79 (without its folders), the patch, GROMACS 05a553da8a, stock's programs for comparisons (2021.7 in double precision; our line without V79, for the
CPU), PLUMED 2.9 with libtorch, the run inputs of VERA's suite and of the stress suite, also those with 10 fs (orion_v79_stress_dt10.py), T24 with 12 seeds and the boxes of
orion_v79_held.py. Unpack it and run kit/run.sh.
"""
import io, json, os, pathlib, subprocess, sys, tarfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
V79 = pathlib.Path(os.environ.get("V79_SRC", ROOT / "src/v79"))  # as for make_patch.sh
HOME = pathlib.Path.home()
SOURCE = pathlib.Path(os.environ.get("SOURCE", HOME / "gmx5x-lab/.work/sif_build/ctx_v78/gromacs-05a553da8a.tar.zst"))
DOUBLE = pathlib.Path(os.environ.get("DOUBLE", HOME / "gromacs-2021.7-double-local"))
NEW = pathlib.Path(os.environ.get("NEW", "/tmp/gmx5x-v73-cpu-7Xcp3nM6/v140/build"))
PLUMED = pathlib.Path(os.environ.get("PLUMED", HOME / "plumed/lib"))  # for the steps cards and bias: 2.9.0 with the patches of orion/plumed_fast_list and orion/pl8, compiled with -O3
PATCHES = pathlib.Path(os.environ.get("PATCHES", "/mnt/r/gmx5x-lab/cg_v79_scratch/orion/plumed_patches"))  # for the step plumedlib
SMALL = pathlib.Path(os.environ.get("SMALL", "/mnt/r/gmx5x-lab/cg_v79_scratch/orion/small_boxes"))  # for the step small
RIDERS = pathlib.Path(os.environ.get("RIDERS", "/mnt/r/gmx5x-lab/cg_v79_scratch/orion/riders"))  # for the step cards: NAME/md.tpr, made by biased_systems.py
STRAIGHT = pathlib.Path(os.environ.get("STRAIGHT", "/mnt/r/gmx5x-lab/cg_v79_scratch/kira/straight/straight"))  # for the step parity: md.tpr and stock's st.trr
FIELD = pathlib.Path(os.environ.get("FIELD", "/mnt/r/gmx5x-lab/cg_v79_scratch/kira/field/systems"))  # for the step field: NAME/md.tpr
PUSH = pathlib.Path(os.environ.get("PUSH", "/mnt/r/gmx5x-lab/cg_v79_scratch/kira/centres_ride/systems"))  # for the step plumed: NAME/md.tpr, see kira_v79_push_test.py
LAB = os.environ.get("LAB")  # for the step bias: a folder NAME/{run.tpr,plumed.dat,...} per system. Lab files go to rented cards only with NEON's OK for each system
TORCH = pathlib.Path(os.environ.get("TORCH", HOME / "software/libtorch/lib"))
TRACE = os.environ.get("TRACE")  # for the step timeline: a folder with libsolis_cupti.so and libcupti.so.12
SUITE = pathlib.Path(os.environ.get("SUITE", "/mnt/r/gmx5x-lab/cg_v79_scratch/vera/suite"))
STRESS = pathlib.Path(os.environ.get("STRESS", "/mnt/r/gmx5x-lab/cg_v79_scratch/stress_suite_cases"))
DT10 = pathlib.Path(os.environ.get("DT10", "/mnt/r/gmx5x-lab/cg_v79_scratch/orion/stress_dt10"))
SEEDS = pathlib.Path(os.environ.get("SEEDS", "/mnt/r/gmx5x-lab/cg_v79_scratch/orion/seeds"))
HELD = pathlib.Path(os.environ.get("V79_HELD", "/mnt/r/gmx5x-lab/cg_v79_scratch/orion/held"))


def members(patch):
    yield ROOT / "tests/v79/orion_v79_kit_run.sh", "run.sh"
    yield patch, "v79.patch"
    yield ROOT / "validation/cg_v79_qual/model.ptc", "model.ptc"
    for folder, place in (("src/v79", V79), ("tests/v79", ROOT / "tests/v79")):
        for f in sorted(place.iterdir()):
            if f.is_file():
                yield f, f"{folder}/{f.name}"
    yield SOURCE, "gromacs-05a553da8a.tar.zst"
    yield DOUBLE / "bin/gmx_d", "stock/gmx_d/bin/gmx_d"
    yield DOUBLE / "lib/libgromacs_d.so.6", "stock/gmx_d/lib/libgromacs_d.so.6"
    for f in sorted((DOUBLE / "share/gromacs/top").iterdir()):  # the files that grompp looks for itself, not the force fields
        if f.is_file():
            yield f, f"stock/gmx_d/share/gromacs/top/{f.name}"
    if (NEW / "bin/gmx").exists():  # without it run.sh takes the program that it builds, which is stock as long as GMX5X_NATIVE isn't set
        yield NEW / "bin/gmx", "stock/new/bin/gmx"
        for name in ("libgromacs.so.13", "libmuparser.so.2"):
            yield NEW / "lib" / name, f"stock/new/lib/{name}"
    yield PLUMED / "libplumedKernel.so", "plumed/lib/libplumedKernel.so"
    for name in ("libtorch_cpu.so", "libc10.so", "libgomp-52f2fd74.so.1"):
        yield TORCH / name, f"plumed/lib/{name}"
    if b"libmpich" in (PLUMED / "libplumedKernel.so").read_bytes():
        yield pathlib.Path("/lib/x86_64-linux-gnu/libmpich.so.12"), "plumed/lib/libmpich.so.12"
    for f in sorted(PATCHES.rglob("*")):  # NN_name.patch, applied in this order, and NAME/run.sh with its files, a test each
        if f.is_file():
            yield f, f"plumed_patches/{f.relative_to(PATCHES)}"
    for f in sorted(SMALL.rglob("*")):
        if f.is_file():
            yield f, f"small/{f.relative_to(SMALL)}"
    for f in sorted(RIDERS.glob("*/md.tpr")):
        yield f, f"riders/{f.relative_to(RIDERS)}"
    for name in ("md.tpr", "st.trr"):
        yield STRAIGHT / name, f"straight/{name}"
    for f in sorted(FIELD.glob("*/md.tpr")):
        yield f, f"field/{f.relative_to(FIELD)}"
    for f in sorted(PUSH.glob("*/md.tpr")):
        yield f, f"push/{f.relative_to(PUSH)}"
    for f in sorted(pathlib.Path(LAB).rglob("*")) if LAB else ():
        if f.is_file():
            yield f, f"lab/{f.relative_to(LAB)}"
    for name in ("libsolis_cupti.so", "libcupti.so.12") if TRACE else ():
        yield pathlib.Path(TRACE) / name, f"trace/{name}"
    for f in sorted(SUITE.iterdir()):
        if f.suffix in (".tpr", ".json"):
            yield f, f"suite/{f.name}"
    yield STRESS / "MANIFEST_SHA256.json", "stress/MANIFEST_SHA256.json"
    for case in sorted(json.loads((STRESS / "MANIFEST_SHA256.json").read_text())["cases"]):
        for f in sorted((STRESS / case).rglob("*")):  # run inputs, and what PLUMED reads in T17
            name = f.relative_to(STRESS)
            if f.is_file() and (f.suffix in (".tpr", ".dat", ".ptc") or "walkers" in name.parts) and "check" not in name.parts:
                yield f, f"stress/{name}"
    for f in sorted(DT10.rglob("*.tpr")):
        yield f, f"stress_dt10/{f.relative_to(DT10)}"
    for f in sorted(SEEDS.glob("*.tpr")):
        yield f, f"seeds/{f.name}"
    for f in sorted(HELD.iterdir()):
        if f.suffix in (".tpr", ".top", ".mdp"):
            yield f, f"held/{f.name}"


def in_patch(patch):
    """The files of src/v79 as the patch adds them. {name: bytes}"""
    files, name, before = {}, None, b""
    for line in patch.read_bytes().split(b"\n"):
        if line.startswith(b"+++ ") and before.startswith(b"--- "):
            path = line[4:].split(b"\t")[0].decode()
            name = path.rsplit("/", 1)[1] if path.startswith("b/src/gromacs/gmx5x/v79/") else None
            files.update({name: b""} if name else {})
        elif line.startswith((b"diff ", b"--- ")):
            name = None
        elif name and line.startswith(b"+"):
            files[name] += line[1:] + b"\n"
        before = line
    return files


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    out, patch = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    part, total, sources = out.with_name(out.name + ".part"), 0, in_patch(patch)
    with open(part, "wb") as f:
        z = subprocess.Popen(["nice", "-n", "10", "zstd", "-q", "-T2", "-3", "-c"], stdin=subprocess.PIPE, stdout=f)
        with tarfile.open(fileobj=z.stdin, mode="w|") as tar:
            for path, name in members(patch):
                info = tarfile.TarInfo("kit/" + name)
                real = path.resolve(strict=True)
                info.size, info.mode, info.mtime = real.stat().st_size, 0o755 if name.endswith((".sh", "/gmx", "/gmx_d")) or ".so" in name else 0o644, int(real.stat().st_mtime)
                total += info.size
                if name.startswith("src/v79/"):  # gmx comes from the patch, the other programs from these files: they have to be the same
                    data = real.read_bytes()
                    if sources.get(real.name) != data and real.name not in ("hooks.patch", "make_patch.sh"):
                        z.kill()
                        raise SystemExit(f"{real} isn't the file that is in the patch. Make a new patch first.")
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
                    continue
                with open(real, "rb") as data:
                    tar.addfile(info, data)
        z.stdin.close()
        if z.wait():
            raise SystemExit("zstd failed")
    os.replace(part, out)
    print(f"{out}: {total / 1e6:.0f} MB packed to {out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
