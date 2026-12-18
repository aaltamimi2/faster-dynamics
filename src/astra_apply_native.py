#!/usr/bin/env python3
"""Install the opt-in native engine into its own pinned GROMACS work tree.

Records the complete reproducible fork as a git patch. Refuses to overwrite
unrecognized edits. No change to the stock, neutral-RF or L1 source trees.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PIN = "05a553da8ab70cec2657bb669adbc3927ba42d64"
COMMON = (
    "astra_native.hpp", "astra_print_forces.hpp", "astra_md_entry.inc", "astra_gmx_system.hpp", "astra_system.hpp",
    "astra_md_gpu.hpp", "astra_md_gpu.cu", "astra_step.cuh", "astra_pbc.cuh",
    "astra_ref_kernels.cuh", "astra_pairlist.cuh", "astra_device_list.cuh", "astra_device_list.cu",
    "astra_compact_nb.cuh", "astra_group_nb.cuh", "astra_search4.cuh", "astra_uniform.cuh", "astra_roll_schedule.hpp",
    "neon_coupling_kernels.cuh", "neon_energy_replay.hpp", "neon_epoch_scheduler.hpp",
)

CMAKE = """
# Single-rank Martini fast path. CUDA translation units are separate from
# stock NBNXM's fast-math settings to preserve exact thermostat and PBC math.
set(_cg_path "${CMAKE_CURRENT_SOURCE_DIR}/gmx5x")
file(GLOB _cg_headers CONFIGURE_DEPENDS "${_cg_path}/*.cuh")
list(APPEND _cg_headers "${_cg_path}/astra_system.hpp" "${_cg_path}/astra_md_gpu.hpp"
                        "${_cg_path}/neon_epoch_scheduler.hpp" "${_cg_path}/astra_roll_schedule.hpp")
foreach(_cg_name IN ITEMS astra_md_gpu astra_device_list)
    set(_cg_obj "${CMAKE_CURRENT_BINARY_DIR}/${_cg_name}.o")
    add_custom_command(
        OUTPUT "${_cg_obj}"
        COMMAND "${CMAKE_CUDA_COMPILER}" -std=c++17 -O3 -arch=sm_89 -lineinfo
                --expt-relaxed-constexpr -Xcompiler=-fPIC,-Wall,-Wextra @DEFINES@
                -c "${_cg_path}/${_cg_name}.cu" -o "${_cg_obj}"
        DEPENDS "${_cg_path}/${_cg_name}.cu" ${_cg_headers}
        VERBATIM)
    set_source_files_properties("${_cg_obj}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
    target_sources(libgromacs PRIVATE "${_cg_obj}")
endforeach()
"""


def replace_once(content, original, new):
    if content.count(original) != 1:
        raise RuntimeError(f"Version mismatch at {original[:50]}")
    return content.replace(original, new)


def modify(path: str, content: str, defines: str):
    if path == "CMakeLists.txt":
        return content + CMAKE.replace("@DEFINES@", defines)
    if path == "mdrun/md.cpp":
        content = replace_once(content, '#include "shellfc.h"',
                               '#include "shellfc.h"\n#include "gromacs/gmx5x/astra_native.hpp"')
        return replace_once(content, "    while (!bLastStep)\n",
                            '#include "gromacs/gmx5x/astra_md_entry.inc"\n    while (!bLastStep)\n')
    if path == "mdlib/sim_util.cpp":
        content = replace_once(content, '#include "gpuforcereduction.h"',
                               '#include "gpuforcereduction.h"\n#include "gromacs/gmx5x/astra_print_forces.hpp"')
        return replace_once(content, "static void print_large_forces(FILE*", "void print_large_forces(FILE*")
    if path == "nbnxm/nbnxm_gpu_data_mgmt.cpp":
        # The first stock pair search normally fills atomTypes, xq and f.
        # Native stepping never runs it. Keep unallocated buffers null so
        # gpu_free can safely release the remaining stock initialization.
        return replace_once(content, "new NBAtomDataGpu;", "new NBAtomDataGpu{};")
    if path == "mdlib/energyoutput.h":
        content = replace_once(content, "class EnergyOutput\n{\npublic:",
                               "class EnergyOutput\n{\npublic:\n"
                               "    void setGpuConstraintRmsd(real value) { gpuConstraintRmsd_ = value; }")
        return replace_once(content, "    int nCrmsd_ = 0;",
                            "    int nCrmsd_ = 0;\n    real gpuConstraintRmsd_ = -1;")
    if path == "mdlib/energyoutput.cpp":
        return replace_once(content, "ebin_->addValue(iconrmsd_, constr->rmsd(), false);",
                            "ebin_->addValue(iconrmsd_, gpuConstraintRmsd_ >= 0 ? "
                            "gpuConstraintRmsd_ : constr->rmsd(), false);")
    raise RuntimeError(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=("native", "native-ref", "native-a", "native-c"))
    p.add_argument("--list-version", type=int, choices=range(2, 71), default=70)
    p.add_argument("--fuse-prune", action="store_true")
    p.add_argument("--reciprocal", choices=("v1", "v2"), default="v1")
    args = p.parse_args()
    if args.reciprocal != "v1" and args.name != "native-c":
        raise SystemExit("Reciprocal kernel selection is specific to System C")
    work = ROOT / "upstream" / args.name
    report = ROOT / "provenance" / args.name
    if work.is_symlink() or work.resolve() != work or not (work / ".git").is_dir():
        raise SystemExit("Need a dedicated native source clone")
    report.mkdir(exist_ok=True, parents=True)

    def git(*args):
        return subprocess.check_output(["git", "-C", work, *args])

    if git("rev-parse", "HEAD").decode().strip() != PIN:
        raise SystemExit("Only pinned GROMACS main supported")
    source = list(COMMON)
    defines = ""
    if args.name != "native-ref":
        source += ["opus_nonbonded.cuh", "opus_bonded.cuh", "opus_fast_prune.cuh"]
        defines = "-DGMX5X_OPUS_NB -DGMX5X_OPUS_BONDED -DGMX5X_OPUS_LINCS"
        if args.list_version >= 28:
            source.append("neon_i16_nb.cuh")
        if args.list_version >= 30 and args.list_version != 31:
            source.append("opus_short_prune.cuh")
        if args.list_version >= 40:
            source.append("opus_initial_prune.cuh")
        if args.list_version >= 55:
            source.append("astra_pair_audit.cuh")
        if args.fuse_prune:
            defines += " -DGMX5X_FUSE_PRUNE"
        if args.name == "native-c":
            if args.list_version != 70 or args.fuse_prune:
                raise SystemExit("Sparse electrostatics requires validated V70 list kernels")
            source += ["astra_ewald.cuh", "neon_sparse_ewald.cuh", "opus_ewald_recip.cuh",
                       "neon_ewald_plan.cuh"]
            defines += " -DGMX5X_EWALD"
    elif args.fuse_prune:
        raise SystemExit("Scalar reference does not fuse list construction")
    files = {f"src/gromacs/gmx5x/{name}": (ROOT / "src" / name).read_bytes() for name in source}
    if args.name == "native-c":
        # Keep the header path stable so the source manifest and Ninja
        # dependency on the reciprocal implementation are both explicit.
        if args.reciprocal != "v1":
            files["src/gromacs/gmx5x/opus_ewald_recip.cuh"] = (
                ROOT / "src" / f"opus_ewald_recip_{args.reciprocal}.cuh").read_bytes()
        # The CPU energy replay and the CUDA writer share RawEnergySample.
        # Both include astra_system.hpp before the coupling declarations.
        abi = "src/gromacs/gmx5x/astra_system.hpp"
        files[abi] = b"#ifndef GMX5X_EWALD\n#define GMX5X_EWALD\n#endif\n" + files[abi]
    if args.name != "native-ref" and args.list_version in (61, 62):
        # Layout experiment on the original published v2 kernel. Change
        # only the final quad permutation in the generated source.
        prune = "src/gromacs/gmx5x/opus_short_prune.cuh"
        if not sha256(files[prune]).hexdigest().startswith("5417ade186499418"):
            raise SystemExit("This experiment requires the pinned v2 short-prune producer")
        files[prune] = replace_once(files[prune].decode(), "dst[u] = *reinterpret_cast<const uint2*>",
                                    "dst[(u & ~15) + ((u & 7) << 1) + ((u & 8) >> 3)]"
                                    " = *reinterpret_cast<const uint2*>").encode()
    if args.name != "native-ref":
        # Keep the CUDA and C++ layouts identical, including the optional
        # end-offset pointer. Pin the setting in the generated fork itself.
        abi = "src/gromacs/gmx5x/astra_pairlist.cuh"
        macro = f"GMX5X_LIST_V{args.list_version}"
        files[abi] = f"#ifndef {macro}\n#define {macro}\n#endif\n".encode() + files[abi]
    originals = {}
    for local in ("CMakeLists.txt", "mdrun/md.cpp", "mdlib/energyoutput.h",
                  "mdlib/energyoutput.cpp", "mdlib/sim_util.cpp", "nbnxm/nbnxm_gpu_data_mgmt.cpp"):
        path = "src/gromacs/" + local
        originals[path] = git("show", "HEAD:" + path)
        files[path] = modify(local, originals[path].decode(), defines).encode()

    receipt = report / "native-inputs.json"
    previous = json.loads(receipt.read_text()) if receipt.exists() else {}
    changed = set(git("diff", "--name-only", "HEAD").decode().splitlines())
    changed.update(git("ls-files", "--others", "--exclude-standard").decode().splitlines())
    if changed - set(files):
        raise SystemExit(f"Unrecognized fork changes: {changed - set(files)}")
    for path in files:
        dst = work / path
        if dst.is_symlink() or dst.resolve() != dst:
            raise SystemExit(f"Symlink in fork: {path}")
        if dst.exists():
            old = dst.read_bytes()
            if (old not in (files[path], originals.get(path))
                    and sha256(old).hexdigest() != previous.get(path)):
                raise SystemExit(f"Unexpected edits to {path}")
    for path, content in files.items():
        dst = work / path
        if not dst.exists() or dst.read_bytes() != content:
            dst.parent.mkdir(exist_ok=True, parents=True)
            dst.write_bytes(content)
    git("add", "--intent-to-add", "--", "src/gromacs/gmx5x")
    receipt.write_text(json.dumps({p: sha256(c).hexdigest() for p, c in files.items()}, indent=2) + "\n")
    patch = git("diff", "--binary", PIN)
    if set(git("diff", "--name-only", PIN).decode().splitlines()) != set(files):
        raise SystemExit("Patch file manifest mismatch")
    (report / "applied.patch").write_bytes(patch)
    print(f"{args.name} patch {len(patch)} bytes SHA256 {sha256(patch).hexdigest()}")


if __name__ == "__main__":
    main()
