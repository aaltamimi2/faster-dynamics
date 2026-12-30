# Patches

Patches for GROMACS [`05a553da8a`](https://github.com/gromacs/gromacs/commit/05a553da8ab70cec2657bb669adbc3927ba42d64) (it calls itself `2028.0-dev`) and for PLUMED 2.9.0. **The current release is CG-V79.2.**

## GROMACS

Each patch holds a complete release. Apply exactly one, to unmodified source:

| Release | Patch | SHA-256 | Certificate |
|---|---|---|---|
| **V79.2, current** | [`gromacs-05a553da8a-gmx5x-v79_2_rc2_558c1a3.patch`](gromacs-05a553da8a-gmx5x-v79_2_rc2_558c1a3.patch) | `5ca87ac50084c407ee337ba7033393da4c4ca35d4fcabedeaadf4fd7fcb66688` | [V79_2-UNIFIED.md](../docs/validation/V79_2-UNIFIED.md) |
| V78 | [`gromacs-05a553da8a-gmx5x-v78_rc4_55ac5f27.patch`](gromacs-05a553da8a-gmx5x-v78_rc4_55ac5f27.patch) | `55ac5f270aa95caac9129f1f0413342484efe3ab7b4583acad52ec82d3508bee` | [V78-UNIFIED.md](../docs/validation/V78-UNIFIED.md) |
| V77 | [`gromacs-05a553da8a-gmx5x-v77.patch`](gromacs-05a553da8a-gmx5x-v77.patch) | `570137fefa2c8ea3ae6b38cc0f289b08b6769bd4d0ad9ac3dac2be2485141de0` | [V77-UNIFIED.md](../docs/validation/V77-UNIFIED.md) |
| V76.1b | [`gromacs-05a553da8a-gmx5x-v76_1b.patch`](gromacs-05a553da8a-gmx5x-v76_1b.patch) | `f1f3af3432a98cd9c645e9a76b1f696d12767299c9040145728afc9e73811973` | [V76_1B-UNIFIED.md](../docs/validation/V76_1B-UNIFIED.md) |

The files `v78_rc1`, `v78_rc2` and `v78_rc3` are candidates of V78 that weren't released. They are only here to repeat old comparisons.

```bash
(cd patches && sha256sum -c SHA256SUMS.txt)

cd gromacs                                      # source at commit 05a553da8a
rm -f cmake/CheckCompilerFlag.cmake             # clashes with CMake 3.30.9 and CUDA 12.2.2
patch --batch --forward --fuzz=0 -p1 < ../faster-dynamics/patches/gromacs-05a553da8a-gmx5x-v79_2_rc2_558c1a3.patch
```

V79.2's patch has 148 files. It changes 12 of GROMACS's own and adds the others. `src/v79/make_patch.sh` at the tag [`v79.2-sealed`](https://github.com/aaltamimi2/faster-dynamics/tree/v79.2-sealed) makes it again from the separate source files, byte for byte.

## PLUMED 2.9.0

V79 works with an unpatched PLUMED 2.9, too. With these three, large groups and small networks cost much less time. Apply them in this order, in the source of PLUMED 2.9.0:

| Patch | SHA-256 | What it does | Its test |
|---|---|---|---|
| [`01_fast-neighbor-list.patch`](plumed/01_fast-neighbor-list.patch) | `d6980304fbd38769d829939a61bfe2aa94ab33d7570355fee8ec6542825acb53` | Finds pairs with a grid of cells. The list is the same, entry by entry | [`lists/run.sh`](plumed/lists/run.sh) |
| [`02_variables-on-the-card.patch`](plumed/02_variables-on-the-card.patch) | `f6e7a8ae8712361f8f6f85fc3783c811bb4ae560119fd9eed5f22305c93e28df` | Lets the engine calculate centres, gyration tensors and contacts on the card | [`card/run.sh`](plumed/card/run.sh) |
| [`03_models-without-libtorch.patch`](plumed/03_models-without-libtorch.patch) | `6a2a31b9107947f06f657094437278a87fa547fa4408aa397192c985ef39321a` | Calculates simple `PYTORCH_MODEL` networks without LibTorch in every step, after a comparison with it | [`models/run.sh`](plumed/models/run.sh) |

```bash
cd plumed-2.9.0
for p in ../faster-dynamics/patches/plumed/0*.patch; do patch --batch --forward --fuzz=0 -p1 < "$p"; done
```

The tests passed in the build of V79.2: [lists](../results/v79_2_rc2_558c1a3/plumed_lists_gate.txt), [card](../results/v79_2_rc2_558c1a3/plumed_card_gate.txt), [models](../results/v79_2_rc2_558c1a3/plumed_models_gate.txt). How to configure and build both programs is in [REPRODUCE.md](../docs/validation/REPRODUCE.md).

## All-atom engine

AA-v3 is a program of its own and needs no patch for GROMACS. Its source is on the branch [`aa-v3`](https://github.com/aaltamimi2/faster-dynamics/tree/aa-v3), the version before it on [`aa-v2`](https://github.com/aaltamimi2/faster-dynamics/tree/aa-v2).
