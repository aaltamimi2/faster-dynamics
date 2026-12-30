# Releases and checksums

**The current release is CG-V79.2**, tag [`v79.2-sealed`](https://github.com/aaltamimi2/faster-dynamics/tree/v79.2-sealed) (commit `3503fbd8169d358bd67e5e9771e6325e8f03287b`), signed by the PI on 2026-12-28.

## CG-V79.2

| File | SHA-256 |
|---|---|
| Image `gmx5x_v79_2_rc2_558c1a3_sm70-90.sif`, 849,776,640 bytes | `4bc7d9beea5c5c1dd0367db9c584135d938e6bf50d9b38d8d8a4ebd07dd60586` |
| Patch [`gromacs-05a553da8a-gmx5x-v79_2_rc2_558c1a3.patch`](../patches/gromacs-05a553da8a-gmx5x-v79_2_rc2_558c1a3.patch) | `5ca87ac50084c407ee337ba7033393da4c4ca35d4fcabedeaadf4fd7fcb66688` |
| [User guide](../docs/CG_V79_USER_GUIDE.md) | `2db07780fce6e7111b527f3f89d6d067e12564b3f68c708931932af1ba4c3f91` |
| Launcher [`gmx5x_hpc_run.sh`](../container/gmx5x_hpc_run.sh) | `af29d162d8384df34b22daf1aa843689c3d0215e67c5506456f4e9e396811228` |
| Receipts for candidate 2, the release: `v792_rc2_558c1a3_receipts_20261228.tar.gz` | `c457f61b3b67b99a0d73468916d263d69b4dd6777f55d3509f8a1ed29810b41f` |
| Receipts for candidate 1: `v792_rc1_e294f5e_receipts_20261227.tar.gz` | `d133aa58a5a13e2af46489e07f948453670975f618e4748b5ae9aec896a59c0e` |

**Inside the image:**

| File | SHA-256 |
|---|---|
| `/opt/gmx5x/v79/bin/gmx` | `59ffde091ea5b698b671980f256c196506800a6734b71bc14080297e45b8a6cd` |
| `/opt/gmx5x/v79/lib/libgromacs.so.13.0.0` | `9ad4f664549f569820a7e75f2ddd80ceaff24569399fd8b9eeb318097d6fd670` |
| `/opt/gmx5x/aa_v3/bin/aa_v3_md`, commit `75869a6` | `1f85b162e44db6709644616c7d4a8aa1d27698fc6546e57057a48125b967e0c8` |
| `/opt/plumed/bin/plumed`, version 2.9.0 | `93d8d3b96e185745ef79019b3a73381ae33d1779f65f338fc401519772592f01` |
| `/opt/plumed/lib/libplumedKernel.so` | `e92a0b4d540474366f2e9d45cb4c7ce4279f07f1da74c6b3fe46e753e93ca0d1` |

The image and the archives aren't stored in this repository. [`BUILD_MANIFEST.txt`](../results/v79_2_rc2_558c1a3/BUILD_MANIFEST.txt) has compilers, versions and all settings of the build. `gmx` has the same checksum in every release of V79 and in V76, because it only starts the library: compare `libgromacs` to tell versions apart.

## Verify a copy

In this folder's parent, the root of the repository:

```bash
(cd patches && sha256sum -c SHA256SUMS.txt)
(cd results/v79_2_rc2_558c1a3 && sha256sum -c SHA256SUMS.txt)

echo "4bc7d9beea5c5c1dd0367db9c584135d938e6bf50d9b38d8d8a4ebd07dd60586  gmx5x_v79_2_rc2_558c1a3_sm70-90.sif" | sha256sum -c     # where the image is
```

[`SHA256SUMS_V79_2.txt`](SHA256SUMS_V79_2.txt) has the sealed checksum list of this release.

## Earlier releases

| Release | Image, SHA-256 | Patch, SHA-256 | More |
|---|---|---|---|
| V79.1 | `d3feba9e341a8b8aa15b6c34de501eadd4038175b90b0382146a1055be143ed0` | `33c0cdf88ea2b4146be5a1571168f7cec1d1a9fced0c320051dbfffc7d6e64e2` | tag [`v79.1-sealed`](https://github.com/aaltamimi2/faster-dynamics/tree/v79.1-sealed) |
| V79.0 | `6cb5aef6b38845004d2727a1edaf7cd72d09f59a1ebbc9bd38df1b726d946105` | not in this repository | tag [`v79.0-sealed`](https://github.com/aaltamimi2/faster-dynamics/tree/v79.0-sealed) |
| V78 | `59f7d948c943661c16c88e31d5c1342177d39b8baf5f0f48c701988ba14f7dbf` | `55ac5f270aa95caac9129f1f0413342484efe3ab7b4583acad52ec82d3508bee` | [certificate](../docs/validation/V78-UNIFIED.md), [`SHA256SUMS_V78.txt`](SHA256SUMS_V78.txt) |
| V77 | `65c7397eff0e66ff41db72d0df850382aed2b3187b6f0424e987202d94afc01c` | `570137fefa2c8ea3ae6b38cc0f289b08b6769bd4d0ad9ac3dac2be2485141de0` | [certificate](../docs/validation/V77-UNIFIED.md) |
| V76.1b | `5feaddc26a74a85f428330a4a2ccb1b016762d3303891b6a518427c4b97b633f` | `f1f3af3432a98cd9c645e9a76b1f696d12767299c9040145728afc9e73811973` | [certificate](../docs/validation/V76_1B-UNIFIED.md) |
| V76 | `0eae177dc6a0d5c95647e35d3fe5e78f478e7a37847c8783af3cd8ebe7e57747` | `cd6f7d44751330483a44f5548efbe2e2ca83624d6e6b959cf5a2c874ff364224` | [certificate](../docs/validation/V76-UNIFIED.md), [`SHA256SUMS.txt`](SHA256SUMS.txt) |

The patch of V76 is no longer in the folder `patches`. It is still in the history of this repository, commit `4ab6c99`.

**V79.0 and V79.1** could report `CARD FAULT` on a healthy card when a box changed very fast or two lists were full shortly after each other. The results were right, but the third message ended the run. V79.2 has fixed this.
