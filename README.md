# Faster Dynamics for GROMACS

<a name="keeping-the-next-step-on-the-gpu"></a>Faster Dynamics runs coarse-grained Martini simulations of GROMACS completely on one NVIDIA GPU. Neighbor search, forces, constraints, virtual sites, thermostat and barostat all stay on the card. The run input, the command `gmx mdrun` and the output files are those of GROMACS.

<a name="start-with-the-evidence"></a><a name="technical-index"></a>**[User guide](docs/CG_V79_USER_GUIDE.md)** · **[How it works](docs/validation/ENGINE.md)** · **[Build and run](docs/validation/REPRODUCE.md)** · **[Certificate of V79.2](docs/validation/V79_2-UNIFIED.md)** · **[All validation pages](docs/validation/README.md)**

## Current release: CG-V79.2

Signed on 2026-12-28, tag [`v79.2-sealed`](https://github.com/aaltamimi2/faster-dynamics/tree/v79.2-sealed).

| | SHA-256 |
|---|---|
| Image `gmx5x_v79_2_rc2_558c1a3_sm70-90.sif` | `4bc7d9beea5c5c1dd0367db9c584135d938e6bf50d9b38d8d8a4ebd07dd60586` |
| [Patch](patches/gromacs-05a553da8a-gmx5x-v79_2_rc2_558c1a3.patch) for GROMACS [`05a553da8a`](https://github.com/gromacs/gromacs/commit/05a553da8ab70cec2657bb669adbc3927ba42d64) | `5ca87ac50084c407ee337ba7033393da4c4ca35d4fcabedeaadf4fd7fcb66688` |

**What it runs.** V79 has two loops on the card and chooses by itself. "Classic" is the loop of V78. "Universal" takes much of what V78 refuses, with up to 2,097,152 beads and 2,048 bead types:

- tilted and small boxes
- PLUMED 2.9.0, with sums over many beads on the card
- pulling, restraints, elastic networks, C-rescale, Berendsen and Parrinello-Rahman

Inputs for other engines are passed on: all-atom systems to [AA-v3](#all-atom-systems), and what no engine here can run to GROMACS's own code. `GMX5X_REQUIRE_NATIVE=1` forbids that last, slow step.

**New in V79.2:** the stop with flag `0x80000` in boxes with crowded charges is cured in our test, six more kinds of input are accepted, and healthy cards no longer get the false `CARD FAULT` messages that V79.0 and V79.1 could give.

## Start a run

You need an NVIDIA card from Volta to Hopper (`sm_70` to `sm_90`) and driver 535.104.05 or newer.

```bash
singularity run --nv --cleanenv \
    --env CUDA_DISABLE_PTX_JIT=1,GMX5X_REQUIRE_NATIVE=1 \
    gmx5x_v79_2_rc2_558c1a3_sm70-90.sif \
    mdrun -s run.tpr -deffnm md                 # with PLUMED: add -plumed plumed.dat
```

The same command goes on from the last checkpoint. The log line `GMX5X_ROUTE` says which loop runs and why. A good run ends with `failure_flags=0x0` or `flags=0x0`.

The image isn't stored in this repository. [Build and run](docs/validation/REPRODUCE.md) explains how to build the programs from source, and has scripts for clusters.

## <a name="throughput-against-stock-gromacs"></a>Speed

Nanoseconds per day on one card, 20 fs time step:

| Box | Beads | RTX 4080 | H100 | A100 | V100 | RTX A4500 | RTX 4000 SFF Ada, 70 W |
|---|---:|---:|---:|---:|---:|---:|---:|
| Neutral micelles | 67,566 | 84,605 | 80,566 | 52,037 | 30,431 | 31,726 | 34,970 |
| Charged micelles, PME | 67,683 | 63,949 | 58,120 | 38,438 | 22,333 | 26,720 | 28,204 |
| Skin-lipid membrane | 23,210 | 96,183 | 75,711 | 55,689 | 32,550 | 50,312 | 52,212 |
| Charged membrane, PME | 71,224 | 29,924 | 25,438 | 17,121 | 10,776 | 13,819 | 14,028 |
| Membrane with cholesterol, PME | 139,544 | 20,462 | 16,084 | 11,165 | 7,232 | 8,253 | 6,390 |

- **Against V78:** the same speed for inputs that V78 runs, too, 1.000 to 1.002 times (mean of 12 boxes on each of six cards).
- **Against GROMACS:** V78 was 4.4 to 32 times as fast as GROMACS `2028.0-dev` on the same kind of card, on five cards. V79.2 itself wasn't timed against GROMACS.
- **An exception:** V79 takes safer lists in low boxes with few beads on the RTX 4000 SFF Ada and the RTX A4500. The box we timed ran at 0.77 and 0.79 times V78's speed there.

[All 12 boxes and how they were measured](docs/validation/V79_2-UNIFIED.md#speed)

## How it was tested

The release gate passed: 198,096 checks passed, 0 failed, 2 accepted by a ruling. An independent program in double precision checked forces, energies, pressure and motion step by step. Energy drift, whole workflows, PLUMED, stops with restarts, and long runs were tested as well.

**Please read [what to know before relying on this](docs/validation/V79_2-UNIFIED.md#what-to-know-before-relying-on-this).** In short:

- Speed, drift, workflows, PLUMED and most inputs of the test kit were tested with release candidate 1. They count for the release because the machine code for the cards is the same and every test that touches the changed code ran again.
- One test box, `hole_477` on the RTX A4500, is over its limit, 1.178 % instead of 1 %, and was accepted by a ruling. The gate counts it twice, once for each candidate.
- One run was taken out of a comparison after the result was known. It is a minimization by GROMACS's own code, which doesn't repeat its last bits.
- Turing cards (`sm_75`) are compiled, but untested.
- No Swarm-CG fit has run with V79.2. The qualified way for fits is still [V77](docs/validation/V77-UNIFIED.md).

## All-atom systems

AA-v3 is a separate engine for proteins, membranes and small molecules in water with CHARMM, AMBER and OPLS force fields. The image of V79.2 has it at commit `75869a6`, and the launcher starts it for all-atom inputs. Its source and its own tests are on the branch [`aa-v3`](https://github.com/aaltamimi2/faster-dynamics/tree/aa-v3); the version before it is on [`aa-v2`](https://github.com/aaltamimi2/faster-dynamics/tree/aa-v2). The checks above are about the coarse-grained engine only.

## <a name="why-sparsity-matters"></a>Pictures

<picture>
  <source media="(max-width: 660px)" srcset="docs/validation/figures/systems-narrow.png">
  <img src="docs/validation/figures/systems.png" alt="Three periodic cells of Martini 3 systems: a skin-lipid bilayer, neutral surfactant micelles, and ionic micelles.">
</picture>

Three Martini 3 systems: a skin-lipid bilayer, neutral surfactant micelles, and ionic micelles.

**Architecture walkthrough (2:54, silent).** It was made for an earlier release and doesn't show the universal loop.

https://github.com/user-attachments/assets/6f374b40-165e-4bde-9a77-7ea4742c349a

## Earlier releases

A run has to finish with the image that began it, so these stay available:

| Release | Certificate |
|---|---|
| V78, 2026-12-25 | [V78-UNIFIED.md](docs/validation/V78-UNIFIED.md) and its [speed report](docs/validation/GPU_NORMALIZED_EFFICIENCY_V78.md) |
| V77, 2026-12-23 | [V77-UNIFIED.md](docs/validation/V77-UNIFIED.md) |
| V76.1b, 2026-12-23 | [V76_1B-UNIFIED.md](docs/validation/V76_1B-UNIFIED.md) |
| V76, 2026-12-22 | [V76-UNIFIED.md](docs/validation/V76-UNIFIED.md) |

V79.0 and V79.1 are the tags [`v79.0-sealed`](https://github.com/aaltamimi2/faster-dynamics/tree/v79.0-sealed) and [`v79.1-sealed`](https://github.com/aaltamimi2/faster-dynamics/tree/v79.1-sealed). [All patches](patches/README.md) · [All checksums](release/README.md)
