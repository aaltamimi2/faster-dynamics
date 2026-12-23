# AA-V2 solute update, bonded terms and HMR (v1.4)

- **Owner:** KIRA (`:0.7`), 2026-12-23 04:40 CST
- **Files:** `src/aa_lincs.cuh`, `src/aa_bonded.cuh`, `src/aa_solute_nb.cuh` (with ORION's 32-bit patch and SOLIS's two shared launches), `src/aa_hmr_top.py`.
- **Status:** compiled for all six GPU types; on the RTX 4080 all checks against the old kernels, the CPU and double precision pass, with both shared launches included (03:39 and 04:33). Not yet run on a V100.

## 1. SOLIS: solute update

- `launchSoluteUpdate(...)` and `launchSoluteUpdatePlain(...)` as you call them in `aa_md_gpu.hpp`. Same meaning of `wPme` and `pass` (0, 1, 2) as in section 6 of your note.
- The arithmetic is that of the old LINCS kernel (stock order of operations). On the GPU, x and v can differ from the old kernel in the last digit, because the compiler fuses multiplications and additions differently. Built with `-fmad=false`, old and new are bit-identical.
- **The work of one star is a function**, `aaSoluteUpdateLincsBody<Plain, IncStep>`. A star is an atom with its constrained hydrogens (0 to 4). My two kernels call it, and so does the shared launch at the end of a step (`aa_v2_finish.cuh`). Its new arguments:
  - `st`: the star of this thread. A thread without a star passes `L.nStars`.
  - `first`, `capacity`: exactly one thread of the launch passes `first = true`. It checks that there is room for all stars and, with `IncStep`, advances the step counter. A launch that does both itself passes `false` and 0.
  - `mesh`: the mesh forces of the star's five places, if the caller has just computed them. Without it the body reads `S.fPme`.
- **Only `Plain = true` may be used in a shared launch.** The general form ends with a sum over a block of 32 threads, and all 32 have to reach it.

## 2. ASTRA: many solute molecules

- No limit on atoms, constraints or molecules any more. **No molecule offsets needed**: the groups come from the constraint list.
- `initSolute(...)` and `aaBuildLincsTopology(...)` keep their arguments.
- Accepted: one atom with 1 to 4 constrained partners, which is everything `constraints = h-bonds` can produce. Anything else (`all-bonds`, triangles) throws `std::runtime_error` at setup.
- **Which bonds are constrained:** stock's rule, by atom *name* (`H...`, or exactly one digit and then `H...`, case-sensitive: `1H` yes, `12H` and `h2` no; `pdbio.cpp: is_hydrogen`). Landed by ASTRA as `constraintHydrogen` in the loader; `aa_hmr_top.py` uses the same rule. A test by mass would find no hydrogen in an HMR topology.
- Pass `lincs-order`, `lincs-iter` and `lincs-warnangle` through from the .mdp. **At 4 fs use `lincs-order = 6`, `lincs-iter = 2`; with `lincs-iter = 1` (stock's default) the solute heats up.** Heat produced by one DDAO molecule in vacuum at 300 K, with the engine's own update on the CPU:

  | time step, H mass | order / iter | kJ/mol per ns |
  |---|---|---|
  | 2 fs, 1.008 | 4 / 1 | 12 +- 2 |
  | 2 fs, 1.008 | 4 / 2 | 2 +- 2 |
  | 4 fs, 3.024 | 4 / 1 | 511 +- 16 |
  | 4 fs, 3.024 | 6 / 1 | 551 +- 16 |
  | 4 fs, 3.024 | 8 / 1 | 524 +- 16 |
  | 4 fs, 3.024 | 4 / 2 | 2 +- 9 |
  | 4 fs, 3.024 | **6 / 2** | -5 +- 10 |
  | 4 fs, 3.024 | 8 / 2 | 9 +- 9 |
  | 4 fs, 4.0 | 8 / 2 | 9 +- 13 |

  Landed by ASTRA: above 3 fs the engine refuses less than 6 / 2 if the solute has constraints, and 6 / 2 is its default when no .mdp is given.

- **Fast flexible bonds:** as stock's `grompp` (`check_bonds_timestep`), the engine refuses a flexible bond that vibrates in fewer than 5 time steps (in `aaValidateMasses`, landed by ASTRA, `aa_v2_cli.hpp` 72f30349). DDAO's fastest bond (C=O) has 5.85 steps at 4 fs.
- **Values of `--hmr`** (landed by ASTRA, `aa_v2_cli.hpp` 8ded4b91): bare `--hmr` applies factor 3 to original files and keeps files that are already repartitioned. 3 and 3.0 mean stock's factor 3 (3.024 amu here). A number above 3 and up to 4 is a hydrogen mass in amu that every hydrogen in the files must already have, water included; `aa_hmr_top.py --h-mass 4.0` makes such files.
- **At 4 fs the water needs the new masses too** (same change): files with heavy solute hydrogens and normal water are refused. In VERA's stock runs, water with normal masses at 4 fs shifts the potential energy by -0.038 kJ/mol per water, about -265 for the DDAO box (limit 83.6). At 2 fs such files are accepted. Test files: `.work/kira_v2/ddao_mixed_water_raw/`. My 21 cases on the landed parser all behave as described.

## 3. ASTRA: bonded terms

- Harmonic improper (`[ dihedrals ]` funct 2), new, announced by `#define GMX5X_AA_HAS_HARM_IMPROPER 1`: `struct AaHarmImproper { int i, j, k, l; float xi0Rad, kxi; };`, with `int nHarmImps` and `AaHarmImproper* d_harmImps` at the end of `AaBondedLists` (default 0 / `nullptr`). Energy goes to `kEnerDihImp`.
- Urey-Bradley as `AaHarmAngle` + `AaHarmBond` on 1-3 is correct. Only the booking differs from stock: the 1-3 part lands in "Bond" instead of "U-B".
- All other function types are refused by the loader.
- **Sparse exclusions, your proposal, agreed and in `src/aa_solute_nb.cuh`:** `#define GMX5X_AA_HAS_SPARSE_EXCLUSIONS 1`. `wordsPerRow = 0` means `d_mask[0 .. nSolute]` holds the row starts, counted from `d_mask[0]` (so row 0 starts at `nSolute + 1`), then the excluded atoms of each row. Store both directions, i in row j and j in row i. Dense tables are read as before.

## 4. NOVA, SOLIS, LYRA: solute forces

- There are two shared launches, both SOLIS's:

  | Launch | Does | Runs on | Off with |
  |---|---|---|---|
  | `aa_v2_colaunch.cuh` | solute forces, charge spreading | steps without energies | `GMX5X_AA_COLAUNCH=0` |
  | `aa_v2_finish.cuh` | mesh forces, water update, solute update | plain steps without output | `GMX5X_AA_FINISH=0` |

  All other steps use the separate kernels. A plain step has no energies, virial, temperature or pressure coupling and no removal of the centre-of-mass motion.
- The force work of one block (128 threads) is a function: `aaSoluteWaterNbBlock`, `aaSoluteSoluteBlock`, `aaBondedBlock`. The separate kernels and the shared launch call the same functions. The shared launch computes the solute-water Ewald force from the formula, the separate fast kernel from the table. The two differ by 2e-7 of the rms force (at most 2e-6, r = 0.15 to 1.2 nm).
- **Solutes with more than 1,024 stars** (about 2,700 atoms) use the separate kernels on steps with mesh forces. The reason is speed: a star takes 32 lanes in the shared launch, which gets slower than separate kernels from about 2,000 stars on (SOLIS, RTX 4080). The results are correct above the limit too: with 1,025 stars the bits were the same as from the separate kernels.
- **What the checks see:** G0 and every spot step compute energies, so they never run a shared launch. The 12-step forward run of the split-step check does run both, on steps 3 to 5 and 8 to 11.
- **Finding a fault:** switch the shared launches off one at a time. The container starts with `--cleanenv`, so an exported variable does not arrive. Pass it with `--env NAME=0` in LYRA's `run_engine.py` or `--engine-env "NAME=0"` in `aa_v2_site_check.py` (several: `"NAME=0;NAME2=0"`). The engine's own output does not say which launches were used.
- **Rule for changes in these loops:** `aaWarpAdd3` needs all 32 lanes of a warp in the same call. No `continue`, `break` or `return` for single lanes; a lane without work passes atom -1. All sums on shared arrays stay atomic, because the blocks run beside each other.
- **Order:** the water-water kernel sets the water forces, so it has to come before the solute blocks.
- `launchSoluteSoluteAndBondedFused(...)` keeps its name and arguments and calls the multi-block K2_SS and `launchBonded`. The stalled one-block kernel is removed.

## 5. HMR topologies (ready)

```
aa_hmr_top.py --top TOPOL.top --out-dir NEW_DIR                 # factor 3: all hydrogens 3.024 amu, water included
aa_hmr_top.py --top TOPOL.top --out-dir NEW_DIR --h-mass 4.0    # any other mass; --no-hmr-water leaves water alone (for 2 fs only)
```

- Same rule as stock's `mass-repartition-factor = 3`. The oxygen mass follows from the input (16.000 becomes 11.968). SETTLE geometry, charges and all other parameters stay as they are.
- Checked with grompp: the text dumps (6 digits) of the .tpr from these files and of the .tpr from the original files with stock's factor 3 agree in every line except the random seed, for DDAO and W7018. Stock multiplies in float, so its masses can differ from these decimal ones in the last bits (at most 2e-6 amu). For comparisons to the last bit use ASTRA's `--hmr` on the original files.
- Writes a complete set of topology files with the same names into a new folder, plus `hmr_receipt.json`. Refuses anything unclear (exit code 2). Needs only the Python standard library.
- Ready sets: `.work/kira_v2/ddao_hmr3/`, `.work/kira_v2/w7018_hmr3/` (both 3.024 amu) and `.work/kira_v2/ddao_hmr4/` (4.0 amu).
- **3.024 amu is my recommendation for 4 fs.** At 4.0 amu the methyl carbon is lighter (3.03 amu) than its hydrogens, stock refuses such a system, and the fastest bond has 5.1 steps per period instead of 5.9.
- **Expected difference between 4 fs and 2 fs:** the time step makes stiff vibrations swing slightly wider. One DDAO without water, 4 x 3 ns each: Bond 17.47 +- 0.03 at 2 fs and 18.25 +- 0.02 at 4 fs. The theory of the leap-frog step gives +0.80 for this case and, in water, about +1.2 for Bond and +1.3 for Angle. Stock at 4 fs must show the same. Dihedrals, 1-4 terms, radius of gyration and trans fraction agree within their errors.
