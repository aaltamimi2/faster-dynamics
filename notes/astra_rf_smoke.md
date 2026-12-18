# Check a V70 build on the two RF systems

Use the [frozen V70 patch](../patches/gromacs-05a553da8a-gmx5x-v70-rf.patch) and the [build recipe](../docs/RF_SPEEDUP.md). The active CUDA sources under `src/` also contain development work on PME. Use the patch for this check. Build an unmodified stock GROMACS separately. The measured stock builds used v2026.4 for the membrane and commit `05a553da8ab70cec2657bb669adbc3927ba42d64` for the micelles.

Run from the repository root on Linux x86-64 with a CUDA GPU, a C compiler, Python 3.10 or later, NumPy and SciPy. Use mixed-precision, shared-library builds with thread-MPI. The step-0 observer requires interposable `libgromacs` symbols. It checks the captured forces against every reported `-pforce 0` magnitude. It is never enabled during throughput measurement. Use `--gpu-uuid` to select one explicitly authorized GPU on a multi-GPU machine.

Supply the original production TPR files privately. The script reads them without writing to them. Substitute the absolute paths to the stock binaries and the input files below. Each output directory must be new.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
python3 -B src/astra_rf_smoke.py --system B \
  --stock /path/to/main/bin/gmx --native "$PWD/gmx5x-build/bin/gmx" \
  --mdp benchmarks/sp2_surf1268_rf/prod.mdp \
  --tpr /path/to/B/prod.tpr --out rf-check-B
python3 -B src/astra_rf_smoke.py --system A \
  --stock /path/to/v2026.4/bin/gmx --native "$PWD/gmx5x-build/bin/gmx" \
  --mdp benchmarks/sc_membrane_1x1_cg/mdp/05_prod_unrestr.mdp \
  --tpr /path/to/A/prod.tpr --out rf-check-A
```

The default digests identify the exact TPRs from the primary comparisons. An independently regenerated TPR can differ, particularly on A where preprocessing chooses a seed. For a separate reproduction, first verify the complete source snapshot against its own manifest, generate one TPR with unmodified stock GROMACS and pin its digest with `--tpr-sha256 DIGEST`. That check shares the regenerated file between both engines. A changed digest yields `archived_tpr=false`. The MDP hashes and resolved-parameter checks remain mandatory. A digest by itself cannot establish that a new TPR came from the declared inputs.

Each invocation makes 14 fresh runs. It checks full step-0 forces and energy terms including the virial, stability and output cadence through steps 1, 5, 10, 100, 101 and 25,000, post-removal center-of-mass velocity at 101, full-precision checkpoint geometry, and actual CUDA graph replays by 25,000 steps. All runs use one rank, one GPU and GPU bonded and nonbonded work. V70 uses `-update cpu` for host initialization, then runs its opt-in GPU loop. The B stock control uses GPU update. The A stock control uses CPU update.

A failure returns a nonzero status and leaves the diagnostic files for inspection. A completed check produces `summary.json` with `ok=true`. It does not establish trajectory identity, a throughput ratio, restarts, 20–50 ns ensemble agreement or production readiness. In particular, retain the A improper-dihedral and B micelle-merger caveats described in the RF guide.
