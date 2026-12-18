# Rechecking the V70 results

## Checks from a clean Git checkout

Run `python3 -B -I -S src/astra_public_check.py` with Python 3.10 or later. It uses only the standard library and repository files. It verifies both MDP digests, the V70 patch, all 36 reported timing trials, the six paired medians, the two smoke summaries and the separate timing and ensemble verdicts. The checks pass when the reports are consistent, including when a reported physical comparison failed. The script cannot authenticate unobserved runs or replay raw trajectory checks.

The next commands exercise the portable smoke runner with NumPy and SciPy installed.

```bash
python3 -B -m unittest discover -s src/tests -p 'test_astra_rf_smoke.py'
python3 -B src/astra_rf_smoke.py --help
echo '5fdd67b58d269fec334d0e72699ef0e71438717800ba2abb0ba202f0714096a7  patches/gromacs-05a553da8a-gmx5x-v70-rf.patch' | sha256sum -c -
```

These commands check the MDP digest guards, the command-line interface and the patch bytes. Running [the actual smoke comparisons](astra_rf_smoke.md) requires a stock-built TPR and the two executables. The public repository intentionally excludes the original TPRs, full input trees, hardware identifiers and raw simulation files.

## Checks with the original small receipts

Run these from the project root containing the original benchmark snapshots, small receipts and source files. They use the recorded results. They cannot recover a trajectory from its digest.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
src/bench_harness.sh check
python3 -B -m unittest discover -s src/tests
python3 -B src/astra_release_audit.py source
for key in A B
do
    for version in main v2026.4 v2025.6
    do
        python3 -B src/astra_release_audit.py "$key" --version "$version"
    done
    python3 -B src/astra_matched_pairs.py "$key"
done
python3 -B src/astra_matched_pairs.py A --sensitivity
python3 -B src/astra_series50.py
python3 -B src/astra_report.py --check-public
```

The release audit checks the patch digest, 28 generated sources, the GPU UUID, launch records and their hashes, TPR identity, clock sampling, output counts, alternation, durations, medians and the reference settings selected in the original stock sweep. Its `timing_threshold_met` field concerns timing alone. The separate paired analysis retains each original physical comparison. The series check compares 251 saved B frames per trajectory with the independently computed structural checks. The report check reconstructs both the [verdict](../results/public_v70/verdict.json) and [HTML report](../results/public_v70/index.html). It also checks the six timing summaries against the public copies. It verifies the private device identity first, then permits exactly the documented redaction in the public display fields. Use `--check` for a private-only restoration without the Git summaries.

The sensitive comparisons remain in the raw results. A uses a static stock list as the primary physical control and reports the tuned stock comparison under `tuned_stock_diagnostics`. B uses tuned stock as its primary physical control and reports the 50 ns static comparison under `outer_diagnostics`. The 20 ns B sensitivity pairs use exactly the same seed. The 50 ns A pairs use different original TPRs across releases. The [acceptance criteria](neon_thermo_acceptance_spec.md) and [harness](astra_harness.md) describe the checks.

Two small standalone C++17 tests check 296,006 cell geometries and 5,991 rolling schedules. The latter cover a development algorithm. The production V70 configuration refreshes the full inner list synchronously. The tests passed with GCC 9.4 using `-O2 -Wall -Wextra -Werror -DGMX5X_LIST_V70 -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie`. In this WSL environment the position-independent sanitizer runtime intermittently failed even on an empty executable. With `-no-pie`, both tests and the empty control succeeded in 12 of 12 launches each.

## Raw archives

The [PI's December 17 storage directive](../inbox/neon/20261217_2005_from_pi_r_drive_storage_policy.md) designates `/mnt/r/gmx5x-lab/final_20261217/` for the final archive. Google Drive and Colab are deferred. **Check [the closeout record](../FINAL_REPORT.md#6-key-artifacts-collaboration--closeout-status) for the destination readback result before restoring.** Use the latest local metadata bundle for the final notes. The earlier `release_notes/` snapshot predates the storage change.

The 19:46 CST source check on December 17, 2026 verified 31 volumes totaling 4,419,793,942 bytes in `/workspace/gmx5x-lab/final_offload/` on `gmx5x_dev_g1` (66462082). Both index files matched the lightweight local copies.

| Index | SHA-256 |
|---|---|
| [manifest.tsv](../results/astra_native/native48/manifest.tsv) | `903b8a3a68738e291302403a9f29efcf7cdbed270c550c4bccd5b6a2c59800d6` |
| [final_sha256sums.txt](../results/astra_native/native48/final_sha256sums.txt) | `3e08e36c297408c28278a5ebd8dcd8e8417b8fc23bc0d166faeb2226e9895cd6` |

The workspace limit is 1 GB and the project directory on R: has a 50 GB limit. Keep the volumes compressed on R: and access only `/mnt/r/gmx5x-lab/`. The following read-only check compares both indexes byte for byte and then reads all 31 files in sequence. Run it after the transfer and any other bulk reads have finished. A successful check reports 31 volumes and 4,419,793,942 bytes. The additional `00_local_meta` bundle and the two indexes are outside that count. Their hashes belong to the destination's `SHA256SUMS.txt`.

```bash
set -euo pipefail
mountpoint -q /mnt/r && test -d /mnt/r/gmx5x-lab || exit 1
volumes=/mnt/r/gmx5x-lab/final_20261217
test ! -L /mnt/r/gmx5x-lab && test ! -L "$volumes" || exit 1
for index in manifest.tsv final_sha256sums.txt
do
    test ! -L "$volumes/$index"
    cmp "results/astra_native/native48/$index" "$volumes/$index"
done
python3 -B src/astra_pack_release.py verify --folder "$volumes"
```

| Prefix | Material |
|---|---|
| 01 | Original inputs, TPRs, source, measured binaries, provenance, small records and a snapshot of the local review materials in `release_notes/` |
| 02 | Paired runs and controls including MD logs, trajectories, energy data, checkpoints, timing and the failed physical comparisons |
| 03 | OPUS stage, L1 build and provenance, L5 and L6 binaries and measurement files |
| 04 | Earlier CUDA, diagnostic and legacy smoke archives |
| 05 | Development measurements, including rejected variants |
| 06 | Earlier build provenance and patch history |
| 07 | Build trees and clean upstream snapshots without Git internals |

The separate [first transfer](../results/neon_drive_manifest_20261217.tsv) covers the earlier CPU staging work. The main source history is pinned by upstream commit and each saved patch. The archives omit rebuildable compiler caches and duplicate worktrees.

The legacy CUDA package in group 04 was compressed with a 256 MiB Zstandard window. Use `zstd --long=28 -dc "$volumes/04_astra_cuda_20261217_181200.tar.zst" | tar -tf -` to list its contents. The other groups use the standard window limit.

### Replaying raw measurements on separate scratch storage

Use an authorized scratch host with sufficient space for extracted files and temporary trajectory conversion. Do not run this extraction on the local workstation or the R: archive share. Set `volumes` to the directory holding all verified copies and `restore` to a new, unused scratch path. The commands require GNU tar and zstd. Each tar file is independent. Only groups 01 and 02 are needed for this replay.

```bash
set -euo pipefail
: "${volumes:?Specify the volume directory}" "${restore:?Specify an unused scratch directory}"
cmp results/astra_native/native48/manifest.tsv "$volumes/manifest.tsv"
cmp results/astra_native/native48/final_sha256sums.txt "$volumes/final_sha256sums.txt"
python3 -B src/astra_pack_release.py verify --folder "$volumes"
mkdir "$restore"
while read -r filename _
do
    case "$filename" in
        01_*.tar.zst|02_*.tar.zst)
            tar --zstd --no-same-owner --no-same-permissions -xf "$volumes/$filename" -C "$restore" ;;
    esac
done < results/astra_native/native48/manifest.tsv
cd "$restore"
OPENBLAS_NUM_THREADS=1 python3 -B src/astra_replay.py --all-releases
OPENBLAS_NUM_THREADS=1 python3 -B src/astra_rescore.py --verify
```

This replay checks the raw file digests, input record, force dumps, logs, cadence, thermodynamic comparisons and clocks from archived measurements without advancing MD. For an independent full trajectory and checkpoint decode, point `decoder` to a compatible local stock GROMACS executable with its corresponding library. The native build is unnecessary for this analysis. The original stock locations can be used directly if their recorded paths and hashes are intact.

```bash
OPENBLAS_NUM_THREADS=1 python3 -B src/astra_replay.py --all-releases --decode --gmx "$decoder"
```

Successful replay means the stored findings were reproduced. The program prints every failed primary check that it re-evaluates, including measurements outside the physical thresholds. Add `--require-pass` for a nonzero exit when any such check fails. Recomputing structural observables can produce double-precision reduction roundoff across NumPy versions. The replay compares original pass/fail decisions exactly.

The 50 ns runs with inner-list refresh every four steps and the one run with a refresh every step are diagnostics. The full replay repeats their checks and prints them separately. The second command verifies the stock CPU energy evaluations on saved A coordinates. It checks the raw digests and frame times and recomputes the difference between the original EDR energies and independently evaluated values from `gmx mdrun -rerun`. The archived full-precision checkpoint and the compressed trajectory provide distinct measurements at the final step. Neither enters the performance comparison.

## Running new simulations

Use the [build and run guide](astra_v70_build.md) on a suitable dedicated GPU. A fresh stock `grompp` can change A's automatic seed. For exact replay, reuse the archived TPR and verify its digest. For a new independent test, start a separate suite and share its TPR across the two arms. Keep stock tuning separate from trajectory diagnostics. Each timing pair must resume from the same initial input, including its velocities, in empty directories.
