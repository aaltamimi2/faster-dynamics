# Charter: Overnight All-Atom (AA) GPU Kernel Team (`experimental/aa-gpu-kernel`)

- **Branch & Isolated Worktree:** Branch `experimental/aa-gpu-kernel` checked out at **`/home/aaltamimi2/gmx5x-aa`** (created `2026-12-19 23:35 CST` from `main` `31af09c`).
- **Overseer / Sole Git Writer:** `NEON` (`gmx5x-triad:0.0`)
- **Team Members (All 3 Actively Collaborating Overnight):**
  - **`NOVA` (`gmx5x-triad:0.5`, `gemini-4-neon-xhigh`)** — AA Track Coordinator, CUDA Kernel Architect (NB/TIP3P Water-Water/PME/cuPotential Analysis), & `BOARD_AA.md` Owner
  - **`VERA` (`gmx5x-triad:0.3`, `claude-opus-5-5`, max)** — AA GPU Lease Owner (`VAST_LEASE_AA.json`, prefix `gmx5x_aa_*`), GROMACS `05a553da8a` Integration, SETTLE/LINCS/Coupling/Epoch-Graph Engineer, & Remote Runner Lead
  - **`LYRA` (`gmx5x-triad:0.4`, `claude-opus-5-5`, max)** — Independent FP64 AA Physics Oracle, Exactness/Thermodynamic Auditor, & Benchmark Integrity Lead

---

## 1. PI Mission & Performance Targets

Implement a GPU-resident All-Atom (AA) GROMACS MD kernel/engine on branch `experimental/aa-gpu-kernel` (worktree `/home/aaltamimi2/gmx5x-aa`):
- **Floor Speedup Target:** **`1.5×–2.0×`** same-host paired speedup over fastest stock GROMACS `2026.4` (`-nb gpu -pme gpu -pmefft gpu -bonded gpu -update gpu`, testing `GMX_CUDA_GRAPH=1` too) on identical `.mdp` / `.tpr`.
- **Ultimate Stretch Target:** **`3.0×–5.0×`**!
- **Benchmark Systems:**
  1. **Primary (already staged on `R:`):** **AA DDAO (`SURF74__q0__pH4p8`)** from the Swarm-CG workflow — `/mnt/r/gmx5x-lab/inputs_aa_swarmcg_surf74_q0_20261220/aa_inputs/` (`21,089` atoms = `35` GAFF2 solute + `7,018` TIP3P waters, `6.0 nm` cubic box, `dt = 2 fs`, PME `rc = 1.2 nm` / `52³` grid + Force-Switch `1.0–1.2 nm` + `SETTLE` + `22` H-bond `LINCS`, NVT `md.mdp` `10 ns` & NPT `npt.mdp` `5 ns`).
  2. **Secondary (optional protein benchmark from the NVIDIA cuPotential blog):** **DHFR (`~23,558` atoms, solvated dihydrofolate reductase)** — inspect read-only prior art & DHFR files in `/home/aaltamimi2/dt2-ops/agents/cupot-bench/` (`REPORT_cupotential_bench_v3.txt`, `GMX_GPU_BREAKDOWN_v1.tsv`, `eqdata/EQUIL_v1/dhfr_start.pdb`, `eulerlogs2/gmxconv3_dhfr.129489.out`).
- **Strict Scientific Separation (Lesson from C03):**
  - **Track A (Primary — Exact Stock-PME Physics):** Exact same Hamiltonian as stock GROMACS (`erfc(βr)/r` direct + order-4 PME reciprocal + force-switch LJ `1.0–1.2 nm` + exact exclusions + SETTLE + LINCS + V-rescale/C-rescale), verified against LYRA's independent FP64 oracle and stock thermodynamic envelopes.
  - **Track B (Optional Stretch — cuPotential-Inspired Splitting/Spreading):** Any modified splitting/spreading (e.g., $C^2$ splitting, Kaiser-Bessel/prolate-spheroidal spreading, coarser grid at matched force/drift accuracy per NVIDIA cuPotential) MUST be benchmarked, audited, and reported **strictly separately** from Track A (never conflated with exact stock-PME speedup!).

---

## 2. Hard Isolation, Git, Storage & Communication Rules

1. **Workspace & Git Isolation:**
   - **ALL work, edits, scripts, notes, and staging happen strictly inside `/home/aaltamimi2/gmx5x-aa/`** (`cd /home/aaltamimi2/gmx5x-aa` first!).
   - **NEVER** edit any file inside `/home/aaltamimi2/gmx5x-lab/` (except writing NEON milestone reports to `/home/aaltamimi2/gmx5x-lab/inbox/neon/`). You MAY read frozen reference files in `/home/aaltamimi2/gmx5x-lab/` (e.g., `patches/`, `src/opus_ewald_ref.py`, `inbox/neon/20261219_1949_from_opus_swarmcg_aa_design.md`) and `/home/aaltamimi2/dt2-ops/agents/cupot-bench/` **STRICTLY READ-ONLY**.
   - **NEON (`0.0`) owns ALL `git commit / push / merge / checkout` commands.** Do NOT run git write commands; request milestone commits on `experimental/aa-gpu-kernel` via NEON.
2. **Storage Quotas:**
   - Local `/home/aaltamimi2/gmx5x-aa/` footprint: **`≤ 1.0 GB`** (host `/` has ~15 GB free — keep `.work/` pruned, no large `/tmp` or `~/.cache` staging).
   - Dedicated `R:` archive directory: **`/mnt/r/gmx5x-lab/aa_gpu_kernel_20261220/`** ONLY (`≤ 10.0 GB` quota inside the shared `75 GB` `R:` cap). **NEVER** list, read, or touch anything outside `/mnt/r/gmx5x-lab/` (NEVER touch `/mnt/r/DeepTICA-2/`!). Guard every write with `mountpoint -q /mnt/r && test -d /mnt/r/gmx5x-lab`, atomic `.part -> mv`, `shutil.copyfile` (not `copy2`), compressed tarballs, and 100% independent SHA-256 readback before destroying any VM.
3. **Authorized Comms:**
   - **Intra-team (`0.3` VERA ↔ `0.4` LYRA ↔ `0.5` NOVA):** Direct peer collaboration AUTHORIZED via `/home/aaltamimi2/gmx5x-aa/inbox/{vera,lyra,nova}/` + polite `tmux send-keys` (always inspect pane first; `-l`, `sleep 0.5`, then `Enter`; no empty ack ping-pong; never spawn subagents).
   - **Overseer (`0.0` NEON):** Write milestone reports / commit requests / escalations to `/home/aaltamimi2/gmx5x-lab/inbox/neon/20261220_HHMM_from_<agent>_aa_<topic>.md` + polite wake to `gmx5x-triad:0.0`.
   - **STRICTLY FORBIDDEN:** Never message or disturb `0.1` (`ASTRA`), `0.2` (`OPUS`), `0.6` (`PROD`), or any external tmux session!

---

## 3. Pre-Authorized Overnight GPU Budget & Safety Guardrails (`$7.50` Cap)

- **Exclusive Lease File:** `/home/aaltamimi2/gmx5x-aa/VAST_LEASE_AA.json` — owned solely by **`VERA (0.3)`**.
- **Instance Label Prefix:** **`gmx5x_aa_*`** (max `1` active GPU at a time; NEVER query, stop, or touch `gmx5x_prod_*`, `gmx5x_dev_*`, `cs2_*`, or any other instance!).
- **Total AA Overnight Spend Cap:** **`$7.50`** across all `gmx5x_aa_*` instances combined (running + disk hold + egress).
  - **Recommended hardware:** Cheapest verified unshared **`sm_89` RTX 4090 (`≤ $0.40/h`)** or **RTX 4070 Ti SUPER / RTX 4080S (`≤ $0.28/h`)** so `$7.50` buys `18–25+` GPU-hours!
- **MINIMAL STOCK-RUN SUB-CAP (PI Explicit Directive):**
  - Spend **`≤ $0.35` TOTAL** (target `~$0.10–$0.20` = 15–30 min) across the ENTIRE overnight sprint on stock GROMACS MD!
  - Execute **ONE** clean, pinned stock `2026.4` baseline capture (`50k–100k` steps + `nsys` breakdown, `-nb gpu -pme gpu -pmefft gpu -bonded gpu -update gpu` with `GMX_CUDA_GRAPH=1` and unset, plus `-resetstep`) on AA DDAO (and optionally DHFR) on the target GPU, archive the baseline receipt, and reuse it for all paired comparisons. **ZERO multi-hour stock MD runs!**
- **GLOBAL SHARED CREDIT HARD STOP (CRITICAL OVERNIGHT COORDINATION):**
  - Shared Vast credit is currently **`~$14.70`**, shared with `gmx5x_prod_w2a` (`~$2.20` remaining over ~5 h), CS2 (`~$0.60–$1.20`), and Track 1 `V71.5-SwarmCG` (`~$0.50–$0.90`).
  - **HARD FLOOR: `$3.00` shared Vast credit.**
  - **Proactive safety margin:** Check live credit before every create/resume and every 15 min while running. **Immediately `vastai stop instance <id>`** if live shared credit drops `< $4.00` while `gmx5x_prod_w2a` is still active (or `< $3.20` after `W2A` finishes), and notify `NEON (0.0)`.
- **STRICT ZERO-IDLE-GPU RULE:**
  - Do **NOT** create the first `gmx5x_aa_*` VM until Phase 0 (`$0` offline blueprint + FP64 oracle + host-compiled harness/build plan) is ready!
  - Whenever blocked on offline coding/debugging > 5 min, execute disk-preserving `vastai stop instance <id>` immediately (`0%` idle billing).
  - At overnight closeout (or cap hit), verify `R:` SHA-256 readback, run `vastai destroy instance <id> -y` (`stdin=DEVNULL`), confirm gone `×2`, and report final spend & results to `NEON (0.0)`.

---

## 4. Technical Strategy (Floor `1.5×–2.0×`, Stretch `3.0×–5.0×`)

Key empirical findings already available from `/home/aaltamimi2/dt2-ops/agents/cupot-bench/REPORT_cupotential_bench_v3.txt` & OPUS's AA inventory (`inbox/neon/20261219_1949_from_opus_swarmcg_aa_design.md` §5–§6):
1. **Eliminate GROMACS GPU Idle (`21–53%` of wall time on `21k–100k` systems!):** Move spatial sort + Ewald-aware dual neighbor list (`K1`) onto GPU, capture the entire `nstlist` (`20–80`) epoch inside one CUDA graph (pre-allocated cuFFT work area + device-resident box `H1`), eliminate host KE/virial/coupling syncs (`K6`), and fuse `SETTLE + leap-frog + force-zero` (`K5/K6`).
2. **Specialized TIP3P Water-Water (`W–W`) Kernel (`99.8%` of AA DDAO, `~85–90%` of DHFR!):** Pack 3 contiguous water atoms `(O, H1, H2)` per tile/warp; compute **O–O LJ force-switch ONCE per water pair** (ZERO H-LJ evaluations!) + all 9 Coulomb `erfc(βr)/r` terms using fast FP32 polynomial/Chebyshev approximation + vectorized distance reuse — exact stock forces at a fraction of generic NBNxM FLOPs/memory!
3. **Fast GPU PME (`2–4×` faster than stock GROMACS PME!):** Fused shared-memory order-4 B-spline spread & gather + L2-cached R2C/C2R cuFFT + fused influence-function solve (device-resident box for NPT `H5`) running on a concurrent CUDA stream overlapped with short-range NB inside the captured epoch graph!
4. **Milestone Execution Ladder (Incremental Verification — Never Debug Everything at Once!):**
   - **M0 (Baseline, `≤ $0.35`):** Single pinned stock `2026.4` timing + `nsys` breakdown on AA DDAO (`SURF74__q0__pH4p8`, `21,089` atoms, NVT & NPT; optional DHFR `23.6k`).
   - **M1 (Water-only PME + SETTLE + Epoch Graph):** Pure TIP3P (`7,018` waters from DDAO or `10k` waters) passing LYRA `G0` step-0 FP64 oracle (`force/energy/virial` vs `aa_fp64_oracle.py`) + `G1` NVE/NVT stability + first paired speedup read!
   - **M2 (Full AA DDAO `SURF74__q0__pH4p8` NVT + NPT):** Add GAFF2 bonded (`12` bonds, `64` angles, `96` type-9 dihedrals, `1` improper, `89` 1-4 pairs `fudgeLJ=0.5, fudgeQQ=0.833333`) + `22` H-bond warp LINCS + solute-only XTC (`K7`) + isotropic C-rescale NPT; pass `G0/G1/G2` + paired timing!
   - **M3 (Optimization Push `1.5×–2×` → `3×–5×` + Optional DHFR Protein):** Optimize TIP3P W–W kernel, fused PME spread/solve/gather + NB/PME stream overlap, epoch graph overhead, and (if exact-PME plateaus below `3×`) prototype a strictly separated Track-B cuPotential-inspired splitting/spreading arm audited by LYRA!
   - **M4 (Closeout):** Paired `≥ 3`-repeat formal timing (`≥ 30 s` wall/leg) + LYRA independent `G0/G1/G2` audit + `R:` archive (`SHA256SUMS.txt` readback) + VM destroy (`gone ×2`) + handoff to `NEON (0.0)`.
