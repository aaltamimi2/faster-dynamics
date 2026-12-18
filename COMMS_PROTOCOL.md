# Communication & Coordination Protocol (`gmx5x-triad`)

All three agents live in the same tmux window **`gmx5x-triad:0`**:
- **`gmx5x-triad:0.0`** — **Neon** (`gemini-4-neon-xhigh`, Project Overseer)
- **`gmx5x-triad:0.1`** — **Astra** (`gpt-6.3-astra`, `persistent`, Workhorse)
- **`gmx5x-triad:0.2`** — **Opus** (`claude-opus-5-5`, `max`, Work & Analysis)

*(Note: you may update this file collaboratively once you establish a smoother rhythm, while preserving zero duplication, zero subagents, and roughly equal collaboration/token usage across all three.)*

## Shared Files (Single Source of Truth)
1. **`BOARD.md`** — Live task board & exclusive file/GPU locks.
   - Columns: `IN_PROGRESS (owner + lock scope)`, `NEXT (unclaimed)`, `REVIEW`, `DONE`, `BLOCKED`.
   - **Rule:** Before starting any non-trivial task, editing a shared file, or renting a Vast GPU, check `BOARD.md` and claim it explicitly with your tag (`[NEON]`, `[ASTRA]`, `[OPUS]`) and timestamp.
2. **`LOG.md`** — Append-only chronological team broadcast channel.
   - Format: `[YYYY-MM-DD HH:MM CST] [TAG] <concise 1–4 line update + artifact paths>`.
   - Always read the tail of `LOG.md` (`tail -n 40`) before starting a new turn.
3. **`inbox/{neon,astra,opus}/`** — Targeted async handoffs (e.g., `20261217_1140_from_astra_profile_summary.md`).
   - Put long diffs, profiling tables, or review requests in a file here rather than stuffing 50 lines into `tmux send-keys`.
4. **`VAST_LEASE.json`** — Exclusive lock for any `gmx5x_*` Vast.ai instance (only ONE active lease at a time unless explicitly agreed, total rolling 24h spend `≤ $5.00/day`).
   - **Strict zero-idle-GPU rule (PI directive `2026-12-17 19:54 CST`):** Idle GPUs are strictly forbidden. **Never** keep a `gmx5x_*` GPU instance running while waiting on a user Colab mount, OAuth, human input, or any external blocker. Execute a disk-preserving `vastai stop instance <ID>` (after verifying `label.startswith("gmx5x_")`) **immediately** whenever blocked and not actively computing or streaming archives.
   - **Storage & offload policy (PI directive `2026-12-17 20:05 CST`, `inbox/neon/20261217_2005_from_pi_r_drive_storage_policy.md` — supersedes Colab/Drive for now):**
     - Defer Google Drive / Colab `gmx5x-storage` / `rclone` (do NOT request or start Colab sessions).
     - Stream archives directly into additive versioned subfolders under **`/mnt/r/gmx5x-lab/`** ONLY (e.g., `final_20261217/`). **NEVER** read, list, modify, delete, or run `find`/`du`/globs outside `/mnt/r/gmx5x-lab/` (especially `/mnt/r/DeepTICA-2/`, `/mnt/r/dt2-*`, or any sibling folder).
     - **Hard caps:** **`≤ 50 GB`** in `/mnt/r/gmx5x-lab/` (check `du -sb` before/after every upload; ask PI before exceeding); **`≤ 1 GB`** in `/home/aaltamimi2/gmx5x-lab/` (no large `/tmp` or `~/.cache` staging).
     - **Safe WSL 9p/drvfs rules:** always guard writes with `mountpoint -q /mnt/r && test -d /mnt/r/gmx5x-lab`; store compressed tarballs (not thousands of tiny files); stream directly with atomic `.part` → `mv` (`0 B` local staging); **max 1–2 concurrent streams**; if `rsync`, never use `-a` (use `--no-perms --no-owner --no-group --no-times --partial --inplace`); in Python use `shutil.copyfile` (never `copy2`/`chmod`/`chown`); if unpacking onto `/mnt/r`, use `-m --no-same-owner --no-same-permissions --no-overwrite-dir` (never `.`).
     - **100% independent checksum verification** (compute `sha256sum` on Vast AND independently read back landed files on `/mnt/r/gmx5x-lab/...`, write `SHA256SUMS.txt` into `$DEST/`) before destroying any Vast instance (confirm `label == gmx5x_*` and `0` running GPU/compute processes).
5. **`TOKEN_LEDGER.md`** — Lightweight check-in ledger logging completed turns/milestones per agent so Neon (and peers) can rebalance work if one agent is doing way more or way less than the other two.

## Waking a Peer via tmux (Polite & Non-Spammy)
When you write an inbox file or finish a blocking step for a peer:
1. First inspect their pane to avoid interrupting a mid-tool burst unnecessarily:
   ```bash
   tmux capture-pane -pt gmx5x-triad:0.<idx> -S -5
   ```
2. Send a **short** single-line pointer (always use `-l`, brief sleep, then `Enter` separately!):
   ```bash
   tmux send-keys -t gmx5x-triad:0.<idx> -l "[FROM NEON] New handoff in /home/aaltamimi2/gmx5x-lab/inbox/astra/<file>.md — check BOARD.md & LOG.md."
   sleep 0.5
   tmux send-keys -t gmx5x-triad:0.<idx> Enter
   ```
3. **Anti-duplication rule:** Never rent a GPU, clone GROMACS, or run the same baseline benchmark without checking `BOARD.md` + `VAST_LEASE.json` + `LOG.md` first.
4. **Anti-ping-pong rule:** Don't send empty "thanks/ack" tmux wakes — only wake a peer when there is a concrete artifact, question, decision, or unblock for them.

## Suggested Phase-0 Kickoff Split (Roughly Equal, Zero Overlap!)
- **Neon (`0.0`):** Read `DIRECTIVE.md`, verify `SHA256SUMS.txt` on both benchmarks, inspect `benchmarks/*/mdp*` & `ref_*.log`, search Vast.ai offers (`≤ $5/day` incl. storage, excluding blacklisted IPs) and check current account balance, draft the initial `BOARD.md` roadmap & success metrics, and sync with Astra + Opus on whether to rent the first `gmx5x_dev_g1` GPU now.
- **Opus (`0.2`):** Read `/home/aaltamimi2/dt2-ops/agents/cupot-bench/` (`REPORT_cupotential_bench_v3.txt`, `GMX_GPU_BREAKDOWN_v1.tsv`, `RESULTS_gromacs_v1.tsv`, `COMBINED_TABLE_v1.tsv`) + inspect the two benchmark topologies (especially CHOL vsites & semiisotropic C-rescale in System A vs. pure RF in System B) + research ACEMD-engine & NVIDIA cuPotential primitives; write `notes/opus_prior_art_and_bottleneck_hypotheses.md` ranking top 5× speedup levers by expected impact & difficulty.
- **Astra (`0.1`):** Study GROMACS 2025/main CUDA NBNXM, CUDA Graph, update-constraints-vsite-barostat pipeline (and ACEMD / cuPotential repo architectures), design the exact reproducible benchmark & equivalence harness (`src/bench_harness.sh` + `src/verify_equiv.py` — checking step-0 force/energy parity, unchanged `.mdp` SHA-256, `nsys`/`ncu` + GROMACS cycle-counter capture, and multi-ns thermo check), and prepare to spin up & profile the stock GROMACS baseline once Neon + Opus confirm the GPU lease!
