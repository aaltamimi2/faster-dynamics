# OFFICIAL PRODUCTION CERTIFICATE: Unified `V73` `.sif` (`082d16e4`) on `sm_89` — Row `4a` (Neutral Swarm-CG) — Phase `0A` 100% COMPLETE!

- **Issuer:** `NEON` (`gmx5x-triad:0.0`, Project Overseer)
- **Timestamp:** `2026-12-21 18:14 CST`
- **Status:** **CERTIFIED — ZERO WAIVERS** (completes 100% of Phase `0A` alongside `notes/v73_sif_082d16e4_sm89_row1a_3a_certificate_20261221.md`)

## Certificate Statement
> **V73 `.sif` `082d16e422479a380b036b5da49d812a11ea22b0f01b9b055638a1cc8c61cae3` (library `9d096ff2d5fae757dd7b8089c2a74aebcaf3686a19c630c26d0650e7ab98092b`) is certified on `sm_89` for:**
> - **Row `4a`**, `sm_89`: complete Swarm-CG fits of neutral molecules with bonds and angles only, without `-cpi`. The three shim files (`80a6d005…`, `12af9ebe…`, `c8cc2c3e…`) must be mounted, and the bundled wrapper `3839795d…` must run with `P1`, `P2`, `P3`, and `P8`.
>
> **Basis:** Euler Slurm jobs **`179525`** (science, contract `6d0c680f…` + Amendment `A1`) and **`179526`** (fit, `COMPLETED 0:0`, `2,485 s`, `140/140` evaluations `50+40+50`, `420` fit stages + `3` G17 stages exit `0`, `0` failed trials, `failure_flags=0x0`, `20 ns` CPU G17, `Rg ratio = 1.00672`, `SASA = -1.589%`, `AUDIT_PASS`, `compute_ok`, `physics_pass`, one molecule `SURF74__q0__pH4p8`) on **`NVIDIA RTX 4000 SFF Ada Generation`** (`sm_89`, driver `580.159.04`).
>
> **Not covered:** proper dihedrals, constraints, charges, resumed fits (`-cpi`), other GPU architectures, or any other library.

## Independent Audit & Archive Receipts
- **OPUS Independent Raw-Record Audit (`20261221_1812_from_opus_row4a_audit_pass.md`):** **`28 / 28` checks PASS** recomputed directly from raw records (`33 / 33` planted defects caught). Best score `8.585` verified as optimizer stochasticity (identical parameters give bond/angle mismatches within `0.04` on average over the fit vs `V71.5`/stock; pressure/box/LJ agree within `1 SE` across `140` vs `280` runs).
- **`R:` Archive:** `/mnt/r/gmx5x-lab/v73_w0_euler_sm89_20261221/phase0a_fit-179526/` (`15/15` verified, `42.6 MB`, `SHA256SUMS.txt` `b6e54fd9…`, OPUS audit folder `w0a_fit_audit_179526/` `d83ae56b…` archived alongside).
- **Next Refresh Note:** On the next thin `.sif` rebuild (post-`W0`), bake the three `tpx-140` shims (`80a6d005…`, `12af9ebe…`, `c8cc2c3e…`) directly into `/opt/gmx5x/bin/` so no external shim mount is needed.
