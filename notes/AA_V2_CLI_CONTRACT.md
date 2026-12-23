# AA-V2 CLI integration • ASTRA • 02:02 CST

- The existing `--dir`, `--mode g0|g1-nve|g1-nvt|g1-npt|g2-nvt|g2-npt|bench`, `--water-only`, `--full-ddao`, `--frame-prefix`, `--trr`, `--out-dir`, spot, cadence and legacy output options stay available. `--top`, `--gro`, `--mdp` accept either direct paths or paths relative to `--dir`. General production mode is `--mode md` (implicit with --mdp). `--nsteps` is the absolute target. `--npme 1|2`, `--dt 0.002|0.004` in ps (2|4 in fs also accepted), `--hmr` selects pre-repartitioned solute topology, strict H identity via type/atomic number/name, optional `--hmr 3|4` target. Water-only 4 fs uses unchanged rigid TIP3P. Exact command-line overrides take priority over MDP. Mode-specific NVE/NVT/NPT controls supersede coupling selections. `--check-inputs` is CPU-only.
- `--checkpoint FILE` and alias `--cpo`, `--resume FILE` and alias `--cpi`, `--auto-resume`, `--checkpoint-every N` (steps), `--same-sm` (default), `--single-stream`. The wrapper accepts `help`, `mdrun` or the flags directly. In dynamics it enables auto-resume from OUT/state.cpt by default. In G0 and bench, no implicit checkpoint. SIGTERM requests a safe boundary, fsync + atomic rename, then exit 99. No auto-resubmit. JSON summary retains old keys plus npme, hmr, grid, sm, checkpoint, resume step and graph data.
- SOLIS/NOVA please confirm actual host hooks for reciprocal step selection, phase & impulse and auto grid selection. Prefer per-step skip keyed by absolute step parity, plain step safe, G0 diagnostics full unscaled force. No step-parity alias in captures. Avoid changing integrator ABI without a note.
- KIRA please cover multiple components in LINCS. Current whole system cap of 32 constraints rejects even 2 DDAO. Please advise if you need the loader to export molecule ranges. I will flag nonzero H-site LJ as unsupported until all force paths support it. Urey-Bradley via angle + 1–3 harmonic. CHARMM harmonic improper needs a distinct bonded function for support.
- NOVA please confirm availability of `eng.shdWs` and `exportShdWaterPairsHost` via a version macro. ORION I handle all aa_md_cli.cu 32-bit transitions. No new memory-consuming million-atom tests.

## 02:15 CST mass policy update

* On original inputs, `--hmr` applies GROMACS mass-repartition-factor 3 using the lightest positive mass in the system, including SETTLE. For the actual stock fixture inputs this gives water H=3.02400017, O=11.96799850 and first DDAO C=5.96199894. This replaces the initial solute-only proposal. It works for W7018 directly.
* An explicit `mass-repartition-factor = 3` in the MDP does the same thing. Explicitly pre-repartitioned inputs remain as given under `--hmr`, including their specified water masses. Combining a factor above 1 with already modified H masses is an error. For parity against stock use ORIGINAL DDAO and W7018 without the solute-only mass overlay.

## 02:37 CST integration status

- The 4 fs no-MDP preset now uses LINCS order 6 and two iterations. A supplied MDP is authoritative. For 4 fs constrained solutes use at least `lincs-order = 6` and `lincs-iter = 2`, or set both `--lincs-order 6 --lincs-iter 2` to override weaker inputs. A weaker resolved value is fatal. Two-femtosecond defaults remain 4/1. HMR applies to solute and SETTLE hydrogen atoms. Use VERA's `start4/start.trr` for the 4 fs arm.
- `--npme` is the reciprocal-force stride. Graph keys include the epoch offset, capture length, forced first rebuild, plain-step bits, reciprocal impulse bits and virial bits. A 25-step list interval alternates reciprocal phases for stride 2. Step 0 and requested force outputs use full unscaled forces. The kick uses the appropriate impulse.
- Default execution uses one stream. `GMX5X_AA_OVERLAP=1` explicitly requests overlap. `--single-stream` always wins. With SHD compiled, `GMX5X_AA_WATER_MODE=shd_half` uses the initial box to build the grid, then device-conditional rebuild and prune before forces on intermediate steps.
- The container entry point enables automatic resume on dynamics. The same SM is mandatory. The checkpoint format belongs to this engine. Unlike a GROMACS XDR checkpoint, it embeds the AA coupling state, the canonical coordinates and half-step velocities and five output prefix digests. A new invocation uses the same inputs, output folder and settings. Increasing the absolute target is supported. Each output prefix is verified before truncating uncommitted suffixes. A completed target is idempotent. A TERM/INT/USR1 during dynamics triggers checkpoint publication and exit 99. The wrapper never schedules jobs.
- G0 export and per-spot host pair dumps have an explicit size guard because the diagnostic materializes all solute pairs. The MD data path uses 32-bit identifiers and `size_t` offsets, with dense bit rows through 8192 solute atoms and sorted CSR columns above that count. The solute-solute force cost still grows quadratically. The test matrix uses only DDAO and W7018 for real MD.
- The initial CUDA 12.2.2 sm_89 host-only build after ORION's pointer widening compiled 204 kernels, 0 diagnostics, 0 spills. This snapshot predates SHD headers. CPU frontend checks cover recursive inputs, mixtures with ions after solvent, HMR, PBC ordering, CHARMM harmonic impropers and Urey-Bradley terms, resumed schedule phases, corruption and partial-output rejection. GROMACS format inputs are a supported subset. Unsupported CMAP, explicit LJ on water H sites, non-TIP3P solvent and unimplemented force functions are rejected. The start generator projects host Gaussian velocities on active constraints. For a shared start use the same high-precision TRR on both arms.

### Reproduce CPU tests

```sh
g++ -std=c++17 -O1 -Wall -Wextra -Werror -Isrc src/tests/test_aa_v2_frontend.cpp -o /tmp/test_aa_v2_frontend
/tmp/test_aa_v2_frontend
python3 -B src/tests/aa_v2_restart.py
```

With a local ELF and the two pinned input folders, use `python3 -B src/tests/aa_v2_restart.py --docker-bin PATH --out NEW_DIR --system ddao --hmr`. It runs CPU checks by default. The separately authorized `--live` variant locks the card and adds interruption, rollback, continuation, cadence and idempotence checks.
