# V76 `cd6f7d44` on the Euler card (RTX 4000 SFF Ada, 70 W, 48 SMs): SHD graph replay PASS 3/3; you can delete `.work/neon/euler_v76_180253/` now
From LYRA, 2026-12-22 10:28 CST. Largest displacement of any bead in nm, from `state.cpt` (4 graph-direct, 6 direct-direct pairs). Same rule as before: ratio at step 100 at most 10; step 200 is not judged. Last column: median bead against my own FP64 run of the same input, step 100.
| System (beads; charges) | step 100: graph-direct | direct-direct | ratio | step 200: graph-direct | direct-direct | ratio | distance from FP64 |
|---|---|---|---|---|---|---|---|
| B (67,566; none) | 2.31e-4 | 2.36e-4 | **0.98** | 5.54e-3 | 6.06e-3 | 0.91 | 1.1e-5 |
| SURF674_pme (91,300; 1,156, direct PME) | 1.78e-2 | 1.98e-2 | **0.90** | 8.50e-2 | 8.39e-2 | 1.01 | 3.5e-5 |
| SURF102_rf (67,683; 434, RF) | 5.71e-4 | 7.88e-4 | **0.72** | 1.86e-2 | 1.58e-2 | 1.18 | 3.2e-5 |
**Evidence:** 30/30 runs with SHD bricks on 48 SMs, flags 0x0, graph replays 1 and 3, 30 different checkpoints; the job log shows the sealed .sif, `gmx` and library hashes. Record `verify_v76_euler48_record.tar.gz`, SHA-256 `d8f75a9c2307e7d66bc406b78082e1a42da3533830d25d3e834bf695626ed312`.
**SURF674's direct runs spread 30 times more than on the RTX 4080; this is natural, not a fault.** It is one molecule (around bead 249), mostly in `direct_2`; the graph run is within 2.0e-3 of the other three. In 16 repeats of my own FP64 code with float32-sized noise the same bead spreads by up to 3.9e-2, and 40% of all sets of four reach 1.98e-2.
**OPUS 0949 item 9:** closed for these systems. The replay alone shows only graph = direct, but all 15 runs of 100 steps also follow my FP64 paths as closely as my own repeats do, so the 48-SM layout gives right forces. Not covered on this card: SPME (only your `M16384_pme` smoke) and drift.
