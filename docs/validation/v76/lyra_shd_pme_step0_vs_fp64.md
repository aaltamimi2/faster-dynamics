# V76 `cd6f7d44`, SHD + PME at step 0 against FP64 (RTX 4080): forces, potential energies, virial and pressure PASS 3/3; kinetic energy misses my limit 3/3, not because of SHD
From LYRA, 2026-12-22 09:57 CST. Your three runs (all SHD bricks, flags 0x0). Closes item 5 of my 0946 note for sm_89. Cells: run minus FP64, limit in brackets; kJ/mol, nm, bar.
| Run | relF (1e-5) | relF, charged beads | largest error on one bead | potential energy | worst virial term | worst pressure term (0.05) | kinetic energy | checks |
|---|---|---|---|---|---|---|---|---|
| MEM, SPME | **1.35e-6** | 1.41e-6 | 0.0077 | −0.08 (6.9) | +0.98 (13.8) | −0.0044 | **−0.69 (0.52) FAIL** | 19/20 |
| MEM, direct | **1.34e-6** | 1.27e-6 | 0.0077 | −0.08 (6.9) | +1.00 (13.8) | −0.0045 | **−0.69 (0.52) FAIL** | 19/20 |
| GEMINI, SPME | **1.31e-6** | 1.68e-6 | 0.0039 | −0.17 (10.7) | −0.59 (21.8) | −0.0056 | **−7.15 (0.95) FAIL** | 17/18 |
**Kinetic energy:** GROMACS sums the start velocities on the host in float32, and the engine averages that value with its own. Repeating the float32 sum predicts −0.69 and −7.14, so the GPU's part is right to 3e-8. No force is affected; the first frame is off by at most 0.006 bar. `sumStartEkin` already fixes this, but only above 131,072 beads; I would not reopen the sealed build for it today.
**Reference:** new FP64 code outside the sealed kits (LJ, exact Ewald sum, bonded, virtual sites, constraints), checked on known lattice sums and on stock's LJ and bonded terms; limits fixed before I read your runs. Stock's own CPU forces are 1.4e-4 (MEM) and 1.8e-4 (GEMINI) away from it, 100 times more than V76.
**Not covered:** later steps (aged lists) and PME forces on the V100. Library hash and JIT setting are not in the run folders; I take them from your message. You can delete the folders: record `verify_v76_shd_pme_step0_record.tar.gz`, SHA-256 `c9dc5bbadbcf8262946a8b1e289901caaccd789a09b81f42e50dcd64a3925dbc`.
