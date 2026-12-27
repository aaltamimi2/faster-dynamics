# What GROMACS really does: facts from the judge's comparison (LYRA)

Checked by numbers against 2021.7 in double precision and our own line (`05a553da8a`, single precision), whole steps with coupling, on 25 synthetic systems. Line numbers: `src/gromacs/pulling/pull.cpp` and so on of our line.

1. **Pulling, `direction-relative`: a bug in GROMACS (both versions).** `calculateVectorForces` (pull.cpp:1258) never sets `force23` for this geometry, but `apply_forces_coord` and `add_virial_coord` use it, because the coordinate has four groups. Groups 3 and 4 and the virial get whatever an earlier coordinate left in memory. Right is `force23 = 0`; the turning forces of `apply_forces_vec_torque` are complete without it (they are the slope of the energy to 1e-10). The judge asks for that, so the engine will differ from GROMACS here, and rightly. In `pull_relative` the CPU program of the 2026 line crashed within its first two steps (signal 11) in all six trials, probably for this reason.
2. **Virial of pulling:** `-1/2 f_j dr_m`, the row is the axis of the **force**. Between beads the matrix is symmetric, so this shows only in Vir-XY against Vir-YX (and Pres-XY, Pres-YX) of the `.edr`.
3. **Virtual sites after a change of the box:** our line places them again at the start of the next step (md.cpp:960); 2021.7 only scales them with the box. For 2FD, 3FD, 3FAD, 3OUT and 4FDN these differ by up to 0.005 nm in a box change of 1 %. The engine has to place them again after the scaling, before the forces.
4. **Parrinello-Rahman at the first step of a new run:** our line pushes the box there with the stored pressure zero (that is, with minus the reference pressure); 2021.7 waits. Seen only if `nstpcouple = 1`, else the step isn't a coupling step.
5. **Beads frozen along some axes and held by constraints:** the constraint of the start positions (`do_constrain_first`) moves them along the frozen axes too; velocities along frozen axes stay zero. In all later steps they don't move along frozen axes, and LINCS uses their full inverse mass.
6. **Beads outside all COM groups** (`comm-grps` that don't cover everything): nothing corrects their motion. **2021.7 has a bug there:** at every COM step it takes the velocity `group_v` of a "rest group"
   off these beads, and that velocity is never set (vcm.cpp, `group_v.resize(size)`, and `BasicVector() {}` leaves the numbers as they are in memory). Mostly it is zero by luck. One of my mixtures got NaN
   in step 0, or didn't, depending on the names of its files. With `GLIBC_TUNABLES=glibc.malloc.tcache_count=0 MALLOC_PERTURB_=1` (new memory is full of garbage) it always gets NaN, with 255 instead of 1
   (full of zeros) it is always right, so whoever takes 2021.7 as a reference should set the two that way. The 2026 line sets the velocity to zero.
7. **Inverted flat-bottomed restraints** (r < 0) at exactly the reference: no force and no energy.
8. **Virtual sites built from sites:** grompp wants each parent site to be of a lower type. Its loop starts at the wrong index for type N, so the first parent of a type N site isn't checked.
9. **Listed `[ pairs ]` beyond rlist + `table-extension`:** skipped only on steps with energies or virial. My inputs use `table-extension = 2`, so it never happens.
10. Surface tension works with all three barostats, C-rescale included (grompp refuses only anisotropic C-rescale). Parrinello-Rahman divides `ref-p` by the box edge
   in the plane (`box[d][d]`, coupling.cpp:835), Berendsen and C-rescale by the height `box[ZZ][ZZ]`. The height is right, so with Parrinello-Rahman stock's mean surface tension comes out as
   gamma Lz / Lx. The box keeps no fixed shape with surface tension (`shouldPreserveBoxShape`: only isotropic and semi-isotropic).
11. PLUMED 2.9 stops at `RESTART` if a hills file doesn't exist. Stock with `-plumed` needs `PLUMED_KERNEL=<...>/libplumedKernel.so`; our CPU build of the 2026 line has the option.
12. **Pulling in a cylinder, order of the coordinates: a bug of the 2026 line (found by KIRA, confirmed here).** `make_cyl_refgrps` (pullutil.cpp) moves its buffer for every coordinate in the first loop, but only for
   cylinders in the second. A cylinder behind any other coordinate stops grompp and mdrun with "The mass of the cylinder selection of pull group ... is zero". With the cylinder first it works; 2021.7 is right.
13. **Pulling from a fixed point (group 0) in `angle` and `dihedral`: a bug in both versions (KIRA, confirmed here).** `low_get_pull_coord_dr` (pull.cpp:465) lets the distances 3-4 and 5-6 begin at the
   origin, too, instead of groups 3 and 5. The judge takes the groups. `direction-relative` is right, it takes its direction from groups 3 and 4 directly (pull.cpp:556).
14. **Pulling in a cylinder along anything but +x, +y or +z: wrong radial forces (KIRA, confirmed here).** `cyl_dev` is summed over x, y and z (`-vec[m] * ...`), so the radial forces are the slope of the energy only for
   the three positive axes; for `pull-coord1-vec = 0 0 -1` they have the wrong sign. The judge takes the slope.
15. **grompp merges bead types with equal parameters** and drops unused ones. To get a run input with many equal types, use `grompp -norenum`.
16. **2021.7 loses the forces on `[ virtual_sites1 ]`.** The parent doesn't get the force of a site built from one bead; the file shows 0 on the site and the virial lacks the term, too. The 2026 line is right
   (`spread_vsite1`: `f[ai] += f[av]`). The judge copies the loss only in comparisons with 2021.7; without the force both agree to 1e-12.
17. **`pull-pbc-ref-prev-step-com = yes`, first step:** `initPullComFromPrevStep` computes the centre around `pbcatom`, step 0 computes it once more around that centre, later steps around the centre of the step before.
   It matters for a plate as wide as the box: a few beads change sides, and the centre moves by L/N for each of them.
18. **Meshes with an odd `pme-order` and an even number of points:** the modulus of the spline is zero at K/2 there. Stock (`make_dft_mod`) takes the mean of its two neighbours.
19. **Excluded charges beyond the cutoff, with a mesh:** the mesh counts every pair of charges, and the kernels take an excluded pair off again only if it is closer than `rcoulomb`. Farther apart the
   two see each other like any other pair (with a reaction field: not at all). At the cutoff the energy jumps by q1 q2 f / (epsilon r). `grompp` refuses a start frame with such a pair for dynamics,
   mdrun says nothing if one comes about in a run (found by ATLAS and VERA; V79 does the same). Until 2026-12-25 the judge took them off at any distance.
20. **The same bug in `grompp` (KIRA, confirmed here):** with `pull-coord?-start = yes`, group 0 first and `angle` or `dihedral`, the reference that grompp writes into the run input comes from the wrong
   angle (68.9 where the angle is 109.2 and `init` 6). V79 refuses such inputs; use `start = no` and give the value in `init`.
21. **PLUMED's stop flag:** the patches for GROMACS 2020 and 2021 make one more step after it (`nsteps = step_rel + 1`), those since 2022 end in the same step and write neither checkpoint nor `confout.gro`;
   the 2026 line's own interface ignores the flag. V79 makes one more step and ends properly.
22. **The temperature of the bath for C-rescale and PLUMED** is `ensemble-temperature` of the run input (by itself the common `ref-t`), not `ref-t` of the first group.
23. **`-noconfout` also switches off the checkpoint at the end,** after a SIGTERM and `-maxh`, too (`CheckpointHandler`: `writeFinalCheckpoint` is `writeConfout`). V79 does the same. A run that has to go on
   later must not be started with it.
24. **`vdw-modifier = Force-switch` acts on excluded pairs: a bug in both versions.** Between `rvdw-switch` and the cutoff the kernels add the switched part of the Lennard-Jones force to excluded pairs, too
   (kernel_ref_inner.h: `rinvsix` is masked by `interact`, the switch terms of `frLJ` aren't; the SIMD kernels do the same, and in the CUDA kernel `calculate_force_switch_F` isn't masked, either). The energy
   leaves these pairs out (`VLJ = VLJ * interact`), so the force isn't the slope of the energy. On the CPU it happens only where the i-cluster holds a charge (`EXCL_FORCES` needs `CALC_COULOMB`), so it also
   depends on which beads share a cluster. It shows only in molecules with excluded beads farther apart than `rvdw-switch`. In a molecule of 1 nm it changed forces by 1 kJ/(mol nm). The judge takes the
   slope of the energy. `against_stock.py` copies the mistake: for each such pair the force is there or it isn't, so it looks for the pairs that explain stock's forces. With them the random mixtures with
   Force-switch agree to 1e-8 and better in double precision. `switch_lump` has 1,560 such pairs in one lump, too many to tell, and is left out.
25. **`DispCorr` with `vdw-modifier = Potential-shift` uses another cutoff.** `dispersioncorrection.cpp` ("Round the cut-offs to exact table values for precision") rounds `rvdw` up to the next point of a table with
   500 points per nm in single precision and 2,000 in double, and takes the shift and the tail from there. A cutoff that is a multiple of 0.002 nm (1.1, 1.2) stays as it is. With 1.1201 nm stock calculates the
   tail for 1.122 nm, 0.5 % less energy and pressure of the tail; with 0.9352 nm and 23 types the pressure of one mixture was 1.6 bar off. The forces aren't touched. Without a modifier and with
   Force-switch nothing is rounded. V79 copies this, and so does the judge (`P["rc_tail"]`; found on 2026-12-25 with random mixtures, whose cutoffs have four digits).
26. **A site of type N whose first parent is itself of type N loses force.** Such a site gets past grompp (fact 8). `spreadForceForThread` (vsite.cpp) goes through the types backwards, but through the sites of one type
   in the order of the file. So the parent has already handed on its force when it gets its share from the other site, and that share moves nothing. The energies are right, the momentum isn't kept (forces off
   by 20 % of their rms in the system `nested`). The judge hands on everything; `against_stock.py` copies the order (`Sites.forward`) and then agrees to 1e-13. A first parent of any other type is fine.
27. **A dihedral whose reference moves by more than two turns gets a wrong force.** `make_periodic_2pi` (pull.cpp) folds an angle back by one turn at most. VERA found it on 2026-12-25: one direction written as 175, 535
   and 895 degrees gives the forces -341.4, -341.4 and +915.2. V79.0 copies this (NEON: parity, a line in the user guide), V79.1 takes back all turns. So does the judge, and beyond 720 degrees it calls stock and
   V79.0 wrong. The system `pull_turns` goes that far within 12 steps: at step 0 stock and the judge agree;
   in steps 10 to 12 the energy of the pulling in stock is off by up to 1,700 kJ/mol, and the largest error of a force is 0.7 of the rms of all forces.
28. **In a long chain of constraints a single step started from a frame doesn't have the pressure of the run.** LINCS in single precision leaves lengths that are off by about 1e-8 of themselves, all in the same
   direction, and keeps them so. A step in FP64 that starts from such a frame corrects all of them at once. In `long_cable` (2,079 constraints in one chain) this makes -0.35 bar, for GROMACS (-0.39, -0.49) as for V79
   (-0.28 to -0.38). FP64 that runs on by itself agrees with V79's pressure to 0.1 bar after seven steps. So nothing is wrong there; the limits know it (`System.held_pressure`).
29. **What stands in the files of the pulling** (`pulling/output.cpp`). For each coordinate in order: its value; with `pull-print-ref-value` the reference (that of a dihedral folded once into -180 to 180
   degrees); with `pull-print-components` the parts of each of its vectors along the axes in `dim`; with `pull-print-com` the centres of its groups along these axes. With `pull-xout-average` or
   `pull-fout-average` every number is the mean over all steps since the last line, step 0 a mean of one. The pull files come after the checkpoint within a step, so the first step after a restart is counted
   once, as without a stop. For a fixed point (group 0) the 2026 line prints the centre 0 0 0, GROMACS 2021.7 the point itself. The judge's numbers agree with the files of the 2026 line to the last digit written (224
   numbers, three steps of `pull_prints`).
30. How far apart pull groups may be (`max_pull_distance2`, pull.cpp of the 2026 line; also asked at every step): the run stops above 0.98 sqrt(m/4). For `direction`, `direction-relative` and `cylinder` m is the
   smallest box[k][k]^2 - sum over d > k of box[d][k]^2 of the axes k along which the vector points, for all others the smallest box[k][k]^2 + sum over d < k of box[k][d]^2 of the axes in `dim`.
   `direction-periodic` has no limit. A constant force between two molecules can carry them there (`pull_prints`, step 307).
31. `mdrun -cpi X -append` stops at once if a file that X names, such as the trajectory, isn't there any more. So nothing of a first part may be deleted before the last one has begun.
32. **A dihedral over a straight angle has two rules.** Its force on an outer bead is 1 / the distance of this bead from the axis through the two inner ones, so close to a straight angle it would grow without end. In
   single precision stock limits it (`listed_forces/bonded.cpp`). In plain steps, with the bonded forces on the CPU, the square of the distance counts as at least 2^-22 nm^2, so the force gets smaller again within
   4.9e-4 nm (`dih_angle_simd`: proper dihedrals, periodic impropers, Ryckaert-Bellemans, Fourier). In steps with energies or a virial, and always for harmonic impropers and dihedral restraints, the whole term
   has no force within 2^-23 nm^2, 3.5e-4 nm (`do_dih_fup`). Steps with a virial are those that change the box, too, and the first and the last step have energies whatever the input says. Function 11 has no limit. With
   these rules the judge has stock's forces for the 224 such terms of `straight` in every kind of step (`against_stock.py SYSTEMS straight`; error at most 0.8 of the rounding to expect, with a wrong rule hundreds of times
   as much). In double precision the limits lie at 1.5e-8 and 2.1e-8 nm.
   The sign of the angle is that of r_ij . (r_kj x r_kl). If both ends are close to the axis at once, rounding decides it in single precision, and the term can get the force of the other sign. That follows from the
   formula in `dih_angle`; it didn't happen in the steps compared here.
33. `mdrun` on the CPU has a second pair list inside the first. In `straight` it reached 0.014 nm beyond the cutoff and was made every five steps, so in step 2 two pairs were missing that had come in from outside of it.
   Forces of single beads are then off by a few tenths of a kJ/(mol nm). That is the planned buffer, not an error: compare forces with stock only in steps that make lists, or allow for it.
34. `.trr` and `.xtc` files hold the lower 32 bits of a step (`trrio.cpp`, `xtcio.cpp`: "we used a default int for the step number"). From step 2^31 on, 43 microseconds at 20 fs, the numbers begin again at -2,147,483,648;
   the times go on. Energy files and checkpoints hold 64 bits.
35. Velocities of virtual sites in checkpoints and in the last structure (`confout.gro`) are those of an earlier step, unless the step writes velocities (`md.cpp`: "vsite velocities might not be up-to-date in checkpoint or
   confout files"; it makes them anew every 1,000 steps). Nothing in the dynamics reads them. V79 does the same.
36. With pulling and `-deffnm NAME`, `-cpi -append` doesn't find `NAME_pullx.xvg` and `NAME_pullf.xvg` again and ends with exit code 1, unless `-px` and `-pf` name them (`handlerestart.cpp` says so itself).
37. The v-rescale thermostat takes only whole numbers of degrees of freedom below three (within 1e-4, `vrescale_sumnoises` in `coupling.cpp`) and stops at the first coupling otherwise: for instance with one bead that has a
   group of its own while the common motion is taken away (3 - 3/N). With exactly one it stops as well, because it makes a gamma distribution of order zero before it looks at the number.
38. When the disk is full, `mdrun` stops with exit code 1 as soon as a frame, an energy record, the log or a checkpoint can't be written, and it goes on from its last checkpoint later. Only the last structure
   (`confout.gro`) isn't checked: it is cut short and the exit code is 0. The same holds for V79, whose files GROMACS' own code writes (tested with `ulimit -f`; after more room all files were equal, byte for byte).
39. `pull-pbc-ref-prev-step-com = yes`: the images of a group's beads are those next to its centre in the step before. That centre is part of the state, and the checkpoint holds it in double precision (`PullComPrevStep` in
   `checkpoint.cpp`). In a loose group beads may drift more than half a box away from `pbcatom`; then no frame of the trajectory tells where the centre is, only the checkpoint does.
40. A checkpoint holds the history of the energies only if there is a sum in it (`nsum > 0 || nsum_sim > 0` in `checkpoint.cpp`). If it was written before the first multiple of `nstcalcenergy`, the run that goes on counts its
   steps anew: the first energy record after it and the line above the averages in the log name too few steps. The sums and averages themselves are right.
41. `constraint-algorithm = SHAKE`: the start of a run (`do_constrain_first`) is only as exact as `shake-tol` (default 1e-4, relative). SHAKE takes the constraints in the order of their lower, then their higher atom
   number and moves both beads of each along the direction that the constraint had at the beginning, until in a whole round every |d^2 - r^2| is at most 2 `shake-tol` d^2 (`shake.cpp`). `step.Shake` repeats this to 1e-15 nm.
   After 1,000 rounds without an end GROMACS writes `step*.pdb` files and a line in the log, and goes on. That happens in single precision with `shake-tol = 1e-6`: bonds of 0.3 nm in a box of 7 nm are rounded by more than that.
   An engine that solves the steps with LINCS therefore begins with a frame whose lengths are off by up to `shake-tol`, and so are the virial and the pressure of its first step. In GROMACS it is every step.
42. The matrix by which Berendsen, C-rescale and Parrinello-Rahman scale the box and the positions is made of `real` (`Matrix3x3`, `matrix.h`; 2021.7: `matrix`), and so is the box. In single precision its numbers,
   which are close to one, have steps of 6e-8 below one and 1.2e-7 above. One coupling therefore moves an edge by up to two units in the last place, and always in the same way if the pressure is the same.
43. The force of an electric field has no virial and no energy. Its time is a `real` (`electricfield.cpp`, `evaluate(real t)`), and so is the time of simulated annealing (`computeAnnealingTargetTemperature` in `coupling.cpp`). In
   single precision times beyond 0.52 microseconds have steps of 0.0625 ps: a fast wave then has a wrong phase (read, not measured).
44. A run has no conserved energy in its files with `integrator = sd` or `bd`, without any coupling, with Andersen's thermostat, or with Parrinello-Rahman and a shear stress in `ref-p` (`integratorHasConservedEnergyQuantity` in
   `inputrec.cpp`). With an electric field, `accelerate`, `cos-acceleration` or `deform` there is one, but nobody has added the work of these forces to it.
45. `mdrun` moves the beads on the CPU as soon as there is one virtual site or a triangle of constraints, unless `GMX_GPU_VSITES` or `GMX_GPU_TRIANGLE_CONSTRAINTS` is set (`decidegpuusage.cpp`).
46. If the compressibility can tilt the box, a box that begins without a tilt gets one in its first coupling, and from then on the frames hold a whole matrix. This judge stops at such an input.
