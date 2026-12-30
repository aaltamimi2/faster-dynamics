# Faster Dynamics CG-V79.2: qualification certificate

| | |
|---|---|
| **Release** | CG-V79.2, tag [`v79.2-sealed`](https://github.com/aaltamimi2/faster-dynamics/tree/v79.2-sealed) (commit `3503fbd`), signed by the PI on 2026-12-28 |
| **Image** | `gmx5x_v79_2_rc2_558c1a3_sm70-90.sif`, SHA-256 `4bc7d9beea5c5c1dd0367db9c584135d938e6bf50d9b38d8d8a4ebd07dd60586` |
| **Engine** | commit `558c1a3`, patch for GROMACS [`05a553da8a`](https://github.com/gromacs/gromacs/commit/05a553da8ab70cec2657bb669adbc3927ba42d64) with SHA-256 `5ca87ac50084c407ee337ba7033393da4c4ca35d4fcabedeaadf4fd7fcb66688` |
| **Gate's verdict on the image** | `RELEASE_QUAL_GATE_PASS v79 4bc7d9beea5c: 198096 checks passed, 0 failed, 2 accepted by a ruling; rules c71cd9a5 efb77071` |

The gate is a program that reads all receipts and applies limits that were fixed beforehand: 198,096 checks passed, none failed, and 2 results over a limit were accepted by a ruling. The image is release candidate 2 (RC2). Part of the evidence comes from candidate 1 (RC1), and one test box is over its limit. [What to know before relying on this](#what-to-know-before-relying-on-this) explains both.

**On this page:** [What is new](#what-is-new) · [What ran on which card](#what-ran-on-which-card) · [Accuracy](#accuracy) · [Energy drift](#energy-drift) · [Speed](#speed) · [Long runs](#long-runs-and-crowded-charges) · [What to know](#what-to-know-before-relying-on-this) · [Known limits](#known-limits) · [All-atom inputs](#all-atom-inputs-aa-v3) · [Files and checksums](#files-and-checksums)

## What is new

Compared with [V78](V78-UNIFIED.md), the last release described here:

- **A second loop on the card, "universal".** It takes what V78 refuses: tilted boxes, small boxes, PLUMED, pulling, restraints and more barostats, with up to 2,097,152 beads and 2,048 bead types. V78's loop, "classic", is still there and runs the inputs that it can keep to the end. The program chooses by itself, and the log says which loop runs and why.
- **PLUMED 2.9.0 in the image.** Centres, gyration tensors and many contact sums are calculated on the card.
- **Up to three programs for one command.** The launcher `gmx5x_hpc_run.sh mdrun` offers an input to V79, then to the all-atom engine AA-v3, then to GROMACS's own code. `GMX5X_REQUIRE_NATIVE=1` forbids the last and slowest step.

New in V79.2, compared with V79.1:

- **The stop with flag `0x80000` is cured in the box that reproduces it.** Lists of charges in classic can now be divided into 32 parts instead of 4.
- **A faster way for few charges with PME, P3M or Ewald.** In universal, the direct sum runs in small pieces together with the bonded terms, so boxes with up to 2,300 charges can take it where V79.1 took a mesh.
- **Six more kinds of input:** `coulombtype = p3m-ad`, several energy groups, `[ intermolecular_interactions ]` in rectangular boxes, periodic molecules, SHAKE (solved with LINCS), and topologies with a state B while `free-energy = no`.
- **No more false `CARD FAULT` messages** of the kind that V79.0 and V79.1 could give, see [point 6](#what-to-know-before-relying-on-this).

The [user guide](../CG_V79_USER_GUIDE.md) says what each loop takes, what is refused and what the messages mean.

## What ran on which card

| Card | Architecture | Regression tests, RC2 | V79 test kit, RC2: the inputs that had to run again | Speed against V78, RC1: mean of 12 boxes (slowest) |
|---|---|---|---|---|
| Tesla V100-SXM2, 32 GB | `sm_70` | PASS | PASS, 231 of 231 | 1.002 (0.983) |
| A100-SXM4, 40 GB | `sm_80` | PASS | not run | 1.002 (0.990) |
| H100, 80 GB | `sm_90` | PASS | not run | 1.000 (0.985) |
| RTX 4080 (WSL2) | `sm_89` | PASS | not run | 1.000 (0.999) |
| RTX A4500 | `sm_86` | PASS except one box, accepted by a ruling | not run | 1.000 (0.994) |
| RTX 4000 SFF Ada, 70 W | `sm_89` | PASS | not run | 1.001 (0.995) |
| RTX 4000 Ada, 130 W | `sm_89` | not run | PASS, 231 of 231 | not run |

- **The gate's name `sff_ada` stands for two cards**, the last two rows. They have the same architecture. Bits were only compared between runs on the same model.
- **`sm_75` (Turing) is compiled, without warnings or register spills, but has never run on a card.**
- **Other tests:** energy drift on the RTX 4080 and the V100; complete workflows, PLUMED and the six new kinds of input on the V100 and the RTX 4000 Ada; long runs on the V100 and both Ada cards.

**Coverage:** 117 of 117 features were judged on two or more cards. All 65 kinds of input that V79 has to refuse were refused (382 inputs, all refusals).

## Accuracy

An independent program in double precision, written from the formulas and without code from the engine, reads what the engine wrote and calculates every checked step again. It found 548 of 548 errors that were planted to test it.

| Test with RC2 | Cards | Result |
|---|---|---|
| 26 boxes from V78's qualification | 6 | 155 of 156 PASS. The other one is [point 2](#what-to-know-before-relying-on-this). On the RTX 4080 all 26 were judged again. On the other five cards 24 of them (23 on the RTX A4500) keep V78's verdict, because their bits are the same as V78's |
| Older inputs (`old24`), refusals, large boxes, renewed plans | 6 | 118 of 118, 9 of 9, 4 of 4 and 6 of 6 on every card |
| V79 test kit: parts h and i completely, 19 of the 261 inputs of parts a, d, e, f and g | V100, RTX 4000 Ada | 231 of 231 on each: 195 runs, 7 runs that have to stop and do, 29 refusals |
| Part i of it, made for the errors that RC2 cures | V100, RTX 4000 Ada | 21 of 21 on each |

**Why there is a second candidate:** RC1 ran the complete test kit, 427 inputs on each of the two cards, and five of the runs failed on both: `stretch-silent`, `bias_squeeze-silent`, `bias_squeeze-files`, `cv_56-silent` and `cv_72-silent`. The causes were three errors in code for the processor: a false `CARD FAULT` after steps were repeated, forces, energies and virial of a step that counted twice with PLUMED, and in `cv_72-silent` a false report that the box no longer fitted. That run has to stop, because its system blows up, and it did so with RC1, too; only the report was wrong. With smaller forces it would have been called a `CARD FAULT`. RC2 passes all five on both cards. Ten more runs per card, which test a stop with the launcher, failed because the kit's own script deleted a file. Another part of the kit repeated all ten with RC1, and they passed. The receipts leave the ten out and have only the repeats, so the gate's "0 failed" doesn't count them. The same holds for two of them that ran again with RC2.

**RC1 and RC2 gave the same bits** in 24 of the 26 boxes, on every card. The other two, `mem139_chol` and `mem23_sc`, are membranes that don't repeat their bits even with one image. Both were judged in full with RC2 on all six cards: 1,223 of 1,223 checks per card.

These tests compare with double precision within limits. They don't claim the same bits as GROMACS: after some hundred steps every program follows a path of its own.

**Whole workflows and PLUMED (RC1):** 15 kinds of systems with 26.6 million steps per card, each with stops and restarts, and 20 PLUMED cases with 165 checks per card all pass on the V100 and the RTX 4000 Ada.

## Energy drift

With RC1. All 953 starts ended with flags `0x0` and without a fallback. They belong to 365 runs, many of them restarted on purpose. The 214 starts in universal also look for faults of the card and found none.

| Card | Loop | Rows | Starts | Constant volume, limit 15 | Added by constant pressure, limit 72.6 |
|---|---|---:|---:|---|---|
| RTX 4080 | as released | 47 of 47 PASS | 638 | −1.3 to +11.5 | +0.2 to +24.3 |
| RTX 4080 | universal | 7 of 7 PASS | 105 | +4.7 to +6.2 | +1.0 to +25.6 |
| V100 | as released | 7 of 7 PASS | 105 | +4.5 to +7.1 | +1.6 to +25.4 |
| V100 | universal | 7 of 7 PASS | 105 | +4.6 to +6.1 | +1.2 to +29.8 |

Drift in kJ/mol per ns and 1,000 beads. The ranges for the RTX 4080 as released leave out the rows with proper dihedrals, whose limit is GROMACS's own drift plus 15. All 11 of them lie below GROMACS's own drift; for four of the 11, GROMACS had run at a larger time step. The closest of all rows to its limit reaches 96 % of it. Every row is in the [four receipts](../../results/v79_2_rc2_558c1a3/qual_receipts/drift/).

"As released" means that the program chooses the loop. It took universal in only 4 of the 638 starts, so the seven membranes ran a second time with universal forced.

Not covered here: tilted boxes, PLUMED and other cards.

## Speed

**V79.2 is as fast as V78 in V78's own benchmark boxes:** 1.000 to 1.002 times, mean of 12 boxes on each of six cards. The slowest single box reaches 0.983. The aim was more inputs without a loss of speed, not a faster classic loop.

Nanoseconds per day with RC1: the median of 15 rounds on the RTX 4080, 3 on the V100 and 5 on the other cards, with V78 and V79 in turn on the same card. Only the steps themselves count. With everything else that a run does between them, but without its start, the numbers are 0.3 to 1.3 % lower on average, depending on the card. Time step 20 fs, except 10 fs in the box marked *.

| Box | Beads | RTX 4080 | H100 | A100 | V100 | RTX A4500 | SFF Ada, 70 W |
|---|---:|---:|---:|---:|---:|---:|---:|
| Neutral micelles, B | 67,566 | 84,605 | 80,566 | 52,037 | 30,431 | 31,726 | 34,970 |
| Neutral micelles, SURF1149 | 67,704 | 73,508 | 67,544 | 45,561 | 25,632 | 28,055 | 31,229 |
| Charged micelles, SURF102 | 67,683 | 63,949 | 58,120 | 38,438 | 22,333 | 26,720 | 28,204 |
| Charged micelles, SURF674 | 91,300 | 40,442 | 41,755 | 25,304 | 15,402 | 17,280 | 16,932 |
| Charged micelles, SURF1033x2 * | 180,476 | 11,824 | 9,086 | 6,229 | 3,958 | 4,563 | 3,928 |
| Skin-lipid membrane | 23,210 | 96,183 | 75,711 | 55,689 | 32,550 | 50,312 | 52,212 |
| Membrane, POPC and DOPE | 17,798 | 71,027 | 61,055 | 37,670 | 31,979 | 39,262 | 36,549 |
| Membrane, POPC and POPG | 9,839 | 83,367 | 64,584 | 47,102 | 36,281 | 42,988 † | 40,056 † |
| Membrane, POPC and DOPE | 71,192 | 31,050 | 27,653 | 18,172 | 11,346 | 14,172 | 14,658 |
| Membrane, POPC and POPG | 71,224 | 29,924 | 25,438 | 17,121 | 10,776 | 13,819 | 14,028 |
| Membrane, POPC and DOPE | 142,384 | 20,026 | 16,372 | 11,236 | 7,357 | 8,072 | 6,037 |
| Membrane, POPC and cholesterol | 139,544 | 20,462 | 16,084 | 11,165 | 7,232 | 8,253 | 6,390 |

† This box is too low for V78's brick lists on cards with 48 or 56 multiprocessors, so V79 takes safe lists there (`GMX5X_NB=i16`). V78 ran with the same lists in this comparison. **Against V78's default lists this box runs at 0.77 (SFF Ada) and 0.79 (RTX A4500) times the speed.** With those lists V78 could stop in the middle of a run. The two ratios were measured with V79.1; the one for the RTX A4500 compares two computers.

**The table's boxes all run in classic.** So "as fast as V78" holds for inputs that V78 runs, too. The speed of universal depends on the input; the [user guide](../CG_V79_USER_GUIDE.md) has a measured example with PLUMED.

**Against GROMACS:** V79.2 itself was compared with V78 only. V78 was 4.4 to 32 times as fast as GROMACS `2028.0-dev` on the same kind of card, on five cards with native Linux ([`S_raw` in V78's speed report](GPU_NORMALIZED_EFFICIENCY_V78.md)). There is no such number for the RTX 4080, because it runs under WSL2. V78's certificate says 34; that value came from a candidate that wasn't released.

## Long runs and crowded charges

| Test | Image | Result |
|---|---|---|
| Runs with 1,734 charges on the RTX 4000 Ada and the SFF Ada | RC2 | 35.9 and 28.8 million steps, 64.6 million together, 0 stops, 0 card faults. In each, one list of charges filled up, and the run went on with a new plan |
| Neighbor searches in the long runs, all in universal. Two runs of RC1 that RC2 repeated aren't counted | RC1 and RC2 | 5.74 and 6.53 million, 12.27 million together, 0 stops, 0 card faults |
| Crowded charges in classic: one droplet of 1,734 charges, 3 starts on the RTX 4000 Ada | RC1 | V79.1 stops with `0x80000` in all three, after 2,666 steps on average. V79.2 ran 3 × 2,000,000 steps, flags `0x0` |
| The same on the V100 | RC1 | V79.1 stops in all three, after 21,866 steps on average. V79.2 ran 3 × 2,000,000 steps, flags `0x0` |

Only the runs with crowded charges show that the `0x80000` stop is cured. The long runs are in universal, which has lists of its own.

`gate.txt` shows 0.0 for the searches of the two RC2 runs. The gate leaves a run out of its own total if its lists were laid out anew on the way. Its other checks of these runs count.

## What to know before relying on this

Points 1 to 5 were put before the PI before the release was signed. Point 4 corrects the sealed release notes, which name the wrong rule and too few cards.

1. **Much of the evidence comes from RC1.** RC2 changes only code for the processor, not for the card: the kernels in both libraries are the same on all six architectures. 112 receipts of RC1 count for RC2, by a rule that was approved before RC2 existed. All runs whose logs show one of the changed parts of the program ran again with RC2. These ran only with RC1: speed, energy drift, workflows, PLUMED, crowded charges, parts b and c of the test kit, 242 of the 261 inputs of its parts a, d, e, f and g, and 5.74 million of the searches. [`CARRIED_FROM_RC1.txt`](../../results/v79_2_rc2_558c1a3/qual_receipts/CARRIED_FROM_RC1.txt) names every receipt with its checksum.
2. **One box is over its limit and was accepted by a ruling.** In `hole_477` on the RTX A4500, 1.178 % of the beads were left out of the check in one step; the limit is 1 %. The result has the same bits (`383a823b59df`) as with V78, V79.0, V79.1 and RC1. A separate examination had found the forces on these beads right, with all pairs present. The gate counts the ruling twice, once for each image.
3. **One exception was made after RC2's result was known.** All 57 runs of part h in V79's own loop have the same bits with RC1 and RC2, on both cards. One further run there, `refused-steep`, is an energy minimization of 5 steps by GROMACS's own code. Its last bits differ between two starts with the same image, too, so it isn't compared.
4. **The rules of the double-precision judge changed twice after RC1's results were known, but before RC2 existed.** Both changes concern forces, or parts of a force, above 8,192 kJ/(mol nm): there the last bits depend on the order in which the card adds. By the first change (`f9c56e6`), the test `no_charge_5-single` went from FAIL to PASS on the V100, A100, H100 and RTX 4080. By the second (`e0658cb`), `no_charge_5-repeat` did so on the RTX 4080. Only last bits were concerned. RC2 was judged with the second version.
5. **"sff_ada" is two cards,** see [above](#what-ran-on-which-card).
6. **Correction for V79.0 and V79.1:** they could report `CARD FAULT` on a healthy card when a box changed very fast or two lists were full shortly after each other. The results were right, but the third message ended the run. V79.2 has fixed this.
7. **An error with PLUMED was only in RC1.** The forces, energies or virial of a step could count twice. No release has had it.
8. **Two small test programs at the tag are out of date.** `solis_mesh_test.sh` in `tests/v79` reports problems with V79.2 in its 7 cases with a direct sum, and `solis_waves_test.cu` doesn't compile. The mistakes are in the tests, not in the engine: with the tests corrected in copies, all 20 cases of the first and all 271 comparisons of the second pass on the sealed source. This was calculated on the processor. The qualification didn't use them.

## Known limits

- **Forces above 8,192 kJ/(mol nm)**, also as a part of a sum: two equal runs may differ in the last bits. With `GMX5X_TWICE` this can look like a fault of the card, so test cards with an equilibrated system.
- **Low boxes with few beads** are slower on cards with 48 or 56 multiprocessors, see [Speed](#speed).
- **If a list of charges in classic doesn't fit even in 32 parts,** the run still stops with `0x80000`, before wrong forces reach a file. It can go on from its checkpoint with `GMX5X_LOOP=universal`.
- **Swarm-CG:** no fit has run with V79.2, so nothing is claimed about results or speed. Two boxes of that size ran 200 ns each on two cards. The qualified way for fits is still [V77](V77-UNIFIED.md).
- **A run has to finish with the image that began it.** The launcher refuses checkpoints of V78 and older (exit code 84) and of V79.0 and V79.1 (exit code 81).
- **PLUMED without MPI only:** no `WALKERS_MPI`, no replica exchange.

The full list is in the [user guide](../CG_V79_USER_GUIDE.md#known-limits-of-v792), all refused inputs in the [interface contract](../CG_V79_INTERFACE_CONTRACT.md#11-refused-with-the-reason-in-the-message).

## All-atom inputs (AA-v3)

The image also has the all-atom engine AA-v3, commit [`75869a6`](https://github.com/aaltamimi2/faster-dynamics/tree/aa-v3) (commit 4 of its series), compiled without warnings and register spills (186 kernels for each of six architectures). **None of the gate's checks above is about AA-v3.** It has tests of its own:

- **Rectangular boxes** (commit 2): 17 systems of 20,000 to 465,000 atoms against double precision, 927 of 927 steps PASS on the H100 and the RTX 4000 Ada (130 W). The largest relative error of the forces is 1.8 × 10⁻⁶.
- **Tilted boxes** (commit 3): 67 of 67 checks PASS on each of V100, H100 and RTX A4500, and 5 of 5 boxes, four of them tilted, pass the test of energy drift on each card. One of the 67 checks failed on the V100 at first. It passed after the judge rounded the barostat's factors as GROMACS does; that change was approved with the result known. In an earlier form of the drift test, one tilted box, a prism, was over its limit on the H100. The test was the cause, because it removed the motion of the centre of mass while atoms were held. That was changed before the runs reported here.
- **Commit 4**, the one in this image, changes only code for the processor. Its own tests passed with the kernels built for the processor, among them 37 of 37 comparisons with GROMACS in double precision over two steps. On a card, a short run of DHFR through the launcher went through on a V100. It hasn't run against the double-precision judge on a card.

## Files and checksums

| File | SHA-256 |
|---|---|
| `gmx5x_v79_2_rc2_558c1a3_sm70-90.sif`, 849,776,640 bytes | `4bc7d9beea5c5c1dd0367db9c584135d938e6bf50d9b38d8d8a4ebd07dd60586` |
| [`gromacs-05a553da8a-gmx5x-v79_2_rc2_558c1a3.patch`](../../patches/gromacs-05a553da8a-gmx5x-v79_2_rc2_558c1a3.patch), 148 files | `5ca87ac50084c407ee337ba7033393da4c4ca35d4fcabedeaadf4fd7fcb66688` |
| `gmx`, in the image | `59ffde091ea5b698b671980f256c196506800a6734b71bc14080297e45b8a6cd` |
| `libgromacs.so.13.0.0`, in the image | `9ad4f664549f569820a7e75f2ddd80ceaff24569399fd8b9eeb318097d6fd670` |
| `aa_v3_md`, in the image | `1f85b162e44db6709644616c7d4a8aa1d27698fc6546e57057a48125b967e0c8` |
| [`gmx5x_hpc_run.sh`](../../container/gmx5x_hpc_run.sh), the launcher | `af29d162d8384df34b22daf1aa843689c3d0215e67c5506456f4e9e396811228` |
| Archive of the 127 receipts for RC2 | `c457f61b3b67b99a0d73468916d263d69b4dd6777f55d3509f8a1ed29810b41f` |
| Archive of the 130 receipts for RC1 | `d133aa58a5a13e2af46489e07f948453670975f618e4748b5ae9aec896a59c0e` |

The image and the two archives aren't in this repository. The checksums let you verify a copy. [`results/v79_2_rc2_558c1a3/`](../../results/v79_2_rc2_558c1a3/) has the build manifest, the compiler report, the gate's verdict and the checksums of all receipts.

**Built with** CUDA 12.2.2, GCC 11.4, `AVX2_256`, without fast math, for `sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90` and PTX for `compute_90`. The driver has to be 535.104.05 or newer.

**Three numbers of kernels appear in the receipts,** and they count different things:

| Kernels per architecture | What is counted | Result |
|---:|---|---|
| 965 | kernels of the engine: its three CUDA files (702 + 49 + 214), compiled alone: [`gate_6arch_report.json`](../../results/v79_2_rc2_558c1a3/gate_6arch_report.json) | 5,790 for six architectures and 1,502 of the guard build: 0 warnings, 0 register spills |
| 1,351 | all kernel entries in the finished library: these 965 per architecture and 386 of GROMACS itself | RC1 and RC2: 0 differences on six architectures. No statement about register spills in GROMACS's 386 |
| 1,343 | the different names among these: [`rc1_vs_rc2_kernels_6arch_diff.txt`](../../results/v79_2_rc2_558c1a3/rc1_vs_rc2_kernels_6arch_diff.txt) | the same comparison by name: 0 differences |

**A detail about register spills:** the compiler report looks at the kernels. A separate compilation with all spill warnings switched on also named a small helper function of CUDA's own compiler. Many kernels of classic have a copy of it, and in four of them, all for `sm_80`, this copy moves 4 bytes to memory and back. The results are the same. V78's source is the same there.

## Who checked what

| Name in the receipts | Task |
|---|---|
| LYRA | double-precision judge, test kit, regression tests |
| VERA | gate, rule for RC1's receipts, workflows, PLUMED, refusals, crowded charges, long runs |
| OPUS | energy drift |
| NOVA | build, compiler report, runs on the clusters |
| ORION, ATLAS, SOLIS, KIRA | the engine and the tests of its parts |
| NEON | rulings, commits, seal |

[Build it and run it](REPRODUCE.md) · [How it works](ENGINE.md) · [All validation pages](README.md)
