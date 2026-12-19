# `validation/inputs/` — Deterministic Offline Fixture Generators & MDPs

Generates all synthetic CG/AA initial boxes, topologies, index files, and `.mdp` templates for `faster-dynamics.plan.1` (`GROMACS-validation.md` §§05–07, §09–10, §15). **Preprocess final `.tpr` files strictly with GROMACS `2026.4` on the target remote host** (never with the legacy local `gmx_mpi 2021.7`).

- `build_cg_fixtures.py`: Pure `W` ladder (`W8192..W1048576`), `M` (`1,024` DMSO + `30,720 W` = `32,768` beads, `1.10×` box), `Y` (`256` `Y8` + `47,104 W` = `49,152` beads, `1.10×` box). Uses canonical seeds `317101, 317203, 317309, 317419, 317509, 317621` with deterministic SHA-256-derived packing/velocity/coupling seeds.
- `build_w2097152_recipe.sh`: Remote `2×2×2` replication of an equilibrated cubic `W262144` parent into `W2097152`, followed by velocity re-randomization and stock `2026.4` re-equilibration.
- `ff/Y8.itp`: Exact §06 synthetic branched neutral amphiphile (`P1,P1,C2,C1,C1,C1,C1,C1`, `q=0`, `72 Da`, `nrexcl=1`, 7 bonds, 7 harmonic angles, no dihedrals/constraints).
- `build_wat_tip3p.py`: `10,000` rigid TIP3P (`30,000` atoms, `amber99sb-ildn.ff`), 3 independent starts (`317101, 317203, 317309`), plus remote prep/NPT/NVE shell recipe.
- `fetch_external.py`: Remote-host downloader and MD5/SHA-256 verifier for GROMACS `2026.4`, `regressiontests-2026.4`, JCP Zenodo `3893789` (`RN`/`GLU`/`ST`), and MPINAT (`benchMEM`, `benchRIB`, `benchPEP-h`). Defaults to `--dry-run`; refuses `--allow-download` into the local repository tree.
- `g0_mutators.py`: Single-field G0 negative-control mutators (`.mdp`, triclinic `.gro`, balanced `±q` `G0_QPAIR`, 17-type `G0_LJ17`).
- `mdp/`: Exact CG prep/relax/production (`A`, `B`) and `WAT` EM/heat/NPT/NVE (`2 fs`, `1 fs`) templates.

## Example (remote host only for large boxes)
```bash
python3 validation/inputs/build_cg_fixtures.py --fixtures W32768 M Y --seeds 317101 317203 317309 317419 317509 317621 --out /scratch/pub/inputs
python3 validation/inputs/build_wat_tip3p.py --out /scratch/pub/inputs
python3 validation/inputs/fetch_external.py --dest /scratch/pub/ext --allow-download --manifest-out /scratch/pub/ext/manifest.json
```
