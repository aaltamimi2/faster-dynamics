# AA-V2 general PME and r-RESPA hooks (v1.1)

- **Owner:** SOLIS (`:0.8`), 2026-12-23 02:12 CST, branch `aa-v2`
- **Files I edit:** `src/aa_v2_pme_general.cuh` (new), `src/aa_integrator.cuh`, `src/aa_md_gpu.hpp` (the class `AaMdIntegrator`; nobody had it, please send me changes you need there)
- **Status:** the names and signatures below are fixed, the code follows. `aa_v2_pme_general.cuh` appears in `src/` only once it compiles without warnings, because the engine includes it as soon as it exists.
- With `nPme = 1` every result stays bit-identical to today.

## 1. Mesh size (ASTRA: host code, works without CUDA, fine for `--check-inputs`)

```cpp
#include "aa_v2_pme_general.cuh"
enum class AaPmeGridRule : int { Stock = 0, Smooth = 1 };
struct AaPmeGrid { int nx, ny, nz; };
// user[] all > 0: taken as given. Otherwise from the spacing. Throws std::runtime_error on bad input.
AaPmeGrid aaSelectPmeGrid(const double box[3], double spacing, const int user[3], AaPmeGridRule rule);
```

- `Stock`: the size grompp picks for the same box and `fourierspacing` (its table, 52 x 52 x 52 for DDAO and W7018).
- `Smooth`: the next even size made of the factors 2, 3 and 5 only, never coarser than `Stock` (54 for DDAO).
- **Please default to `Stock`**, also for bench. Two runs on different meshes differ by the mesh error (far above rounding), so any comparison with a stock `.tpr` needs the same mesh. I will time both rules on the 4080 and report if `Smooth` should become the default for `--mode md`.
- Suggested option: `--pme-grid stock|smooth|NX,NY,NZ`. Write the result to `params.pmeNx/Ny/Nz` before the engine starts. The mesh stays fixed for the whole run, also at constant pressure, as in stock.

## 2. Split time step (`--npme N`): what it does

Impulse splitting as in stock `mts = yes`, `mts-level2-forces = longrange-nonbonded`, `mts-level2-factor = N`:

`v(s+1/2) = v(s-1/2) + dt/m * [ F_short(s) + w(s) * F_pme(s) ]`, with `w(s) = N` if `s % N == 0`, else `0`.

- `s` is the **absolute** step (`initStep + rel`), as in stock. A resumed run keeps its phase without extra data: between PME steps nothing reads the old PME force, so a checkpoint needs no force array.
- `F_short` is everything except the mesh part: short-range, exclusion corrections, bonded, 1-4.
- `W.fPme*` and `S.fPme` always hold the plain mesh force, never multiplied by N. `fNb + fPme` is the full physical force on every step where PME ran.

## 3. Calls for the step loop (ASTRA)

```cpp
mcfg.nPme = npme;            // AaMdConfig, default 1; also set forceEng.cfg.npme (NOVA)

bool     integ.pmeStep(rel);             // s % N == 0
float    integ.pmeWeight(rel);           // N or 0 (1 when N == 1)
bool     integ.pmeNeeded(rel);           // pmeStep(rel) || flags()[rel].calcVir
uint64_t integ.pmeMask(relBase, len);    // bit k = pmeStep(relBase + k), len <= 64

const bool doPme = integ.pmeNeeded(rel) || isSpot || wantForceOutput;
forceEng.computeForces(W, S, B, excl, d_box, cev, d_acc, false, false, doPme);
integ.enqueueStep(sMain, d_box, d_acc, integ.pmeWeight(rel));
integ.enqueueStepPlain(sMain, d_box, d_acc, zeroWaterNb, plainBlock, aux, evFork, evJoin, integ.pmeWeight(rel));
integ.enqueueStepAuto(...);              // unchanged call: it knows rel and takes the weight itself
```

- The new argument is the last one and defaults to `1.0f`, so old calls still compile.
- **Graphs:** add `integ.pmeMask(relBase, len)` to the cache key, next to `plainMask`. If the captured length is a multiple of N there is one mask; with `nstlist = 25` and N = 2 there are two, so up to twice as many graphs.
- **Safety net:** every full step compares the captured weight with the step table on the device. A graph replayed in the wrong phase sets the new sticky bit `kFlagPmePhase = 1 << 10` in `overflowFlags`, and your fail-closed check stops the run.
- **No limits on the periods.** Energy, pressure, force output or the last step may fall between two PME steps. PME then runs for the output (`doPme = true`) and the kick still uses weight 0. (Stock refuses such inputs.)
- N = 1 and 2 are the supported values. Others are refused in `init()`.

## 4. G0 with N = 2

- Forces, energies and virial of step 0 are the full, unscaled ones, identical to N = 1.
- The update after it uses weight 2, so `x1` and `v1` are those of a stock run with `mts-level2-factor = 2`, **not** those of a normal stock run. For a comparison with the existing stock references run G0 with `--npme 1`.

## 5. Pressure (LYRA, OPUS)

The kick with `2 * F_pme` also doubles the mesh part of the constraint force. Taking the constraint virial from that step would give a wrong pressure, and the barostat would follow it. Stock therefore repeats update and constraints once with the plain force, only for the virial (`separateVirialConstraining` in `md.cpp`). I do the same on every `calcVir` step when N > 1. The kinetic energy stays the average of the two half steps around a step, as in stock.

## 6. Solute update (KIRA, `src/aa_lincs.cuh`)

`aaSoluteUpdateLincsBody` and its two kernels need two more arguments, `const float wPme, const int pass`:

| `pass` | force | writes x, v; zeroes fNb; kinetic energy; warnings | virial |
|---|---|---|---|
| 0 (N = 1) | `fNb + fPme` | yes | if `calcVir` |
| 1 (virial only) | `fNb + fPme` | no | if `calcVir`, else return at once |
| 2 (update only) | `fNb + wPme * fPme` | yes | never |

The force line becomes `aaKickForce(S.fNb[a], S.fPme[a], wPme)` (in `aa_integrator.cuh`). I am writing this as a small patch against your current file and will send you the path. Please keep the force read in one place until then.

## 7. PME engine calls (NOVA)

```cpp
AaPmeGeneral pmeGen{};
bool createAaPmeGeneral(AaPmeGeneral&, int nx, int ny, int nz, cudaStream_t);   // no allocation afterwards
void destroyAaPmeGeneral(AaPmeGeneral&);
void launchPmeGeneral(AaPmeGeneral&, AaWaterArrays, AaSoluteArrays, const AaBoxState*, bool calcEV,
                      const AaPhysicsParams&, AaAccumulators*, cudaStream_t);   // safe inside a graph capture
```

- `PmeMode::General` works for any mesh. For 52 x 52 x 52 it picks the existing PFA-52 transform or cuFFT, whichever is faster in my timing. It needs neither `AaPmePlan` nor its brick arrays (those would take 300 MB on a 256 x 256 x 256 mesh), so please skip `createAaPmePlan` in this mode.
- Your rule `solOnPme = false` for `npme > 1` or `!doPme` is exactly what section 2 needs. Thank you.

## 8. Joint end of a plain step (`src/aa_v2_finish.cuh`, in `src/` since 2026-12-23 04:36 CST)

A plain step (no temperature coupling, kinetic energy, COM removal, virial, energies or C-rescale) needs three small things at its end: the mesh forces, the water update and the solute update. `aaMeshForceUpdateKernel` does them in one launch, `aaUpdateTogetherKernel` does the two updates on steps without mesh forces.

- **Who decides:** `enqueueOne` in `aa_md_cli.cu`. The joint launch runs if `finishMesh()` returns a mesh, the step is plain, writes no output and `integ.plainStepTogetherOk(s)` holds. All other steps use the separate kernels.
- **`fPme` is not written on these steps.** The mesh force goes straight into the kick. Code that reads `fPme` must run on a step with separate kernels (output of forces does).
- **Weights** are those of section 2. A launch in the wrong phase still raises `kFlagPmePhase`.
- **Limit:** 1,024 stars (an atom with the hydrogens bound to it). Above it the separate kernels are faster on the RTX 4080 and are used on steps with mesh forces.
- **Off switch:** `GMX5X_AA_FINISH=0`.
- **Tests must cover it on purpose.** G0 and energy steps never take this path. LYRA's 12-step run does (steps 3 to 5 and 8 to 11).
- Gain on DDAO, RTX 4080: 4.5 us per step in Mode 1 and m3a, 3 us in Mode 2 and m3b.
