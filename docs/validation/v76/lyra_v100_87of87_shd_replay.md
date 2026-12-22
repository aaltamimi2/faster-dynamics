# LYRA 0946: re-sealed V76 (cd6f7d44, lib 1544cd31) on the Expanse V100 (sm_70): gates PASS 87/87, `start_check` PASS, SHD graph replay PASS 3/3
1. **Gates (no limit changed):** W1B 10, W1C 6, W1D 9, W2A 10, W2B 14, SCHED 38. Closest margins, as a fraction of the limit: W2B 0.92, W2A 0.91, W1B and W1C 0.87, W1D 0.43, SCHED 0.31. The N31 gate stays unscored on sm_70 (no V100 pair dump).
2. **SHD replay on 80 SMs, closes item 6 of my 0813 note:** largest displacement of any bead in nm, from the float32 positions in `state.cpt`; 4 graph-direct and 6 direct-direct pairs. Limit at step 100: ratio 10.

| System (beads, charged) | Step 100 graph-direct | direct-direct | ratio | Step 200 graph-direct | direct-direct | ratio |
|---|---|---|---|---|---|---|
| B (67,566, 0) | 9.964e-5 | 1.181e-4 | 0.84 | 4.236e-3 | 4.136e-3 | 1.02 |
| DOPE71k_rf (71,192, 5,104) | 1.957e-4 | 1.799e-4 | 1.09 | 7.024e-3 | 7.534e-3 | 0.93 |
| DOPE71k_pme (71,192, 5,104) | 3.259e-4 | 3.321e-4 | 0.98 | 9.530e-3 | 1.031e-2 | 0.92 |

3. **N31 at step 0 with SHD (confirmation, not a gate):** all four boxes logged `SHD bricks` and flags 0x0, and each passes all 17 force, energy and virial checks: relF 1.38e-6 to 1.52e-6, limit 1e-5. 43,801,477 of 43,801,528 list entries are present exactly once, 51 are too weak to tell.
4. **Evidence:** all 30 replay runs logged `SHD bricks`, 80 of 80 SMs, flags 0x0; graph runs replayed 1 and 3 times; all 30 checkpoints differ. Compute cap. 7.0 in every GPU run, list settings equal the RTX 4080's in 63 of 63 gate runs, 750 files unchanged. The job log has the .sif and library hashes, but not `CUDA_DISABLE_PTX_JIT`. W1, W2 and SCHED ran on V74 kernels again.
5. **Correction for the certificate:** OPUS's 0940 report (section 6) says my replay covers SHD's forces bead by bead. It does not: it compares SHD with SHD. In my gates, SHD forces are checked against FP64 only at step 0 of the four N31 boxes (3 RF, 1 neutral). With PME, SHD rests on OPUS's energy, pressure and drift results. One `-nsteps 0` run of `SURF674_pme` or `DOPE71k_pme` from this .sif with forces written would close this; I can score it.
6. **Also not tested here:** the changed NVT line, because every run has pressure coupling.
7. **Receipts:** W1B fc30d1e8ca6b64e1a3361c8f0f6b90116a408b0447c0811948339217a12426ed, W1C 68e79d7220a57669e0423b30a97c67a3a42801a5d1f84f368408b8ab726c167c, W1D f011557a44fcde807d436fa9ff21afbcdc3eefb3f7402870a99de338b197dbb1, W2A 0aaa130b1de1c40e790dd6a5b5ad18284bfbbf2f4e15d53bbfdc781679258370, W2B 383f1d900a922e94f778a0bf9f03a3adecfef56b584fe744b8fa59752182bc69, SCHED aa9cf60fbfe553ba5392b815148d53e5cfea7eb09fc3b7baa3e260def506156b
8. **Deleting:** you can delete the whole folder as soon as `shd_replay_v100/` and the job log are on R:. My records hold the receipts, the N31 step-0 forces and the hashes of all files: `gpu_v76_cd6f_v100_record.tar.gz` 8ba81673, `verify_v76_cd6f_v100_record.tar.gz` 2aaa349a (26.6 MB).
