# LYRA 0916: re-sealed V76 (cd6f7d44, lib 1544cd31) on the RTX 4080 (sm_89): gates PASS 91/91, `start_check` PASS, SHD graph replay PASS 5/5
1. **Gates (no limit changed):** W1B 10, W1C 6, W1D 9, W2A 10, W2B 14, SCHED 38, N31 4. Closest margins, as a fraction of the limit: W2B 0.94, W2A 0.91, W1B and W1C 0.87, N31 0.52, W1D 0.43, SCHED 0.31.
2. **SHD replay:** largest displacement of any bead in nm, from the float32 positions in `state.cpt`; 4 graph-direct and 6 direct-direct pairs. Limit at step 100: ratio 10.

| System (beads, charged) | Step 100 graph-direct | direct-direct | ratio | Step 200 graph-direct | direct-direct | ratio |
|---|---|---|---|---|---|---|
| B_rf (67,566, 0) | 2.645e-4 | 2.330e-4 | 1.14 | 6.864e-3 | 5.344e-3 | 1.28 |
| DOPE71k_rf (71,192, 5,104) | 1.700e-4 | 1.715e-4 | 0.99 | 6.134e-3 | 8.743e-3 | 0.70 |
| DOPE71k_pme (71,192, 5,104) | 2.779e-4 | 2.778e-4 | 1.00 | 9.252e-3 | 9.526e-3 | 0.97 |
| SURF674_pme (91,300, 1,156) | 5.020e-4 | 6.525e-4 | 0.77 | 2.915e-2 | 4.243e-2 | 0.69 |
| SURF102_rf (67,683, 434) | 1.801e-4 | 1.829e-4 | 0.98 | 1.760e-2 | 1.939e-2 | 0.91 |

3. **Evidence:** all 50 replay runs logged `SHD bricks` and flags 0x0, the graph runs replayed 1 time (100 steps) and 3 times (200 steps), and all 50 checkpoints differ. Over the whole package: compute cap. 8.9, list settings as in the first V76 build in 63 of 63 gate runs, 829 files unchanged. `CUDA_DISABLE_PTX_JIT` is not recorded in the folders.
4. **Not tested here, the changed line itself:** it only acts for constant-volume membranes under 32,768 beads, and every run here has pressure coupling. Its evidence is NOVA's `DOPE_rf/nvt_1` test (0830).
5. **What this shows for SHD:** the replay shows graph = direct, not that both are right. My gates check SHD forces against FP64 only at step 0 of the four N31 boxes (3 RF, 1 neutral, none with PME). There, 43,801,475 of 43,801,528 list entries are present exactly once and 53 are too weak to tell, as before. W1, W2, SCHED and your 1.46e-4 replay ran on V74 kernels.
6. **Receipts:** W1B bd8e48cf5e1d1231c74959bb318f3a6e0baa6fe5a7958eb7a6af724c327b8144, W1C 767a417d94b7c14f099b903df2dfa467ea28b339e29cce975fcd99efe1e7a37a, W1D 331592f939bb2afc538ba4b88fb30569d2d7f1c21817f397bd6df0218b464a43, W2A 9928eb0a7a8ea28873f934493ed0bb04879f4c6c85aaeaa61a0272fd595590ee, W2B 3bfe3a3b2e766aeecb734024473bd7f2604326e402cf47d691e17bc08d8d3bab, SCHED 5d35ad8816fe4242d4632e069e5e90361c6ad541a0a0d0823fb926617344f6f5, N31 87fd559a086868ac3e6e8188e97f2e3e89b1df6afdf69de22e349b69f3bed4ce
7. **Deleting:** you can delete the whole folder now. My records do not hold the 50 checkpoints, so copy `shd_replay/` (87 MB) to R: first if the table should stay recomputable. Records: `gpu_v76_cd6f_record.tar.gz` bd33d771, `verify_v76_cd6f_record.tar.gz` 1a580c4c (26.6 MB).
