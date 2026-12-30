# Validation of Faster Dynamics

**The current release is CG-V79.2.** Start with its certificate, [V79_2-UNIFIED.md](V79_2-UNIFIED.md): what was tested on which card, the results, and what to know before relying on them.

## Current pages

| Page | What it answers |
|---|---|
| [V79_2-UNIFIED.md](V79_2-UNIFIED.md) | What was tested, with which result, and what are the limits? |
| [User guide](../CG_V79_USER_GUIDE.md) | How do I start a run, what does V79 take, what do its messages mean? |
| [ENGINE.md](ENGINE.md) | How does it work? |
| [REPRODUCE.md](REPRODUCE.md) | How do I build it, run it on a cluster and repeat the checks? |
| [Interface contract](../CG_V79_INTERFACE_CONTRACT.md) | What did the authors of the parts agree on? With all limits and refused inputs |
| [Charter](../CG_V79_CHARTER.md) | What was planned on 2026-12-24? Where plan and program differ, the contract and the guide are right |
| [Receipts of V79.2](../../results/v79_2_rc2_558c1a3/) | Build manifest, compiler report, the gate's verdict, checksums |
| [Checksums of all releases](../../release/README.md) and [patches](../../patches/README.md) | Is my copy the right one? |

## Results of V79.2 in short

| Test | Result |
|---|---|
| Release gate | 198,096 checks passed, 0 failed, 2 accepted by a ruling (one box, `hole_477` on the RTX A4500, once for each candidate) |
| Coverage | 117 of 117 features on two or more cards, 65 of 65 kinds of input that have to be refused |
| Regression tests against double precision, six cards | 155 of 156 boxes PASS, the other one is `hole_477` |
| V79 test kit, V100 and RTX 4000 Ada | RC1: 427 inputs on each card, five runs failed. RC2: these five and all inputs that the changes touch, 231 of 231 on each |
| Energy drift, RTX 4080 and V100, seven membranes in both loops | 953 of 953 starts without flags, 68 of 68 rows within their limits |
| Speed for inputs that V78 runs, too | 1.000 to 1.002 times V78, mean of 12 boxes on each of six cards |
| Long runs | 12.27 million neighbor searches, 0 stops, 0 card faults |
| Compiler | 965 kernels of the engine for each of six architectures, 0 warnings, 0 register spills |

Drift, speed and part of the other tests ran with release candidate 1. The [certificate](V79_2-UNIFIED.md#what-to-know-before-relying-on-this) says why they count and lists the exceptions.

## Archive

These pages are kept as they were signed. Where they say "current", they mean their own time.

| Page | Release |
|---|---|
| [V78-UNIFIED.md](V78-UNIFIED.md) | V78, 2026-12-25 |
| [GPU_NORMALIZED_EFFICIENCY_V78.md](GPU_NORMALIZED_EFFICIENCY_V78.md) | V78: how much of each card is used, and the comparison with GROMACS |
| [V77-UNIFIED.md](V77-UNIFIED.md) | V77, 2026-12-23. Still the qualified version for Swarm-CG fits |
| [GPU_NORMALIZED_EFFICIENCY_BASELINE_V77.md](GPU_NORMALIZED_EFFICIENCY_BASELINE_V77.md) | V77: the first speed report |
| [V76_1B-UNIFIED.md](V76_1B-UNIFIED.md) | V76.1b, 2026-12-23 |
| [V76-UNIFIED.md](V76-UNIFIED.md) and [`v76/`](v76/) | V76, 2026-12-22, with the original reports |

Older tools that these releases used: the drift scorer [`src/scorer_v18/`](../../src/scorer_v18/) and the check for rigid rings [`src/check_rings.py`](../../src/check_rings.py).

**All-atom engines** have pages of their own on the branches [`aa-v3`](https://github.com/aaltamimi2/faster-dynamics/tree/aa-v3) (commit `75869a6` is in the image of V79.2) and [`aa-v2`](https://github.com/aaltamimi2/faster-dynamics/tree/aa-v2).
