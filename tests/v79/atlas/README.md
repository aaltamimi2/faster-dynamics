# Tests of the pair forces (ATLAS)

Everything is checked against sums over all pairs in double precision that know nothing of lists and kernels.

| what | how |
|---|---|
| build for the CPU | `./build_cpu.sh t_pairs.cu OUT` (waits for the compiler lock and for memory) |
| lists alone | `OUT lists cases_lists.txt` |
| lists of a box with an empty region, moved through the box | `OUT lists - "name n=15000 box=12.48,12.48,36 slab=0.375 vapour=30 shifts=24 gap=1"`; of a run input at another frame: `tpr=FILE gro=FILE` |
| lists, forces, energies, virials | `OUT cases_pairs.txt`, one system: `OUT cases_pairs.txt NAME`, a new one: `OUT - "name n=4000 types=40"` |
| the same with other ways through the code | `GMX5X_PAIRS=bricks`, `GMX5X_PAIRS=all`, `GMX5X_CHARGES=bricks`, `GMX5X_CHARGES=all`, `GMX5X_TABLE=wide` and `cases_ways.txt`; for one case alone `ask=bricks` or `ask=all` (GMX5X_CHARGES) |
| up to 2,097,152 beads, on a card only | `OUT cases_big.txt` |
| run inputs, pair forces only | `OUT cases_tpr.txt`, with the `.tpr` files of the stress suite in `tpr/` |
| on a card: compiler messages, the tests above, times | `./pack.sh NAME` makes a package, `run.sh` in it does the rest, `results.py out/` turns what comes back into tables |
| excluded pairs of a reaction field and the forces between few charges in pieces for the launch of the terms: the same bits as from launches of their own; small work in the wrong step is refused | in every run of `t_pairs.cu` with a reaction field; few charges: `rffew`, `rfscarce`, `rffewtilt`, `tinytilt`, `small` |
| each pair of charges once beside a direct sum (`HalfWork`): alone in a block, eight in a block, by way of the table of a direct sum, and with the forces left there for the update: the same bits | in every run of `t_pairs.cu` with Ewald and without lists of the charges |
| two versions of the list kernel | `HASH=1`: one number for everything that the force kernel reads of the lists |
| two versions of anything here | `bits=1`: one number for the forces in each of the four modes; `foot=1`: what the kernels read, and the longest chain of rows that one warp works off |
| on a card: two orders of the same lists, or all pairs of the charges in 1 to 8 blocks for a row, taking turns inside one program | `t_turns.cu`, `OUT - "name tpr=FILE ask=bricks"`, `OUT - "name tpr=FILE ask=all part=split"`; those blocks against each pair once: `part=half` |
| what the planner tries after a full list, and how long it takes | `./build_cpu.sh t_walk.cu OUT`, `OUT "name tpr=FILE room=1.5 trials=2"` or with the keys of a mixture; `EMU_MEMORY=300` for a card with little memory |
| lists that live a given number of steps | `renew=N` (beads), `renewq=N` (charges) in the line of a case |
| registers and spills of the kernels with guests and pieces | `k_pieces.cu` with `nvcc -Xptxas -v`, for all of `k_pairs.cu` too |
| what the planner chooses for a card, without that card | `./build_cpu.sh t_plan.cu OUT`, `OUT - "name n=25000 charged=0.02 sms=124 arch=80 shared=..."`; `direct=1`: with a direct sum instead of a mesh |
| shape of the lists: groups and rows per brick, the longest brick | `t_shape.cu`; the same for V78's lists of the same box: `old_shape.cu`, built with V78's headers |
| bricks in the whole loop against stock | `../atlas_v79_bricks_in_loop.py PROGRAM OUT` |

The options of a case are at the top of `bench79.cuh`, `forces79.cuh` and `t_pairs.cu`.
