#!/usr/bin/env python3
"""[OPUS] Pair-work efficiency of nonbonded pair-list layouts on the two Martini benchmark frames.

Emulates (approximately) the GROMACS 2025/2026 NBNXM *GPU* grid on a .gro frame:
  - xy columns of width 2*cbrt(8/rho) (getTargetCellLength, GPU branch, 2x2 clusters per cell in x/y),
  - atoms sorted on z per column, split in z-slabs of 32, sorted on y -> 2 x 16, sorted on x -> 2 x 8,
    giving 8-atom clusters (c_nbnxnGpuClusterSize=8) and 64-atom cells (2x2x2 clusters),
  - axis-aligned bounding box per cluster.
Then counts the atom-pair work of several list layouts, relative to the useful pairs (r < rc):
  gmx_bbox_outer : 8x8 tiles for all cluster pairs whose bbox distance < rlist_outer (list as built by search)
  gmx_pruned     : 8x8 tiles for cluster pairs with >=1 atom pair < rlist_inner (after GPU dynamic pruning)
  iset8_j1       : ACEMD-style: 8-atom i-sets vs single j atoms within rlist of any i (8 lanes per j entry)
  atom_half      : per-atom half neighbour list within rlist (ideal Verlet list)
Self-cluster tiles are counted as 64 (the GPU kernel evaluates the full tile with a mask) for the gmx layouts.
Exclusions are ignored (they are a few hundred pairs). Newton's third law (half lists) is assumed everywhere.

Usage: python3 -I opus_pairlist_efficiency.py <frame.gro> --rc 1.1 --rlist-outer 1.25 --rlist-inner 1.15 [--tag A]
"""
import argparse
import sys

import numpy as np
from scipy.spatial import cKDTree


def read_gro(path):
    with open(path) as f:
        f.readline()
        n = int(f.readline())
        xyz = np.empty((n, 3))
        for i in range(n):
            line = f.readline()
            xyz[i] = (float(line[20:28]), float(line[28:36]), float(line[36:44]))
        box = np.array([float(v) for v in f.readline().split()[:3]])
    return xyz, box


def gmx_gpu_clusters(x, box, cs=8):
    """Return (list_of_atom_index_arrays, grid) following the GPU grid sorting order (cluster size cs)."""
    n = len(x)
    rho = n / np.prod(box)
    tlen = np.cbrt(cs / rho) * 2.0  # column width (2 clusters per cell in x and y)
    ncx = max(1, int(box[0] / tlen))
    ncy = max(1, int(box[1] / tlen))
    csx, csy = box[0] / ncx, box[1] / ncy
    gx = np.minimum((x[:, 0] / csx).astype(int), ncx - 1)
    gy = np.minimum((x[:, 1] / csy).astype(int), ncy - 1)
    col = gx * ncy + gy
    clusters = []
    for c in range(ncx * ncy):
        idx = np.nonzero(col == c)[0]
        idx = idx[np.argsort(x[idx, 2], kind="stable")]
        for z0 in range(0, len(idx), 4 * cs):  # z slab = 2 y-halves x 2 x-halves x cs
            slab = idx[z0:z0 + 4 * cs]
            slab = slab[np.argsort(x[slab, 1], kind="stable")]
            for y0 in range(0, len(slab), 2 * cs):
                half = slab[y0:y0 + 2 * cs]
                half = half[np.argsort(x[half, 0], kind="stable")]
                for x0 in range(0, len(half), cs):
                    clusters.append(half[x0:x0 + cs])
    return clusters, (ncx, ncy, csx, csy)


def min_image(d, box):
    return d - box * np.round(d / box)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gro")
    ap.add_argument("--rc", type=float, default=1.1)
    ap.add_argument("--rlist-outer", type=float, default=1.25)
    ap.add_argument("--rlist-inner", type=float, default=1.15)
    ap.add_argument("--tag", default="")
    ap.add_argument("--cluster-size", type=int, default=8, help="GPU cluster size (8 = CUDA default; 4 = build option)")
    a = ap.parse_args()

    x, box = read_gro(a.gro)
    x = np.mod(x, box)
    n = len(x)
    rho = n / np.prod(box)

    # useful pairs (r < rc) and ideal per-atom half lists
    tree = cKDTree(x, boxsize=box)
    n_rc = len(tree.query_pairs(a.rc, output_type="ndarray"))
    n_rlo = len(tree.query_pairs(a.rlist_outer, output_type="ndarray"))
    n_rli = len(tree.query_pairs(a.rlist_inner, output_type="ndarray"))

    CS = a.cluster_size
    clusters, (ncx, ncy, csx, csy) = gmx_gpu_clusters(x, box, CS)
    nclu = len(clusters)
    # pad to CS with -1 (fillers) as GROMACS does
    cl = -np.ones((nclu, CS), dtype=np.int64)
    for k, c in enumerate(clusters):
        cl[k, :len(c)] = c
    valid = cl >= 0
    # cluster bboxes (unwrapped around first atom to be safe within a column; z sorted so contiguous)
    pos = x[np.where(valid, cl, cl[:, :1])]
    ref = pos[:, :1, :]
    pos = ref + min_image(pos - ref, box)
    lo = np.where(valid[..., None], pos, np.inf).min(axis=1)
    hi = np.where(valid[..., None], pos, -np.inf).max(axis=1)
    cen = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    ext = 2 * half
    maxhd = np.linalg.norm(half, axis=1).max()

    # candidate cluster pairs from centre distance; i<=j (half list incl. self)
    ctree = cKDTree(np.mod(cen, box), boxsize=box)
    cand = ctree.query_pairs(a.rlist_outer + 2 * maxhd + 1e-6, output_type="ndarray")
    cand = np.vstack([cand, np.stack([np.arange(nclu)] * 2, axis=1)])  # self pairs
    i, j = cand[:, 0], cand[:, 1]
    dc = np.abs(min_image(cen[j] - cen[i], box))
    gap = np.maximum(0.0, dc - half[i] - half[j])
    bbd2 = (gap ** 2).sum(axis=1)
    outer = bbd2 < a.rlist_outer ** 2
    n_tiles_outer = int(outer.sum())

    # atom-level min distance per outer tile (for pruning), chunked
    oi, oj = i[outer], j[outer]
    min_d2 = np.empty(len(oi))
    any_rc = np.zeros(len(oi), dtype=bool)
    iset_j_entries = 0
    chunk = 20000
    for s in range(0, len(oi), chunk):
        ii, jj = oi[s:s + chunk], oj[s:s + chunk]
        pi = x[np.where(cl[ii] >= 0, cl[ii], 0)]  # (m,8,3)
        pj = x[np.where(cl[jj] >= 0, cl[jj], 0)]
        d = min_image(pi[:, :, None, :] - pj[:, None, :, :], box)
        d2 = (d ** 2).sum(-1)  # (m,8,8)
        m = (cl[ii] >= 0)[:, :, None] & (cl[jj] >= 0)[:, None, :]
        self_tile = (ii == jj)
        # self tiles: count each pair once (upper triangle) for the useful/ideal counters
        tri = np.triu(np.ones((CS, CS), dtype=bool), 1)
        m = np.where(self_tile[:, None, None], m & tri, m)
        d2 = np.where(m, d2, np.inf)
        min_d2[s:s + chunk] = d2.reshape(len(ii), -1).min(axis=1)
        # ACEMD-style i-set(8) x single j atoms: j atom listed if within rlist_outer of any i in the set
        within = d2 < a.rlist_outer ** 2  # (m, 8i, 8j)
        iset_j_entries += int(within.any(axis=1).sum())
    pruned = min_d2 < a.rlist_inner ** 2
    n_tiles_pruned = int(pruned.sum())

    work = {
        f"gmx_bbox_outer({CS}x{CS},rlist_outer)": CS * CS * n_tiles_outer,
        f"gmx_pruned({CS}x{CS},rlist_inner)": CS * CS * n_tiles_pruned,
        f"iset{CS}_x_j1(rlist_outer)": CS * iset_j_entries,
        "atom_half_list(rlist_outer)": n_rlo,
        "atom_half_list(rlist_inner)": n_rli,
    }
    tag = a.tag or a.gro
    print(f"# {tag}: N={n} box={box.round(4).tolist()} rho={rho:.3f}/nm^3 clusters={nclu}(cs={CS}) "
          f"grid={ncx}x{ncy} cols ({csx:.3f}x{csy:.3f} nm) mean|cluster ext|={ext.mean(axis=0).round(3).tolist()} nm")
    print(f"# rc={a.rc} rlist_outer={a.rlist_outer} rlist_inner={a.rlist_inner} useful pairs(r<rc)={n_rc} "
          f"({2 * n_rc / n:.1f} nbrs/atom full)")
    print("layout\tpair_evals\tevals_per_useful\tuseful_fraction")
    for k, v in work.items():
        print(f"{k}\t{v}\t{v / n_rc:.2f}\t{n_rc / v:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
