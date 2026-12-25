#!/usr/bin/env python3
"""count_work.py GMX MANIFEST ROOT RUNLOGS OUT.csv [BOX ...]: useful work of one MD step for the benchmark boxes, CPU only.

Counts from the start frame in each .tpr: LJ pairs and charge pairs inside the cutoff (each pair once, without exclusions),
bonded terms, constraints, sites. Cutoff and mesh for the charges are those V77 printed in RUNLOGS/<box>_v77_r0_long/stderr.log.
FLOPs per unit: table of GROMACS itself (src/gromacs/gmxlib/nrnb.cpp), so the result does not depend on our kernels.
Needs numpy and scipy. See inputs/COUNTING_RULES.txt for what counts.
"""
import csv, json, math, os, re, subprocess, sys
import numpy as np
from scipy.spatial import cKDTree

# FLOPs per unit, nrnb.cpp of GROMACS 2026 (names as printed there)
F = {'lj': 33, 'ewald': 61, 'spread_point': 2, 'gather_point': 6, 'weights': 36, 'solve': 64, 'virial': 18, 'update': 31, 'ekin': 27,
     'pcoupl': 6, 'stopcm': 10, 'lincs': 60, 'Bond': 59, 'G96Bond': 44, 'Harmonic Pot.': 59, 'Restraint Pot.': 86, 'Angle': 168, 'G96Angle': 150,
     'Restr. Angles': 168, 'Lin. Angle': 57, 'Proper Dih.': 229, 'Ryckaert-Bell.': 247, 'Restr. Dih.': 200, 'CBT Dih.': 247, 'Fourier Dih.': 247,
     'Improper Dih.': 208, 'Per. Imp. Dih.': 229, 'LJ-14': 90, 'LJC Pairs NB': 90, 'Vir. site 1': 1, 'Vir. site 2': 23, 'Vir. site 2fd': 63,
     'Vir. site 3': 37, 'Vir. site 3fd': 95, 'Vir. site 3fad': 176, 'Vir. site 3out': 87, 'Vir. site 4fdn': 254, 'Vir. site N': 15}
ATOMS = {'Bond': 2, 'G96Bond': 2, 'Harmonic Pot.': 2, 'Restraint Pot.': 2, 'Angle': 3, 'G96Angle': 3, 'Restr. Angles': 3, 'Lin. Angle': 3, 'Constraint': 2,
         'Constr. No Conn.': 2, 'LJ-14': 2, 'LJC Pairs NB': 2, 'Vir. site 1': 2, 'Vir. site 2': 3, 'Vir. site 2fd': 3, 'Vir. site N': 2}


def dump(gmx, tpr):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2')
    p = subprocess.Popen([gmx, '-quiet', 'dump', '-s', tpr], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, universal_newlines=True)
    ir, blocks, mols, x, box, cur, last = {}, [], {}, [], [], None, None
    inx = False
    for l in p.stdout:
        s = l.strip()
        m = re.match(r'([A-Za-z0-9_-]+)\s+=\s+(\S.*)$', s)
        if m and cur is None and m.group(1) not in ('moltype', '#molecules'): ir.setdefault(m.group(1), m.group(2))
        if s.startswith('moltype ') and '=' in s: blocks.append([int(s.split('=')[1].split()[0]), 0])
        elif s.startswith('#molecules'): blocks[-1][1] = int(s.split('=')[1])
        elif re.match(r'moltype \(\d+\):', s): cur = mols.setdefault(int(s[9:s.index(')')]), {'q': [], 'terms': {}, 'excl': []})
        elif cur is not None and re.match(r'atom\[\s*\d+\]=\{type=', s): cur['q'].append(float(re.search(r'\bq=\s*(\S+?),', s).group(1)))
        elif cur is not None and re.match(r'excls\[\d+\]\[', s):
            i = int(s[6:s.index(']')]); cur['excl'] += [(i, int(j)) for j in re.findall(r'\d+', s[s.index('{') + 1:]) if int(j) > i]
        elif cur is not None and s.endswith(':') and not s.startswith(('atom', 'cgs', 'excls', 'iatoms')): last = s[:-1]
        elif cur is not None and s.startswith('nr:') and last:
            n = int(s[3:]); last_, last = last, None
            if n: cur['terms'][last_] = n
        elif s.startswith('grp['): cur = None
        elif re.match(r'box\[\s*\d\]=\{', s): cur = None; box.append([float(v) for v in re.findall(r'-?\d+\.\d+e[+-]\d+', s)])
        elif s.startswith('x ('): inx = True
        elif s.startswith('v ('): inx = False
        elif inx and s.startswith('x['): x.append([float(v) for v in re.findall(r'-?\d+\.\d+e[+-]\d+', s)])
    if p.wait(): sys.exit('gmx dump failed for ' + tpr)
    return ir, blocks, mols, np.array(x), np.array(box)


def pairs(x, box, rc):
    """number of pairs (each once) closer than rc in a rectangular periodic box"""
    assert 2 * rc < box.min(), 'cutoff over half the box'
    t = cKDTree(np.mod(x, box) % box, boxsize=box)
    return (int(t.count_neighbors(t, rc)) - len(x)) // 2


def count(gmx, box_id, tpr, dt, runlog):
    ir, blocks, mols, x, B = dump(gmx, tpr)
    B = B[:3]; assert np.abs(B - np.diag(np.diag(B))).max() < 1e-6, 'box not rectangular'
    L = np.diag(B); N = len(x); q = []; terms = {}; excl = []; o = 0
    for t, n in blocks:
        m = mols[t]; k = len(m['q'])
        for name, nr in m['terms'].items(): terms[name] = terms.get(name, 0) + nr * n
        if m['excl']:
            e = np.array(m['excl']); excl.append((e[None] + (o + k * np.arange(n))[:, None, None]).reshape(-1, 2))
        q.append(np.tile(m['q'], n)); o += k * n
    q = np.concatenate(q); assert len(q) == N, (len(q), N)
    excl = np.concatenate(excl) if excl else np.zeros((0, 2), int)
    d = x[excl[:, 0]] - x[excl[:, 1]]; d -= L * np.round(d / L); de = np.sqrt((d ** 2).sum(1))
    rc = float(ir['rvdw']); lj = pairs(x, L, rc) - int((de < rc).sum())
    txt = open(runlog, errors='replace').read(); g = re.search(r'GMX5X_CHARGE .*', txt).group(0); path = re.search(r'GMX5X_PATH .*', txt).group(0)
    tier = re.search(r'tier=(\w+)', path).group(1); mesh = [int(v) for v in re.search(r'grid=(\d+,\d+,\d+)', g).group(1).split(',')]
    order = int(re.search(r'order=(\d+)', path).group(1)); rq = float(re.search(r'rcElec=([0-9.]+)', g).group(1)); kh = int(re.search(r'k_half=(\d+)', g).group(1))
    c = np.nonzero(q)[0]; M = len(c); nst = {k: int(ir[k]) for k in ('nsttcouple', 'nstpcouple', 'nstcalcenergy', 'nstcomm')}
    npt = ir['pcoupl'].lower() not in ('no', 'false'); vir = 1 / nst['nstpcouple'] if npt else 1 / nst['nstcalcenergy']; kin = 1 / min(nst['nsttcouple'], nst['nstpcouple'] if npt else 10 ** 9)
    rows = []
    add = lambda item, units, flops, bytes_=0, stages=0, note='': rows.append([box_id, item, round(units, 3), round(flops, 3), round(bytes_), stages, note])
    add('lj_rf_pairs', lj, F['lj'], 0, 1, 'r < %g nm, %d exclusions left out' % (rc, len(excl)))
    if M:
        qe = np.isin(excl, c).all(1) & (de < rq); qq = pairs(x[c], L, min(rq, L.min() / 2 * 0.999999))
        add('charge_pairs', qq - int(qe.sum()), F['ewald'], 0, 0, 'r < %g nm, %d charges' % (rq, M))
    if tier == 'spme':
        n = mesh[0] * mesh[1] * mesh[2]; half = mesh[0] * mesh[1] * (mesh[2] // 2 + 1)
        add('mesh_charges', M, 3 * F['weights'] * order / 3 + (F['spread_point'] + F['gather_point']) * order ** 3, 0, 0, 'order %d' % order)
        add('mesh_transforms', 1, 2 * 2.5 * n * math.log2(n), 4 * 8 * half, 3, 'mesh %dx%dx%d, 2.5 N log2 N each way; half mesh written and read twice' % tuple(mesh))
        add('mesh_solve', half, 4, 0, 0, 'complex times stored real factor; virial part left out')
    if tier == 'direct':
        add('direct_ewald', M * kh, 2 * 8 + 6, kh * 16, 2, '%d charges x %d waves: phase recurrence, sum, force' % (M, kh))
    for name, nr in sorted(terms.items()):
        a = ATOMS.get(name, 4)
        if name == 'Vir. site N': a = 2
        if name == 'SETTLE': continue
        n = nr / (1 + a)
        if name in ('Constraint', 'Constr. No Conn.'):
            nl = int(ir.get('lincs-iter', 2)); no = int(ir.get('lincs-order', 4)); add('constraints', n, F['lincs'] * (1 + nl) + 8 * no * (1 + nl), 0, 0, 'LINCS order %d, %d iterations' % (no, nl))
        elif name in F: add('bonded: ' + name, n, F[name])
        elif name not in ('Position Rest.',): add('bonded: ' + name, n, 0, 0, 0, 'NO FLOP VALUE')
    add('update', N, F['update'], 52 * N, 0, 'positions and velocities 12 B each, read and written, 4 B type and charge read')
    add('virial, kinetic energy, coupling', N, vir * F['virial'] + kin * F['ekin'] + (vir * F['pcoupl'] if npt else 0) + F['stopcm'] / nst['nstcomm'], 0, 0,
        'virial on 1 of %d steps, kinetic energy on 1 of %d' % (round(1 / vir), round(1 / kin)))
    tot = sum(r[2] * r[3] for r in rows)
    print('%-22s N %6d, M %5d, box %s, tier %s, LJ pairs/bead %.2f, useful %.1f MFLOP, %.2f MB, stages %d' % (
        box_id, N, M, 'x'.join('%.1f' % v for v in L), tier, lj / N, tot / 1e6, sum(r[4] for r in rows) / 1e6, max(r[5] for r in rows)), flush=True)
    return rows


def main():
    gmx, manifest, root, logs, out = sys.argv[1:6]; only = sys.argv[6:]
    rows = []
    for s in json.load(open(manifest))['systems']:
        if only and s['id'] not in only: continue
        c = s.get('tpr_candidates') or [v for k, v in s.items() if 'tpr' in k][0]
        tpr = next(os.path.join(root, t) for t in ([c] if isinstance(c, str) else c) if os.path.isfile(os.path.join(root, t)))
        rows += count(gmx, s['id'], tpr, s['dt_ps'], os.path.join(logs, s['id'] + '_v77_r0_long', 'stderr.log'))
    with open(out, 'w', newline='') as f:
        w = csv.writer(f); w.writerow('system item units_per_step flops_per_unit bytes_per_step stages note'.split()); w.writerows(rows)


main()
