"""A perfect engine in single precision, made of the FP64 step: state and forces get rounded after every step. With planted errors it shows what the judge can see."""
from types import SimpleNamespace

import numpy as np

from . import files, forces as fo, noise
from .step import Stepper

f32 = np.float32


class FakeStepper(Stepper):
    """Stepper with the errors that sit in the update. plant: name of the error."""
    plant = None

    def lambdas(self, s, ek):
        if self.plant == "thermostat reads the wrong half step" and self.t_step(s):
            ek = ek * (1.0 + 2e-3)
        if self.plant == "thermostat with the random numbers of the next step":
            seed, self.r.ld_seed = self.r.ld_seed, self.r.ld_seed + 1
            out = super().lambdas(s, ek)
            self.r.ld_seed = seed
            return out
        lam, heat = super().lambdas(s, ek)
        return (lam[::-1].copy(), heat) if self.plant == "factors of two temperature groups swapped" else (lam, heat)

    def constrain(self, x, xu, L):
        if self.lincs is not None:
            keep = self.lincs.iter
            if self.plant == "one LINCS correction less":
                self.lincs.iter -= 1
        m = self.m
        if self.plant == "light hydrogens in SETTLE":
            self.m = m.copy()
            self.m[self.w[:, 1:]] = 1.008
            self.m[self.w[:, 0]] = 15.9994
        xc, vir = super().constrain(x, xu, L)
        self.m = m
        if self.lincs is not None:
            self.lincs.iter = keep
        return xc, vir * (0.999 if self.plant == "constraint virial 0.1 % too small" else 1.0)

    def com_step(self, s):
        return super().com_step(s) and self.plant != "centre of mass keeps moving"

    def mu(self, s, p, V):
        if self.plant == "barostat reads a pressure 1 bar too high":
            p = p + np.eye(3)
        if self.plant == "barostat with one random number for all axes" and self.r.epct == 1:
            g = noise.barostat(s, self.r.ld_seed, 1)[0]
            keep, noise.barostat = noise.barostat, lambda *a: [g, g]
            out = super().mu(s, p, V)
            noise.barostat = keep
            return out
        return super().mu(s, p, V)


def pair_force(S, P, i, j, x, L):
    d = fo.near(x[j] - x[i], L)
    r = np.sqrt((d * d).sum(-1))
    qq = P["fel"] * S["charge"][i] * S["charge"][j]
    b = P["beta"]
    g = qq * (fo.erfc(b * r) / r + 2 * b / np.sqrt(np.pi) * np.exp(-(b * r) ** 2)) / r ** 2
    c6, c12 = S["c6"][S["type"][i], S["type"][j]], S["c12"][S["type"][i], S["type"][j]]
    (A6, B6, _), (A12, B12, _), t = P["d6"], P["d12"], np.maximum(r - P["rsw"], 0.0)
    g = g + (c12 * (12 / r ** 13 + A12 * t ** 2 + B12 * t ** 3) - c6 * (6 / r ** 7 + A6 * t ** 2 + B6 * t ** 3)) / r
    return g[..., None] * d                                                            # force on j; -this on i


def pairs_between(S, x, L, lo, hi, water=False):
    from scipy.spatial import cKDTree
    ix = np.flatnonzero((S["mass"] > 0) & (S["c6"][S["type"], S["type"]] > 0)) if water else np.flatnonzero(S["charge"] != 0)
    if np.ndim(L) == 1:
        y = np.mod(x[ix], L)
        y[y >= L] = 0.0
        pr = ix[cKDTree(y, boxsize=L).query_pairs(hi, output_type="ndarray")]
    else:                                                                              # the atoms of the block, and one of every two opposite images of them
        y = x[ix].copy()
        for k in (2, 1, 0):
            y -= np.floor(y[:, k : k + 1] / L[k, k]) * L[k]
        home, found = cKDTree(y), []
        found.append(home.query_pairs(hi, output_type="ndarray"))
        for k in ((a, b, c) for a in range(-2, 3) for b in range(-1, 2) for c in range(2) if (c, b, a) > (0, 0, 0)):
            z = y + np.array(k) @ L
            near_block = np.flatnonzero(((z > -hi) & (z < np.diag(L) + hi)).all(1))
            if len(near_block):
                m = home.sparse_distance_matrix(cKDTree(z[near_block]), hi, output_type="coo_matrix")
                found.append(np.c_[m.row, near_block[m.col]])
        pr = ix[np.concatenate(found)]
    r = np.linalg.norm(fo.near(x[pr[:, 0]] - x[pr[:, 1]], L), axis=1)
    pr = np.sort(pr[r > lo], axis=1)
    e = S["excl"]
    n = S["n"]
    return pr[~np.isin(pr[:, 0].astype(np.int64) * n + pr[:, 1], e[:, 0].astype(np.int64) * n + e[:, 1])]


def spoil(sys_, r, s, x, L, plant, rng, before):
    """Plants an error into the forces r of step s. before: (x, box) of the step before."""
    S, P = sys_.S, sys_.P
    rc = P["rc"]

    def add(pr, w):
        f = pair_force(S, P, pr[:, 0], pr[:, 1], x, L) * w
        for k in (0, 1):
            for a in range(3):
                part = np.bincount(pr[:, k], weights=(f if k else -f)[:, a], minlength=S["n"])
                r["near"][:, a] += part
                r["coul"][:, a] += part

    def redo(key, fun, **change):
        """Recalculates one bonded term with other parameters or positions."""
        F0, F1, T = np.zeros((S["n"], 3)), np.zeros((S["n"], 3)), {**S, **change.get("S", {})}
        e0, w0 = fun(S, x, L, F0)[0], fun(S, x, L, np.zeros((S["n"], 3)))[-1]
        out = fun(T, change.get("x", x), L, F1)
        for a in ("near", "bonded"):
            r[a] += F1 - F0
        r["E"][key] += out[0] - e0
        r["vir"][key] = r["vir"][key] + out[-1] - w0
    if plant == "one pair lost at 0.8 rc in one step" and s == 13:
        pr = pairs_between(S, x, L, 0.75 * rc, 0.8 * rc, water=True)
        add(pr[:1], -1.0)
    elif plant == "one pair counted twice in one step" and s == 13:
        pr = pairs_between(S, x, L, 0.75 * rc, 0.8 * rc, water=True)
        add(pr[:1], 1.0)
    elif plant == "old list: 5 % of the pairs in the last 2 pm lost at steps 8 and 9 of ten" and s % 10 in (8, 9):
        pr = pairs_between(S, x, L, rc - 0.002, rc)
        add(pr[rng.random(len(pr)) < 0.05], -1.0)
    elif plant == "list without cutoff test: 5 % of the pairs in the first 2 pm beyond it act at steps 8 and 9 of ten" and s % 10 in (8, 9):
        pr = pairs_between(S, x, L, rc, rc + 0.002)
        add(pr[rng.random(len(pr)) < 0.05], 1.0)
    elif plant == "old list: half of the pairs in the last 2 pm lost at steps 8 and 9 of ten" and s % 10 in (8, 9):
        pr = pairs_between(S, x, L, rc - 0.002, rc)
        add(pr[rng.random(len(pr)) < 0.5], -1.0)
    elif plant and "Ewald function of single precision: off by up to " in plant:           # as a fitted polynomial is: its error changes sign every 45 pm
        pr = pairs_between(S, x, L, rc - 0.25, rc)
        d = fo.near(x[pr[:, 1]] - x[pr[:, 0]], L)
        q = np.sqrt((d * d).sum(1))
        f = (float(plant.split("up to ")[1].split()[0]) * np.sin(2 * np.pi * q / 0.09) * P["fel"] * S["charge"][pr[:, 0]] * S["charge"][pr[:, 1]] / q ** 3)[:, None] * d
        for a in range(3):
            part = np.bincount(pr[:, 1], weights=f[:, a], minlength=S["n"]) - np.bincount(pr[:, 0], weights=f[:, a], minlength=S["n"])
            r["near"][:, a] += part
            r["coul"][:, a] += part
    elif plant == "mesh forces 0.01 % too large":
        r["mesh"] = r["mesh"] * 1.0001
    elif plant == "Coulomb constant wrong in the fifth digit":
        r["near"] += 3e-5 * r["coul"]
        r["coul"] = r["coul"] * (1 + 3e-5)
    elif plant == "mesh with the box of the step before":
        q = fo.evaluate(S, x, before[1], P)
        r["mesh"], r["E"]["mesh"], r["vir"]["mesh"] = q["mesh"], q["E"]["mesh"], q["vir"]["mesh"]
    elif plant == "one torsion map read from the neighbour type" and "CMAP" in S:
        p = S["CMAP_p"].copy()
        k = np.flatnonzero(p[:, 0] != (p[:, 0] + 1) % len(S["cmap"]))[0]
        p[k, 0] = (p[k, 0] + 1) % len(S["cmap"])
        redo("cmap", fo.cmap, S={"CMAP_p": p})
    elif plant == "one 1-4 pair missing":
        ix, p = np.delete(S["LJ14"], 7, 0), np.delete(S["LJ14_p"], 7, 0)
        F0, F1 = np.zeros((S["n"], 3)), np.zeros((S["n"], 3))
        a, b = fo.pairs14(S, x, L, P, F0), fo.pairs14({**S, "LJ14": ix, "LJ14_p": p}, x, L, P, F1)
        r["near"] += F1 - F0
        r["E"]["lj14"], r["E"]["coul14"], r["vir"]["14"] = b
    elif plant == "correction of one excluded pair missing":
        i, j = S["excl"][5]
        d = fo.near(x[j] - x[i], L)
        q = np.sqrt((d * d).sum())
        b, qq = P["beta"], P["fel"] * S["charge"][i] * S["charge"][j]
        g = qq * (2 * b / np.sqrt(np.pi) * np.exp(-(b * q) ** 2) - (1 - fo.erfc(b * q)) / q) / q ** 2
        r["near"][j] -= g * d
        r["near"][i] += g * d
    elif plant == "torsions from the positions of the step before in one step" and s == 13:
        redo("proper", lambda T, y, B, F: fo.periodic(T, y, B, F, "PDIHS"), x=before[0])
    elif plant == "virial of the 1-4 pairs missing":
        r["vir"]["14"] = np.zeros((3, 3))
    elif plant and plant.startswith("mesh with a tilt off by "):
        B = L.copy()
        B[2, 0] *= 1.0 + 0.01 * float(plant.split()[-2])
        q = fo.evaluate(S, x, B, P)
        r["mesh"], r["E"]["mesh"], r["vir"]["mesh"] = q["mesh"], q["E"]["mesh"], q["vir"]["mesh"]
    elif plant == "nearest image along x first in one step" and s == 13:
        pr = pairs_between(S, x, L, 0.0, rc)
        d = x[pr[:, 0]] - x[pr[:, 1]]
        for k in (0, 1, 2):
            d = d - np.rint(d[:, k : k + 1] / L[k, k]) * L[k]
        add(pr[np.linalg.norm(d, axis=1) > rc], -1.0)
    elif plant == "tail correction missing in the pressure":
        r["vir"]["tail"] = np.zeros((3, 3))
    elif plant == "references of the restraints don't follow the box":
        redo("posres", fo.restraints, S={"tpr": SimpleNamespace(ir=SimpleNamespace(refcoord_scaling=2, posres_com=S["tpr"].ir.posres_com * fo.edges(S["box"]) / fo.edges(L)))})
    elif plant == "one restraint with the centre of the other group":
        g = S["com"].copy()
        g[S["POSRES"][3, 0]] = 1
        redo("posres", fo.restraints, S={"com": g})
    elif plant == "virial of the restraints from the displacements only":
        q, g = S["tpr"].ir, S["com"][S["POSRES"][:, 0]]
        redo("posres", fo.restraints, S={"tpr": SimpleNamespace(ir=SimpleNamespace(refcoord_scaling=1)), "POSRES_x": S["POSRES_x"] @ np.linalg.inv(fo.rows(L)) + q.posres_com[g]})
    elif plant == "one torsion restraint without its flat part":
        p = S["DIHRES_p"].copy()
        p[np.flatnonzero(p[:, 1] == 20.0)[2], 1] = 0.0
        redo("dihres", fo.dihedral_restraints, S={"DIHRES_p": p})
    elif plant == "energy of the 1-4 pairs 0.1 % too large":
        r["E"]["coul14"] *= 1.001
    return r


def run(sys_, out, nsteps, plant=None, forces=True, every=1, seed=1):
    """Writes out.trr and out.edr of nsteps steps. every: steps between energies (and forces in the file)."""
    S, q, rng = sys_.S, FakeStepper(sys_.S, sys_.P, sys_.step.every, sys_.step.order, sys_.step.iterations), np.random.default_rng(seed)
    q.plant, q.single = plant, plant != "allowed: the barostat's factors in double precision"
    v, L, ek = S["v"].astype(f32), S["box"].astype(f32), None
    x = fo.place_sites(S, S["x"].astype(f32).astype(float), L.astype(float)).astype(f32)
    frames, recs, conserved, before = [], [], 0.0, (x.astype(float), L.astype(float))
    T = S
    if plant == "massless site 0.1 % too far from the oxygen in the forces":
        T = {**S, "VSITE3_p": S["VSITE3_p"] * 1.001}
    for s in range(nsteps + 1):
        y, B = x.astype(float), L.astype(float)
        sx = float(np.spacing(f32(max(B.max(), np.abs(y).max()))))
        moved = y + rng.uniform(-0.5, 0.5, y.shape) * sx                                 # rounding of the positions in the pair forces
        r = fo.evaluate(T, y, B, sys_.P, with_mesh=q.mesh_step(s))
        t = fo.evaluate(T, moved, B, sys_.P, with_mesh=False)
        for k in ("lj", "coul"):
            r["near"] += t[k] - r[k]
            r[k] = t[k]
        r = spoil(sys_, r, s, y, B, plant, rng, before)
        o = q.advance(s, y, v.astype(float), B, ek, r)
        if plant == "one barostat step doesn't scale the velocities" and s == 10:
            o["v"] = o["v"] * o["mu"]
        if plant == "one barostat step leaves the tilt of the box as it was" and s == 10:
            o["L"][np.tril_indices(3, -1)] = B[np.tril_indices(3, -1)]
        if plant == "one water without a kick in one step" and s == 13:
            w = q.w[7]
            o["v"][w], o["x"][w] = v[w] / o["mu"], (y[w] + v[w].astype(float) * q.dt) * o["mu"]
        if plant == "one step too many" and s == 13:
            z = q.advance(s + 1, o["x"], o["v"], o["L"], o["ek"], fo.evaluate(S, o["x"], o["L"], sys_.P, with_mesh=q.mesh_step(s + 1)))
            o = {**o, **{k: z[k] for k in ("x", "v", "L", "ek")}}
        if plant == "mesh kick with weight one in one step" and s == 12:
            o["v"] = o["v"] - r["mesh"] * (q.im * q.dt)[:, None] * (q.every - 1)
        due = s % every == 0
        frames.append({"step": s, "t": s * q.dt, "box": L.copy(), "x": x.copy(), "v": v.copy(), "f": (r["near"] + r["mesh"]).astype(f32) if forces and due else None})
        conserved += -o["heat"] + o["work"]
        if due:
            e = fo.gromacs_terms(r["E"])
            e["Kinetic En."], e["Total Energy"] = o["ekin"], e["Potential"] + o["ekin"]
            e["Conserved En."] = e["Total Energy"] + conserved
            e["Temperature"], e["Pressure"] = 2 * o["ekin"] / (sys_.ndf * fo.BOLTZ), float(np.trace(o["p"]) / 3)
            xi = o["fvir"] + o["cvir"]
            for k, (a, b) in {"XX": (0, 0), "XY": (0, 1), "XZ": (0, 2), "YY": (1, 1), "YZ": (1, 2), "ZZ": (2, 2)}.items():
                e["Vir-" + k], e["Pres-" + k] = xi[a, b], o["p"][a, b]
            recs.append({"step": s, "t": s * q.dt, **e})
        before = (y, B)
        v, L, ek = o["v"].astype(f32), o["L"].astype(f32), o["ek"]
        x = fo.place_sites(S, o["x"].astype(f32).astype(float), L.astype(float)).astype(f32)
    files.write_trr(str(out) + ".trr", frames)
    files.write_edr(str(out) + ".edr", [k for k in recs[0] if k not in ("step", "t")], recs)
