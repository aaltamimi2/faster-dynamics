"""Shape of a POPC bilayer from single frames: area per lipid, thickness, order of the two tails, density along the normal. The bilayer lies in the xy plane.
The same code evaluates the engine's trajectory and the public stock run (doi 10.5281/zenodo.6342104)."""
import re
import numpy as np

BINS = np.linspace(-4.0, 4.0, 81)                                          # nm from the middle of the bilayer


class Popc:
    def __init__(self, S, per=134, n=200):
        """S: tpr.flatten(...)"""
        name = np.array(S["atomname"][:per]); at = lambda q: int(np.flatnonzero(name == q)[0]); self.first = per * np.arange(n); self.n = n; self.S = S
        self.P = self.first + at("P"); self.end = np.concatenate([self.first + at("C218"), self.first + at("C316")])
        h = {}                                                             # carbon -> its hydrogens, from the constraints
        for i, j in S["CONSTR"][S["CONSTR"].max(1) < per]:
            c, q = (i, j) if S["mass"][i] > 5 else (j, i); h.setdefault(int(c), []).append(int(q))
        self.tail = {}
        for t, chain in (("2", "oleoyl"), ("3", "palmitoyl")):
            for k in range(2, 19 if t == "2" else 17): self.tail[f"{chain} {k}"] = (at(f"C{t}{k}"), h[at(f"C{t}{k}")])
        q = np.flatnonzero(np.array([r.startswith("TIP") for r in S["resname"]]) & (S["mass"] > 10)); self.water = q; self.carbon = np.concatenate([self.first + c for c, _ in self.tail.values()])

    def frame(self, x, L):
        x = x.astype(float); w = np.exp(2j * np.pi * x[self.end, 2] / L[2]).mean(); mid = np.angle(w) / (2 * np.pi) * L[2]
        rel = lambda a: (x[a, 2] - mid + L[2] / 2) % L[2] - L[2] / 2
        p = rel(self.P); up = p > 0; row = {"area": 2 * L[0] * L[1] / self.n, "thickness": p[up].mean() - p[~up].mean(), "upper": int(up.sum())}; order = []
        for c, hs in self.tail.values():
            s = 0.0
            for k in hs:
                d = x[self.first + k] - x[self.first + c]; d -= L * np.round(d / L); s += np.mean(1.5 * d[:, 2] ** 2 / (d ** 2).sum(1) - 0.5)
            order.append(-s / len(hs))
        vol = L[0] * L[1] * np.diff(BINS)[0]; row["order"] = np.array(order); row["density"] = np.array([np.histogram(rel(a), BINS)[0] / vol for a in (self.water, self.carbon, self.P)]); return row

    def many(self, frames):
        r = [self.frame(x, L) for x, L in frames]; return {"area": np.array([q["area"] for q in r]), "thickness": np.array([q["thickness"] for q in r]), "upper": [q["upper"] for q in r],
                                                           "order": np.array([q["order"] for q in r]), "density": np.array([q["density"] for q in r]), "names": list(self.tail)}
