"""FP64 one-step constraint solver for V73 pressure checks (section 8.11.2 gate c). Written independently of the engine.
State: x(t), v(t-dt/2) of a leap-frog step without velocity scaling at t. All constraints are solved to machine precision
along the bond directions at time t (the SHAKE equations that LINCS approximates)."""
import numpy as np


def components(pairs):
    """Connected constraint components as lists of constraint indices, in first-atom order."""
    parent = {}
    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for i, j in pairs:
        parent.setdefault(int(i), int(i)); parent.setdefault(int(j), int(j))
        a, b = root(int(i)), root(int(j))
        if a != b:
            parent[max(a, b)] = min(a, b)
    out = {}
    for c, (i, _j) in enumerate(pairs):
        out.setdefault(root(int(i)), []).append(c)
    return [out[k] for k in sorted(out)]


def solve(pairs, d, x, xp, invm, box, tol=1e-14, maxit=50):
    """Lagrange displacements: returns (dx, lam, r0, info). dx_i = invm_i * sum_c s_ic lam_c u_c, u_c = r0_c/|r0_c|."""
    L = np.diag(box); mi = lambda r: r - L * np.rint(r / L)
    pairs = np.asarray(pairs, np.int64); d = np.asarray(d, float)
    r0 = mi(x[pairs[:, 0]] - x[pairs[:, 1]]); u = r0 / np.linalg.norm(r0, axis=1)[:, None]
    lam = np.zeros(len(d)); dx = np.zeros_like(xp); groups = {}
    for comp in components(pairs):
        atoms = sorted({int(a) for c in comp for a in pairs[c]}); loc = {a: k for k, a in enumerate(atoms)}
        sig = (len(atoms), tuple((loc[int(pairs[c][0])], loc[int(pairs[c][1])]) for c in comp))
        groups.setdefault(sig, []).append((atoms, comp))
    worst, its = 0.0, 0
    for (na, lp), rows in groups.items():
        at = np.array([r[0] for r in rows]); cs = np.array([r[1] for r in rows]); lp = np.array(lp); nc = len(lp)
        s = np.zeros((nc, na)); s[np.arange(nc), lp[:, 0]] = 1.0; s[np.arange(nc), lp[:, 1]] = -1.0
        im = invm[at]; U = u[cs]; D = d[cs]; X = xp[at]
        rp = mi(X[:, lp[:, 0]] - X[:, lp[:, 1]])
        # W[c,e] = sum_i s_ci invm_i s_ei : coupling of constraint e's force into bond c
        W = np.einsum("ci,ni,ei->nce", s, im, s); l = np.zeros(D.shape)
        for it in range(maxit):
            r = rp + np.einsum("nce,ne,nek->nck", W, l, U)
            g = np.einsum("nck,nck->nc", r, r) - D * D; dev = float(np.max(np.abs(g) / (D * D)))
            if dev <= tol: break
            J = 2.0 * np.einsum("nck,nek->nce", r, U) * W
            l = l - np.linalg.solve(J, g[..., None])[..., 0]
        else:
            raise ArithmeticError(f"constraint solver did not converge: relative deviation {dev:.3g} after {maxit} iterations")
        its = max(its, it); worst = max(worst, dev); lam[cs] = l
        dx[at] = im[..., None] * np.einsum("ci,nc,nck->nik", s, l, U)
    return dx, lam, r0, {"iterations": its, "max_rel_dev": worst, "components": sum(len(v) for v in groups.values()), "shapes": len(groups)}


def pressure(o, sysm, x, v, F, vir_force, box, dt):
    """Average kinetic energy, constraint virial and pressure at x(t), from v(t-dt/2) and the exact constrained v(t+dt/2)."""
    m = sysm.mass; real = m > 0; invm = np.where(real, 1.0 / np.where(real, m, 1.0), 0.0)
    vn = v + dt * F * invm[:, None]; vir_c = np.zeros((3, 3)); info = {"n_constraints": 0}
    if "CONSTR" in sysm.terms:
        pr, d = sysm.terms["CONSTR"]["atoms"], sysm.terms["CONSTR"]["p"][:, 0]
        o.require(bool(np.all(real[pr])), "constraint on a massless site")
        dx, lam, r0, info = solve(pr, d, x, x + dt * vn, invm, box); vn = vn + dx / dt; info["n_constraints"] = len(d)
        u = r0 / np.linalg.norm(r0, axis=1)[:, None]
        vir_c = -0.5 * np.einsum("c,ca,cb->ab", lam / dt ** 2, r0, u)
        info["start_rel_dev"] = float(np.max(np.abs(np.linalg.norm(r0, axis=1) / d - 1)))
    kin = 0.25 * float(np.sum(m[:, None] * (v * v * real[:, None] + vn * vn * real[:, None])))
    V = float(np.linalg.det(box)); tot = np.asarray(vir_force) + vir_c
    return {"kinetic": kin, "vir_constr": vir_c, "vir_total": tot, "P": 2 * o.PRESFAC * (kin - np.trace(tot)) / (3 * V),
            "P_without_constraints": 2 * o.PRESFAC * (kin - np.trace(np.asarray(vir_force))) / (3 * V), "volume": V, "info": info}
