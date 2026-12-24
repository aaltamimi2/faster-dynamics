"""ORION's reference systems (tests/aa_v3_fp64_oracle.py, checked against double precision GROMACS) as input of aa_v3_pme_test.

write FOLDER OUT      writes SYSTEM for the test and prints its arguments: sites waters solute box mesh
cmp FOLDER RESULT     compares the mesh forces, energy and virial with those of the reference"""
import json, sys
import numpy as np

mode, folder, name = sys.argv[1:]
terms, ref = (json.load(open(f"{folder}/{f}.json")) for f in ("terms", "reference"))
par, box = ref["params"], np.array(ref["box"])
x, q = np.fromfile(folder + "/x.f64").reshape(-1, 3), np.array(terms["charge"])
o, four = np.array([int(s[0]) for s in terms["settle"]]), len(terms["vsite"]) > 0
a = terms["vsite"][0][4] if four else 0.0
for k in (1, 2):
    x[o + k] -= box * np.round((x[o + k] - x[o]) / box)  # the engine keeps waters whole, the file wraps every atom
other = np.ones(len(q), bool)
for k in range(4 if four else 3):
    other[o + k] = False
solute = np.flatnonzero(other)

if mode == "write":
    def four_floats(i, w=0.0):
        return np.c_[x[i], np.broadcast_to(w, len(i))].astype("<f4").tobytes()
    with open(name, "wb") as out:
        out.write(np.array([par["beta"], a, q[o[0] + (3 if four else 0)], q[o[0] + 1], 138.935458], "<f4").tobytes())
        out.write(four_floats(o) + four_floats(o + 1) + four_floats(o + 2) + four_floats(solute, q[solute]))
    print(4 if four else 3, len(o), len(solute), *ref["box"], *par["grid"])
    sys.exit()

data = open(name, "rb").read()
got = np.frombuffer(data, "<f4", -1, 112).reshape(-1, 4)[3 * len(o) + len(solute):, :3].astype(float)
energy, virial = np.frombuffer(data, "<f8", 1, 56)[0], np.frombuffer(data, "<f8", 6, 64)
f = np.fromfile(folder + "/f_mesh.f64").reshape(-1, 3)
if four and np.abs(f[o + 3]).max() > 0:  # forces still on the M sites
    m = f[o + 3].copy()
    f[o] += (1 - 2 * a) * m
    f[o + 1] += a * m
    f[o + 2] += a * m
want = np.r_[f[o], f[o + 1], f[o + 2], f[solute]]
e_want, v_want = ref["energy_parts"]["mesh"], np.array(ref["virial"]["mesh"])
v_want[:3] += ref["energy_parts"]["background"] / box.prod()  # the background of a net charge belongs to the pair forces
rms = np.sqrt((want ** 2).mean())
force, energy_off = np.sqrt(((got - want) ** 2).mean()) / rms, abs(energy / e_want - 1)
virial_off = np.abs(virial - v_want).max() / np.abs(v_want).max()
good = force < 1e-5 and energy_off < 1e-6 and virial_off < 5e-6
print(f"{'ok  ' if good else 'FAIL'} {folder.rstrip('/').split('/')[-1]:5s} forces {force:.1e} (rms)  energy {energy_off:.1e} of {e_want:.3f}  virial {virial_off:.1e}")
sys.exit(not good)
