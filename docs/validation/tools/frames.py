"""Extract selected molecular frames from the three public 1995-format XTCs.

This intentionally small decoder only handles the coordinate ranges, precision,
and orthorhombic cells in this release. The endpoint is tested against the GRO
in file order. For general trajectory work use an established XTC reader.
"""
import math
import struct
import numpy as np
from evidence import sample, check

# Standard XTC small-difference radices, indexed by the bit width of a triplet.
RADIX = [0]*9 + [8,10,12,16,20,25,32,40,50,64,80,101,128,161,203,256,322,
                 406,512,645,812,1024,1290,1625,2048,2580,3250,4096,5160,6501,8192]


def gro(path):
    lines = path.read_text().splitlines()
    atoms = lines[2:-1]
    check(len(atoms) == int(lines[1]), "GRO size")
    return (np.array([a[5:10].strip() for a in atoms]),
            np.array([a[10:15].strip() for a in atoms]),
            np.array([[float(a[k:k+8]) for k in (20, 28, 36)] for a in atoms]),
            np.fromstring(lines[-1], sep=" "))


def unpack(data, n, minimum, maximum, idx):
    widths = [b-a+1 for a,b in zip(minimum,maximum)]
    check(max(widths) < 2**24, "large-range XTC")
    wide = math.prod(widths).bit_length()
    cursor = 0
    def take(bits):
        nonlocal cursor
        start = cursor//8
        cursor += bits
        end = (cursor+7)//8
        return (int.from_bytes(data[start:end], "big") >> (end*8-cursor)) & ((1 << bits)-1)
    def triple(bits, rad):
        value = sum(take(min(8,bits-j)) << j for j in range(0,bits,8))
        value, z = divmod(value,rad[2])
        x, y = divmod(value,rad[1])
        return x,y,z
    coords, run = [], 0
    while len(coords) < n:
        start = len(coords)
        base = tuple(u+v for u,v in zip(minimum, triple(wide, widths)))
        coords.append(base)
        adjust = 0
        if take(1):
            run, delta = divmod(take(5), 3)
            adjust = delta-1
        for _ in range(run):
            r = RADIX[idx]
            diff = triple(idx, (r,r,r))
            base = tuple(u+v-r//2 for u,v in zip(base,diff))
            coords.append(base)
        if run:
            coords[start], coords[start+1] = coords[start+1], coords[start]
        idx += adjust
    check(len(coords)==n and (cursor+7)//8 == len(data), "XTC bitstream")
    a = np.array(coords)
    check(tuple(a.min(0))==minimum and tuple(a.max(0))==maximum, "XTC coordinate bounds")
    return a


def frames(s, times):
    data = sample(s, ".xtc").read_bytes()
    p = 0
    selected = {}
    while p < len(data):
        magic, n, step, t, *rest = struct.unpack_from(">iiif9fif8i", data, p)
        box = np.asarray(rest[:9]).reshape(3,3)
        count, precision, *ranges, idx, size = rest[9:]
        check(magic==1995 and count==n and precision==1000 and (box == np.diag(box.diagonal())).all(),
              "XTC format")
        if t/1000 in times:
            xyz = unpack(data[p+92:p+92+size], n, tuple(ranges[:3]), tuple(ranges[3:]), idx)
            selected[t/1000] = (xyz/precision, box.diagonal())
        p += 92 + 4*((size+3)//4)
    check(set(selected)==set(times) and t/1000 in selected, "include endpoint")
    _, _, gro_xyz, gro_box = gro(sample(s, ".gro" if s=="A" else "_nonwater.gro"))
    xyz, box = selected[t/1000]
    check(abs(gro_box-box).max() < 1e-5 and abs(gro_xyz-xyz-box*np.rint((gro_xyz-xyz)/box)).max() < .00101, "GRO/XTC agreement")
    return selected


if __name__ == "__main__":
    for s in "ABC":
        last = 20 if s=="C" else 100
        print(s, list(frames(s, [0, last*.5, last])))

