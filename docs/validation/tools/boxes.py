"""Whole periodic cells from the public GRO snapshots and matched XTCs."""
from itertools import product
import hashlib
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from matplotlib import pyplot as plt
from matplotlib.patches import Polygon
from evidence import sample, save, check
from frames import frames, gro
from systems import bead_colors, camera, label, publish, spheres, NAVY, TEAL, MUTED, CL

TITLES = ["A    Skin lipid bilayer", "B    Neutral surfactant", "C    Ionic surfactant"]
ANGLES = [(21,-11), (26,-18), (28,-17)]


def origin(s, res, xyz, box):
    # A single translation per system. Place faces in the widest gap in
    # projected endpoint surfactant coordinates. All particles are retained.
    if s=="A":
        return np.zeros(3)
    solute = xyz[res=="SUR"] % box
    p = []
    for j,L in enumerate(box):
        a = np.sort(solute[:,j])
        gaps = np.diff(np.r_[a,a[0]+L])
        p.append((a[gaps.argmax()]+gaps.max()/2)%L/L)
    return np.array(p)


def water_layer(xy, span, size, ra):
    # Accumulate every projected water site, then smooth to a small glyph.
    counts = np.histogram2d(xy[:,1], xy[:,0], bins=size, range=[[-span/2,span/2]]*2)[0]
    width = ra*size/span
    density = gaussian_filter(counts,width)*(2*np.pi*width**2)
    a = np.zeros((size,size,4),dtype=np.uint8)
    a[:,:,:3] = [52,139,196]
    a[:,:,3] = 255*(1-np.exp(-(.41 if len(xy)<5000 else .18)*density))
    return a


def cell(fig,center,y,width,s,xyz,box,pal,res,frac,angles,show_water,scale=1):
    h = width*fig.get_figwidth()/fig.get_figheight()
    ax = fig.add_axes([center-width/2,y-h/2,width,h])
    ax.axis("off")
    # Coordinate units are nm. Project exactly the eight cell corners.
    corners = np.array(list(product([0,1],repeat=3)))
    wire = camera((corners-.5)*box,*angles)
    span = max(np.ptp(wire[:,:2],axis=0))*1.096
    for dim in range(3):
        face = wire[corners[:,dim]==int(wire[corners[:,dim]==1,2].mean()<0)]
        ax.add_patch(Polygon(face[[0,1,3,2],:2],fc=["#e7f2f8","#e0edf5","#eff7fb"][dim],lw=0))
    far = np.argmin(wire[:,2])
    for i,p in enumerate(corners):
        for j,q in enumerate(corners[:i]):
            if sum(p!=q)!=1:
                continue
            back = far in (i,j)
            ax.plot(wire[[i,j],0],wire[[i,j],1],c="#6d8ea7" if back else "#244965",
                    lw=(.78 if back else 1.12)*scale,ls=(0,(4,3)) if back else "-",
                    zorder=2 if back else 5,solid_capstyle="round")
    proj = camera(((xyz-frac*box)%box)-box/2,*angles)
    extent = (-span/2,span/2,span/2,-span/2)
    sites = res[:len(proj)]
    if show_water:
        water = water_layer(proj[sites=="W"],span,900,.060 if s=="A" else .046)
        ax.imshow(water,extent=extent,zorder=1,interpolation="lanczos")
    active = sites!="W"
    if not active.any():
        ax.set(xlim=extent[:2],ylim=extent[2:])
        return
    c = pal[:len(proj)][active]
    r = np.where(c==CL,.16,.241)
    image = spheres(proj[active],c,r,span,1120 if show_water else 790,transparent=True)
    ax.imshow(image,extent=extent,zorder=3,interpolation="lanczos")
    ax.set(xlim=extent[:2],ylim=extent[2:])


def panels():
    hero = plt.figure(figsize=(14,6.25))
    label(hero,.026,.934,"Martini 3 systems in their full periodic cells",20,w="bold")
    label(hero,.026,.862,"Final recorded structures   /   water in light blue   /   box lengths in nm",12,MUTED)
    detail = plt.figure(figsize=(12,13.4))
    label(detail,.033,.965,"Inside the simulation cell",22,w="bold")
    label(detail,.033,.929,"Full periodic cells from the trajectories   /   water hidden   /   fixed viewing angle within each row",12,MUTED)
    records = []
    for j,s in enumerate("ABC"):
        res,names,xyz,box = gro(sample(s,".gro"))
        frac = origin(s,res,xyz,box)
        records.append(dict(system=s, **{f"origin_{d}_fraction":f"{x:.8f}" for d,x in zip("xyz",frac)},
                            azimuth_deg=ANGLES[j][0],elevation_deg=ANGLES[j][1]))
        pal = bead_colors(s,res,names)
        t = 20 if s=="C" else 100
        mid = (.18,.50,.82)[j]
        label(hero,mid,.768,TITLES[j],14,w="bold",align="center")
        cell(hero,mid,.440,.281,s,xyz,box,pal,res,frac,ANGLES[j],True)
        dims = " × ".join(f"{v:.2f}" for v in box) if s=="A" else f"{box[0]:.2f} nm cube"
        label(hero,mid,.111,f"{len(xyz):,} beads   /   {t} ns",12,w="bold",align="center")
        label(hero,mid,.054,dims if s!="A" else dims+" nm",11,MUTED,align="center")
        y = .790-j*.286
        label(detail,.032,y+.103,["A    Bilayer","B    Neutral","C    Ionic"][j],15,w="bold")
        label(detail,.032,y+.073,["V71.3   /   P4","V71.3   /   P10","C04-D"][j],11,TEAL,"bold")
        for k,text in enumerate([["5,259 beads","96 ceramides","96 cholesterol","96 fatty acids"],["67,566 beads","217 SURF1268","Neutral chains"],["90,483 beads","289 SURF762","578 chloride ions"]][j]):
            label(detail,.032,y+.025-.022*k,text,11,MUTED)
        for l,(time,(coord,L)) in enumerate(frames(s,[0,t/2,t]).items()):
            cx = .353+l*.248
            cell(detail,cx,y,.241,s,coord,L,pal,res,frac,ANGLES[j],False,.85)
            label(detail,cx,y-.126,f"{time:g} ns",12,w="bold",align="center")
    label(detail,.035,.037,"Each row uses the same fractional origin throughout. Opposite faces are periodic neighbors.",11,MUTED)
    publish(hero,"systems.png")
    publish(detail,"timepoints.png")
    save("views.csv",records)


def packings(folder):
    fig = plt.figure(figsize=(14,6.25))
    label(fig,.026,.93,"Initial periodic cells before equilibration",20,w="bold")
    label(fig,.026,.862,"Seed 317101   /   water in light blue   /   DMSO in gold   /   Y8 in teal and purple",12,MUTED)
    digests = ["a8a94e9a63e9d95fef1b2d1ee73fbaac816765ec67c46a0c7f5aaea0f50ed303",
               "25bcfbf3e13ac00ab917e1a1c254e634565b4e91c8d45098eb6367ad777d089d",
               "46a5f0be8756e0256860bb8d4411d4b3f0350f0fb461544ebea0f8ad530da4a8"]
    for j,s in enumerate(("W32768","M","Y")):
        path = Path(folder)/s/"seed_317101/init.gro"
        check(hashlib.sha256(path.read_bytes()).hexdigest()==digests[j],"packing digest")
        res,names,xyz,box = gro(path)
        pal = bead_colors(s,res,names)

        mid = (.18,.50,.82)[j]
        label(fig,mid,.768,["W    Martini water","M    DMSO in water","Y    Branched amphiphile"][j],14,w="bold",align="center")
        cell(fig,mid,.44,.281,s,xyz,box,pal,res,np.zeros(3),(22,-15),True)
        label(fig,mid,.111,f"{len(xyz):,} beads",12,w="bold",align="center")
        label(fig,mid,.054,f"{box[0]:.2f} nm cube",11,MUTED,align="center")
    publish(fig,"fixtures.png")


if __name__=="__main__":
    panels()
    if len(sys.argv)==2:
        packings(sys.argv[1])
