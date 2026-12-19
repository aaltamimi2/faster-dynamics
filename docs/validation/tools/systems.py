"""Render measured coordinates as orthographic, shaded bead diagrams."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
from matplotlib import pyplot as plt, colors
from matplotlib.lines import Line2D

from evidence import sample, check, FIG, save
from frames import gro

NAVY = "#112B41"
MUTED = "#425D70"
TEAL = "#00837c"
PURPLE = "#7761c5"
HEAD = "#25c1ae"
GOLD = "#f7b853"
CHARGE = "#ff754e"
CL = "#3386e5"
W = "#a0cef0"
SILVER = "#97b8ca"
BG = "#f0f5f8"
LIGHT = "#96e8d3"
plt.rcParams.update({"font.family":"DejaVu Sans", "text.color": NAVY})
RGB = lambda c: np.array(colors.to_rgb(c), dtype=np.float32)


def unwrap(s, xyz, box):
    """Return intact surfactants in the largest tail-contact component."""
    count, k = (217,11) if s=="B" else (289,15)
    group = xyz[:count*k].reshape(count,k,3)
    group = group - box*np.rint((group-group[:,:1])/box)
    tails = [0,1,2,3] if s=="B" else [0,1,2,3,10,11,12,13]
    points = group[:,tails].reshape(-1,3)
    pairs = sorted(cKDTree(points % box,boxsize=box).query_pairs(.60))
    adj = [{} for _ in group]
    for i,j in pairs:
        a,b = i//len(tails),j//len(tails)
        if a == b:
            continue
        delta = np.rint((points[i]-points[j])/box).astype(int)
        adj[a][b] = delta
        adj[b][a] = -delta
    seen, components = {}, []
    for start in range(count):
        if start in seen:
            continue
        seen[start] = np.zeros(3,dtype=int)
        queue = [start]
        for a in queue:
            for b,delta in adj[a].items():
                image = seen[a]+delta
                if b not in seen:
                    seen[b] = image
                    queue.append(b)
                check(np.array_equal(seen[b],image), "percolating component")
        components.append(sorted(queue))
    ids = max(components,key=len)
    mol = np.array([group[i]+box*seen[i] for i in ids]).reshape(-1,3)
    return mol, ids, k


def bead_colors(s, res, names):
    c = np.full(len(res), PURPLE, dtype="<U7")
    c[res=="W"] = W
    if s == "A":
        c[np.isin(names, ["COH","OH1","AM2","COOH"])] = HEAD
        c[res=="CHOL"] = GOLD
    elif s == "B":
        c[np.char.startswith(names,"E")] = HEAD
        c[names=="P11"] = LIGHT
    elif s == "C":
        c[np.isin(names,["R07","R08","R15","C06","C09"])] = HEAD
        c[np.char.startswith(names,"Q")] = CHARGE
        c[names=="CL"] = CL
    else:
        c[res=="DMS"] = GOLD
        c[np.char.startswith(names,"P")] = HEAD
    return c


def camera(xyz, az, el):
    a,b = np.deg2rad([az,el])
    x,y,z = xyz.T
    v = -np.sin(a)*x + np.cos(a)*y
    return np.array([np.cos(a)*x+np.sin(a)*y, np.sin(b)*v-np.cos(b)*z,
                     -np.cos(b)*v-np.sin(b)*z]).T


def spheres(xyz, palette, radii, span, size, background=BG, transparent=False):
    """CPU z-buffer, two lights and short-range screen-space shading."""
    zoom = size/span
    pos = xyz*zoom
    pos[:,:2] += size/2
    radius = radii*zoom
    depth = np.full((size,size),-100000,dtype=np.float32)
    out = np.full((size,size,3),RGB(background),dtype=np.float32)
    lut = {c:RGB(c) for c in set(palette)}
    for (x,y,z),r,c in zip(pos,radius,palette):
        i0,j0 = max(0,int(y-r)),max(0,int(x-r))
        i1,j1 = min(size,int(y+r)+2),min(size,int(x+r)+2)
        if i0>=i1 or j0>=j1:
            continue
        rows = np.arange(i0,i1,dtype=np.float32)
        cols = np.arange(j0,j1,dtype=np.float32)
        a,b = (cols-x)/r, (rows[:,None]-y)/r
        disc = 1-a*a-b*b
        front = np.sqrt(disc.clip(min=0))
        h = z+r*front
        tile = np.s_[i0:i1,j0:j1]
        show = (disc>0)&(h>depth[tile])
        if not show.any():
            continue
        diffuse = np.maximum(0,-.41*a-.55*b+.73*front)
        shine = np.maximum(0,-.23*a-.30*b+.926*front)**35
        rim = (1-front)**3
        base = (.5 + .55*diffuse)*(.93+.07*front)
        out[tile][show] = (base[show,None]*lut[c]+(.23*shine[show,None]+.12*rim[show,None]))
        depth[tile][show] = h[show]
    mask = depth > -99000
    ao = np.zeros_like(depth)
    for dist in [.09,.23,.45]:
        for angle in np.arange(8)*np.pi/4:
            sh = tuple(np.rint(zoom*dist*np.array([np.cos(angle),np.sin(angle)])).astype(int))
            dz = (np.roll(depth,sh,axis=(0,1))-depth)/zoom
            ao += np.minimum(1,np.maximum(0,dz/(dist+.02)))*np.clip(1-dz/.95,0,1)
    light = np.clip(1.02-ao*.035,.43,1)
    light *= .84+.16*(depth-depth[mask].min())/max(1,np.ptp(depth[mask]))
    out[mask] *= light[mask,None]
    shade = gaussian_filter(mask.astype(np.float32),.075*zoom)
    out[~mask] *= 1-.32*shade[~mask,None]
    if transparent:
        return np.dstack((np.uint8(np.clip(out,0,1)*255+.5),mask.astype(np.uint8)*255))
    return np.uint8(np.clip(out,0,1)*255+.5)


def label(fig,x,y,t,fs=13,c=NAVY,w="normal",align="left"):
    fig.text(x,y,t,fontsize=fs,weight=w,color=c,ha=align,va="center")


def picture(fig, center, cy, width, image, span, scale, back=BG):
    h = width*fig.get_figwidth()/fig.get_figheight()
    ax = fig.add_axes([center-width/2, cy-h/2, width, h])
    ax.imshow(image, interpolation="lanczos", extent=(0,span,0,span))
    ax.axis("off")
    length = scale/span
    x,y=.06,.063
    ax.add_line(Line2D([x,x+length],[y,y],lw=2.5,solid_capstyle="butt",c=NAVY,transform=ax.transAxes))
    ax.text(x+length+.022,y,f"{scale} nm",transform=ax.transAxes,ha="left",va="center",
            fontsize=10,color=NAVY,weight="bold",bbox=dict(fc=back,ec="none",pad=.4))
    return ax


def publish(fig,name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG/name,dpi=170,facecolor="white",pil_kwargs={"compress_level":8})
    plt.close(fig)


def gallery():
    fig = plt.figure(figsize=(13.5,6.02))
    label(fig,.026,.931,"Molecular detail at the final recorded frame",20,w="bold")
    ids_table = []
    for j,s in enumerate("ABC"):
        res,names,xyz,box = gro(sample(s,".gro"))
        palette = bead_colors(s,res,names)
        t = 20 if s=="C" else 100
        center = (.18,.5,.82)[j]
        title = ["A    Skin lipid bilayer","B    Neutral surfactant","C    Ionic surfactant"][j]
        label(fig,center-.154,.835,title,14,w="bold")
        if s=="A":
            mask = res!="W"
            pos = camera(xyz[mask]%box-box/2, 17, 11)
            col = palette[mask]
            r = np.full(len(col),.238)
            span = 10.0
            caption = "288 lipids   /   100 ns"
        else:
            mol, ids, k = unwrap(s, xyz, box)
            print(s, "largest endpoint component",len(ids))
            for i in ids:
                ids_table.append(dict(system=s,ns=t,contact_nm="0.60",molecule_1based=i+1))
            col = np.tile(palette[:k],len(ids))
            pos = camera(mol-mol.mean(0), 25, 18)
            pos -= (pos.max(0)+pos.min(0))/2
            span = np.ceil((np.ptp(pos[:,:2],axis=0).max()+.48)*1.18*10)/10
            r = np.where(col==PURPLE,.246,np.where(col==CHARGE,.267,.197))
            caption = f"{len(ids)} molecules in view   /   {t} ns"
        picture(fig,center,.459,.308,spheres(pos,col,r,span,1300),span,1)
        label(fig,center-.154,.068,caption,12,MUTED)
    publish(fig,"closeups.png")
    save("closeup-selection.csv",ids_table)


if __name__=="__main__":
    gallery()
