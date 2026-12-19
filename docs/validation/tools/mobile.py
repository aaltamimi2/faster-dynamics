"""Narrow layouts for the same five landing-page figures."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from boxes import origin, cell, TITLES, ANGLES
from systems import bead_colors
from frames import gro
from evidence import sample, SYSTEMS, edr, rate_rows, GPU, ORDER
from tables import control
from charts import txt, box, saveplot, TEAL, BLUE, BODY, INK, LINE, RED, VIOLET


def portraits():
    f = plt.figure(figsize=(5.8,14.0))
    for i,s in enumerate("ABC"):
        res, names, xyz, L = gro(sample(s,".gro"))
        off = origin(s,res,xyz,L)
        y = .835-i*.332
        txt(f,.5,y+.137,TITLES[i],15,INK,True,"center")
        cell(f,.5,y,.566,s,xyz,L,bead_colors(s,res,names),res,off,ANGLES[i],True)
        dim = "6.97 × 6.97 × 11.15 nm" if i==0 else f"{L[0]:.2f} nm cube"
        txt(f,.5,y-.137,f"{len(xyz):,} beads   /   {20 if s=='C' else 100} ns   /   {dim}",11.6,BODY,False,"center")
    saveplot(f,"systems-narrow")


def medians():
    f = plt.figure(figsize=(5.9,6.6))
    rates = {(r["host"],r["system"]):float(r["median_us_day"]) for r in rate_rows()}
    txt(f,.05,.925,"Single-GPU throughput",18,INK,True)
    txt(f,.05,.855,"V71.3    /    median µs per day    /    six trials",12,BODY)
    for i,s in enumerate(("A","B","W","M","Y")):
        txt(f,.275+i*.154,.742,s,13,INK,True,"center")
    for j,(h,name) in enumerate(GPU.items()):
        y = .62-j*.129
        txt(f,.04,y,["3090","4090","H100*","5090"][j],12,INK,True)
        for i,s in enumerate(ORDER):
            val = rates.get((h,s))
            x = .275+i*.154
            txt(f,x,y, f"{val:.2f}" if val else "—",11.7,INK,True,"center")
            if val:
                box(f,x-.066,y-.045,.132,.014,"#e4eff2")
                box(f,x-.066,y-.045,.132*val/150,.014,TEAL)
    txt(f,.04,.118,"A bilayer    B neutral    W water    M DMSO    Y branched",10.2,BODY)
    txt(f,.04,.052,"* NVL per report. Dashes mark unscheduled cells.",10.2,BODY)
    saveplot(f,"throughput-narrow")


def flow():
    f = plt.figure(figsize=(5.8,7.8))
    txt(f,.06,.936,"One interval on the GPU",17,INK,True)
    txt(f,.06,.874,"25 steps on A   /   50 steps on B",12,BODY)
    steps = [("Host","Verify inputs and schedule"),
             ("GPU","Build and prune neighbor lists"),
             ("GPU","Compute pair and bonded forces"),
             ("GPU","Integrate and apply coupling"),
             ("GPU","Reuse state and buffer samples"),
             ("Host","Write files when scheduled")]
    for i,(name,description) in enumerate(steps):
        y = .756-.116*i
        host = name=="Host"
        box(f,.055,y-.049,.89,.10,"#eef2f7" if host else "#e5f5f1")
        txt(f,.078,y,name,12,BLUE if host else TEAL,True)
        txt(f,.25,y,description,12.1,INK)
    txt(f,.06,.056,"The GPU repeats the step using device state.",11,BODY)
    saveplot(f,"engine-narrow")


def energy():
    f = plt.figure(figsize=(6.35,10.3))
    txt(f,.05,.958,"Energy change per bead",17,INK,True)
    txt(f,.05,.912,"kJ mol⁻¹    /    slopes per ns    /    individual scales",11,BODY)
    for i,s in enumerate("ABC"):
        d=edr(sample(s,".edr"))
        t=d["t"]
        y0=.860-i*.275
        txt(f,.05,y0,TITLES[i]+"    /    "+SYSTEMS[s][0],13.5,INK,True)
        for j,name in enumerate(["Conserved En.","Total Energy"]):
            x0=.129+j*.477
            ax=f.add_axes([x0,y0-.217,.339,.137])
            v=(d[name]-d[name][0])/SYSTEMS[s][1]
            rate=np.polyfit(t,v,1)[0]
            color=BLUE if j else TEAL
            ax.grid(axis="y",color=LINE)
            ax.plot(t,v,color=color,lw=.85 if j else 2)
            if j:
                ax.plot(t,(t-t.mean())*rate+v.mean(),color=INK,ls="--",lw=1)
            ax.tick_params(length=0,labelsize=9.2)
            ax.yaxis.set_major_locator(MaxNLocator(3))
            ax.set_xlim(0,t[-1])
            ax.set_xticks([0,t[-1]/2,t[-1]])
            txt(f,x0+.145,y0-.044,("Total " if j else "Conserved ")+f"{rate:+.6f}".replace("-","−"),11,color,True,"center")
    txt(f,.50,.027,"Elapsed time (ns)",12,BODY,False,"center")
    saveplot(f,"drift-narrow")


def diagnostic():
    f = plt.figure(figsize=(5.8,5.4))
    data=control()
    txt(f,.05,.921,"Bilayer control at 64 ns",16,INK,True)
    txt(f,.05,.837,"Mean increment in kJ mol⁻¹ bead⁻¹ ns⁻¹",12,BODY)
    for x,t in [(.05,"Arm"),(.64,"Mean K"),(.94,"Drift")]:
        txt(f,x,.717,t,12,INK,True,"left" if x<.1 else "right")
    for i,(arm,color) in enumerate([("Dynamic stock",BLUE),("V72D-slim",TEAL),("Static stock",VIOLET)]):
        group = [v for v in data if v["arm"]==arm]
        y=.594-.119*i
        txt(f,.05,y,arm,12,color,True)
        txt(f,.64,y,f'{np.mean([v["temperature_K"] for v in group]):.4f}',12,INK,True,"right")
        txt(f,.94,y,f'{np.mean([v["mean_increment_per_bead"] for v in group]):+.4f}'.replace("-","−"),12,INK,True,"right")
    txt(f,.05,.221,"Three timed pairs and one shared static reference.",10.9,BODY)
    txt(f,.05,.109,"All three pairs failed both checks.",13,RED,True)
    saveplot(f,"controls-narrow")


if __name__=="__main__":
    medians()
    flow()
    energy()
    diagnostic()
    portraits()

