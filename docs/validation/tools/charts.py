"""Produce the landing-page figures from the public numerical records."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.ticker import MaxNLocator
from evidence import FIG, SYSTEMS, GPU, ORDER, edr, sample, energy_rows, rate_rows
from tables import screen, control

INK, BODY, SUB, LINE = "#112b41","#39596b","#527084","#d8e4ea"
TEAL, BLUE, VIOLET, RED = "#007a73","#2167a3","#6554ab","#bb4923"
plt.rcParams.update({"font.family":"DejaVu Sans", "text.color":INK,
                     "xtick.color":BODY,"ytick.color":BODY,"axes.labelcolor":BODY,
                     "axes.spines.right":False,"axes.spines.top":False,"axes.edgecolor":LINE,
                     "axes.spines.left":False, "axes.unicode_minus":True, "font.size":11})


def txt(f,x,y,t,size=11,color=INK,b=False,ha="left"):
    f.text(x,y,t,ha=ha,va="center",color=color,size=size,weight="bold" if b else "normal")


def canvas(h,title,sub):
    f = plt.figure(figsize=(13.5,h))
    txt(f,.031,1-.38/h,title,19,b=True)
    txt(f,.031,1-.79/h,sub,12,BODY)
    return f


def saveplot(f,name):
    FIG.mkdir(exist_ok=True)
    f.savefig(FIG/f"{name}.png",dpi=175,facecolor="white")
    plt.close(f)


def box(f,x,y,w,h,color):
    f.add_artist(Rectangle((x,y),w,h,fc=color,ec="none",transform=f.transFigure,zorder=-2))


def speed():
    rates = {(r["host"],r["system"]):float(r["median_us_day"]) for r in rate_rows()}
    f = canvas(6.05, "Throughput across four single-GPU hosts",
               "V71.3   /   median simulated µs per day   /   six timed intervals per value   /   bars span 0–150 µs/day")
    for j, (h,name) in enumerate(GPU.items()):
        txt(f,.288+j*.196,.760,name,13,INK,True,"center")
    for i,s in enumerate(ORDER):
        y = .654-i*.124
        txt(f,.033,y+.006,["A    Bilayer","B    Neutral","W   Water","M   DMSO","Y    Branched"][i],12,INK,True)
        for j,h in enumerate(GPU):
            x = .209+j*.196
            v = rates.get((h,s))
            if v is None:
                txt(f,x+.079,y+.004,"Unscheduled",11,SUB,False,"center")
                continue
            txt(f,x+.079,y+.024,f"{v:.2f}",13,INK,True,"center")
            box(f,x,y-.034,.158,.022,"#e4eff2")
            box(f,x,y-.034,.158*v/150,.022,TEAL)
    txt(f,.032,.047,"* H100 NVL per the campaign report. Hardware metadata in the plan differ. Host configurations and inputs vary.",10.7,BODY)
    saveplot(f,"throughput")


def traces():
    summary = energy_rows()
    f = canvas(7.45,"The conserved quantity rises in all three trajectories",
               "Change from the first saved value in kJ mol⁻¹ per bead   /   signed fitted slopes per ns   /   independent vertical scales")
    for j,s in enumerate("ABC"):
        d = edr(sample(s,".edr"))
        t = d["t"]
        x = .079+.316*j
        title = ["A   /   Bilayer","B   /   Neutral","C   /   Ionic"][j]
        txt(f,x,.811,title,14,INK,True)
        txt(f,x,.764,f'{SYSTEMS[s][0]}    ·    {len(t):,} samples',11,BODY)
        for i,term in enumerate(("Conserved En.","Total Energy")):
            ax = f.add_axes([x,.477-i*.348,.250,.202])
            y = (d[term]-d[term][0])/SYSTEMS[s][1]
            rate = float(summary[j][("conserved_ols_per_bead","total_ols_per_bead")[i]])
            ax.set_axisbelow(True)
            ax.grid(axis="y",color=LINE,lw=.8)
            ax.axhline(0,lw=.9,c=SUB)
            ax.plot(t,y,c=TEAL if not i else BLUE,lw=2.2 if not i else 1.04)
            if i:
                ax.plot(t,rate*(t-t.mean())+y.mean(),c=INK,lw=1.3,ls="--")
            ax.set_xlim(0,t[-1])
            ax.set_xticks(np.linspace(0,t[-1],5,dtype=int))
            ax.yaxis.set_major_locator(MaxNLocator(4,steps=[1,2,2.5,5,10]))
            ax.tick_params(length=0,pad=6,labelsize=10)
            txt(f,x,.712-i*.348,("Conserved" if not i else "Total energy")+f"    {rate:+.6f}".replace("-", "−"),
                11.6,TEAL if not i else BLUE,True)
            if i:
                ax.set_xlabel("Time (ns)",labelpad=6,fontsize=10)
    txt(f,.03,.029,"Each column represents one pressure- and temperature-coupled run. Dashed lines show the fits to total energy.",10.5,BODY)
    saveplot(f,"drift")


def bilayer():
    data = control()
    f = canvas(5.55,"The bilayer result changes with the stock neighbor list",
               "V72D-slim   /   64 ns per run   /   RTX 4080 SUPER   /   mean of three timed legs per arm and one shared static control")
    for x,t in [(.034,"Arm"),(.258,"Throughput"),(.526,"Temperature"),(.756,"Mean increment")]:
        txt(f,x,.745,t,13,INK,True)
    for x,t in [(.034,"System A"),(.258,"µs/day"),(.526,"K"),(.756,"kJ mol⁻¹ bead⁻¹ ns⁻¹")]:
        txt(f,x,.681,t,11,BODY)
    for k,(arm,color) in enumerate([("Dynamic stock",BLUE),("V72D-slim",TEAL),("Static stock",VIOLET)]):
        group = [v for v in data if v["arm"]==arm]
        y = .544-.157*k
        txt(f,.034,y,arm,12,color,True)
        if k<2:
            rate = np.mean([v["ns_day"] for v in group])/1000
            box(f,.258,y-.018,rate/170*.141,.036,color)
            txt(f,.478,y,f"{rate:.2f}",11,INK,True,"right")
        else:
            txt(f,.258,y,"Diagnostic only",11,BODY)
        t = np.mean([v["temperature_K"] for v in group])
        drift = np.mean([v["mean_increment_per_bead"] for v in group])
        txt(f,.526,y,f"{t:.4f}",12,INK,True)
        zero = .840
        box(f,zero-.0007,y-.045,.0014,.09,SUB)
        box(f,zero+min(0,drift)*.048,y-.018,abs(drift)*.048,.036,color)
        txt(f,.972,y,f"{drift:+.4f}".replace("-","−"),11,INK,True,"right")
    box(f,.028,.042,.944,.098,"#fff1e9")
    txt(f,.04,.091,"All three paired comparisons failed the temperature and drift limits. The static control is shared across comparisons.",11,RED,True)
    saveplot(f,"controls")



def survey():
    data = screen()
    f = canvas(9.7,"Conserved-energy drift across 20 surfactant systems",
               "RTX 4090   /   one completed trajectory per system   /   colors distinguish the two builds")
    for x,t in [( .034,"Surfactant"),(.193,"Build"),(.315,"Slope   /   kJ mol⁻¹ bead⁻¹ ns⁻¹"),(.748,"Drift"),(.836,"ns"),(.922,"µs/day")]:
        txt(f,x,.867,t,11,INK,True,"left" if x<.7 else "center")
    def loc(v):
        return .317+.364*(v-.055)/.055
    for v in [.06,.07,.08,.09,.10,.11]:
        xx = loc(v)
        box(f,xx,.117,.001,.72,LINE)
        txt(f,xx,.094,f"{v:.2f}",10,SUB,ha="center")
    for i,r in enumerate(data):
        y = .813-i*.0356
        if i%2:
            box(f,.025,y-.017,.95,.034,"#f4f8fa")
        color = VIOLET if r["build"]=="V71.3" else TEAL
        mark = {"matched":" *","smoke":" †","none":""}[r["prior_overflow"]]
        txt(f,.034,y,r["surf"]+mark,10.8,INK,True)
        txt(f,.193,y,r["build"],10.8,color,True)
        v=float(r["ols_per_bead"])
        txt(f,loc(v),y,"●" if r["build"]=="V71.4" else "◆",13,color,True,"center")
        for x,t in [(.748,f"{v:+.5f}"),(.836,r["ns"]),(.922,f'{float(r["log_ns_day"])/1000:.2f}')]:
            txt(f,x,y,t,10.8,INK,ha="center")
    txt(f,.033,.045,"Prior V71.3 overflows     * production inputs matched in the public record     † smoke run without the same identity check",10.5,BODY)
    saveplot(f,"screen")


def engine():
    f = canvas(5.7,"How the neutral path keeps a step on the GPU",
               "One CUDA graph covers a neighbor-list interval. The host handles setup and scheduled file output.")
    def arrow(x,y,x2,y2,style="-",color=BODY):
        f.add_artist(FancyArrowPatch((x,y),(x2,y2),arrowstyle="-|>",lw=1.5,
                     mutation_scale=12,color=color,linestyle=style,transform=f.transFigure))
    def stage(x,y,w,t,sub,tint="#e5f5f1",color=TEAL):
        box(f,x,y-.074,w,.148,tint)
        txt(f,x+w/2,y+.024,t,12.2,color,True,"center")
        txt(f,x+w/2,y-.033,sub,10.4,BODY,ha="center")
    stage(.032,.699,.207,"Host preflight","Topology and schedule","#eef2f7",BLUE)
    txt(f,.300,.700,"Device replay",12,TEAL,True)
    txt(f,.425,.700,"25 steps on A    /    50 steps on B",11.5,BODY)
    stage(.761,.699,.208,"Host output","Energy and trajectory","#eef2f7",BLUE)
    stage(.032,.343,.207,"Prepare neighbors","Sort, build and prune")
    stage(.289,.449,.192,"Pair forces","Lennard-Jones")
    stage(.289,.236,.192,"Bonded forces","Bonds and angles")
    stage(.537,.343,.176,"Update","Integrate and couple")
    stage(.761,.343,.208,"Device state","Coordinates and samples")
    arrow(.135,.619,.135,.423)
    arrow(.239,.354,.287,.452)
    arrow(.239,.330,.287,.237)
    arrow(.482,.452,.535,.354)
    arrow(.482,.237,.535,.330)
    arrow(.714,.343,.759,.343)
    arrow(.865,.424,.865,.619,"--",BLUE)
    for x in (.135,.865):
        box(f,x,.088,.0013,.17,TEAL)
    arrow(.865,.088,.135,.088,color=TEAL)
    arrow(.135,.09,.135,.264,color=TEAL)
    box(f,.314,.051,.395,.068,"white")
    txt(f,.512,.039,"Reuse device state between steps",11,TEAL,True,"center")
    saveplot(f,"engine")


if __name__=="__main__":
    speed()
    traces()
    bilayer()
    survey()
    engine()

