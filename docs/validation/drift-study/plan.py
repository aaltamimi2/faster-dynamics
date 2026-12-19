"""Build the prospective drift matrix and price selected modules. Never submits a job."""
from argparse import ArgumentParser
from collections import Counter
import csv
from decimal import Decimal as D
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from nova_common import derive_seed

HERE = Path(__file__).resolve().parent
SIZES = ("A1", "A2")
BASE = (317101, 317203, 317309, 317419, 317509, 317621)
SEARCH = ("S", "L", "P4")
ISOLATE = (("NPT", 20), ("NVT", 20), ("NVE", 20), ("NVE", 10), ("NVE", 5))
ONLY = {"S":"stock_winner", "L":"stock_list_control", "F":"stock_fixed_list",
        "T":"stock_water", "X":"future_native_fixed_list", "D9":"V72D-slim",
        "PREP":"stock_relax"}
COUNTS = {"prep-screen":(6,120), "smoke":(6,12), "core":(18,360),
          "stride":(18,360), "slim":(3,60), "isolate":(30,150),
          "pressure":(12,240), "rotate":(9,180), "cgwater":(9,180),
          "tip3p":(12,"48.6"), "prep-confirm":(12,240), "confirm":(36,3600),
          "future":(30,150)}


def make():
    rows = []
    def add(module, system, family, i, arm, ns, dt=20, ensemble="NPT", skip=0, tau="8"):
        key = f"{family}{i+1:02d}"
        parent = "A2" if system=="A2Y" else system
        salt = parent if system in ("WAT","W32768") else f"drift.v1/{family}/{parent}"
        seed = BASE[i]
        if system=="WAT":
            role = "ld_heat" if ensemble=="NVT" else "ld_npt"
        elif arm=="PREP":
            role = "ld_relax"
        else:
            role = "ld_prod"
        noise = "" if ensemble=="NVE" else derive_seed(seed, salt, role)
        gen = ""
        if arm=="PREP":
            gen = derive_seed(seed,salt,"gen_vel_relax")
        if system=="WAT" and ensemble=="NVT":
            gen = derive_seed(seed,salt,"gen_vel_heat")
        steps = D(str(ns))*1000000 / dt
        assert steps==int(steps)
        if module in ("isolate","future"):
            cadence = 200
        elif system=="WAT":
            cadence = {"NVE":200,"NPT":1000,"NVT":2000}[ensemble]
        else:
            cadence = 500000 if system=="W32768" else 100000
        code = f"{system}.{key}.{ensemble}.{dt}fs"
        identity = f"{module}.{code}.{arm}"
        pricing = f"{system}/{arm}/{ensemble}/{dt}fs"
        group = f"{module if module not in ('core','stride','slim') else 'screen'}.{code}"
        order = hashlib.sha256(f"drift.v1/{group}/{arm}".encode()).hexdigest()[:12]
        rows.append(dict(id=identity, module=module, system=system, start=key,
                         seed_base=seed, seed_namespace=salt, gen_seed=gen, ld_seed=noise,
                         arm=arm, engine=ONLY.get(arm,"V71.3"), ensemble=ensemble,
                         dt_fs=dt, duration_ns=ns, steps=int(steps), fit_from_ns=skip,
                         edr_stride_steps="" if cadence is None else cadence//dt,
                         tau_p_ps=tau if ensemble=="NPT" else "",
                         comparison_group=group, order_key=order, cost_key=pricing,
                         status="UNSUPPORTED" if module=="future" else "HOLD"))
    for s in SIZES:
        for i in range(3):
            add("prep-screen",s,"D",i,"PREP",20,skip="")
            for a in SEARCH:
                if i==0:
                    add("smoke",s,"D",i,a,2,skip="")
                add("core",s,"D",i,a,20,skip=2)
            for a in ("P1","P8","P9"):
                add("stride",s,"D",i,a,20,skip=2)
            if s=="A1":
                add("slim",s,"D",i,"D9",20,skip=2)
            for en,dt in ISOLATE:
                for module,arm in [("isolate","F"), ("future","X")]:
                    add(module,s,"D",i,arm,5,dt,en,skip="0.02")
            for a in ("S","P4"):
                add("pressure",s,"D",i,a,20,skip=2,tau="16")
        for i in range(6):
            add("prep-confirm",s,"C",i,"PREP",20,skip="")
            for a in SEARCH:
                add("confirm",s,"C",i,a,100,skip=20)
    for i in range(3):
        for a in SEARCH:
            add("rotate","A2Y","D",i,a,20,skip=2)
        for a in ("S","L","P10"):
            add("cgwater","W32768","W",i,a,20,skip=2,tau="4")
        for en,dt,ns,skip in [("NVT",1,"0.2",""),("NPT",2,5,1),
                               ("NVE",2,10,"0.02"),("NVE",1,1,"0.02")]:
            add("tip3p","WAT","W",i,"T",ns,dt,en,skip,tau="5")
    check(rows)
    return rows


def check(rows):
    assert len({r["id"] for r in rows})==len(rows)
    assert {r["module"] for r in rows}==set(COUNTS)
    for k,(num,ns) in COUNTS.items():
        a=[r for r in rows if r["module"]==k]
        assert len(a)==num and sum(D(str(r["duration_ns"])) for r in a)==D(ns), k
    assert not any(r["arm"]=="D9" and r["system"]!="A1" for r in rows)
    for r in rows:
        if r["engine"] in ("V71.3","V72D-slim"):
            assert r["dt_fs"]==20 and r["ensemble"]=="NPT" and r["system"]!="WAT"
        if r["edr_stride_steps"]:
            assert r["steps"]%r["edr_stride_steps"]==0
    for group in {r["comparison_group"] for r in rows}:
        g=[r for r in rows if r["comparison_group"]==group]
        assert len({r["ld_seed"] for r in g})==1
        assert len({r["arm"] for r in g})==len(g)
    sets = {r["start"][0]:set() for r in rows}
    for r in rows:
        if r["ld_seed"]!="":
            sets[r["start"][0]].add(r["ld_seed"])
    assert sets["D"].isdisjoint(sets["C"])


def encode(rows):
    import io
    f=io.StringIO()
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue()


def project(rows, path, setup, reserve):
    with path.open(newline="") as f:
        data=list(csv.DictReader(f))
    if len({r["cost_key"] for r in data})!=len(data):
        raise ValueError("Duplicate cost_key")
    rates={r["cost_key"]:r for r in data}
    amount=D("0")
    for r in rows:
        k=r["cost_key"]
        if k not in rates:
            raise ValueError("Missing cost observation for "+k)
        values=[D(rates[k][x]) for x in ("ns_day","extra_s","node_usd_h")]
        if not all(v.is_finite() for v in values) or min(values)<0 or values[0]<=0 or values[2]<=0:
            raise ValueError("Invalid rate or price for "+k)
        rate,extra,price=values
        seconds=D(str(r["duration_ns"]))*86400/rate+extra
        amount+=seconds*price/3600
    return (amount+setup)*(1+reserve)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true", help="regenerate the adjacent planning CSV")
    p.add_argument("--modules",nargs="+",choices=COUNTS)
    p.add_argument("--system", choices=["A1","A2","A2Y","W32768","WAT"])
    p.add_argument("--start", nargs="+", choices=[f"{family}{i:02d}"
                   for family,n in (("D",3),("C",6),("W",3)) for i in range(1,n+1)])
    p.add_argument("--rates",type=Path)
    p.add_argument("--rate-template",type=Path)
    p.add_argument("--extra-usd",type=D,help="setup, tests, equilibration outside selected rows, transfer and idle")
    p.add_argument("--reserve",type=D,default=D(".25"))
    args=p.parse_args()
    if not __debug__:
        p.error("Run without -O so that matrix checks remain enabled")
    rows=make()
    matrix=HERE/"matrix.csv"
    if args.write:
        matrix.write_text(encode(rows),encoding="utf-8")
    elif matrix.read_text(encoding="utf-8")!=encode(rows):
        p.error("Matrix differs from generator")
    sel=[r for r in rows if (not args.modules or r["module"] in args.modules)
         and (not args.system or r["system"]==args.system)
         and (not args.start or r["start"] in args.start)]
    if not sel:
        p.error("No selected rows")
    for k in COUNTS:
        sub=[r for r in sel if r["module"]==k]
        if sub:
            print(k,len(sub),"legs",sum(D(str(r["duration_ns"])) for r in sub),"ns",
                  sum(r["steps"] for r in sub),"steps")
    print("Planning only.",dict(Counter(r["status"] for r in sel)))
    if args.rate_template:
        keys=sorted({r["cost_key"] for r in sel})
        with args.rate_template.open("x",encoding="utf-8") as f:
            f.write(encode([dict(cost_key=k,ns_day="",extra_s="",node_usd_h="") for k in keys]))
    if args.rates:
        if not args.modules or "future" in args.modules:
            p.error("Specify currently supported modules to price")
        if args.extra_usd is None or not all(v.is_finite() and v>=0 for v in [args.extra_usd,args.reserve]):
            p.error("Set nonnegative extra costs and reserve")
        amount=project(sel,args.rates,args.extra_usd,args.reserve)
        print(f"Selected rows plus supplied overhead and reserve: USD {amount:.2f}")


if __name__=="__main__":
    main()

