#!/usr/bin/env python3
"""Independent untimed System C stock controls. Reuse only complete runs with identical options."""
from __future__ import annotations

import argparse
import re
from pathlib import Path
import astra_c_ensemble as ensemble
import astra_c_confirm as conf
import astra_c_gate as gate
import astra_confirm
import astra_phase4
import verify_equiv as eq


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control",choices=("outer","replica"))
    p.add_argument("--version",choices=conf.VERSIONS,default="main")
    p.add_argument("--steps",type=int,choices=(1000000,2500000),default=1000000)
    p.add_argument("--candidate")
    p.add_argument("--launch",action="store_true")
    p.add_argument("--score",action="store_true")
    a=p.parse_args()
    eq.require(eq.ROOT==Path("/workspace/gmx5x-lab") and (a.launch or a.score),"Use the authorized host")
    eq.require(not a.candidate or re.fullmatch(r"c[0-9][a-zA-Z0-9_-]{0,32}",a.candidate),"Invalid label")
    base,best,tuned=ensemble.selection(a.version)
    fixed=gate.STOCK
    outer=a.control=="outer"
    parent=fixed if outer else best
    label=("stock-outer-fixed" if outer else "stock-tuned-twin")+"-"+str(a.steps)
    reference=parent+"-"+str(a.steps)
    original=eq.load_run(base/reference/"thermo","thermo")
    eq.same_configuration(original,eq.load_run(base/parent/"step0","step0"))
    if a.launch and not (base/label/"thermo").exists():
        astra_phase4.check_build(original)
        flags=(conf.GRID["gg00t8"]+["--stock-outer-control"]) if outer else conf.GRID[tuned]
        astra_confirm.perform("C",a.version,label,flags,"thermo",1,a.steps,0)
    control=eq.load_run(base/label/"thermo","thermo")
    eq.require(original.meta["nsteps"]==control.meta["nsteps"]==a.steps and
               control.meta["resetstep"]==0,"Wrong control length")
    if outer:
        eq.check_outer_reference(original,control)
    else:
        eq.same_configuration(original,control)
    print(a.control, label, conf.pme_details(control.path)["pme"],flush=True)
    if not a.score:
        return
    pairs=[(reference,label)]
    if a.candidate:
        pairs.append((label,a.candidate+"-"+str(a.steps)))
    failures=[]
    for metric in ("thermo","structure"):
        for left,right in pairs:
            report=eq.compare(metric,base/left,base/right)
            gate.save(base/right/(metric+"-vs-"+left+"-locked.json"),report,True)
            print(metric,left,right,report["ok"],report[metric].get("failures",[]),flush=True)
            if not report["ok"]:
                failures.append([metric,left,right,report[metric]["failures"]])
    eq.require(not failures,f"Failed measurements {failures}")


if __name__=="__main__":
    main()
