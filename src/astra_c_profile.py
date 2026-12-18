#!/usr/bin/env python3
"""Measure final steady-state GPU intervals, counting concurrent kernels once."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sqlite3
import numpy as np
import verify_equiv as eq


def category(name):
    s=name.lower()
    for code,parts in (
        ("LJ",("lji16kernel",)),
        ("PP",("nbnxm_kernel_elec","nbnxn_kernel_elec")),
        ("search_prune",("prunekernel","pruneonly","shortprun","::strips","findneighbors","search4",
                         "prunepairs","radixsort","::makekeys","::putinbox","::gather(","remapbonded")),
        ("FFT",("fft","c2r","r2c","radix2","radix4","radix8","radix16","radix32","radix64")),
        ("PME_spread_gather",("pme_spline","pme_gather")),
        ("PME_solve",("pme_solve","pme_grid","pme_kernel")),
        ("bonded",("bondedkernel","bonded_kernel","listedforces")),
        ("pack",("packu32","unpacku32")),
        ("coupling",("leapfrog","couple","advanceepoch","reducetemp","reduceekin")),
        ("reciprocal",("recip","kspace","::ewk::","structurefactor","wavevector")),
        ("sparse",("ewald","chargedfromorig","chargedgather")),
    ):
        if any(p in s for p in parts):
            return code
    return "other"


def union(intervals):
    total,last=0,0
    for lo,hi in sorted(intervals):
        total+=max(0,hi-max(lo,last))
        last=max(last,hi)
    return total


def summarize(folder, length):
    run=eq.load_run(folder,"nsys")
    n=run.meta["nsteps"]
    eq.require(0<length<=n, "Insufficient MD steps for profiling window")
    log=(folder/"md.log").read_text(errors="replace")
    tune=[int(s) for s in re.findall(r"step (\d+): timed with pme grid",log)]
    eq.require(max(tune or [0])<=n-length,"Load balancing overlaps final window")
    path=folder/"timeline.sqlite"
    with sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        names=dict(db.execute("select id,value from StringIds"))
        events=[(lo,hi,names[name]) for lo,hi,name in db.execute(
            "select start,end,demangledName from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
        clock=[lo for lo,hi,name in events if category(name) in ("PP","LJ") and "prune" not in name.lower()]
        eq.require(len(clock)==n+1,f"Expected one force launch per step. Observed {len(clock)}/{n+1}")
        t0,t1=clock[n-length], clock[n]
        moves=[]
        if db.execute("select count(*) from sqlite_master where name='CUPTI_ACTIVITY_KIND_MEMCPY'").fetchone()[0]:
            moves=db.execute("select start,end,bytes,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY "
                             "where start>=? and start<?",(t0,t1)).fetchall()
    intervals=[]
    totals,counts,durations,launches,traffic=Counter(),Counter(),Counter(),Counter(),Counter()
    for start,end,name in events:
        if start<t1 and end>t0:
            lo,hi=max(t0,start),min(t1,end)
            intervals.append((lo,hi))
            cat=category(name)
            totals[cat]+=hi-lo
            counts[cat]+=t0<=start
            durations[name]+=hi-lo
            launches[name]+=t0<=start
    for lo,hi,volume,kind in moves:
        traffic[{1:"H2D",2:"D2H",8:"D2D"}.get(kind,"other")]+=volume
    busy=union(intervals)
    scale=1000*length
    measured=np.diff(np.asarray(clock[-length-1:],dtype=np.int64))/1000
    return dict(steps=length,starts_at=n-length,ends_before=n,kind="profile_only",
                grid_last_tuning_step=max(tune or [0]),
                gpu_interval_us=(t1-t0)/scale, interval_p50_us=float(np.median(measured)),
                interval_p95_us=float(np.percentile(measured,95)),
                kernel_busy_us=busy/scale,kernel_sum_us=sum(totals.values())/scale,
                overlapped_us=(sum(totals.values())-busy)/scale, no_kernel_us=(t1-t0-busy)/scale,
                copy_bytes_step={k:v/length for k,v in traffic.items()},
                groups={k:dict(us_step=v/scale,calls=counts[k]) for k,v in totals.most_common()},
                kernels=[dict(name=k,group=category(k),us_step=v/scale,calls=launches[k])
                         for k,v in durations.most_common()])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("--length",type=int,default=1000)
    a=p.parse_args()
    eq.require((eq.ROOT/"results/astra_sysC") in a.path.resolve().parents,"Not a System C profile")
    report=summarize(a.path.resolve(),a.length)
    eq.write_json(a.path/f"window{a.length}.json",report)
    print(json.dumps({k:v for k,v in report.items() if k!="kernels"},indent=1))
