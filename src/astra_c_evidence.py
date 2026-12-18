#!/usr/bin/env python3
"""Publish portable, hash-bound System C diagnostics separately from paired timing."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import astra_c_public as public
import verify_equiv as eq
from astra_release_audit import receipt

ROOT = public.TREE
BASE = ROOT / "main" / "C"
MDP = eq.SYSTEMS["C"].mdp_sha256
RUNS = {"step0":0, "step1":1, "step5":5, "step10":10, "short":100,
        "outputs":25000, "cycles":5000, "nsys":2000}


def checked_run(path, mode, steps, tpr):
    row = receipt(path)
    eq.require(row["system"]=="C" and row["tpr_sha256"]==tpr and row["mdp_sha256"]==MDP
               and row["kind"]==mode and row["nsteps"]==steps and not row["resetstep"],
               "Input or step mismatch in "+str(path))
    eq.check_native_selection(row,row["metrics"])
    for name in ("md.log","energy.xvg","forces.f32","console.txt"):
        if (path/name).is_file():
            eq.require(eq.sha256(path/name)==row["sha256"][name],"Changed "+name)
    return row


def comparison(path, gate, left, right, tpr):
    d=eq.read_json(path)
    eq.require(d["gate"]==gate and d["system"]=="C" and d["tpr_sha256"]==tpr
               and d["mdp_sha256"]==MDP and Path(d["stock"]).name==left
               and Path(d["candidate"]).name==right, "Mismatched comparison "+str(path))
    v=d[gate]
    if "ok" in v:
        eq.require(d["ok"]==v["ok"] and d["ok"]==bool(not v.get("failures")),"Conflicting pass fields")
    return {"ok":d["ok"], "receipt_sha256":eq.sha256(path), **v}


def build_id(tag):
    eq.require(re.fullmatch(r"c[0-9]{2,3}",tag), "Invalid build")
    root=ROOT/"builds"/tag
    patch=(root/"patch.sha256").read_text().split()[0]
    eq.require(eq.sha256(root/"applied.patch")==patch,"Patch changed")
    files={Path(p).name:h for h,p in (line.split() for line in (root/"sha256").read_text().splitlines())}
    for key in ("gmx","libgromacs.so"):
        eq.require(re.fullmatch("[0-9a-f]{64}",files[key]),"Invalid binary digest")
    return dict(upstream=(root/"commit").read_text().split()[0],patch_sha256=patch,
                gmx_sha256=files["gmx"],lib_sha256=files["libgromacs.so"],
                source_manifest_sha256=eq.sha256(root/"native-inputs.json"))


def input_state():
    inp=eq.read_json(BASE/"input"/"input.json")
    eq.require(inp["snapshot"]==eq.snapshot("C"),"Input snapshot changed")
    return inp


def prove_build(build,row):
    eq.require(all(row["build"][x]==build[x] for x in ("gmx_sha256","lib_sha256")),
               "Candidate executed a different binary")


def gates(label,build_tag,restart_tag):
    eq.require(re.fullmatch(r"c[0-9][a-zA-Z0-9_-]{0,32}",label) and
               re.fullmatch(r"test[0-9]+",restart_tag),"Invalid trial name")
    root=BASE/label
    inp=input_state()
    tpr=inp["tpr_sha256"]
    build=build_id(build_tag)
    trials={key:checked_run(root/key,key,n,tpr) for key,n in RUNS.items()}
    trials["postcm"]=checked_run(BASE/(label+"-postcm")/"short","short",101,tpr)
    first=trials["step0"]
    for meta in trials.values():
        prove_build(build,meta)
        eq.require(meta["flags"]==first["flags"] and meta["device"]==first["device"],
                   "Configuration drift in gates")
    zero={}
    for name,ref in (("fixed","stock-probe"),("tuned","locked-default")):
        zero[name]=comparison(root/f"step0-vs-{name}.json","step0",ref,label,tpr)
    eq.require(zero["fixed"]==comparison(root/"step0.json","step0","stock-probe",label,tpr),
               "Fixed report was replaced after first comparison")
    short={m:comparison(root/(m+".json"),m,"stock-probe",label,tpr)
           for m in ("step1","step5","step10","short","outputs")}
    checkpoint=comparison(root/"checkpoint.json","checkpoint","stock-probe",label,tpr)
    postcm=eq.read_json(BASE/(label+"-postcm")/"stopcm.json")
    eq.require(all([s["step"] for s in postcm[k]["states"]]==[100,101] for k in ("stock","candidate")),
               "Missing Stop-CM boundary")
    twin=eq.read_json(root/"divergence.json")
    eq.require(not twin["missing"] and not twin.get("step_mismatch"),"Missing divergence data")
    impulse=eq.read_json(root/"charged_impulse.json")
    eq.require(impulse["tpr_sha256"]==tpr and impulse["candidate"]==label,"Mismatched impulse test")
    audit_root=BASE/(label+"-audit")
    audit=checked_run(audit_root/"cycles","cycles",5000,tpr)
    prove_build(build,audit)
    contacts=eq.read_json(audit_root/"contacts.json")
    eq.require(contacts["console_sha256"]==audit["sha256"]["console.txt"] and
               contacts["library_sha256"]==build["lib_sha256"] and contacts["tpr_sha256"]==tpr,
               "Unbound contact report")
    restarts={}
    for reader in ("stock","native"):
        p=root/("restart-"+reader+"-"+restart_tag)/"restart.json"
        doc=eq.read_json(p)
        meta=doc["meta"]
        prove_build(build if reader=="native" else inp["stock"],meta)
        eq.require(meta["source"]==label and meta["checkpoint_sha256"]==trials["outputs"]["sha256"]["md.cpt"]
                   and meta["tpr_sha256"]==tpr and meta["mdp_sha256"]==MDP and
                   (doc["start"],doc["end"])==(25000,26000), "Restart did not read the same parent")
        restarts[reader]={k:doc[k] for k in ("start","end","ok","checks","first_minus_last")}
    return dict(scope="System C experimental diagnostics. No timing claim.",label=label,build=build,
                mdp_sha256=MDP,tpr_sha256=tpr,gpu=first["device"]["name"],driver=first["device"]["driver"],
                flags=first["flags"],native=first["metrics"]["native"]["config"],
                step0=zero,short=short,stopcm=postcm,checkpoint_checks=checkpoint["checks"],
                checkpoint_ok=checkpoint["ok"],restarts=restarts,
                divergence=twin["runs"][label]["assessment"],charged_impulse=impulse["groups"],
                contacts={k:contacts[k] for k in ("nsteps","directed","missing","ppm","max_force","rms_force")},
                profile=public.profile(root),artifacts={k:v["sha256"] for k,v in trials.items()})


def ensemble(label, build_tag, steps, twin=False):
    """Keep the original fixed PME failure even when other controls pass."""
    eq.require(steps in (1000000,2500000) and re.fullmatch(r"c[0-9][a-zA-Z0-9_-]{0,32}",label),
               "Unsupported ensemble or trial")
    build=build_id(build_tag)
    inp=input_state()
    tpr=inp["tpr_sha256"]
    suffix="-"+str(steps)
    src=dict(fixed="stock-probe",tuned="locked-default",outer="stock-outer-fixed",candidate=label)
    pairs=[("fixed","tuned"),("fixed","outer"),("fixed","candidate"),
           ("tuned","candidate"),("outer","candidate")]
    if twin:
        src["twin"]="stock-tuned-twin"
        pairs.extend([("tuned","twin"),("twin","candidate")])
    dirs={m:BASE/(stem+suffix) for m,stem in src.items()}
    rows={m:checked_run(p/"thermo","thermo",steps,tpr) for m,p in dirs.items()}
    primary=rows["candidate"]
    for mode in ("fixed","tuned","candidate"):
        zero=checked_run(BASE/src[mode]/"step0","step0",0,tpr)
        eq.require(all(rows[mode][k]==zero[k] for k in ("device","flags","build")),"Swapped step-0 settings")
    runs={}
    for m,run in rows.items():
        prove_build(build if m=="candidate" else inp["stock"],run)
        eq.require(run["device"]==primary["device"],"Mixed devices")
        metrics=run["metrics"]
        eq.require(metrics["xtc_frames"]==1+steps//10000 and metrics["energy_frames"]==1+steps//25000
                   and metrics["log_steps"]==list(range(0,steps+1,50000)) and not metrics["nstlist_changes"],
                   "Output cadence mismatch")
        if m in ("outer","twin"):
            parent=rows["fixed" if m=="outer" else "tuned"]
            extra=m=="outer"
            eq.require(run["command"]==parent["command"] and
                       run["env"]==dict(parent["env"],**({"GMX_DISABLE_DYNAMICPRUNING":"1"} if extra else {}))
                       and run["flags"]==dict(parent["flags"],**({"stock_outer_control":True} if extra else {})),
                       "Changed control settings")
        runs[m]=dict(label=dirs[m].name,flags=run["flags"],sha256=run["sha256"],
                     xtc_frames=metrics["xtc_frames"],energy_frames=metrics["energy_frames"])
        if m!="candidate":
            pme=public.conf.pme_details(dirs[m]/"thermo")
            runs[m].update(pme=pme["pme"],last_tuning_step=pme["last_tuning_step"])
        else:
            runs[m]["native"]=metrics["native"]["config"]
    scores={}
    for left,right in pairs:
        a,b=dirs[left],dirs[right]
        variant=left in ("outer","twin") or right in ("outer","twin")
        name=a.name if variant else left
        row={}
        for metric in ("thermo","structure"):
            tail="-locked" if variant or metric=="structure" else ""
            result=comparison(b/(metric+"-vs-"+name+tail+".json"),metric,a.name,b.name,tpr)
            if metric=="structure":
                eq.require(result["candidate_nframes"]==result["stock_nframes"]==1+steps//10000 and
                           len(result["checks"])==19, "Wrong structural test suite")
                result.pop("summaries",None)
            else:
                eq.require(result["duration_ns"]==steps*eq.DT/1000, "Mismatched thermodynamic interval")
            row[metric]=result
        scores[left+"_to_"+right]=row
    return dict(scope="System C untimed experimental NPT comparisons. All prespecified controls retained.",
                label=label,build=build,mdp_sha256=MDP,tpr_sha256=tpr,steps=steps,
                gpu=primary["device"]["name"],driver=primary["device"]["driver"],runs=runs,scores=scores)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("label")
    p.add_argument("build")
    p.add_argument("--restart",default="test1")
    p.add_argument("--steps",type=int,choices=(1000000,2500000))
    p.add_argument("--twin",action="store_true")
    args=p.parse_args()
    if args.steps:
        evidence=ensemble(args.label,args.build,args.steps,args.twin)
        public.save(args.label+"-"+str(args.steps)+("-twin" if args.twin else "")+".json",evidence)
    else:
        eq.require(not args.twin,"Use --twin for the thermodynamic comparison")
        evidence=gates(args.label,args.build,args.restart)
        public.save(args.label+"-gates.json",evidence)
