#!/usr/bin/env python3
"""Pack the closed System C lab on its assigned host. No network or cleanup operations."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import io
import os
from pathlib import Path
import re
import shutil
import subprocess

from astra_pack_release import ROOT, LIMIT, archive, digest

OUT = ROOT / "final_offload_sysC"
MANIFEST = "manifest.tsv"
SUMS = "final_sha256sums.txt"
VERSIONS = ("main","v2026.4","v2025.6")
TAG = "c03p10j16"
VOLUMES = ("01_receipts","01_software","01_source","02_timing","03_ensembles",
           "04_controls","05_development")
SUFFIX = ".tar.zst"
MAX_BYTES = 500 * 1024**2
RUNS = (TAG,"locked-default","stock-probe","stock-outer-fixed",TAG+"-r2",
        TAG+"-r3","locked-default-r2","locked-default-r3")


def require(ok, error):
    if not ok:
        raise ValueError(error)


def category(path):
    parts = path.parts
    require(not path.is_absolute() and parts and all(x not in (".","..") for x in parts), "Unsafe path")
    if parts[0] in ("src","notes","benchmarks","provenance"):
        return "01_source"
    if parts[0] in ("build","upstream"):
        return "01_software"
    require(parts[0]=="results","Unexpected top level")
    if len(parts)<5 or parts[1]!="astra_sysC" or parts[2] not in VERSIONS or parts[3]!="C":
        return "05_development" if parts[1:3]==("astra_sysC","rf-smoke") else "01_receipts"
    label=parts[4]
    if label.endswith(("-1000000","-2500000")):
        return "03_ensembles"
    if label.startswith((TAG,"pair-"+TAG,"paired-"+TAG)):
        return "02_timing"
    if label.startswith(("grid-","locked-","stock-")):
        return "04_controls"
    return "05_development" if label.startswith(("c0","repeat")) else "01_receipts"


def enumerate_files():
    dirs=["src","benchmarks","provenance","results","notes","build/c-bench","build/c-ref"]
    for version in (*VERSIONS,"native-c"):
        dirs.extend([f"build/{version}/lib",f"build/{version}/bin",f"upstream/{version}/share"])
    found=[]
    for folder in map(Path,dirs):
        require(folder.is_dir() and folder.resolve()==Path.cwd()/folder, f"Unexpected root {folder}")
        for path in sorted(folder.rglob("*")):
            if "__pycache__" in path.parts or path.suffix==".pyc":
                continue
            require(all(not x.startswith(".") for x in path.parts) and
                    not any(x in path.as_posix() for x in ("\n","\r","\t")) and
                    path.suffix.lower() not in (".key",".pem",".p12",".env") and
                    path.name not in ("VAST_LEASE.json","id_ed25519","id_rsa","authorized_keys"),
                    f"Excluded or hidden path under {folder}")
            if path.is_symlink():
                target=Path(os.readlink(path))
                require(folder.name=="lib" and len(target.parts)==1 and not target.is_absolute()
                        and path.is_file() and path.resolve().parent==folder.resolve(),
                        f"Non-local symlink {path}")
            elif path.is_dir():
                continue
            else:
                require(path.is_file(),f"Non-regular {path}")
            found.append(path)
    for version in (*VERSIONS,"native-c"):
        for f in ("CMakeCache.txt","build.ninja"):
            path=Path("build")/version/f
            if path.exists():
                require(not path.is_symlink() and path.is_file(),f"Invalid build record {path}")
                found.append(path)
    require(len(found)==len(set(found)), "Repeated archive input")
    return sorted(found)


def volumes(paths):
    groups=defaultdict(list)
    for path in paths:
        groups[category(path)].append(path)
    require(set(groups)==set(VOLUMES),"Missing experiment group")
    for group in VOLUMES:
        batch=[]
        size=0
        num=1
        for p in groups[group]:
            n=p.lstat().st_size
            require(n<=LIMIT, f"Oversize file {p}")
            if batch and n+size>LIMIT:
                yield f"{group}_{num:02d}{SUFFIX}", size, batch
                size=0
                num+=1
                batch=[]
            batch.append(p)
            size+=n
        if batch:
            yield f"{group}_{num:02d}{SUFFIX}",size,batch


def verify_manifest(manifest: bytes, sums: bytes):
    reader=csv.DictReader(io.StringIO(manifest.decode("ascii")),delimiter="\t")
    require(reader.fieldnames==["file","bytes","sha256"],"Bad header")
    require(len(manifest)<512*1024 and len(sums)<512*1024,"Oversize index")
    entries={}
    nums=defaultdict(int)
    for row in reader:
        require(None not in row and all(row.values()),"Invalid index row")
        name,amount,sha=row["file"],row["bytes"],row["sha256"]
        m=re.fullmatch(r"([0-9]{2}_[a-z]+)_([0-9]{2})\.tar\.zst",name)
        require(m and m[1] in VOLUMES and int(m[2])==nums[m[1]]+1 and name not in entries,
                "Invalid volume name, index or order")
        require(re.fullmatch(r"[1-9][0-9]{0,8}",amount) and int(amount)<=MAX_BYTES and
                re.fullmatch("[a-f0-9]{64}",sha),"Invalid volume length or digest")
        nums[m[1]]+=1
        entries[name]=(int(amount),sha)
    require(set(nums)==set(VOLUMES) and list(entries)==sorted(entries),"Missing or unsorted group")
    expected="".join(f"{sha}  {name}\n" for name,(_,sha) in entries.items())
    require(sums==expected.encode("ascii"),"Inconsistent hashes")
    return entries


def indexes(entries):
    manifest="file\tbytes\tsha256\n"+"".join(f"{name}\t{n}\t{h}\n" for name,(n,h) in entries.items())
    pairs="".join(f"{h}  {name}\n" for name,(_,h) in entries.items())
    files={MANIFEST:manifest.encode("ascii"), SUMS:pairs.encode("ascii")}
    require(verify_manifest(files[MANIFEST],files[SUMS])==entries,"Index round-trip mismatch")
    return files


def verify_folder(folder):
    require(not folder.is_symlink() and folder.is_dir(),"Unsafe transfer directory")
    for f in (MANIFEST,SUMS):
        require((folder/f).is_file() and not (folder/f).is_symlink(),"Missing transfer index")
    entries=verify_manifest((folder/MANIFEST).read_bytes(),(folder/SUMS).read_bytes())
    require(set(p.name for p in folder.iterdir())==set(entries)|{MANIFEST,SUMS},"Unexpected source file")
    for name,(n,h) in entries.items():
        dst=folder/name
        require(not dst.is_symlink() and dst.is_file() and dst.stat().st_size==n and digest(dst)==h,
                f"Volume verification failure {name}")
    print("sha256sum at source",flush=True)
    subprocess.run(["sha256sum","--",*entries,MANIFEST,SUMS],cwd=folder,check=True)
    print(len(entries),"volumes",sum(n for n,_ in entries.values()),"bytes",flush=True)


def ensure_closed():
    import json
    app=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"])
    require(not app.strip(),"GPU in use")
    c=Path("results/astra_sysC")
    def recorded(path):
        require(path.is_file() and not path.is_symlink(),f"Missing record {path}")
        return json.loads(path.read_bytes())
    for version in VERSIONS:
        public=recorded(c/"public"/f"{TAG}-{version}-paired.json")
        require(public["private_report_sha256"]==digest(c/version/"C"/f"paired-{TAG}.json"),
                "Different paired report")
    final=recorded(c/"public"/f"{TAG}-50ns-through-3.json")
    require(final["completed"] and {d["label"] for d in final["runs"].values()}==
            {arm+"-2500000" for arm in RUNS} and len(final["comparisons"])==7,"Incomplete cohort")
    for arm in final["runs"].values():
        for f in ("md.xtc","md.edr","md.cpt","md.log","md.gro"):
            require(digest(c/"main/C"/arm["label"]/"thermo"/f)==arm["sha256"][f], f"Changed {f}")


def pack(plan,folder):
    require(not folder.is_symlink(),"Symlink target")
    folder.mkdir(exist_ok=True)
    allowed={name for name,_,_ in plan}|{MANIFEST,SUMS}
    require(all(p.name in allowed and not p.is_symlink() and p.is_file() for p in folder.iterdir()),
            "Unexpected staged files")
    needed=sum(size for name,size,_ in plan if not (folder/name).exists())
    require(shutil.disk_usage(folder).free > needed+1024**3,"Insufficient free disk")
    entries={}
    for name,n,paths in plan:
        dst=folder/name
        if dst.exists():
            # An interrupted transfer may resume only from byte-verified matching members.
            listing=subprocess.check_output(["tar","-I","zstd -q","-tf",dst,"--quoting-style=literal"])
            require(listing==b"".join(os.fsencode(p)+b"\n" for p in paths),"Staged layout differs")
            subprocess.run(["tar","-I","zstd -q","-df",dst],check=True)
        else:
            archive(dst,paths)
        entries[name]=(dst.stat().st_size,digest(dst))
        print(name,len(paths),n,*entries[name],flush=True)
    require(list(volumes(enumerate_files()))==plan,"Changed file set")
    for name,data in indexes(entries).items():
        if (folder/name).exists():
            require((folder/name).read_bytes()==data,"Conflicting indexes")
        else:
            with (folder/name).open("xb") as f:
                f.write(data)
    verify_folder(folder)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=["plan","pack","verify"])
    mode=ap.parse_args().action
    require(Path.cwd()==ROOT and Path(__file__).resolve()==ROOT/"src/astra_c_pack.py","Assigned lab only")
    if mode=="verify":
        verify_folder(OUT)
        return
    if mode=="pack":
        ensure_closed()
    layout=list(volumes(enumerate_files()))
    for name,n,paths in layout:
        print(name,n,len(paths))
    print("Total",sum(n for _,n,_ in layout),"bytes",sum(len(p) for _,_,p in layout),"members")
    if mode=="pack":
        pack(layout,OUT)


if __name__=="__main__":
    main()
