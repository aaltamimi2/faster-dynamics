#!/usr/bin/env python3
"""Collect small immutable System C audit records from the assigned host."""
from __future__ import annotations
from pathlib import Path
import argparse, subprocess, sys, re, tarfile
from verify_equiv import ROOT, require

def collect(patterns):
    prefix='results/astra_sysC/'
    require(all(re.fullmatch(r'[a-zA-Z0-9_./*?-]+',p) and '..' not in p and not p.startswith('/') for p in patterns),
            'Invalid receipt pattern')
    patterns=[prefix+p for p in patterns]
    before=sum(p.stat().st_size for p in ROOT.rglob('*') if not p.is_symlink() and p.is_file())
    capacity=min(48*1024**2,950*1024**2-before)
    cmd='''set -eo pipefail;cd /workspace/gmx5x-lab; shopt -s nullglob;
    declare -A seen; files=()
    for f in '''+' '.join(patterns)+'''; do
      if [[ -f "$f" && ! -L "$f" && ! ${seen[$f]+x} ]]; then seen[$f]=1; files+=("$f");fi
    done
    (( ${#files[@]} > 0 )); tar --no-recursion -czf - -- "${files[@]}"'''
    data={}
    with subprocess.Popen([sys.executable,'-B',ROOT/'src/astra_remote.py','ssh',cmd],stdout=subprocess.PIPE) as child:
        with tarfile.open(fileobj=child.stdout,mode='r|gz') as arc:
            for member in arc:
                name=Path(member.name)
                require(member.isfile() and not name.is_absolute() and '..' not in name.parts
                        and member.name.startswith(prefix) and any(name.match(p) for p in patterns),
                        'Invalid remote member')
                dst=ROOT/name
                capacity-=member.size
                require(dst.resolve()==dst and dst not in data and capacity>=0 and member.size<=6*1024**2,
                        'Invalid path or receipt size')
                content=arc.extractfile(member).read()
                require(len(content)==member.size and (not dst.exists() or dst.read_bytes()==content),
                        f'Changed receipt {name}')
                data[dst]=content
        require(child.wait()==0 and data,'Transfer failed')
    for dst,content in data.items():
        if not dst.exists():
            dst.parent.mkdir(parents=True,exist_ok=True)
            with dst.open('xb') as f: f.write(content)
        require(dst.read_bytes()==content,'Local readback failed')
    print(f'{len(data)} verified System C receipts, {sum(map(len,data.values()))} bytes')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('patterns',nargs='+',help='unexpanded globs relative to results/astra_sysC')
    collect(p.parse_args().patterns)
