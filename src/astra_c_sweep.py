#!/usr/bin/env python3
"""System C short screening, separate from locked stock and crossover timings."""
import argparse, csv, json, os, random, re
from pathlib import Path
import astra_sweep
from verify_equiv import ROOT, require

VERSIONS = ('main','v2026.4','v2025.6')
TREE = ROOT / 'results/astra_sysC'

def grid():
    yield 'default',['--ntomp','0','--pin','auto','--default-offload']
    for nt in (4,8,12,16,32):
        for bond,update in [('gpu','gpu')]+([('cpu','gpu'),('gpu','cpu')] if nt==8 else []):
            for graph in ((False,True) if update=='gpu' else (False,)):
                for tune in (True,False):
                    label=f'{bond[0]}{update[0]}{int(graph)}{int(tune)}t{nt}'
                    opt=['--ntomp',str(nt),'--pin','on','--bonded',bond,'--update',update,'--pme','gpu',
                         '--tunepme' if tune else '--no-tunepme']
                    yield label,opt+(['--graph'] if graph else [])
def run(args):
    require(ROOT==Path('/workspace/gmx5x-lab'),'Use only the leased benchmark host')
    cases=list(grid())
    jobs=[(v,k,flags) for v in args.versions.split(',') for k,flags in cases if not args.only or k in args.only.split(',')]
    require(jobs and all(v in VERSIONS for v,k,f in jobs) and args.tag.isalnum(),'Check sweep labels')
    random.Random(762).shuffle(jobs)
    report=TREE/(args.tag+'.tsv')
    rows=[]
    print('Cases',len(jobs),'reset',args.reset,'steps',args.steps,flush=True)
    for i,(v,k,flags) in enumerate(jobs):
        print(i+1,v,flush=True)
        suite=TREE/v
        row=astra_sweep.pilot(suite,ROOT/'build'/v/'bin/gmx','C',args.tag+'-'+k,flags,args.steps,args.reset)
        row['version']=v
        rows.append(row)
        with report.with_suffix('.tmp').open('w') as fp:
            writer=csv.DictWriter(fp,fieldnames=row.keys(),delimiter='\t')
            writer.writeheader()
            writer.writerows(sorted(rows,key=lambda r:-float(r['ns_day'] or 0)))
        os.replace(report.with_suffix('.tmp'),report)
        require(i<2 or any(r['ns_day'] for r in rows[-3:]),'Three consecutive failures')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',default='grid')
    p.add_argument('--steps',type=int,default=16500)
    p.add_argument('--reset',type=int,default=12000)
    p.add_argument('--versions',default=','.join(VERSIONS))
    p.add_argument('--only')
    run(p.parse_args())
