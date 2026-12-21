"""Null calibration of the live-vs-guard ordinary-step binding: 3 'live' + 1 'guard' drawn from the 20 same-engine continuations of
each archived restart seam; T = mean rms dx (guard vs live) / max pair rms dx (live)."""
import sys,json,itertools,importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
R=Path(__file__).resolve().parents[2]/'scorer_v15'
def mod(p,n):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
o=mod(R/'opus_v73_oracle.py','o'); j=mod(R/'opus_v73_scorer.py','j')
def arm(d):
    d=Path(d); N=int(d.name[1:].split('-')[0]); fr=[]
    for k in range(20):
        f={q.step:q for q in o.read_trr(d/'proof'/f'null-{k:02d}'/'diagnostic.trr')}; fr.append(f)
    out={'arm':'/'.join(d.parts[-4:]),'steps':sorted(fr[0])[:6],'fields':{int(s):[k for k in 'xvf' if getattr(fr[0][s],k) is not None] for s in sorted(fr[0])[:4]}}
    rng=np.random.default_rng(1)
    for h in (100,1000):
        if N+h not in fr[0]: continue
        for fld in 'xv':
            if any(getattr(f[N+h],fld) is None for f in fr): continue
            Q=[getattr(f[N+h],fld).astype(float) for f in fr]; box=fr[0][N+h].box.astype(float); D=np.zeros((20,20))
            for a in range(20):
                for b in range(a):
                    d_=Q[a]-Q[b]
                    if fld=='x': L=np.diag(box); d_-=np.round(d_/L)*L
                    D[a,b]=D[b,a]=np.sqrt(np.mean(np.sum(d_*d_,1)))
            T=[]
            for _ in range(4000):
                p=rng.choice(20,4,replace=False); live=p[:3]; g=p[3]; e=max(D[a,b] for a,b in itertools.combinations(live,2)); T.append(D[g,live].mean()/e if e>0 else np.nan)
            T=np.array(T); iu=np.triu_indices(20,1)
            out[f'{fld}{h}']={'med':float(np.median(D[iu])),'min':float(D[iu].min()),'max':float(D[iu].max()),'T99':float(np.nanquantile(T,.99)),'Tmax':float(np.nanmax(T)),'nan':int(np.isnan(T).sum()),'P3':float(np.nanmean(T>3))}
    return out
if __name__=='__main__':
    roots=[Path(sys.argv[1])/'runs/restart',Path(sys.argv[2])/'runs/restart']
    L=sorted(str(p) for r in roots for p in r.glob('*/*/N*-R1') if 'no-R1' not in p.name)
    with ProcessPoolExecutor(6) as ex: Z=list(ex.map(arm,L))
    json.dump(Z,open(sys.argv[3],'w'),indent=1)
    print(Z[0]['steps'],Z[0]['fields'])
    for z in Z:
        print(f"{z['arm']:<44}",' '.join(f"{k}: med {v['med']:.2e} [{v['min']:.1e},{v['max']:.1e}] T99 {v['T99']:.2f} max {v['Tmax']:.2f} P3 {v['P3']:.4f} |" for k,v in z.items() if isinstance(v,dict) and 'med' in v))
