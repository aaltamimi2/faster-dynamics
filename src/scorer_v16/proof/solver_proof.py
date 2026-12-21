import sys,os,re,json,subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, importlib.util
# Pre-data proof of gate (c): engine pressure against the FP64 oracle with the exact constraint virial, on every archived 2C end state.
# Environment: W work folder with cpt/ (archived checkpoints), A tree that holds readback2c/ and v140/, FX fixture folder.
R=Path(__file__).resolve().parents[2]; W,A,FX=(Path(os.environ[k]) for k in ('W','A','FX')); GMX=str(A/'v140/build/bin/gmx')
def mod(p,n):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
o=mod(R/'scorer_v15/opus_v73_oracle.py','o'); c=mod(R/'scorer_v16/constr_fp64.py','c')
def dump(tpr,tag):
    f=W/f'dump_{tag}.txt'
    if not f.exists(): f.write_text(subprocess.run([GMX,'-quiet','dump','-s',str(tpr)],capture_output=True,text=True,check=True).stdout)
    return f
def one(rel):
    leg=rel[:-len('/state.cpt')]; p=leg.split('/'); sysn,model,ens=p[3],p[4],p[5]; neutral='reference' in p and sysn!='MEM_NEUT_SC13'
    tag=leg.replace('/','_'); trr=W/f'{tag}.trr'
    if not trr.exists(): subprocess.run([GMX,'-quiet','trjconv','-f',str(W/'cpt'/rel),'-s',str(FX/sysn/('rf' if (FX/sysn/'rf/prod.tpr').exists() else 'pme')/'prod.tpr'),'-o',str(trr)],input='0\n',text=True,capture_output=True,check=True,env=dict(os.environ,GMX_MAXBACKUP='-1'))
    fr=o.read_trr(trr)[-1]; step=int(round(fr.time/0.02)) if hasattr(fr,'time') else int(round(fr.t/0.02))
    el='rf' if model in('rf','none') else 'pme'
    tpr=(W/'cpt/runs/drift/p1/MEM_POPC_POPG_Q4/rf/npt/reference/input/neutral.tpr') if neutral else FX/sysn/el/'prod.tpr'
    lit=o.parse_top_literals(FX/sysn/'system.top')
    if neutral:
        for m in lit.values(): m['q']=[0.]*len(m['q'])
    s=o.build_system(o.parse_tpr_dump(dump(tpr,f"{sysn}_{'neutral' if neutral else el}").read_text()),lit)
    x,v,box=(np.asarray(a,float) for a in (fr.x,fr.v,fr.box))
    d,z=o.evaluate(s,x,box,{'stock_acc':False})
    if 'target' in d: F=z['F_target_total']; vf=np.array(d['target']['virial_exact_ewald'])
    else: F=z['F']; vf=np.array(d['virial'])
    r=c.pressure(o,s,x,v,F,vf,box,.02)
    kv=[dict(t.split('=',1) for t in l.split()[1:]) for l in open(A/'readback2c'/leg/'mdrun.out',errors='replace') if l.startswith(f'GMX5X_SCALAR step={step} ')]
    if kv: h={k:float.fromhex(q) for k,q in kv[-1].items() if 'x' in q}
    else:
        T=['Pressure','Kinetic-En.','LJ-(SR)','Vir-XX','Vir-YY','Vir-ZZ','Box-X','Box-Y','Box-Z']; xv=W/f'{tag}.xvg'
        subprocess.run([GMX,'-quiet','energy','-f',str(A/'readback2c'/leg/'ener.edr'),'-dp','-o',str(xv)],input='\n'.join(T)+'\n0\n',text=True,capture_output=True,check=True,env=dict(os.environ,GMX_MAXBACKUP='-1'))
        q=o.parse_xvg(xv.read_text()); print(leg,'read from the energy file, terms',list(q)[:12],flush=True); tm=q[[k for k in q if 'ime' in k][0]] if any('ime' in k for k in q) else None
        g=lambda n:q[n][-1]; h={'pressure':g('Pressure'),'kinetic':g('Kinetic En.'),'lj':g('LJ (SR)'),'vxx':g('Vir-XX'),'vyy':g('Vir-YY'),'vzz':g('Vir-ZZ'),'Lx':g('Box-X'),'Ly':g('Box-Y'),'Lz':g('Box-Z')}
    box_same=[np.float32(h['L'+a])==np.float32(fr.box[i,i]) for i,a in enumerate('xyz')]
    ve=np.array([h['v'+a+a] for a in 'xyz'])
    return dict(leg=leg.replace('runs/drift/',''),step=step,trr_step=int(fr.step),n=s.natoms,q=int(np.count_nonzero(s.q)),box=all(box_same),P=h['pressure'],dP=h['pressure']-r['P'],dP_noc=h['pressure']-r['P_without_constraints'],
        dK=h['kinetic']-r['kinetic'],dvir=(ve-np.diag(r['vir_total'])).tolist(),con=float(np.trace(r['vir_constr'])),dLJ=h['lj']-d['energies']['LJ (SR)'],info=r['info'])
if __name__=='__main__':
    L=sorted(str(q.relative_to(W/'cpt')) for q in (W/'cpt').rglob('state.cpt')); 
    for sysn,el in {(l.split('/')[3],'rf' if l.split('/')[4] in('rf','none') else 'pme') for l in L}: dump(FX/sysn/el/'prod.tpr',f'{sysn}_{el}')
    dump(W/'cpt/runs/drift/p1/MEM_POPC_POPG_Q4/rf/npt/reference/input/neutral.tpr','MEM_POPC_POPG_Q4_neutral')
    with ProcessPoolExecutor(int(os.environ.get('NP','6'))) as ex: Z=list(ex.map(one,L))
    json.dump(Z,open(W/'proof.json','w'),indent=1)
    for z in Z: print(f"{z['leg']:<52} P {z['P']:8.3f}  dP {z['dP']:+.5f}  without constraints {z['dP_noc']:+9.3f}  dK {z['dK']:+.4f}  dvir {' '.join('%+.4f'%q for q in z['dvir'])}  box {z['box']} dev {z['info'].get('max_rel_dev',0):.0e} it {z['info'].get('iterations',0)} start {z['info'].get('start_rel_dev',0):.0e}")
