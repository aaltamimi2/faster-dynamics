import sys,os,json,numpy as np
os.environ.setdefault('W',sys.argv[1]); sys.argv=[sys.argv[0]]; sys.path.insert(0,os.environ['W'])
import proof as p; o,c=p.o,p.c
def lincs(pr,d,x,xp,im,box,order=8,it=2,f=np.float64):
    "the engine's triangle LINCS (Neumann order+1+order terms, `it` rotational iterations) for isolated triangles, precision f"
    L=np.diag(box).astype(f); mi=lambda r:r-L*np.rint(r/L); comps=c.components(pr); 
    out=np.zeros((3,3)); 
    for cs in comps:
        P=pr[cs]; D=d[cs].astype(f); r0=mi((x[P[:,0]]-x[P[:,1]])).astype(f); u=(r0/np.sqrt((r0*r0).sum(1))[:,None]).astype(f); s=(1/np.sqrt(im[P[:,0]]+im[P[:,1]])).astype(f)
        A=np.zeros((3,3),f)
        for a in range(3):
            for b in range(3):
                if a!=b:
                    for ia,sa in((P[a,0],1),(P[a,1],-1)):
                        for ib,sb in((P[b,0],1),(P[b,1],-1)):
                            if ia==ib: A[a,b]-=f(sa*sb*im[ia])*s[a]*s[b]*(u[a]@u[b])
        S=np.eye(3,dtype=f); T=np.eye(3,dtype=f)
        for _ in range(order+order): T=T@A; S=S+T
        X={int(i):xp[i].astype(f).copy() for i in np.unique(P)}; lag=np.zeros(3,f)
        def app(r):
            m=s*(S@r); 
            for b in range(3): X[int(P[b,0])]-=f(im[P[b,0]])*m[b]*u[b]; X[int(P[b,1])]+=f(im[P[b,1]])*m[b]*u[b]
            return m
        lag+=app(s*np.array([u[b]@mi(X[int(P[b,0])]-X[int(P[b,1])])-D[b] for b in range(3)],f))
        for _ in range(it):
            q=[]
            for b in range(3):
                r=mi(X[int(P[b,0])]-X[int(P[b,1])]); e=2*D[b]*D[b]-r@r; q.append(s[b]*(D[b]-np.sqrt(e)))
            lag+=app(np.array(q,f))
        for b in range(3): out+=0.5*float(D[b]*lag[b])*np.outer(u[b],u[b]).astype(float)
    return out/.02**2
R={z['leg']:z for z in json.load(open(p.W/'proof.json'))}
for leg in ('primary/MEM_POPC_POPG_Q4/rf/npt/candidate','primary/MEM_POPC_POPG_Q4/spme/npt/candidate','primary/MEM_POPC_POPG_Q4/direct/npt/candidate','p1/MEM_POPC_POPG_Q4/rf/npt/candidate','primary/MEM_NEUT_SC13/none/nvt/candidate','primary/MEM_NEUT_SC13/none/npt/candidate'):
    q=leg.split('/'); el='rf' if q[2] in('rf','none') else 'pme'; s=o.build_system(o.parse_tpr_dump((p.W/f'dump_{q[1]}_{el}.txt').read_text()),o.parse_top_literals(p.FX/q[1]/'system.top'))
    fr=o.read_trr(p.W/('runs_drift_'+leg.replace('/','_')+'.trr'))[-1]; x,v,box=(np.asarray(a,float) for a in(fr.x,fr.v,fr.box)); dd,z=o.evaluate(s,x,box,{'stock_acc':False}); F=z['F_target_total'] if 'target' in dd else z['F']
    im=np.where(s.mass>0,1/np.where(s.mass>0,s.mass,1),0); xp=x+.02*(v+.02*F*im[:,None]); pr,d=s.terms['CONSTR']['atoms'],s.terms['CONSTR']['p'][:,0]
    dx,lam,r0,i=c.solve(pr,d,x,xp,im,box); u=r0/np.linalg.norm(r0,axis=1)[:,None]; ex=-.5*np.einsum('c,ca,cb->ab',lam/.02**2,r0,u); em=lincs(pr,d,x,xp,im,box); ob=np.array(R[leg]['dvir'])
    print(f"{leg:<48} engine-exact {np.round(ob,3)}  LINCS64-exact {np.round(np.diag(em-ex),3)}  engine-LINCS64 {np.round(ob-np.diag(em-ex),3)}  trace left {float((ob-np.diag(em-ex)).sum()):+.3f}",flush=True)
