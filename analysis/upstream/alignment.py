"""Do robots that share estimates end up wrong in the same direction? (writes pb_03_copied_errors/alignment.json)
Mean cosine between the error vectors of robot pairs within 7u and beyond 30u, and how independent a receiver's senders are.

usage: python alignment.py DIR200 DIR50 [--out alignment.json]
  DIR200   cells n200_{silent,once,honest}_r{1..5} with their .probe.npz logs (pb_03_copied_errors/evals)
  DIR50    cells n50_{silent,once,honest}_r{1..10} with their .probe.npz logs (pb_02_density200/evals)

The logs are too large for the bundle (about 6 GB). cells/rerun_cell.py writes them again next to each new cell."""
import argparse
import json,os,numpy as np
from concurrent.futures import ProcessPoolExecutor
T={2:12.706,3:4.303,4:3.182,5:2.776,6:2.571,7:2.447,8:2.365,9:2.306,10:2.262}
def cell(k):
    k,d=k;n,a,r=k;f=os.path.join(d,'%s_%s_r%d'%k)
    if not os.path.exists(f+'.json'): return k,None
    o={}
    z=np.load(f+'.probe.npz');t=z['traj'];c={q:i for i,q in enumerate(z['traj_fields'])}
    t=t[(t[:,c['conf']]>=.85)&(t[:,c['tick']]>=1180)]
    P={'near':{},'far':{}};bins=np.round(t[:,c['tick']]/20).astype(int)
    for a_ in np.unique(t[:,c['arena']]):
        for b in range(60,401,5):
            q=t[(t[:,c['arena']]==a_)&(bins==b)]
            if len(q)<2: continue
            q=q[np.unique(q[:,c['robot']],return_index=True)[1]]
            e=q[:,[c['ex'],c['ey']]].astype(float);m=np.linalg.norm(e,axis=1);q=q[m>1e-6];e=e[m>1e-6]/m[m>1e-6][:,None]
            p=q[:,[c['px'],c['py']]];D=np.linalg.norm(p[:,None]-p[None],axis=-1);C=e@e.T;i,j=np.triu_indices(len(q),1);dd=D[i,j]
            for nm,s in(('near',dd<7),('far',dd>30)):
                for x,y in zip(i[s],j[s]): P[nm].setdefault((a_,q[x,c['robot']],q[y,c['robot']]),[]).append(C[x,y])
    for nm in P:
        v=np.array([np.mean(q) for q in P[nm].values()]);o[nm]=v.mean();o[nm+'_n']=len(v);o[nm+'45']=(v>.7071).mean()
    if a=='once':
        # errors of the distinct senders each receiver used, at the time it used them
        tr={}
        for q in z['traj']: tr.setdefault((q[c['arena']],q[c['robot']]),[]).append((q[c['tick']],q[c['ex']],q[c['ey']]))
        tr={k_:np.array(v) for k_,v in tr.items()}
        e=z['events'];g={q:i for i,q in enumerate(z['event_fields'])};u=e[(e[:,g['fused']]>.5)&(e[:,g['stopped']]<.5)];G={}
        for w in u:
            h=tr.get((w[g['arena']],w[g['sender']]))
            if h is not None: G.setdefault((w[g['arena']],w[g['recv']]),[]).append(h[np.abs(h[:,0]-w[g['tick']]).argmin(),1:])
        R=[(len(v),(np.mean(v,0)**2).sum()/np.mean((np.array(v)**2).sum(1))) for v in G.values() if len(v)>=4]
        o['nsend']=np.mean([q[0] for q in R]) if R else np.nan;o['ratio']=np.mean([q[1] for q in R]) if R else np.nan;o['indep']=np.mean([1/q[0] for q in R]) if R else np.nan
    return k,o
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dir200');ap.add_argument('dir50');ap.add_argument('--out',default='alignment.json');A=ap.parse_args()
    K=[('n200',a,r) for a in('silent','once','honest') for r in range(1,6)]+[('n50',a,r) for a in('silent','once','honest') for r in range(1,11)]
    with ProcessPoolExecutor(4) as x: D=dict(x.map(cell,[(k,A.dir200 if k[0]=='n200' else A.dir50) for k in K]))
    for n in('n200','n50'):
        for a in('silent','once','honest'):
            R=[r for r in range(1,11) if D.get((n,a,r))]
            if not R: continue
            g=lambda a,m,R:np.array([D[(n,a,r)][m] for r in R],float)
            print(n,a,'runs',len(R),'near %.2f (within 45deg %.0f%%, %d pairs) far %.2f'%(g(a,'near',R).mean(),100*g(a,'near45',R).mean(),g(a,'near_n',R).sum(),g(a,'far',R).mean()))
            if a=='once': print('   sources per receiver %.1f: |mean e|^2/mean|e|^2 = %.2f, independent would be %.2f'%tuple(np.nanmean(g(a,m,R)) for m in('nsend','ratio','indep')))
            Q=[r for r in R if D.get((n,'silent',r))]
            if a!='silent' and len(Q)>1:
                for m in('near','far'):
                    x=g(a,m,Q)-g('silent',m,Q);h=T[len(Q)]*x.std(ddof=1)/len(x)**.5;print('   %s vs silent %+.2f [%+.2f, %+.2f] up in %d/%d'%(m,x.mean(),x.mean()-h,x.mean()+h,(x>0).sum(),len(x)))
    json.dump({'%s_%s_r%d'%k:{m:float(v) for m,v in o.items()} for k,o in D.items() if o},open(A.out,'w'),indent=1)
