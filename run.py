"""Retrospective, pool-based BO benchmark; run from repository root."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import json, pathlib, time, warnings
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=pathlib.Path(__file__).resolve().parent
C=json.loads((ROOT/'config.json').read_text()); R=ROOT/'results'; F=ROOT/'figures'
R.mkdir(exist_ok=True); F.mkdir(exist_ok=True)
RE=['Sc','Y','La','Ce','Pr','Nd','Gd','Tb','Dy','Ho','Er','Yb']
METHODS=['Random','BO-UCB','Safe-UCB']

def load():
    raw=pd.read_csv(ROOT/C['source']); elems=list(raw.columns[4:35]); assert len(raw)==916 and len(elems)==31
    assert raw[elems+['YS(MPa)','UTS(MPa)','Ductility','Coded']].notna().all().all()
    rf=raw.loc[(raw[RE]==0).all(axis=1)].copy(); rf['source_row']=rf.index+2
    assert len(rf)==482
    g=rf.groupby(elems+['Coded'],as_index=False,sort=True).agg(YS=('YS(MPa)','median'),EL=('Ductility','median'),UTS=('UTS(MPa)','median'),n=('Ductility','size'),source_rows=('source_row',lambda x:';'.join(map(str,x))), names=('Name',lambda x:';'.join(sorted(set(x)))))
    assert len(g)==346 and not g.duplicated(elems+['Coded']).any()
    g.insert(0,'id',np.arange(len(g)))
    # Fixed input-only transform; no fitting to hidden labels or unseen data statistics.
    solutes=[x for x in elems if x!='Mg' and x not in RE and x!='Be']
    X=np.column_stack([np.log1p(g[solutes].to_numpy()),np.eye(6)[g.Coded.to_numpy()-1]])
    return g, X, solutes

class Oracle:
    def __init__(self,labels): self.__labels=labels.copy(); self.seen=set(); self.log=[]
    def query(self,idx):
        idx=int(idx); assert idx not in self.seen
        self.seen.add(idx); y=self.__labels[idx].copy(); self.log.append((idx,*y)); return y

# Exact GP with isotropic Matern 5/2, constant mean (observed average), fitted amplitude,
# length scale and independent observation noise. Outputs normalized on queried labels only.
def gp(X, ids, y):
    ym=float(np.mean(y)); ys=max(float(np.std(y)),1e-6); z=(y-ym)/ys
    D=cdist(X[ids],X[ids]); Dt=cdist(X[ids],X)
    def corr(d,l):
        r=np.sqrt(5)*d/l; return (1+r+r*r/3)*np.exp(-r)
    def fit(theta, posterior=False):
        a,l,n=np.exp(theta); K=a*corr(D,l)+(n+1e-8)*np.eye(len(ids))
        L=cho_factor(K,lower=True,check_finite=False); alpha=cho_solve(L,z,check_finite=False)
        if posterior:
            k=a*corr(Dt,l); mu=ym+ys*(k.T@alpha)
            var=np.maximum(a-np.sum(k*cho_solve(L,k,check_finite=False),axis=0),1e-12)
            return mu,ys*np.sqrt(var),np.exp(theta)
        return .5*(z@alpha)+np.log(np.diag(L[0])).sum()+.5*len(ids)*np.log(2*np.pi)
    opt=minimize(fit,np.log([1,2,.1]),method='L-BFGS-B',bounds=[(-4,4),(-2.3,3),(-4.6,.7)],options={'maxiter':35})
    # Bounded optimizer may stop at maxiter; finite solution is still usable.
    assert np.isfinite(opt.fun)
    return fit(opt.x,True)

def campaign(X, oracle, initial, budget, method, rng):
    ids=[]; obs=[]; rows=[]; states=[]; stop='budget'; started=time.perf_counter()
    for step in range(budget):
        predicted=np.nan; uncertainty=np.nan; safe_lcb=np.nan; n_safe=np.nan; theta_y=[np.nan]*3; theta_e=[np.nan]*3
        if step<len(initial): idx=int(initial[step]); phase='initial'
        else:
            avail=np.ones(len(X),bool); avail[ids]=False; phase='acquisition'
            if method=='Random': idx=int(rng.choice(np.flatnonzero(avail)))
            else:
                y=np.asarray(obs); mu,s,theta_y=gp(X,ids,y[:,0]); score=mu+C['beta']*s
                if method=='Safe-UCB':
                    em,es,theta_e=gp(X,ids,y[:,1]); lcb=em-C['beta']*es
                    avail &= lcb>=C['elongation_min']; n_safe=int(avail.sum())
                    states.append((step+1,n_safe,float(np.max(lcb[np.setdiff1d(np.arange(len(X)),ids)]))))
                    if not avail.any(): stop='empty_safe_set'; break
                idx=int(np.argmax(np.where(avail,score,-np.inf))); predicted=mu[idx]; uncertainty=s[idx]
                if method=='Safe-UCB': safe_lcb=lcb[idx]
        assert idx not in ids
        qt=time.perf_counter(); val=oracle.query(idx); lookup_seconds=time.perf_counter()-qt; ids.append(idx); obs.append(val)
        rows.append(dict(query=step+1,id=idx,phase=phase,elapsed_seconds=time.perf_counter()-started,lookup_seconds=lookup_seconds,YS=val[0],EL=val[1],predicted_YS=predicted,YS_sd=uncertainty,EL_lcb=safe_lcb,safe_set_size=n_safe,YS_amp=theta_y[0],YS_length=theta_y[1],YS_noise=theta_y[2],EL_amp=theta_e[0],EL_length=theta_e[1],EL_noise=theta_e[2],oracle='frozen grouped literature median'))
    assert len(oracle.seen)==len(ids)==len(rows) and len(ids)<=budget
    return rows,states,stop

def main():
    g,X,solutes=load(); g.to_csv(R/'pool.csv',index=False); labels=g[['YS','EL']].to_numpy(); budget=min(C['max_queries'],int(len(g)*C['pool_fraction']))
    allrows=[]; curves=[]; summ=[]; state_rows=[]
    for seed in C['seeds']:
        init=np.random.default_rng(seed).choice(len(g),C['initial_queries'],replace=False)
        for method in METHODS:
            t=time.perf_counter(); oracle=Oracle(labels); rows,states,stop=campaign(X,oracle,init,budget,method,np.random.default_rng(seed+10000)); runtime=time.perf_counter()-t
            for row in rows: row.update(seed=seed,method=method)
            allrows.extend(rows)
            for step,ns,mx in states: state_rows.append(dict(seed=seed,method=method,query=step,safe_set_size=ns,max_EL_lcb=mx))
            best=np.nan; failures=0; hit=None; initial_fail=0
            for i in range(budget):
                active=i<len(rows)
                if active:
                    y,e=rows[i]['YS'],rows[i]['EL']; good=e>=C['elongation_min']; failures+=int(not good)
                    if i<C['initial_queries']: initial_fail+=int(not good)
                    if good: best=y if np.isnan(best) else max(y,best)
                    if good and y>=C['ys_target'] and hit is None: hit=i+1
                curves.append(dict(seed=seed,method=method,query=i+1,best_feasible_YS=best,cumulative_failures=failures,queried=active,found_feasible=not np.isnan(best)))
            summ.append(dict(seed=seed,method=method,queries=len(rows),best_feasible_YS=best,failures=failures,initial_failures=initial_fail,adaptive_failures=failures-initial_fail,hit=hit is not None,query_to_target=hit if hit else budget+1,stop=stop,runtime_seconds=runtime))
        print('seed',seed,'complete',flush=True)
    log=pd.DataFrame(allrows); log.to_csv(R/'query_log.csv',index=False); log.merge(g[['id']+solutes+['Mg','Coded','source_rows']],on='id').to_csv(R/'query_log_with_inputs.csv',index=False)
    pd.DataFrame(state_rows).to_csv(R/'safe_set_history.csv',index=False); cur=pd.DataFrame(curves); cur.to_csv(R/'curves.csv',index=False); su=pd.DataFrame(summ); su.to_csv(R/'runs.csv',index=False)
    stats=su.groupby('method').agg(n=('seed','size'),best_mean=('best_feasible_YS','mean'),best_sd=('best_feasible_YS','std'),best_n=('best_feasible_YS','count'),fail_mean=('failures','mean'),fail_sd=('failures','std'),adaptive_fail_mean=('adaptive_failures','mean'),adaptive_fail_sd=('adaptive_failures','std'),hit_rate=('hit','mean'),restricted_mean_q=('query_to_target','mean'),query_mean=('queries','mean'),stopped=('stop',lambda x:(x!='budget').sum())).reindex(METHODS)
    stats['AF_restricted']=stats.loc['Random','restricted_mean_q']/stats['restricted_mean_q']; stats['adaptive_failure_fraction_pooled']=su.groupby('method').adaptive_failures.sum()/(su.groupby('method').queries.sum()-C['initial_queries']*len(C['seeds'])); stats.to_csv(R/'summary.csv')
    # Basic replay/no-peeking checks: unique query IDs; identical initial IDs; log values match oracle;
    # safe acquisition choices satisfy predicted bound; actual safety may still be violated.
    assert not log.duplicated(['seed','method','id']).any()
    for seed in C['seeds']:
        initlog=log[(log.seed==seed)&(log.phase=='initial')].pivot(index='query',columns='method',values='id'); assert (initlog.nunique(axis=1)==1).all()
    safe=log[(log.method=='Safe-UCB')&(log.phase=='acquisition')]; assert (safe.EL_lcb>=C['elongation_min']).all()
    assert np.allclose(log[['YS','EL']].to_numpy(),labels[log.id])
    assert (log.groupby(['seed','method']).size()<=budget).all()
    # Deliberately isolate evaluation from acquisition. All-label summaries only after campaigns.
    print('pool',len(g),'budget',budget,'feasible',sum(g.EL>=C['elongation_min']),'target',sum((g.EL>=C['elongation_min'])&(g.YS>=C['ys_target'])))
    print(stats.to_string()); figures(g,cur,su,stats,pd.DataFrame(state_rows),budget)

def figures(g,cur,su,stats,states,budget):
    plt.rcParams.update({'font.size':13,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':240})
    colors={'Random':'#777777','BO-UCB':'#2468a2','Safe-UCB':'#00866a'}
    def save(fig,name): fig.tight_layout(); fig.savefig(F/(name+'.png'),bbox_inches='tight'); fig.savefig(F/(name+'.pdf'),bbox_inches='tight'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.5)); good=g.EL>=C['elongation_min']; ax.scatter(g.loc[~good,'EL'],g.loc[~good,'YS'],s=20,c='#999999',alpha=.6,label='Infeasible'); ax.scatter(g.loc[good,'EL'],g.loc[good,'YS'],s=23,c='#00866a',alpha=.7,label='Feasible'); ax.axvline(10,ls='--',c='black'); ax.axhline(C['ys_target'],ls=':',c='#2468a2'); ax.set(xlabel='Elongation (%)',ylabel='Yield strength (MPa)'); ax.legend(); save(fig,'01_pool')
    for key,yl,name in [('best_feasible_YS','Best feasible YS (MPa)','02_best_feasible'),('cumulative_failures','Cumulative violations','03_violations')]:
        fig,ax=plt.subplots(figsize=(7,4.5));
        for m in METHODS:
            a=cur[cur.method==m].groupby('query')[key].agg(['mean','std']); x=a.index.to_numpy(); y=a['mean'].to_numpy(); sd=a['std'].fillna(0).to_numpy(); ax.plot(x,y,label=m,c=colors[m],lw=2); ax.fill_between(x,y-sd,y+sd,color=colors[m],alpha=.12)
        ax.axvline(C['initial_queries'],c='black',ls=':',lw=1); ax.set(xlabel='Query budget position',ylabel=yl,xlim=(1,budget)); ax.legend(); save(fig,name)
    fig,ax=plt.subplots(figsize=(6.5,4.3)); ax.bar(METHODS,stats.hit_rate*100,color=[colors[m] for m in METHODS]); ax.set(ylabel='Target attainment (%)',ylim=(0,105)); save(fig,'04_target_hit')
    # Diagnostic across all seeds at the first adaptive decision.
    a=states[states['query']==C['initial_queries']+1].sort_values('seed'); fig,ax=plt.subplots(figsize=(7,4.5)); ax.bar(a.seed,a.max_EL_lcb,color=np.where(a.safe_set_size>0,'#00866a','#999999')); ax.axhline(C['elongation_min'],ls='--',c='black',label='Safety threshold'); ax.set(xlabel='Random seed',ylabel='Maximum EL lower confidence bound (%)',xticks=[0,4,8,12,16,19]); ax.legend(); save(fig,'05_safe_set_failure')
    fig,ax=plt.subplots(figsize=(7,4.5));
    for m in METHODS:
        a=cur[cur.method==m].groupby('query').found_feasible.mean(); ax.plot(a.index,a*100,label=m,c=colors[m]);
    ax.set(xlabel='Query budget position',ylabel='Runs with feasible incumbent (%)',ylim=(0,105)); ax.legend(); save(fig,'06_feasible_coverage')
if __name__=='__main__': main()
