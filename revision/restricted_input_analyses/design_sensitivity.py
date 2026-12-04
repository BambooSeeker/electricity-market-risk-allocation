"""Replay the paper's two Zhejiang allocation branches without refitting."""
from pathlib import Path
from itertools import product
import argparse,json
import numpy as np
import pandas as pd

keys=['dc','ub','ud','ug','lb','ld','phi']
# Fractions in thousandths avoid floating-point errors at integer cutoffs.
levels=[[50,75,100],[325,350,400],[350,400,450],[400,500,600],[100,200,300],[100,200,300],[25,50,100]]
mid=tuple(v[1] for v in levels)
def run(audit,meta,out):
    x=pd.read_csv(audit,parse_dates=['time']).sort_values('time')
    assert x.time.is_unique and len(x)==7873 and x.negative_tail.sum()==624
    th=json.loads(meta.read_text(encoding='utf8'))['q60_threshold']
    monthly=[];allrows=[]
    for month,g in x.groupby('test_month'):
        n=len(g);k=(3*n+9)//10;idx=np.arange(n)
        y=g.negative_tail.values;e=g.negative_excess.values
        r=g.base_score.values;l=g.local_score.values;u=g.c22_deep_w20.values
        rank=np.rint(g.base_rank.values*n).astype(int)
        assert sorted(rank)==list(range(1,n+1))
        gate=g.net_load_pred.values>=th
        def order(score):return np.lexsort((idx,-score))
        orders={}
        for lb,ld in product(levels[4],levels[5]):
            ls=l if lb==200 else r+(lb/200)*(l-r)
            us=u if lb==ld==200 else ls+(ld/200)*(u-l)
            orders[lb,ld]=order(ls),order(us)
        def sets(t):
            dc,ub,ud,ug,lb,ld,phi=t;kc=n*(300-dc)//1000
            core=rank<=kc;lo,up=orders[lb,ld]
            def pick(maxrank,order):
                m=core.copy();ids=order[(rank[order]>kc)&(rank[order]<=n*maxrank//1000)]
                m[ids[:k-kc]]=True;return m
            start=pick(ub,lo);prot=pick(ud,up)
            free=np.zeros(n,bool);free[up[:k]]=True
            eligible=~start & (rank<=n*ug//1000)&gate
            add=up[eligible[up]];rem=idx[start&~core]
            rem=rem[np.lexsort((rem,r[rem]))];h=min(len(add),len(rem),k*phi//1000)
            final=start.copy();final[add[:h]]=True;final[rem[:h]]=False
            assert start.sum()==prot.sum()==final.sum()==k and final[core].all() and prot[core].all()
            return core,start,prot,free,final,len(add),h
        _,S,P,F,G,_,_=sets(mid)
        assert np.array_equal(S,g.start_alert) and np.array_equal(G,g.gate_alert) and np.array_equal(F,g.full_alert)
        for t in product(*levels):
            core,start,prot,free,final,eligible,h=sets(t)
            row=dict(zip(keys,[v/1000 for v in t]))
            row.update(month=month,core=core.sum(),eligible=eligible,pairs=h,K=k,events=y.sum(),excess=e.sum(),
              start_changes=(start&~S).sum(),protected_changes=(prot&~P).sum(),gate_changes=(final&~G).sum(),
              gated_event=y[final].sum(),protected_event=y[prot].sum(),gated_excess=e[final].sum(),protected_excess=e[prot].sum(),
              free_event=y[free].sum(),free_excess=e[free].sum(),local_pool=n*t[1]//1000-core.sum(),deep_pool=n*t[2]//1000-core.sum())
            allrows.append(row)
            if sum(a!=b for a,b in zip(t,mid))<=1:monthly.append(row)
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(monthly).to_csv(out/'monthly_one_factor.csv',index=False)
    allg=pd.DataFrame(allrows).groupby(keys).sum(numeric_only=True).reset_index()
    for branch in ['gated','protected','free']:
        allg[branch+'_R']=100*allg[branch+'_event']/allg.events
        allg[branch+'_ES']=100*allg[branch+'_excess']/allg.excess
    allg['protection_cost_ES']=allg.free_ES-allg.protected_ES
    assert (allg.K==2364).all() and len(allg)==2187
    allg.to_csv(out/'joint_grid.csv',index=False)
    diag=(allg[keys]!=(np.array(mid)/1000)).sum(axis=1)
    oat=allg[diag<=1].copy()
    oat['change']=['/'.join(k for k,v,mm in zip(keys,row,mid) if v!=mm/1000) or 'nominal' for row in oat[keys].values]
    assert len(oat)==15 and round(oat.loc[oat.change=='nominal','protected_ES'].item(),2)==84.70
    oat.to_csv(out/'one_factor.csv',index=False)
    print(oat[['change','core','eligible','pairs','start_changes','gate_changes','protected_changes','protected_R','protected_ES','gated_R','gated_ES','protection_cost_ES']].round(3).to_string(index=False))
    print(allg[['pairs','protected_R','protected_ES','gated_R','gated_ES']].agg(['min','max']).round(3))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['audit','meta','out']:p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
