"""Conditional replay on authorized Zhejiang exports. Only aggregates are written."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

def run(pred, audit, out, draws=1000):
    alpha=np.array([.05,.1,.2], dtype=np.float32)
    cols=lambda name:[f'c31_{name}_q{i:02d}' for i in [5,10,20]]
    use=['time','tau_negative','spread_rt_minus_da','c31_tail_prob_iso','c31_tail_prob_raw','c31_conf_expected_shortfall','negative_excess','test_month']+cols('raw')+cols('conf')
    x=pd.read_csv(pred,usecols=use,parse_dates=['time']).set_index('time').sort_index()
    a=pd.read_csv(audit,parse_dates=['time']).set_index('time').sort_index()
    assert len(a)==7873 and a.index.is_unique and x.index.equals(a.index)
    assert a.test_month.equals(x.test_month)
    np.testing.assert_allclose(x.negative_excess,a.negative_excess)
    rng=np.random.default_rng(1606)
    rows=[];sim=[]
    for month,g in x.groupby('test_month'):
        start=pd.Timestamp(month+'-01'); hist=x[(x.index<start)&(x.index>=start-pd.Timedelta(days=56))]
        z=a.loc[g.index];n=len(z);k=(3*n+9)//10
        rank=np.rint(z.base_rank.to_numpy()*n).astype(int);core=rank<=9*n//40;pool=rank<=2*n//5
        raw=g[cols('raw')].to_numpy();arch=g[cols('conf')].to_numpy()
        prob=g.c31_tail_prob_iso.values; tau=g.tau_negative.values[:,None]; y=g.spread_rt_minus_da.values
        e=g.negative_excess.values
        # Ex-post severity stress only; this indicator never enters selection.
        deep=e>np.quantile(e[e>0],.9)
        def masks(s):
            order=np.argsort(-s,kind='stable');f=np.zeros(n,bool);f[order[:k]]=True
            m=core.copy();idx=order[pool[order]&~core[order]];m[idx[:k-core.sum()]]=True
            onlypool=np.zeros(n,bool);onlypool[order[pool[order]][:k]]=True
            return [f,m,onlypool]
        # Replace only the probability and severity ranks in the archived score.
        # Other terms (including the standalone q20 component) stay fixed.
        sev0=np.maximum(tau-arch,0).mean(axis=1)
        np.testing.assert_allclose(sev0,g.c31_conf_expected_shortfall,atol=3e-5)
        np.testing.assert_array_equal(rankdata(sev0),rankdata(g.c31_conf_expected_shortfall))
        p0,s0=rankdata(prob),rankdata(sev0)
        def scores(q,p,tilt):
            d=np.maximum(tau-q,0);sev=d[:,0] if tilt else d.mean(axis=1)
            return z.c22_deep_w20.values+(.2/(3*n))*(rankdata(p)-p0+rankdata(sev)-s0)
        s=scores(arch,prob,False)
        np.testing.assert_allclose(s,z.c22_deep_w20.values,atol=1e-12)
        ref=masks(z.c22_deep_w20.values);assert np.array_equal(ref[0],z.full_alert)
        def evaluate(q,p,tilt,scenario,j=-1):
            selected=masks(scores(q,p,tilt))
            if scenario=='archived': assert all(np.array_equal(v,w) for v,w in zip(selected,ref))
            for policy,m,b in zip(['full','protected','pool_only'],selected,ref):
                assert m.sum()==k and (policy!='protected' or m[core].all())
                diff=m.astype(int)-b.astype(int); de=diff@e; de_deep=diff@(e*deep)
                row=dict(month=month,scenario=scenario,draw=j,policy=policy,n=n,K=k,core=core.sum(),changes=(m&~b).sum(),core_lost=(core&~m).sum(),
                    events=z.negative_tail.sum(),hits=m@z.negative_tail.astype(int),E=e.sum(),capture=m@e,
                    in_E=e[m&~b].sum(),out_E=e[b&~m].sum(),in_deep=(deep&m&~b).sum(),out_deep=(deep&b&~m).sum(),
                    delta_E=de,deep_delta_E=de_deep,value=.5*(m@e)-4*k,delta_value=.5*de,stressed_delta_value=.5*(de+de_deep),
                    q10_hits=(y<=q[:,1]).sum())
                (rows if j<0 else sim).append(row)
        def recal(indices):
            err=hist[cols('raw')].to_numpy()-hist.spread_rt_minus_da.to_numpy()[:,None]
            offset=np.array([np.quantile(err[indices,i],1-float(q),method='higher') for i,q in enumerate(alpha)])
            return np.maximum.accumulate(raw-offset,axis=1)
        evaluate(arch,prob,False,'archived')
        evaluate(arch,g.c31_tail_prob_raw.values,False,'raw_probability')
        evaluate(raw,prob,False,'raw_quantiles')
        evaluate(arch,prob,True,'q05_severity')
        if month<'2025-11':continue
        d=(hist.index.normalize()-(start-pd.Timedelta(days=56))).days.to_numpy()
        assert len(np.unique(d))==56
        for days in [28,56]:
            q=recal(np.where(d>=56-days)[0]);evaluate(q,prob,False,f'past{days}')
        evaluate(q,prob,True,'past56_q05')
        days=[np.where(d==i)[0] for i in range(56)]
        for j in range(draws):
            blocks=rng.integers(0,56,size=8)
            indices=np.concatenate([days[(v+h)%56] for v in blocks for h in range(7)])
            evaluate(recal(indices),prob,False,'block56',j)
    out.mkdir(exist_ok=True,parents=True)
    r=pd.DataFrame(rows);r.to_csv(out/'monthly.csv',index=False)
    total=pd.concat([v.groupby(['scenario','policy']).sum(numeric_only=True).drop(columns='draw') for v in
        [r[r.month>='2025-11'],r[r.scenario.isin(['archived','raw_probability','raw_quantiles','q05_severity'])]]],
        keys=['four','six'],names=['period'])
    total['ES']=100*total.capture/total.E;total.to_csv(out/'scenarios.csv')
    st=pd.DataFrame(sim).groupby(['policy','draw']).sum(numeric_only=True)
    st.to_csv(out/'calibration_draws.csv');st.groupby('policy').quantile([.05,.5,.95]).to_csv(out/'draw_percentiles.csv')
    print(total[['K','changes','hits','ES','value','delta_value','stressed_delta_value']].round(2))
    print(st.groupby('policy')[['changes','delta_value','core_lost']].quantile([.05,.5,.95]))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['pred','audit','out']:p.add_argument('--'+key,type=Path,required=True)
    run(**vars(p.parse_args()))
