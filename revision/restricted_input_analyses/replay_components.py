"""Replay frozen Zhejiang score components. Inputs require data-holder authorization."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def run(predictions, audit, output):
    a=pd.read_csv(audit,parse_dates=["time"]).sort_values("time").set_index("time")
    names=["c31_tail_prob_raw","c31_tail_prob_iso","c31_conf_q20_risk","c31_conf_expected_shortfall"]
    d=pd.read_csv(predictions,usecols=["time","negative_tail","negative_excess","test_month"]+names,parse_dates=["time"]).set_index("time").sort_index()
    assert a.index.equals(d.index) and a.index.is_unique and len(a)==7873
    for col in ["negative_tail","negative_excess","test_month"]:pd.testing.assert_series_equal(a[col],d[col],check_dtype=False)
    assert np.isfinite(d[names].values).all()
    rank=lambda s:s.groupby(d.test_month).rank(method="average",pct=True)
    raw,p,q,s=[rank(-d[c] if c.endswith("_risk") and d[c].median()<0 else d[c]) for c in names]
    base,loc=a.base_score,a.local_score
    full=loc+.2*(p+q+s)/3
    np.testing.assert_allclose(full,a.c22_deep_w20,atol=1e-12)
    def select(score,protect=False):
        m=pd.Series(False,index=a.index)
        for _,g in a.groupby("test_month"):
            n=len(g);idx=g.sort_values("base_score",ascending=False,kind="stable").index
            core=idx[:9*n//40] if protect else idx[:0]
            pool=idx[len(core):2*n//5] if protect else g.index
            k=(3*n+9)//10
            m.loc[core]=True
            m.loc[score.loc[pool].sort_index().sort_values(ascending=False,kind="stable").iloc[:k-len(core)].index]=True
        assert m.sum()==2364
        return m
    masks={k:select(v) for k,v in {"base":base,"local":loc,"raw_probability":loc+.2*(raw+q+s)/3,"omit_probability":loc+.2*(q+s)/2,"omit_q20":loc+.2*(p+s)/2,"omit_severity":loc+.2*(p+q)/2,"full":full}.items()}
    masks["protected"]=select(full,True)
    rows=[];months=[]
    for k,m in masks.items():
        def metric(g):
            v=m.loc[g.index]
            return [int(v.sum()),int(g.negative_tail[v].sum()),100*g.negative_tail[v].sum()/g.negative_tail.sum(),100*g.negative_excess[v].sum()/g.negative_excess.sum(),int((v&~masks["full"].loc[g.index]).sum())]
        rows.append([k,*metric(a)])
        for mo,g in a.groupby("test_month"):months.append([mo,k,*metric(g)])
    # Paired resampling of whole delivery days within each month, with fixed alert sets.
    arr=pd.DataFrame({"y":a.negative_tail,"e":a.negative_excess})
    for name in ["base","local"]:
        diff=masks["full"].astype(int)-masks[name].astype(int)
        arr["y"+name]=arr.y*diff;arr["e"+name]=arr.e*diff
    days=arr.groupby(arr.index.normalize()).sum()
    rng=np.random.default_rng(20261203); sums=np.zeros((5000,6))
    for _,g in days.groupby(days.index.to_period("M")):
        sums+=g.values[rng.integers(0,len(g),size=(5000,len(g)))].sum(axis=1)
    output.mkdir(parents=True,exist_ok=True)
    c=["policy","alerts","events","recall","excessshare","admitted_vs_full"]
    pd.DataFrame(rows,columns=c).to_csv(output/"components.csv",index=False)
    pd.DataFrame(months,columns=["month"]+c).to_csv(output/"monthly.csv",index=False)
    ci=np.quantile(100*sums[:,2:]/sums[:,[0,1,0,1]],[.025,.975],axis=0)
    pd.DataFrame(ci,columns=["recall_full_base","excess_full_base","recall_full_local","excess_full_local"]).to_csv(output/"paired_intervals.csv",index=False)
    print(pd.DataFrame(rows,columns=c).round(4).to_string(index=False));print(ci)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ["predictions","audit","output"]:p.add_argument(arg,type=Path)
    args=p.parse_args();run(**vars(args))
