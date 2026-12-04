"""Conditional exchange replay on authorized frozen inputs; no test-label tuning."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd

def run(audit,predictions,metadata,out):
    out.mkdir(exist_ok=True,parents=True)
    x=pd.read_csv(audit,parse_dates=["time"]).set_index("time").sort_index()
    cols=["c31_conf_q05","c31_conf_q10","c31_conf_q20"]
    q=pd.read_csv(predictions,usecols=["time","tau_negative","test_month"]+cols,parse_dates=["time"]).set_index("time").sort_index()
    assert x.index.is_unique and x.index.equals(q.index) and x.test_month.equals(q.test_month)
    threshold=json.loads(metadata.read_text(encoding="utf8"))["q60_threshold"]
    assert np.isfinite(q[cols+["tau_negative"]]).all().all()
    x["proxy"]=.5*np.maximum(q.tau_negative.values[:,None]-q[cols].values,0).mean(axis=1)
    rows=[]
    for mo,g in x.groupby("test_month"):
        old=g.start_alert;core=g.base_rank<=.225;k=int(old.sum());assert k==int(np.ceil(.3*len(g))) and old[core].all()
        pos=g[~old & (g.base_rank<=.5)&(g.net_load_pred>=threshold)]
        neg=g[old & ~core]
        cap=min(k//20,len(pos),len(neg))
        for mode,penalties in [("priority",[0,.05,.1,.2,.4]),("exposure",[0,1,4,8])]:
            cs,rs=("c22_deep_w20","base_score") if mode=="priority" else ("proxy","proxy")
            add=pos.sort_values(cs,ascending=False,kind="stable").iloc[:cap]
            drop=neg.sort_values(rs,kind="stable").iloc[:cap]
            gain=add[cs].values-drop[rs].values
            for h in penalties:
                n=int((gain>h).sum())
                assert n==np.argmax(np.r_[0,(gain-h).cumsum()])
                m=old.copy();m.loc[drop.index[:n]]=False;m.loc[add.index[:n]]=True
                assert m.sum()==k and m[core].all()
                if mode=="priority" and h==0:assert np.array_equal(m,g.gate_alert)
                diff=m.astype(int)-old.astype(int)
                de=float(diff@g.negative_excess)
                rows.append([mo,mode,h,n,cap,int(diff@g.negative_tail),de,.5*de,.5*de-h*n if mode=="exposure" else np.nan])
            if mode=="priority":
                # Restrict to prefixes of the original priority order. Zero is feasible.
                proxy=np.r_[0,(add.proxy.values-drop.proxy.values).cumsum()]
                for h in penalties:
                    obj=np.r_[0,(gain-h).cumsum()]
                    n=int(np.argmax(np.where(proxy>=0,obj,-np.inf)))
                    m=old.copy();m.loc[drop.index[:n]]=False;m.loc[add.index[:n]]=True
                    assert m.sum()==k and m[core].all()
                    diff=m.astype(int)-old.astype(int);de=float(diff@g.negative_excess)
                    rows.append([mo,"priority_with_exposure_floor",h,n,cap,int(diff@g.negative_tail),de,.5*de,np.nan])
    df=pd.DataFrame(rows,columns=["month","objective","penalty","pairs","cap","delta_events","delta_excess","gross_delta_CNY","net_delta_CNY"])
    df.to_csv(out/"monthly.csv",index=False)
    totals=df.groupby(["objective","penalty"]).sum(numeric_only=True,min_count=1)
    totals.to_csv(out/"sensitivity.csv");print(totals.round(3).to_string())
    print(df.query("pairs>0 and ((objective=='priority' and penalty==0.1) or (objective=='exposure' and penalty==4))").round(2))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for a in ["audit","predictions","metadata","out"]:p.add_argument(a,type=Path)
    run(**vars(p.parse_args()))
