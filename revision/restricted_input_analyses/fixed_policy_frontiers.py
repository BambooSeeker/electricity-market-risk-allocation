"""Private local replay. Export aggregated results only."""
from pathlib import Path
from fractions import Fraction
import math, hashlib, json
import numpy as np
import pandas as pd

import argparse
parser = argparse.ArgumentParser(description='Fixed-policy capacity frontiers on authorized frozen predictions.')
for name in ('c38', 'audit', 'out'):
    parser.add_argument('--'+name, required=True, type=Path)
args = parser.parse_args()
c38, audit, out = args.c38, args.audit, args.out
out.mkdir(exist_ok=True,parents=True)
a='c20_blend_c20_hgb_tail_prob_cls__C13_best_exact_w0p2'
b='c20_blend_c20_iso_tail_prob__C19_high_recall_pair_proxy_w0p2'
deep='c22_deep_w20'
common=['test_month','negative_tail','negative_excess',deep]
x=pd.read_csv(c38,usecols=['time',a,b,*common]).set_index('time').sort_index()
y=pd.read_csv(audit).set_index('time').sort_index()
assert x.index.equals(y.index) and x.index.is_unique and len(x)==7873
assert x[common].equals(y[common]) and not x.isna().any().any()
assert x.negative_tail.sum()==624 and len(x.test_month.unique())==6
assert (x.test_month==x.index.str[:7]).all()
x['base_score']=.6*x[a].rank(pct=True)+.4*x[b].rank(pct=True)
assert np.allclose(x.base_score,y.base_score,atol=1e-12,rtol=0)
tot=x.negative_excess.sum();rows=[];months=[]
for policy in ['Full QMLP','HGB-isotonic base','Protected QMLP']:
    prev=set();ek=0;kk=0
    for j in range(5):
        B=Fraction(j,10); mask=set()
        for m,g in x.groupby('test_month'):
            n=len(g);k=math.ceil(B*n)
            base=g.sort_values('base_score',ascending=False,kind='stable')
            if policy=='Protected QMLP':
                kc=math.floor(max(0,B-Fraction(75,1000))*n)
                ku=math.floor(min(1,B+Fraction(1,10))*n)
                ids=base.head(kc).index.union(base.iloc[kc:ku].sort_values(deep,ascending=False,kind='stable').head(k-kc).index)
            else:
                ids=(base if policy.startswith('HGB') else g.sort_values(deep,ascending=False,kind='stable')).head(k).index
            assert len(ids)==k
            mask.update(ids)
            months.append(dict(policy=policy,budget=float(B),month=m,n=n,k=k,hits=g.loc[ids,'negative_tail'].sum(),excess=g.loc[ids,'negative_excess'].sum()))
        v=x.loc[sorted(mask)];K=len(v);E=v.negative_excess.sum();h=int(v.negative_tail.sum())
        if j==3 and policy=='Full QMLP':assert mask==set(y.index[y.full_alert.astype(bool)]) and h==475 and abs(E-59647.735)<1e-5
        if j==3 and policy.startswith('HGB'):assert h==471 and abs(E-58352.009)<1e-5
        if j==3 and policy.startswith('Protected'):assert h==473 and round(100*E/tot,2)==84.70
        lost=len(prev-mask)
        if not policy.startswith('Protected'):assert lost==0
        rows.append(dict(policy=policy,B=float(B),K=K,hits=h,recall=100*h/624,excess=E,excess_share=100*E/tot,marginal=.5*(E-ek)/(K-kk) if j else None,V4=.5*E-4*K,added=len(mask-prev),removed=lost))
        prev=mask;ek=E;kk=K
df=pd.DataFrame(rows)
df.to_csv(out/'fixed_policy_curves.csv',index=False);pd.DataFrame(months).to_csv(out/'monthly_checks.csv',index=False)
print(df.round(4).to_string(index=False))
print('indifference intervals for B=.3, direct comparison with every other candidate:')
for p,g in df.groupby('policy'):
    t=g.iloc[3];rat=.5*(g.excess-t.excess)/(g.K-t.K)
    print(p,rat[g.B>.3].max(),rat[g.B<.3].min())
(out/'input_manifest.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (audit,c38)},indent=2),encoding='utf-8')
