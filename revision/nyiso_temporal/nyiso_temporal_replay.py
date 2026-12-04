"""Reproduce the NYISO temporal validation from the accompanying settlement panels."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from risk_allocation import frozen_ecdf, topk, boundary

HERE=Path(__file__).resolve().parent
def run(data, out):
    out.mkdir(exist_ok=True, parents=True)
    read=lambda f: pd.read_csv(f,parse_dates=['timestamp','issue_date'],float_precision='round_trip')
    prior=read(data/'history_2025.csv.gz');new=read(data/'test_2026H1.csv.gz')
    assert len(new)==47773 and new.timestamp.min()==pd.Timestamp('2026-01-01') and new.timestamp.max()==pd.Timestamp('2026-06-30 23:00')
    d=pd.concat([prior,new],ignore_index=True).sort_values(['zone','timestamp','occurrence']).reset_index(drop=True)
    assert not d.duplicated(['zone','timestamp','occurrence']).any() and (d.issue_date<d.timestamp.dt.normalize()).all()
    assert np.allclose(d.real_time_price-d.day_ahead_price,d.da_rt_spread,atol=1e-9)
    d['month']=d.timestamp.dt.strftime('%Y-%m')
    thresholds=d[d.month<'2025-04'].groupby('zone').da_rt_spread.quantile([.01,.1]).unstack()
    assert np.allclose(d.tail_threshold,d.zone.map(thresholds[.1]))
    assert ((d.da_rt_spread<=d.tail_threshold)==d.lower_tail_event).all()
    assert np.allclose(d.negative_excess,(d.tail_threshold-d.da_rt_spread).clip(lower=0))
    d['deep']=d.da_rt_spread<=d.zone.map(thresholds[.01])
    h=d.groupby(['zone',d.timestamp.dt.hour])
    d['q']=-h.da_rt_spread.transform(lambda s:s.shift().rolling(60,min_periods=10).quantile(.1))
    d['f']=h.lower_tail_event.transform(lambda s:s.shift().rolling(30,min_periods=10).mean())
    rows=[];details=[]
    for zone,g in d.groupby('zone'):
        for start in ['2025-04','2025-06']:
            ref=g[g.month.between(start,'2025-06')]
            for month,p in g[g.month>'2025-06'].groupby('month'):
                score=frozen_ecdf(p.q,ref.q);loc=score+.2*frozen_ecdf(p.f,ref.f)
                b=topk(score,.3);a,c=boundary(score,loc,.3,.075,.5)
                assert b[c].all() and a[c].all() and b.sum()==a.sum()
                rows.append(dict(ref=start,zone=zone,month=month,n=len(p),alerts=b.sum(),at_ceiling=(score==1).sum(),events=p.lower_tail_event.sum(),excess=p.negative_excess.sum(),base_events=p.lower_tail_event[b].sum(),local_events=p.lower_tail_event[a].sum(),base_excess=p.negative_excess[b].sum(),local_excess=p.negative_excess[a].sum()))
                if start=='2025-04' and month>='2026-01':
                    details.append(p[['timestamp','zone','lower_tail_event','negative_excess','deep']].assign(base=b,local=a))
    z=pd.DataFrame(rows);z.to_csv(out/'zone_month.csv',index=False)
    ref=pd.read_csv(HERE/'expected/zone_month.csv').sort_values(['ref','zone','month']).reset_index(drop=True)
    pd.testing.assert_frame_equal(z.sort_values(['ref','zone','month']).reset_index(drop=True),ref[z.columns],check_dtype=False,rtol=1e-10,atol=1e-8)
    def rates(g):
        return {f'{s}_{t}':100*g[s+'_'+den].sum()/g[den].sum() for s in ['base','local'] for t,den in [('Recall','events'),('ExcessShare','excess')]}
    monthly=[];periods=[]
    for (r,m),g in z.groupby(['ref','month']):monthly.append(dict(ref=r,month=m,**rates(g)))
    for (r,yr),g in z.groupby(['ref',z.month.str[:4]]):
        row=dict(ref=r,period=yr,**rates(g))
        for den in ['events','excess']:
            v=g.groupby('month')[[den,'local_'+den,'base_'+den]].sum().to_numpy()
            draws=np.random.default_rng(1303).integers(len(v),size=(20000,len(v)))
            s=v[draws].sum(axis=1);lo,hi=np.quantile(100*(s[:,1]-s[:,2])/s[:,0],[.025,.975])
            row[den+'_gain_lo'],row[den+'_gain_hi']=lo,hi
        periods.append(row)
    pd.DataFrame(monthly).to_csv(out/'monthly.csv',index=False);pd.DataFrame(periods).to_csv(out/'periods.csv',index=False)
    v=pd.concat(details);v.to_csv(out/'test_membership.csv.gz',index=False)
    j=v[v.timestamp.dt.month==1];ad=j[j.local&~j.base];rm=j[j.base&~j.local]
    assert (len(ad),len(rm),ad.lower_tail_event.sum(),rm.lower_tail_event.sum(),(j.deep&j.base).sum(),(j.deep&j.local).sum())==(183,183,77,13,609,667)
    print('Matched all 132 zone-months for both references. January: 77 events admitted, 13 removed; deep-tail hits 609 to 667.')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=HERE/'output');args=ap.parse_args()
    run(HERE/'data',args.out)
