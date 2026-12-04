"""Chronological replay. Outputs are aggregates; all Zhejiang inputs remain local."""
from pathlib import Path
import argparse,sys,zipfile
import numpy as np
import pandas as pd

def nyiso(repo,cache,out):
    sys.path.insert(0,str(repo));import prepare_public_data as etl
    from risk_allocation import topk,boundary,frozen_ecdf
    old=pd.read_csv(repo/'data/nyiso/processed/nyiso_clean_dataset.csv',parse_dates=['timestamp','issue_date'])
    def archives(raw,fam):
        paths=sorted(raw.glob(f'nyiso_{fam}_2026*.zip'))
        assert len(paths)==6
        if fam=='isolf':paths=[repo/'data/nyiso/raw/nyiso_isolf_202512.zip']+paths
        for p in paths:
            with zipfile.ZipFile(p) as z:
                for f in sorted(z.namelist()):
                    if f.endswith('.csv'):
                        with z.open(f) as h:yield f,pd.read_csv(h)
    etl.archives=archives
    keys=['zone','timestamp','occurrence']
    a=etl.prices(cache,'damlbmp').merge(etl.prices(cache,'rtlbmp'),on=keys,validate='one_to_one').merge(etl.loads(cache),on=keys,validate='one_to_one')
    a['da_rt_spread']=a.rtlbmp_price-a.damlbmp_price
    a['tail_threshold']=a.zone.map(old.groupby('zone').tail_threshold.first())
    a['lower_tail_event']=(a.da_rt_spread<=a.tail_threshold).astype(int)
    a['negative_excess']=(a.tail_threshold-a.da_rt_spread).clip(lower=0)
    a['zone_month']=a.zone+'_'+a.timestamp.dt.strftime('%Y-%m')
    d=pd.concat([old,a],ignore_index=True).sort_values(keys).reset_index(drop=True)
    assert not d.duplicated(keys).any() and (d.issue_date<d.timestamp.dt.normalize()).all()
    assert not a[['tail_threshold','da_rt_spread','load_forecast']].isna().any().any()
    d['hour']=d.timestamp.dt.hour;d['month']=d.timestamp.dt.strftime('%Y-%m')
    g=d.groupby(['zone','hour'])
    d['q']= -g.da_rt_spread.transform(lambda s:s.shift().rolling(60,min_periods=10).quantile(.1))
    d['f']=g.lower_tail_event.transform(lambda s:s.shift().rolling(30,min_periods=10).mean())
    rows=[]
    for zone,t in d.groupby('zone'):
        for refstart in ['2025-04','2025-06']:
            ref=t[t.month.between(refstart,'2025-06')]
            for month,v in t[t.month>'2025-06'].groupby('month'):
                b=frozen_ecdf(v.q,ref.q);l=b+.2*frozen_ecdf(v.f,ref.f)
                m=topk(b,.3);n,c=boundary(b,l,.3,.075,.5)
                assert n[c].all() and sum(m)==sum(n)
                rows.append(dict(zone=zone,month=month,ref=refstart,n=len(v),at_ceiling=(b==1).sum(),events=v.lower_tail_event.sum(),excess=v.negative_excess.sum(),base_events=v.lower_tail_event[m].sum(),local_events=v.lower_tail_event[n].sum(),base_excess=v.negative_excess[m].sum(),local_excess=v.negative_excess[n].sum(),alerts=m.sum(),load=v.load_forecast.mean(),high_load=v.load_forecast.mean()>=ref_load(t)))
    z=pd.DataFrame(rows);z.to_csv(out/'nyiso_zone_month.csv',index=False)
    oldblocks=pd.read_csv(repo/'results/nyiso_historical/nyiso_zone_month_totals.csv').sort_values(['zone','month'])
    base=z.query("month<'2026' and ref=='2025-04'").sort_values(['zone','month'])
    for col in ['n','events','excess','base_events','local_events','base_excess','local_excess','high_load']:
        assert np.allclose(base[col],oldblocks[col]),col
    rows=[]
    for ref,zz in z.groupby('ref'):
        for period,subset in zz.groupby(zz.month.str[:4]):
            for name,v in [('pooled',subset),('high_load',subset[subset.high_load]),('other_load',subset[~subset.high_load]),*subset.groupby('month')]:
                if v.empty:continue
                rec={'ref':ref,'period':period,'scope':name,'zone_months':len(v),'n':v.n.sum(),'events':v.events.sum(),'alerts':v.alerts.sum()}
                for col,den in [('events','R'),('excess','ES')]:
                    for model in ['base','local']:rec[model+den]=100*v[model+'_'+col].sum()/v[col].sum()
                    stat=v.groupby('month')[[col,'local_'+col,'base_'+col]].sum().to_numpy()
                    if len(stat)>1:
                        rng=np.random.default_rng(1303);ss=stat[rng.integers(len(stat),size=(20000,len(stat)))].sum(axis=1)
                        rec[den+'lo'],rec[den+'hi']=np.quantile(100*(ss[:,1]-ss[:,2])/ss[:,0],[.025,.975])
                rows.append(rec)
    pd.DataFrame(rows).to_csv(out/'nyiso_monthly.csv',index=False)
def ref_load(t):return t[t.month.between('2025-04','2025-06')].groupby('month').load_forecast.mean().quantile(.6)
def zhejiang(file,out):
    x=pd.read_csv(file,parse_dates=['time']).sort_values('time')
    assert len(x)==7873 and x.time.is_unique and x.negative_tail.sum()==624
    q=np.array([.05,.1,.2,.5,.9,.95],dtype=np.float32)
    def arr(v,m):return v[[f'c31_{m}_q{int(round(100*float(a))):02d}' for a in q]].to_numpy()
    rows=[]
    for month,v in x[x.test_month>='2025-11'].groupby('test_month'):
        date=pd.Timestamp(month+'-01');y=v.spread_rt_minus_da.to_numpy();raw=arr(v,'raw')
        for name in ['raw','conf','past28','past56']:
            pred=raw.copy();ncal=None
            if name=='conf':pred=arr(v,'conf')
            if name.startswith('past'):
                days=int(name[4:]);cal=x[(x.time<date)&(x.time>=date-pd.Timedelta(days=days))]
                assert (date-cal.time.min())>=pd.Timedelta(days=days-1) and cal.time.max()<v.time.min()
                yc=cal.spread_rt_minus_da.to_numpy();qc=arr(cal,'raw');ncal=len(cal)
                for j,alpha in enumerate(q):
                    if alpha<=.5:pred[:,j]-=np.quantile(qc[:,j]-yc,1-float(alpha),method='higher')
                    else:pred[:,j]+=np.quantile(yc-qc[:,j],float(alpha),method='higher')
                pred=np.maximum.accumulate(pred,axis=1)
            err=y[:,None]-pred
            rows.append(dict(month=month,method=name,n=len(y),ncal=ncal,events=v.negative_tail.sum(),q10=(err[:,1]<=0).mean()*100,cover90=((err[:,0]>=0)&(err[:,-1]<=0)).mean()*100,width90=(pred[:,-1]-pred[:,0]).mean(),pinball=np.maximum(q*err,(q-1)*err).mean()))
    pd.DataFrame(rows).to_csv(out/'zhejiang_calibration.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();[p.add_argument('--'+s,required=True,type=Path) for s in ['repo','cache','pred','out']]
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);zhejiang(a.pred,a.out);nyiso(a.repo,a.cache,a.out)
