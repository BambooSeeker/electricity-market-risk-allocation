"""Matched-origin HGB comparison. Source observations require authorized access."""
import argparse,sys,zipfile
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit,logit
from scipy.optimize import brentq
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

def experiment(a):
    sys.path.insert(0,str(a.public));from risk_allocation import frozen_ecdf, boundary, topk
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    old=pd.read_csv(a.old,parse_dates=['timestamp','issue_date']);zones=sorted(old.zone.unique())
    n=pd.read_csv(a.new,parse_dates=['timestamp','issue_date'],float_precision='round_trip')
    cong=[]
    for path in sorted(a.raw.glob('nyiso_damlbmp_2026*.zip')):
        with zipfile.ZipFile(path) as z:
            for name in sorted(z.namelist()):
                if not name.endswith('.csv'):continue
                t=pd.read_csv(z.open(name));t=t[t.Name.isin(zones)].copy()
                t['timestamp']=pd.to_datetime(t['Time Stamp']);t['occurrence']=t.groupby(['Name','timestamp']).cumcount()
                t=t.rename(columns={'Name':'zone','Marginal Cost Congestion ($/MWHr)':'day_ahead_congestion'})
                cong.append(t[['zone','timestamp','occurrence','day_ahead_congestion']])
    n=n.merge(pd.concat(cong),on=['zone','timestamp','occurrence'],validate='one_to_one');assert len(n)==47773
    n=pd.concat([old,n],ignore_index=True);assert (n.issue_date<n.timestamp.dt.normalize()).all()
    fields=['zone','timestamp','occurrence','day_ahead_price','day_ahead_congestion','load_forecast','da_rt_spread']
    src=pd.read_csv(a.source,parse_dates=['time'])
    src=src[src.code.eq('YQFDC-01')&src.time.dt.minute.eq(0)&src.time.ge('2025-01-01')].dropna(subset=['price_real','price_day_ahead']).copy()
    src['da_rt_spread']=src.price_real-src.price_day_ahead
    src=src.rename(columns={'time':'timestamp','price_day_ahead':'day_ahead_price','price_day_ahead_cong':'day_ahead_congestion','load_day_ahead_pred':'load_forecast'}).assign(zone='Zhejiang',occurrence=0)
    frames={};features=['price_pct','cong_pct','load_pct','depth_pct','sin','cos']
    for zone,g in pd.concat([src[fields],n[fields]]).groupby('zone'):
        g=g.sort_values(['timestamp','occurrence']).reset_index(drop=True);g['month']=g.timestamp.dt.strftime('%Y-%m');g['hour']=g.timestamp.dt.hour
        ref=g.month.lt('2025-04');tau=g.loc[ref,'da_rt_spread'].quantile(.1)
        g['y']=g.da_rt_spread.le(tau).astype(int);g['e']=(tau-g.da_rt_spread).clip(lower=0)
        # One observation per preceding local date/hour in the history, including the autumn clock change.
        u=g[g.occurrence.eq(0)].copy();by=u.groupby('hour')
        u['depth']=-by.da_rt_spread.transform(lambda s:s.shift().rolling(60,min_periods=10).quantile(.1))
        u['freq']=by.y.transform(lambda s:s.shift().rolling(30,min_periods=10).mean())
        g=g.merge(u[['timestamp','depth','freq']],on='timestamp',validate='many_to_one')
        ref=g.month.lt('2025-04');g['abscong']=g.day_ahead_congestion.abs()
        for k,f in zip(features[:4],['day_ahead_price','abscong','load_forecast','depth']):
            g[k]=frozen_ecdf(g[f],g.loc[ref,f])
        g['sin']=np.sin(2*np.pi*g.hour/24);g['cos']=np.cos(2*np.pi*g.hour/24)
        g['tail_signal']=frozen_ecdf(g.freq,g.loc[g.month.between('2025-04','2025-06'),'freq'])
        m=g[g.month.between('2025-04','2025-06')].groupby('month').load_forecast.mean().quantile(.6)
        g['high_load']=g.groupby('month').load_forecast.transform('mean')>=m
        frames[zone]=g
    def train(g):
        t=g[g.month.between('2025-07','2025-11')&g.occurrence.eq(0)]
        assert len(t)==3672 and t.y.nunique()==2 and t.timestamp.is_unique
        assert t.timestamp.tolist()==list(pd.date_range('2025-07-01',periods=3672,freq='h'))
        return HistGradientBoostingClassifier(max_iter=220,max_leaf_nodes=31,learning_rate=.035,l2_regularization=.12,early_stopping=False,random_state=20260521).fit(t[features],t.y)
    def intercept(p,y):
        assert 0<np.mean(y)<1
        return brentq(lambda v:expit(logit(np.clip(p,1e-12,1-1e-12))+v).mean()-np.mean(y),-40,40)
    sz=frames['Zhejiang'];sc=sz[sz.month.eq('2025-12')];sm=train(sz)
    shift0=intercept(sm.predict_proba(sc[features])[:,1],sc.y)
    pred=[];native=None;sh=[]
    for zone,g in frames.items():
        gt=g[g.month.between('2025-07','2025-11')&g.occurrence.eq(0)];cal=g[g.month.eq('2025-12')];v=g[g.month.ge('2026-01')].copy()
        assert len(cal)==744
        for name,t in [('fit',gt),('cal',cal),('test',v)]:
            sh.append(dict(zone=zone,phase=name,n=len(t),rate=t.y.mean(),price_above90=(t.price_pct>.9).mean(),load_above90=(t.load_pct>.9).mean(),depth_above90=(t.depth_pct>.9).mean()))
        for origin,model in ([('source',sm)] if zone=='Zhejiang' else [('source',sm),('local',train(g))]):
            scores=model.predict_proba(v[features])[:,1]
            off=intercept(model.predict_proba(cal[features])[:,1],cal.y)
            v[origin]=scores
            v[origin+'_destcal']=expit(logit(np.clip(scores,1e-12,1-1e-12))+off)
            if origin=='source':v['source_homecal']=expit(logit(np.clip(scores,1e-12,1-1e-12))+shift0)
        if zone=='Zhejiang':native=v; continue
        for origin in ['source','local']:
            for _,t in v.groupby('month'):
                s=t[origin].to_numpy();base=topk(s,.3);adj,core=boundary(s,s+.2*t.tail_signal.to_numpy(),.3,.075,.5)
                assert base[core].all() and adj[core].all() and base.sum()==adj.sum()
                pc=t[origin+'_destcal'].to_numpy()
                assert np.array_equal(topk(pc,.3),base)
                adjcal,cc=boundary(pc,pc+.2*t.tail_signal.to_numpy(),.3,.075,.5)
                assert np.array_equal(core,cc) and adjcal.sum()==base.sum()
                for name,mask in [('base',base),('adjusted',adj),('intercept_adjusted',adjcal)]:v.loc[t.index,origin+'_'+name]=mask
        pred.append(v)
    alln=pd.concat(pred);assert len(alln)==47773 and alln.y.sum()==2571
    assert np.allclose(alln.e.sum(),n[n.timestamp.ge('2026-01-01')].negative_excess.sum())
    metrics=[];rates=[]
    def met(tag,v):
        for origin in ['source','local']:
            for policy in ['base','adjusted','intercept_adjusted']:
                w=v[v[origin+'_'+policy].astype(bool)]
                metrics.append(dict(scope=tag,origin=origin,policy=policy,n=len(v),alerts=len(w),events=v.y.sum(),hits=w.y.sum(),total_e=v.e.sum(),captured_e=w.e.sum(),recall=100*w.y.sum()/v.y.sum() if v.y.sum() else np.nan,ES=100*w.e.sum()/v.e.sum() if v.e.sum() else np.nan))
    for tag,v in [('all',alln),('without_january',alln[alln.month>'2026-01']),('high',alln[alln.high_load]),('other',alln[~alln.high_load]),*alln.groupby('month')]:met(tag,v)
    for (zone,m),v in alln.groupby(['zone','month']):met(zone+'_'+m,v)
    for tag,g in [('native_overlap',native),('ny_overlap',alln[alln.timestamp.isin(native.timestamp)]),('ny_all',alln),('ny_high',alln[alln.high_load]),('ny_other',alln[~alln.high_load])]:
        for name in ['source','source_homecal','source_destcal','local','local_destcal']:
            if name not in g:continue
            s=np.clip(g[name].to_numpy(),1e-12,1-1e-12);y=g.y.to_numpy()
            rates.append(dict(scope=tag,method=name,n=len(g),events=y.sum(),rate=100*y.mean(),mean_p=100*s.mean(),gap=100*(s.mean()-y.mean()),brier=np.mean((s-y)**2),logloss=-np.mean(y*np.log(s)+(1-y)*np.log1p(-s))))
    pd.DataFrame(metrics).to_csv(out/'coverage.csv',index=False)
    pd.DataFrame(rates).to_csv(out/'calibration.csv',index=False)
    pd.DataFrame(sh).to_csv(out/'shift.csv',index=False)
    return alln
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['source','old','new','public','raw','out']:p.add_argument('--'+name,type=Path,required=True)
    with threadpool_limits(limits=2):experiment(p.parse_args())
