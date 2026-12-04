"""Daily NYISO admission; S1 data. See Supplementary Table S5 for timing scope."""
import argparse, calendar, json, os, sys, time
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd

@lru_cache(None)
def hours(date):
    start=pd.Timestamp(date); end=start+pd.Timedelta(days=1)
    return pd.date_range(start.tz_localize('America/New_York'),end.tz_localize('America/New_York'),freq='h',inclusive='left').hour.to_numpy()

def read(data):
    x=pd.concat([pd.read_csv(f,parse_dates=['timestamp']) for f in [data/'history_2025.csv.gz',data/'test_2026H1.csv.gz']])
    x['date']=x.timestamp.dt.normalize();x['hour']=x.timestamp.dt.hour
    return x.sort_values(['zone','timestamp','occurrence'])

class History:
    def __init__(self,zone):
        self.days=zone[zone.occurrence==0].pivot(index='date',columns='hour',values='da_rt_spread').sort_index()
        assert self.days.index.equals(pd.date_range(self.days.index[0],self.days.index[-1]))
        self.x=self.days.to_numpy()
        self.tau=float(zone.tail_threshold.iloc[0])
    def features(self,date,h):
        i=(date-self.days.index[0]).days
        v=self.x[i-61:i-1] # D-61,...,D-2 (60 local calendar dates).
        assert v.shape==(60,24)
        a=v[-30:];f=np.nansum(a<=self.tau,axis=0)/np.isfinite(a).sum(axis=0)
        arr=np.array([-np.nanquantile(v,.1,axis=0),f,np.nanmean(v,axis=0),np.nanstd(v,axis=0)]).T
        return np.column_stack([arr[h],np.sin(2*np.pi*h/24),np.cos(2*np.pi*h/24)])

def pct(v,ref):
    return (np.searchsorted(ref,v,'left')+np.searchsorted(ref,v,'right'))/(2*len(ref))

def select(base,score,k):
    order=np.argsort(-base,kind='stable'); c=3*k//4
    pool=order[c:max(k,len(order)//2)]
    idx=pool[np.argsort(-score[pool],kind='stable')[:k-c]]
    sel=np.zeros(len(base),bool);sel[np.r_[order[:c],idx]]=True
    assert sel.sum()==k and sel[order[:c]].all()
    return sel

class Budget:
    def __init__(self):self.month=None
    def issue(self,date,base,score,adaptive):
        m=date.to_period('M');h=len(base)
        if self.month!=m:
            self.month=m;self.n=sum(len(hours(date.replace(day=i))) for i in range(1,calendar.monthrange(date.year,date.month)[1]+1))
            self.K=(3*self.n+9)//10;self.seen=self.used=0
        self.seen+=h;left=self.n-self.seen;target=(3*self.seen+9)//10
        lb=max(0,self.K-self.used-left,target-self.used-(8 if adaptive else 0))
        ub=min(h,self.K-self.used,target-self.used+(8 if adaptive else 0))
        assert lb<=ub
        k=int(np.clip((base>=.7).sum() if adaptive else target-self.used,lb,ub))
        mask=select(base,score,k);self.used+=k
        assert self.used<=self.K and (left or self.used==self.K)
        return mask

def build_ref(hist):
    x=np.vstack([hist.features(t,hours(t)) for t in pd.date_range('2025-04-01','2025-06-30')])
    return [np.sort(x[:,i]) for i in range(2)]

def replay(data,out):
    d=read(data);out.mkdir(exist_ok=True,parents=True); rows=[];daily=[]
    for zone,v in d.groupby('zone'):
        hist=History(v);ref=build_ref(hist); bs=[Budget(),Budget()]
        testperiod=v[v.date>='2026']
        for mo,test in testperiod.groupby(testperiod.date.dt.to_period('M')):
            scores=[];bases=[];ma=[];mf=[];ys=[];es=[]
            for date,g in test.groupby('date'):
                h=hours(date);assert np.array_equal(g.hour,h)
                f=hist.features(date,h);base=pct(f[:,0],ref[0]);s=base+.2*pct(f[:,1],ref[1])
                fixed=bs[0].issue(date,base,s,False);adapt=bs[1].issue(date,base,s,True)
                # Settlement is consulted only after both irrevocable masks have been formed.
                y=g.lower_tail_event.to_numpy(dtype=int);e=g.negative_excess.to_numpy()
                daily.append([zone,date,len(g),fixed.sum(),adapt.sum(),bs[1].K-bs[1].used,y.sum(),e.sum(),fixed@e,adapt@e])
                scores.extend(s);bases.extend(base);ma.extend(adapt);mf.extend(fixed);ys.extend(y);es.extend(e)
            bm=select(np.array(bases),np.array(scores),bs[0].K)
            off=0
            for row in daily[-test.date.nunique():]:
                stop=off+row[2];row.extend([bm[off:stop].sum(),bm[off:stop]@es[off:stop]])
                off=stop
            assert off==len(bm)
            for name,m in [('cohort',bm),('paced',np.array(mf)),('flexible',np.array(ma))]:
                assert sum(m)==bs[1].K
                rows.append([zone,str(mo),name,len(m),sum(m),sum(ys),m@ys,sum(es),m@es])
    r=pd.DataFrame(rows,columns='zone month policy n alerts events hits E capture'.split());r.to_csv(out/'zone_month.csv',index=False)
    pd.DataFrame(daily,columns='zone date n paced flexible remaining events E paced_capture flexible_capture cohort cohort_capture'.split()).to_csv(out/'daily.csv',index=False)
    print(r.groupby('policy').sum(numeric_only=True))

def bench(a):
    import psutil,torch,sklearn
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.isotonic import IsotonicRegression
    from threadpoolctl import threadpool_limits
    sys.path.insert(0,str(a.models));import c31_conformalized_deep_ensemble as mlp
    import c33_conditional_diffusion_residual_baseline as dif
    torch.set_num_threads(2);torch.set_num_interop_threads(1);mlp.DEVICE=dif.DEVICE=torch.device('cpu')
    proc=psutil.Process();clock=time.perf_counter;mb=lambda:proc.memory_info().peak_wset/2**20
    with threadpool_limits(2):
        d=read(a.data);v=d[d.zone=='CAPITL'].copy();del d
        hist=History(v);ref=build_ref(hist)
        def batch(f,t):
            xx=[];yy=[]
            for date,g in v[v.date.between(f,t)].groupby('date'):
                xx.append(hist.features(date,g.hour.to_numpy()));yy.extend(g.da_rt_spread)
            return np.vstack(xx),np.array(yy)
        x,y=batch('2025-07-01','2025-11-30');xc,yc=batch('2025-12-01','2025-12-29')
        baseline=mb();start=clock();sc=StandardScaler().fit(x);x=sc.transform(x).astype('float32')
        tau=hist.tau
        if a.family=='HGB':
            model=HistGradientBoostingClassifier(max_iter=220,learning_rate=.035,max_leaf_nodes=31,l2_regularization=.12,early_stopping=False,random_state=20260521).fit(x,y<=tau)
            def pred(x):return model.predict_proba(x)[:,1]
        elif a.family=='QuantileMLP':
            models=[mlp.train_one(x,y.astype('float32'),tau,mlp.SEED+s) for s in mlp.ENSEMBLE_SEEDS]
            def pred(x):return mlp.predict_ensemble(models,x)[1]
        else:
            mean=y.mean();std=y.std();model=dif.train_diffusion(x,((y-mean)/std).astype('float32'),dif.SEED)
            def pred(x):return (dif.sample_scenarios(model,x,mean,std)<=tau).mean(axis=1)
        train=clock()-start;start=clock()
        iso=IsotonicRegression(out_of_bounds='clip').fit(pred(sc.transform(xc).astype('float32')),yc<=tau)
        cal=clock()-start;fit_peak=mb()
        def issue(date,state):
            start=clock();h=hours(date);f=hist.features(date,h);base=pct(f[:,0],ref[0]);t1=clock()
            p=iso.predict(pred(sc.transform(f).astype('float32')));t2=clock()
            m=state.issue(date,base,base+.2*p,True);end=clock()
            return (end-start)*1000,(t1-start)*1000,(t2-t1)*1000,(end-t2)*1000,int(m.sum())
        # Warm runtime with a separate state. No future outcome is used by issue().
        issue(pd.Timestamp('2025-12-01'),Budget());budget=Budget()
        timings=[(str(t.date()),*issue(t,budget)) for t in pd.date_range('2026-01-01','2026-06-30')]
        out=a.out;out.mkdir(exist_ok=True,parents=True)
        f=pd.DataFrame(timings,columns=['date','ms','features_ms','inference_ms','allocation_ms','alerts']);f.to_csv(out/(a.family+'_daily.csv'),index=False)
        result=dict(family=a.family,train_n=len(x),cal_n=len(xc),fit_s=train,cal_s=cal,baseline_peak_MiB=baseline,fit_peak_MiB=fit_peak,peak_MiB=mb(),p50=f.ms.median(),p95=f.ms.quantile(.95),max=f.ms.max(),days=len(f),python=sys.version.split()[0],torch=torch.__version__,sklearn=sklearn.__version__)
        (out/(a.family+'.json')).write_text(json.dumps(result,indent=2));print(result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--family',choices=['HGB','QuantileMLP','Diffusion']);p.add_argument('--models',type=Path)
    a=p.parse_args()
    if a.family:bench(a)
    else:replay(a.data,a.out)
