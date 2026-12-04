"""Resource profile of the original Zhejiang September fit. No row-level output."""
import argparse,json,sys,time
from pathlib import Path
import pandas as pd
import numpy as np
import psutil,torch
from threadpoolctl import threadpool_limits

def run(root,out):
    sys.path.insert(0,str(root))
    import c31_conformalized_deep_ensemble as m
    torch.set_num_threads(2);torch.set_num_interop_threads(1);m.DEVICE=torch.device('cpu')
    v=pd.read_csv(m.EVAL_PRED,usecols=['time','test_month','tau_negative'],parse_dates=['time'])
    with threadpool_limits(2):
        tic=time.perf_counter;start=tic();panel=m.add_features(m.build_long_feature_panel());prep=tic()-start
        cols=m.feature_cols(panel);fit=m.train_one;log=[];models=[]
        def track(x,y,tau,seed):
            t=tic();model=fit(x,y,tau,seed);log.append([len(x),tic()-t]);models.append(model);return model
        m.train_one=track;start=tic()
        pred=m.fit_fold(panel,v,'2025-09',cols);elapsed=tic()-start
        assert len(log)==4 and len(pred)==1440 and pred.c31_tail_prob_iso.notna().all()
        res=dict(month='2025-09',fit_n=log[0][0],cal_n=int((panel.month=='2025-08').sum()),test_n=len(pred),features=len(cols),members=len(log),fit_s=sum(t for _,t in log),fold_s=elapsed,panel_s=prep,peak_MiB=psutil.Process().memory_info().peak_wset/2**20)
        (out/'Zhejiang.json').write_text(json.dumps(res,indent=2));print(res)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--models',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();run(a.models,a.out)
