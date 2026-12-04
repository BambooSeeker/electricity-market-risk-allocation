"""Prepare the new test panel from standard NYISO monthly archives and 2025 history."""
from pathlib import Path
import argparse,zipfile,hashlib
import pandas as pd
import prepare_public_data as etl

def build(raw,history,out,manifest):
    wanted=pd.read_csv(manifest)
    for row in wanted.itertuples():
        if row.period>=202601 or (row.period==202512 and row.family=='isolf'):
            f=raw/f'nyiso_{row.family}_{row.period}.zip'
            if hashlib.sha256(f.read_bytes()).hexdigest()!=row.sha256:raise ValueError(f'Archive hash mismatch: {f.name}')
    def archives(folder,family):
        months=[f'2026{i:02d}' for i in range(1,7)]
        if family=='isolf':months.insert(0,'202512')
        for month in months:
            with zipfile.ZipFile(folder/f'nyiso_{family}_{month}.zip') as z:
                for name in sorted(z.namelist()):
                    if name.endswith('.csv'):
                        with z.open(name) as stream:yield name,pd.read_csv(stream)
    etl.archives=archives
    keys=['zone','timestamp','occurrence']
    d=etl.prices(raw,'damlbmp').merge(etl.prices(raw,'rtlbmp'),on=keys,validate='one_to_one').merge(etl.loads(raw),on=keys,validate='one_to_one')
    d=d.rename(columns={'damlbmp_price':'day_ahead_price','rtlbmp_price':'real_time_price'})
    h=pd.read_csv(history,float_precision='round_trip')
    d['tail_threshold']=d.zone.map(h.groupby('zone').tail_threshold.first());d['da_rt_spread']=d.real_time_price-d.day_ahead_price
    d['lower_tail_event']=(d.da_rt_spread<=d.tail_threshold).astype(int);d['negative_excess']=(d.tail_threshold-d.da_rt_spread).clip(lower=0)
    assert len(d)==47773 and not d[h.columns].isna().any().any()
    d.sort_values(keys)[h.columns].to_csv(out,index=False)
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,default=Path('test_rebuilt.csv.gz'));a=p.parse_args()
    build(a.raw,root/'data/history_2025.csv.gz',a.out,root/'source_archives.csv')
