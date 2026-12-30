"""Pair matched files; effects and CIs are in percentage points."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
BANDS=['point','short','medium','long','verylong']

def main(path,folder):
    folder.mkdir(parents=True,exist_ok=True)
    cases=pd.read_csv(HERE/'all_cases.csv')
    reference=pd.read_csv(HERE/'reference.csv')
    pilot=pd.read_csv(HERE/'cases.csv')
    data=pd.read_csv(path)
    keys=[k for k in data if 'mae_'+k in data]
    assert len(keys)==14 and not data.isna().any().any()
    assert data.route_max.max()==0 and data.reference_mae.max()<=1e-6
    for k in keys:
        assert data[k].between(0,1).all() and data['hit_'+k].between(0,1).all()
    assert len(cases)==len(reference)==350
    data=data.merge(cases,on=['file','source','period','n','band'],validate='1:1').merge(
        reference,on=['file','period','n'],validate='1:1')
    assert len(data)==len(pd.read_csv(path)) and (data.w_tsb==data.period).all()
    data=data.sort_values('file').reset_index(drop=True)
    assert len(data) in (350,75)
    if len(data)==75:
        assert set(data.file)==set(pilot.file)
    route=pd.DataFrame({
        'file':data.file,
        'cache_pp':100*data.one,
        'live_pp':100*data.reference,
        'cache_delta_pp':100*(data.reference-data.one),
        'tr_pp':100*data.tr_full,
        'full_vs_compact_max_abs':data.route_max,
        'manual_vs_eager_max_abs':data.reference_mae})
    route.to_csv(folder/'audit.csv',index=False)
    out=[]
    rng=np.random.default_rng(19)
    def describe(label,x,ci=False):
        if not len(x): return
        codes,groups=pd.factorize(x.source)
        if ci: samples=rng.integers(0,len(groups),size=(10000,len(groups)))
        for k in keys+['one','tr_full']:
            d=(x[k]-x.reference)*100.
            row=dict(group=label,n=len(x),sources=len(groups),arm=k,mean_pp=100*x[k].mean(),
                     delta_pp=d.mean(),median_delta_pp=d.median(),
                     wins=int((d>1e-8).sum()),ties=int((abs(d)<=1e-8).sum()),
                     losses=int((d<-1e-8).sum()))
            if k in keys:
                row.update(mean_logit_mae=x['mae_'+k].mean(),
                           coverage_pp=100*x['hit_'+k].mean(),
                           coverage_delta_pp=100*(x['hit_'+k]-x.hit_reference).mean())
            if ci:
                # Sample sources with replacement. Retain every file per draw.
                totals=np.bincount(codes,weights=d)
                sizes=np.bincount(codes)
                mean=totals[samples].sum(1)/sizes[samples].sum(1)
                row['lo_pp'],row['hi_pp']=np.quantile(mean,[.025,.975])
            out.append(row)
    describe('all',data,True)
    describe('pilot',data[data.file.isin(pilot.file)])
    describe('extension',data[~data.file.isin(pilot.file)])
    for b in BANDS:
        describe(b,data[data.band==b])
    describe('up_to_32',data[data.median_duration<=32])
    describe('over_128',data[data.median_duration>128])
    for src,x in data.groupby('source'):
        describe('source/'+src,x)
    table=pd.DataFrame(out)
    table.to_csv(folder/'effects.csv',index=False)
    print(table.query('group=="all"')[['arm','mean_pp','delta_pp','lo_pp','hi_pp','wins','ties','losses','coverage_delta_pp']].round(4).to_string(index=False))
    print('max cache delta (pp)',abs(route.cache_delta_pp).max(),
          'max manual reference difference',data.reference_mae.max(),
          'max route difference',data.route_max.max())
    profiles=[]
    for name,column in [('ATF','fine_only'),('coarse statistics','zero_coarse_stats'),
                        ('fine statistics','zero_fine_stats'),('pool FF','no_pool_ff')]:
        d=100*(data[column]-data.reference)
        for j in (d.idxmin(),d.idxmax()):
            r=data.loc[j]
            profiles.append(dict(module=name,file=r.file,source=r.source,
                                 median_duration=r.median_duration,
                                 tr_pp=100*r.tr_full,mr_pp=100*r.reference,
                                 removed_pp=100*r[column],delta_pp=d.loc[j]))
    pd.DataFrame(profiles).to_csv(folder/'contrasts.csv',index=False)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--scores',type=Path,default=HERE/'scores_all.csv')
    ap.add_argument('--out',type=Path,default=HERE)
    a=ap.parse_args()
    main(a.scores,a.out)
