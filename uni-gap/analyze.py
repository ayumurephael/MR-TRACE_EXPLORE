"""Recompute paired contrasts from the published per-file evidence. All gaps in pp."""
from pathlib import Path
import json
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent
P=R/'probe'
def read(p):return pd.read_csv(R/p)
def merge(d,b):
    v=d.merge(b,on='file',validate='1:1')
    assert len(v)==len(d)
    return v

def interval(d):
    # resample sources, retain all files and paired results within each source
    g=d.groupby('source').gap.agg(['sum','size'])
    rng=np.random.default_rng(1707)
    weights=rng.multinomial(len(g),np.ones(len(g))/len(g),10000)
    return list(np.quantile((weights@g['sum'])/(weights@g['size']),[.025,.975]))

def compile():
    d=merge(read('probe/manifest.csv'),read('probe/paired.csv'))
    assert len(d)==350 and d.source.nunique()==23
    assert np.max(abs(d.mr-d.single))<1e-9 and np.max(abs(d.uni-d.tr_full))<2e-5
    d['gap']=(d.uni-d.mr)*100
    d['weight']=(d.uni-d.multi)*100
    d['other']=(d.multi-d.mr)*100
    np.testing.assert_allclose(d.gap,d.weight+d.other)
    d['group']=pd.cut(d.duration,[0,1,32,128,512,np.inf],labels=['1','(1,32]','(32,128]','(128,512]','>512']).astype(str)
    d=merge(d,read('windows/results.csv'))
    d=merge(d,read('windows/normalization.csv').drop(columns=['n','source','band']))
    d=merge(d,read('windows/reference_shift.csv'))
    d=merge(d,read('probe/precision.csv'))
    d=merge(d,read('windows/contributions.csv')[['file','checkpoint_stack','window_grid','normalization','native_execution']])
    d['dense']=d.overlap_majority>0
    d['scope_iqr']=100*(d.mr_global_iqr-d.mr_local_iqr)
    d['scope_z']=100*(d.mr_global_z-d.mr_local_z)
    d['uniq']=~d.duplicated(['obs_sha','label_hash'])
    d.to_csv(R/'files.csv',index=False,float_format='%.11g')
    agg=[]
    for k,x in [('all',d),('unique',d.loc[d.uniq]),('excl_ex',d[d.source!='Exathlon']),('excl_y',d[d.source!='YAHOO']),
                ('excl_both',d[~d.source.isin(['YAHOO','Exathlon'])]),('dense',d[d.dense]),('rest',d[~d.dense]),
                ('single_Y',d[(d.duration==1)&(d.source=='YAHOO')]),('single_other',d[(d.duration==1)&(d.source!='YAHOO')]),
                *list(d.groupby('group')),*list(d.groupby('source'))]:
        low,hi=interval(x) if x.source.nunique()>=2 else (np.nan,np.nan)
        m=x.mean(numeric_only=True).to_dict()
        keys=['mr','uni','multi','logit','mr_cov','uni_cov','mr_cov1','uni_cov1','mr_local_iqr','mr_global_iqr','mr_local_z','mr_global_z','tr_global_z','mr_z_long','tr_z_long']
        agg.append(dict(group=k,files=len(x),sources=x.source.nunique(),uniq=len(x.drop_duplicates(['obs_sha','label_hash'])),
                        **{n:m[n]*100 for n in keys},gap=m['gap'],tr_wins=int((x.gap>0).sum()),contribution=x.gap.sum()/350,
                        lo=low,hi=hi,weight=m['weight'],other=m['other'],iqr_effect=m['scope_iqr'],z_effect=m['scope_z']))
    pd.DataFrame(agg).to_csv(R/'groups.csv',index=False,float_format='%.9f')
    ev=read('probe/events.csv.gz')
    assert len(ev)==16308
    ev['band']=pd.cut(ev.length,[0,1,32,128,512,np.inf],labels=['1','(1,32]','(32,128]','(128,512]','>512'])
    q=ev.groupby('band',observed=True)
    means=q.mean(numeric_only=True)
    means.insert(0,'events',q.size());means.insert(1,'files',q.file.nunique())
    means.to_csv(R/'intervals.csv',float_format='%.9f')
    print(pd.DataFrame(agg).iloc[:14][['group','files','mr','uni','multi','gap','contribution','lo','hi','iqr_effect','z_effect']].round(3).to_string(index=False))
    return d
if __name__=='__main__':compile()
