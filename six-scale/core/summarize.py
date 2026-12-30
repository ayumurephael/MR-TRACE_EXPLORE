"""Recompute reported failure signatures, controls and grouped comparisons."""
from pathlib import Path
import json,base64
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
def check(a,b,tol=1e-8):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol)
def main():
    a=pd.read_csv(ROOT/'scores.csv')
    m=pd.read_csv(ROOT/'manifest.csv')
    assert a.file.is_unique and a.file.equals(m.file)
    assert len(a)==530 and a.n.sum()==37749177 and a.events.sum()==28504
    assert not a.isna().any().any()
    for left,right,tol in [('one','single',1e-10),('six','max12_sp',1e-6),('linear','linear_sp',1e-8),
                            ('cal','current',1e-8),('cal_sup6','full',1e-9)]:
        check(a[left],m[right],tol)
        check(a[left+'_err'],abs(a[left]-m[right]),1.e-9)
    check(a.one,a.one_sp)
    a['shift']=(a.shift0+a.shift1)/2
    a['branch']=m.branch
    a['band']=pd.cut(a['median'],[0,1,8,32,128,512,np.inf],labels=['1','2–8','9–32','33–128','129–512','>512'])
    # Labels such as "2–8" are shorthand for the right-closed interval (1,8].
    a['gain']=a.cal-a.one
    a['supported_gain']=a.cal_sup6-a.one_sp_sup6
    a['resample']=a.box-a.one
    a['spreading']=a.six-a.box
    a['correction']=a.cal-a.six
    a['fusion']=a.six-a.one
    a['beyond_sham']=a.six-a.sham
    a['max_vs_linear']=a.six-a.linear
    a['support']=a.cal_sup6-a.cal
    a['zero_gain']=a.zero_cal-a.zero_one
    a['sign']=np.where(a.gain>1.e-10,'win',np.where(a.gain<-1.e-10,'loss','tie'))
    stages=['resample','spreading','correction']
    a['largest_drop']=np.where(a.sign=='loss',a[stages].idxmin(axis=1),'')
    check(a[stages].sum(axis=1),a.gain)
    for d in [1,2,4,8,16,32]:a['added'+str(d)]=a.six-a['omit'+str(d)]
    attr=pd.read_csv(ROOT/'attribution.csv')
    subsets=pd.read_csv(ROOT/'subsets.csv')
    strong=a[a.branch=='strong'].set_index('file')
    assert len(strong)==55 and len(subsets)==55*64 and len(attr)==55*6
    check(attr.groupby('file').shapley.sum().reindex(strong.index),strong.correction)
    for m,col in [(0,'six'),(63,'cal')]:
        check(subsets[subset_mask(subsets,m)].set_index('file').VUS_PR.reindex(strong.index),strong[col],1e-6)
    for row in a.itertuples():assert row.channels>0 and row.events>0 and row.positive>=row.events
    path=ROOT/'envelopes.json'
    if path.exists():
        envelopes=json.loads(path.read_bytes())
        assert set(envelopes)==set(a.file)
        for rec in envelopes.values():
            for view in ['full','zoom']:
                l,r,lines,payload=rec[view]
                assert len(lines)==5 and len(base64.b64decode(payload))==11*min(r-l,432)
    cols=['task','source','file','n','channels','events','median','positive','period','branch','band','sign','largest_drop']
    names=['one','sham','sham_cal','shift','box','linear','six','cal','one_sp_sup1','one_sp_sup6','six_sup1','six_sup6','cal_sup1','cal_sup6','gain','fusion','beyond_sham','resample','spreading','correction','max_vs_linear','support','supported_gain','zero_gain']+[col for col in a if col.startswith(('added','only','upto'))]
    a[cols+names].to_csv(ROOT/'files.csv',index=False,float_format='%.12g')
    records=[]
    for part in ['all','source','band','branch','largest_drop']:
        a['all']='all'
        for (task,group),g in a.groupby(['task',part],observed=True):
            if not group:continue
            records.append(dict(task=task,by=part,group=group,count=len(g),wins=sum(g.sign=='win'),losses=sum(g.sign=='loss'),
                           med_gain=g.gain.median(),**g[names].mean().to_dict()))
    out=pd.DataFrame(records)
    out.to_csv(ROOT/'groups.csv',index=False,float_format='%.12g')
    print(out[out.by.isin(['all','largest_drop'])][['task','group','count','wins','losses','gain','resample','spreading','correction','supported_gain']].round(5).to_string(index=False))
def subset_mask(d,m):return d['mask']==m
if __name__=='__main__':main()
