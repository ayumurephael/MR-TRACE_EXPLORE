"""Reproduce the training-audit tables using ONLY the compressed summaries in this directory."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import json
ROOT=Path(__file__).resolve().parent
groups=['1','1to8','8to32','32to128','128to512','over512']
labels=['1','2–8','9–32','33–128','129–512','513+']
def prepare(study,paired):
    events=pd.read_csv(study/'fusion/events.csv.gz').query("task=='U'").copy()
    n=events.stop-events.start
    bins=np.searchsorted([1,8,32,128,512],n,side='left')
    for k,g in enumerate(groups):
        events['events_'+g]=(bins==k).astype(int)
        events['points_'+g]=n*(bins==k)
    counts=events.groupby('file')[[s+g for s in ['events_','points_'] for g in groups]].sum()
    q=pd.read_csv(study/'duration/inputs.csv').query("task=='U'")[['file','source','n','pos','events','duration','n1','single','rate','group']].rename(columns={'pos':'positive','duration':'median'})
    q=q.merge(counts,on='file',validate='1:1')
    ext=events.merge(q[['file','n']],on='file',validate='m:1')
    assert ext.stop.le(ext.n).all() and ext.start.ge(0).all()
    ext['interior1']=(ext.events_1.eq(1)&ext.start.gt(0)&ext.stop.lt(ext.n)).astype(int)
    q=q.merge(ext.groupby('file').interior1.sum(),on='file',validate='1:1')
    targets=pd.read_csv(paired)[['file','mr','uni','multi']].rename(columns={'uni':'tr_full'})
    q=q.merge(targets,on='file',validate='1:1')
    assert len(q)==350 and q.tr_full.notna().all() and np.allclose(q.single,q.mr,rtol=0,atol=1e-10)
    assert (q.events_1==q.n1).all() and (q.filter(like='points_').sum(axis=1)==q.positive).all()
    assert (q.filter(like='events_').sum(axis=1)==q.events).all()
    q.to_csv(ROOT/'test.csv',index=False)
def bands(label,z):
    out=[]
    for band,g in zip(labels,groups):
        e=int(z['events_'+g].sum());p=int(z['points_'+g].sum())
        out.append(dict(domain=label,band=band,events=e,positive=p,event_pct=100*e/z.events.sum(),positive_pct=100*p/z.positive.sum(),windows=int((z['events_'+g]>0).sum()),windows_pct=100*(z['events_'+g]>0).mean()))
    return out
def gaps(name,x,c):
    v=x.tr_full-x.single
    return dict(group=name,n=len(x),tr=100*x.tr_full.mean(),tr_multi=100*x.multi.mean(),weight_lift_pp=100*(x.tr_full-x.multi).mean(),mr=100*x.single.mean(),gap_pp=100*v.mean(),contribution_pp=100*v.sum()/c,mr_wins=int((v<0).sum()))
def run():
    a=pd.read_csv(ROOT/'univariate.csv.gz')
    s=pd.read_csv(ROOT/'updates.csv.gz')
    t=pd.read_csv(ROOT/'test.csv')
    assert len(a)==65250 and s.shape[0]==1024*24
    assert (a.filter(like='points_').sum(axis=1)==a.positive).all()
    assert (a.filter(like='events_').sum(axis=1)==a.events).all()
    samples=s.step.unique()
    fields=['tsad_share','rca_share','visible_scalars_share','anomaly_weight','singleton_weight','short_weight']
    sh=s[s.n==1].groupby('step')[fields].sum().reindex(samples,fill_value=0)
    summary=dict(updates=len(samples),U_windows=len(a),U_healthy=int((a['mode']==0).sum()),U_positives=int((a.positive>0).sum()),U_events=int(a.events.sum()),U_points=int(a.positive.sum()),U_valid=int(a.valid.sum()),U_interior_singletons=int(a.interior1.sum()),U_duration_median=float(a[a.events>0]['median'].median()),test_median=float(t['median'].median()),test_points=int(t.positive.sum()),U_observed_singleton=int(a.events_1.sum()),test_windows=len(t))
    summary.update({k+'_pct':100*sh[k].mean() for k in fields})
    summary.update({k+'_se_pp':100*sh[k].sem()*np.sqrt((19000-1024)/(19000-1)) for k in fields})
    summary['U_singleton_steps_sampled']=int((sh.singleton_weight>0).sum())
    summary['U_positive_tr_rate']=a.positive.sum()/float(a.valid.sum())
    summary['U_positive_test_rate']=t.positive.sum()/float(t.n.sum())
    assert (t.interior1==t.n1).all()
    strict=(s.interior1*(s.n==1)/s.groupby('step').valid.transform('sum')).groupby(s.step).sum()
    clean=a[a.valid==a.t]
    train_share=float(a.interior1.sum()/a.positive.sum())
    test_share=float(t.interior1.sum()/t.positive.sum())
    summary.update(
        strict_train_positive_pct=100*train_share,strict_test_positive_pct=100*test_share,
        strict_ratio=test_share/train_share,
        strict_coefficient_pct=100*strict.mean(),
        strict_coefficient_se_pp=100*strict.sem()*np.sqrt((19000-1024)/(19000-1)),
        strict_batches_observed=int((strict>0).sum()),
        fully_valid_windows=len(clean),
        fully_valid_positive=int(clean.positive.sum()),
        fully_valid_strict=int(clean.interior1.sum()),
        fully_valid_ratio=test_share*clean.positive.sum()/clean.interior1.sum(),
        strict_windows=int((a.interior1>0).sum()))
    assert len(samples)==1024 and s.groupby('step').size().eq(24).all()
    assert a.interior1.le(a.events_1).all() and a.positive.le(a.valid).all()
    for key in ['tsad_share','rca_share']:
        np.testing.assert_allclose(s.groupby('step')[key].sum(),1.)

    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    pd.DataFrame(bands("train_U",a)+bands("TSB-AD-U",t)).to_csv(ROOT/'lengths.csv',index=False)
    m=t['median']
    parts=[('all',t),('median=1',t[m==1]),('median>1',t[m>1]),('any singleton',t[t.n1>0]),('no singleton',t[t.n1==0]),('all singletons',t[t.n1==t.events])]
    mask=t.source=='YAHOO'
    for a,b in [('YAHOO',mask),('other',~mask)]:
        parts.extend([(a+' & median=1',t[b&(m==1)]),(a+' & median>1',t[b&(m>1)])])
    # Drop a whole source, then re-estimate the duration contrast. Preserves file weighting.
    deleted=[]
    for omit in sorted(t.source.unique()):
        sub=t[t.source!=omit]
        one=sub[sub['median']==1]
        rest=sub[sub['median']>1]
        gap1=100*(one.tr_full-one.single).mean()
        gap2=100*(rest.tr_full-rest.single).mean()
        deleted.append(dict(excluded=omit,n1=len(one),rest=len(rest),gap1=gap1,gap_rest=gap2,difference_pp=gap1-gap2))
    pd.DataFrame(deleted).to_csv(ROOT/'drop_source.csv',index=False)

    splits=[gaps(name,x,len(t)) for name,x in parts if not x.empty]
    paired=[]
    for src,x in t.groupby('source'):
        for k,b in [('median=1',x['median']==1),('median>1',x['median']>1)]:
            if b.any():paired.append(dict(source=src,**gaps(k,x[b],len(t))))
    pd.DataFrame(paired).to_csv(ROOT/'by_source.csv',index=False)
    pd.DataFrame(splits).to_csv(ROOT/'gap.csv',index=False)
    print(summary);print(pd.DataFrame(splits).round(4).to_string(index=False))
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--study',type=Path)
    ap.add_argument('--paired',type=Path)
    args=ap.parse_args()
    if args.study or args.paired:
        assert args.study and args.paired
        prepare(args.study,args.paired)
    run()
