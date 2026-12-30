"""Quick audit of per-file and event summaries without raw series.
Use --reference to compare calibration on random examples to _mr_trace_support.py.
"""
import argparse
import importlib.util
import tempfile
from diagnose import ROOT, D, np, pd, rank_stats, alarm, restore, calibrated, json
import diagnose
import attenuation
from pathlib import Path

def check_frames(a,b):
    assert list(a.columns)==list(b.columns) and a.shape==b.shape
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]):
            np.testing.assert_allclose(a[c],b[c],atol=1e-8,rtol=1e-8,equal_nan=True)
        else:
            assert a[c].tolist()==b[c].tolist()

def verify(root,ref=None):
    records=json.loads((root/'manifest.json').read_bytes())
    e=pd.read_csv(root/'events.csv.gz')
    f=pd.read_csv(root/'per-file.csv.gz')
    assert len(records)==530 and sum(r['n'] for r in records)==37749177
    assert len(e)==28504 and len(f)==530*20
    assert not e.duplicated(['file','start']).any()
    assert not f.duplicated(['file','variant']).any()
    assert f.groupby(['task','variant']).size().unstack().loc['U'].eq(350).all()
    assert f.groupby(['task','variant']).size().unstack().loc['M'].eq(180).all()
    g=f.pivot(index='file',columns='variant',values='tpr_05')
    assert set(g.index)==set(e.file)=={r['file'] for r in records}
    assert set(e.start>=0)=={True} and set(e.stop>e.start)=={True}
    np.testing.assert_allclose(f.gain_05-f.loss_05,f.tpr_05-f.file.map(g.one),atol=1e-9)
    for v,k in [('one','before'),('six_cal','after')]+[
            (prefix+str(d),col+str(d)) for prefix,col in [('native_','pre_'),('max12_','post_')] for d in D[1:]]:
        w=e.stop-e.start
        lookup=(w*e[k]).groupby(e.file).sum()/w.groupby(e.file).sum()
        np.testing.assert_allclose(lookup,g[v],atol=1e-9)
        np.testing.assert_allclose(e.groupby('file')[k].mean(),f[f.variant==v].set_index('file').sort_index().event_cov_05,atol=1e-9)
    for kind in ('linear_','hold_','rect_'):
        for d in D[1:]:
            assert e[kind+str(d)].dropna().between(0,1+1e-8).all()
    for d in D[1:]:
        endcell=e.file.map({r['file']:r['n'] for r in records})
        sub=e[(e.stop-e.start==1)&((e.start//d+1)*d<=endcell)]
        np.testing.assert_allclose(sub['linear_'+str(d)].dropna(),1./d,atol=1e-10)
    check_frames(pd.read_csv(root/'by-event.csv'),attenuation.summarize(e))
    with tempfile.TemporaryDirectory() as tmp:
        diagnose.summarize(f,Path(tmp))
        for name in ('by-duration.csv','by-source.csv','by-branch.csv'):
            check_frames(pd.read_csv(root/name),pd.read_csv(Path(tmp)/name))
    # Test ties, exact AP, pairwise half-credit and budget on random small cases.
    rng=np.random.default_rng(7)
    for n in range(2,130):
        y=rng.random(n)<.5
        y[0],y[-1]=True,False
        s=rng.integers(-3,4,size=n).astype(float)
        ap,auc,a=rank_stats(y,s)
        check=np.mean([y[s>=t].mean() for t in s[y]])
        assert abs(check-ap)<1e-12
        assert abs(auc-((s[y,None]>a).mean()+.5*(s[y,None]==a).mean()))<1e-12
        for budget in (.01,.05):
            assert abs(alarm(a,s,budget)[~y].mean()-budget)<1e-10
    print('OK: 530 files, 10600 file variants, 28504 events and all summaries')
    if ref:
        spec=importlib.util.spec_from_file_location('reference',ref)
        support=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(support)
        modes=set()
        for n in (511,2048,16385,200001):
            for shift in (-2.,3.):
                raw=[rng.normal(shift,1.,size=(n+d-1)//d) for d in D]
                mode,res=calibrated(raw,np.stack([restore(x,d,n) for d,x in zip(D,raw)]))
                assert np.array_equal(res,support.calibrate(raw))
                modes.add(mode)
        assert modes=={'offset','strong','std'}
        print('OK: reference calibration on all three branches')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT)
    p.add_argument('--reference',type=Path)
    args=p.parse_args()
    verify(args.output,args.reference)
