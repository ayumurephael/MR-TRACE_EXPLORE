"""Paired file-level analysis; outputs percentages and differences in percentage points.
Every row must have a complete raw score set. No model choice uses test labels.
"""
from pathlib import Path
from itertools import product, permutations
import argparse
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
BANDS = ("point", "short", "medium", "long", "verylong")
EDGES = [0, 1, 32, 128, 512, np.inf]
NBOOT = 10000

def summary(group, df, contrasts):
    """Bootstrap resamples source collections jointly, reweighting files by copies."""
    ids, labels = pd.factorize(df.source, sort=True)
    rng = np.random.default_rng(1702)
    k = len(labels)
    weights = rng.multinomial(k, np.full(k,1/k), size=NBOOT)
    per_source = np.bincount(ids)
    denom = weights @ per_source
    for name, a, b in contrasts:
        x,y=df[a].to_numpy()*100,df[b].to_numpy()*100
        d=x-y
        bdiff=(weights @ np.bincount(ids,weights=d))/denom
        lo,hi=np.quantile(bdiff,[.025,.975])
        yield dict(group=group,contrast=name,n=len(d),sources=k,
            left=a,right=b,left_mean=x.mean(),right_mean=y.mean(),
            delta=d.mean(),median_delta=np.median(d),
            left_wins=int((d>1.e-10).sum()),ties=int((abs(d)<=1.e-10).sum()),
            right_wins=int((d< -1.e-10).sum()),cluster_ci025=lo,cluster_ci975=hi)

def common_contrasts():
    yield 'historical','tr_full','single'
    yield 'native','tr_native','mr_native'
    for normalizer,grid in product(('r','z'),('long','short','overlap')):
        yield 'matched_'+normalizer+'_'+grid,'tr_'+normalizer+'_'+grid,'mr_'+normalizer+'_'+grid
    for model,norm in product(('mr','tr'),('r','z')):
        key=model+'_'+norm
        yield key+'_long_minus_short',key+'_long',key+'_short'
        yield key+'_overlap_minus_short',key+'_overlap',key+'_short'
        yield key+'_long_minus_overlap',key+'_long',key+'_overlap'
    for model,grid in product(('mr','tr'),('long','short','overlap')):
        yield model+'_'+grid+'_z_minus_r',model+'_z_'+grid,model+'_r_'+grid
    yield 'tail_score_residual','tr_native','tr_z_long'
    yield 'mr_batch_residual','mr_r_overlap','mr_native'
    yield 'mr_numerical_residual','mr_native','single'
    yield 'tr_numerical_residual','tr_full','tr_native'
    yield 'common_core_gap','tr_z_long','mr_r_overlap'
    for c in ['checkpoint_stack','window_grid','normalization','native_execution']:
        yield 'shapley_'+c,c,'zero'

def factor_contrasts():
    for scope,norm in product(('local','global'),('z','iqr')):
        key=scope+'_'+norm
        yield 'matched_'+key,'tr_'+key,'mr_'+key
    for m in ('mr','tr'):
        for norm in ('z','iqr'):
            yield m+'_'+norm+'_global_minus_local',m+'_global_'+norm,m+'_local_'+norm
        for scope in ('local','global'):
            yield m+'_'+scope+'_z_minus_iqr',m+'_'+scope+'_z',m+'_'+scope+'_iqr'

def components(df):
    """Order-averaged path from MR/overlap/r to TR/long/z. Each path sums exactly."""
    key=lambda a,b,c: '_'.join([('mr','tr')[a],('overlap','long')[b],('r','z')[c]])
    def value(state):
        model,grid,norm=key(*state).split('_')
        return df[model+'_'+norm+'_'+grid]
    vals=np.zeros((len(df),3))
    for order in permutations(range(3)):
        state=[0,0,0]
        prev=value(state)
        for j in order:
            state[j]=1
            curr=value(state)
            vals[:,j]+=(curr-prev)/6
            prev=curr
    residual=(df.tr_native-df.tr_z_long)+(df.mr_r_overlap-df.mr_native)
    np.testing.assert_allclose(vals.sum(axis=1)+residual, df.tr_native-df.mr_native, atol=1.e-12)
    df['checkpoint_stack'],df['window_grid'],df['normalization']=vals.T
    df['native_execution']=residual
    df['zero']=0.
    return df

def groups(x, per_source=False):
    yield 'all',x
    for band in BANDS:
        yield 'duration_'+band,x[x.band==band]
    yield 'n_le_2048',x[x.n<=2048]
    yield 'n_mid',x[(x.n>2048)&(x.n<=15000)]
    yield 'n_gt_15000',x[x.n>15000]
    if per_source:
        for source,g in x.groupby('source'):
            yield 'source_'+source,g

def clean(raw,manf,partial):
    assert raw.file.is_unique and manf.file.is_unique
    assert set(raw.file)<=set(manf.file)
    if not partial: assert set(raw.file)==set(manf.file)
    assert raw.notna().all().all()
    return manf.merge(raw,on='file',validate='1:1')

def main(a):
    dest=a.out
    dest.mkdir(exist_ok=True,parents=True)
    x=clean(pd.read_csv(a.results),pd.read_csv(HERE/'manifest.csv'),a.partial)
    b=pd.read_csv(HERE/'baseline.csv')
    assert set(x.file)<=set(b.file)
    x=x.merge(b,on='file',validate='1:1')
    x['band']=pd.cut(x.duration,EDGES,labels=BANDS)
    x=components(x)
    sub=pd.read_csv(HERE/'cases.csv')
    f=clean(pd.read_csv(a.factor).drop(columns='band'),sub,False)
    assert (pd.cut(f.median_duration,EDGES,labels=BANDS).astype(str)==f.band).all()
    assert len(f)==75 and f.band.value_counts().eq(15).all()
    keys=['checkpoint_stack','window_grid','normalization','native_execution']
    c=x[['file','source','n','band']].copy()
    c['native_gap']=100*(x.tr_native-x.mr_native)
    for k in keys:c[k]=100*x[k]
    c.to_csv(dest/'contributions.csv',index=False,float_format='%.9f')
    for frame,fn,cf in [(x,'paired.csv',common_contrasts),(f,'factor_pairs.csv',factor_contrasts)]:
        out=pd.DataFrame(row for name,g in groups(frame) if len(g) for row in summary(name,g,cf()))
        out.to_csv(dest/fn,index=False,float_format='%.9f')
        print(fn)
        show=out[(out.group=='all') & out.contrast.str.match('native|historical|matched|shapley')]
        print(show[['contrast','n','left_mean','right_mean','delta','cluster_ci025','cluster_ci975']].round(4).to_string(index=False))
    by=x.groupby('source')[['tr_native','mr_native']+keys].mean()*100
    by['n']=x.groupby('source').size()
    by['native_gap']=by.tr_native-by.mr_native
    by.sort_values('native_gap',ascending=False).to_csv(dest/'by_source.csv',float_format='%.9f')
    print('Largest absolute deviations, pp')
    print('MR vs history',100*abs(x.single-x.mr_native).max())
    print('Time-RCD vs history',100*abs(x.tr_full-x.tr_native).max())
    print('MR overlap vs native, raw logit',x.raw_diff.max())
    both=f.merge(x,on='file',suffixes=('_sub',''))
    for model in ('mr','tr'):
        for std,tag in [('global_z','z'),('local_iqr','r')]:
            print(model,std,'between runs',100*abs(both[model+'_'+std]-both[model+'_'+tag+'_overlap']).max(),len(both))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HERE)
    p.add_argument('--results',type=Path,default=HERE/'results.csv')
    p.add_argument('--factor',type=Path,default=HERE/'factor.csv')
    p.add_argument('--partial',action='store_true')
    main(p.parse_args())
