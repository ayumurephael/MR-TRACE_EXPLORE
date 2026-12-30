"""Paired protocol contrasts. All effects are percentage points, after scoring."""
from pathlib import Path
import argparse
import hashlib
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
REQUIRED = {'U': {'single', 'clone', 'sync', 'noise', 'clone_off', 'sync_off', 'noise_off'},
            'M': {'single', 'real', 'real_off'}}

def load(folder=BASE, partial=False):
    cases = pd.read_csv(folder / 'cases.csv')
    observed = pd.read_csv(folder / 'scores.csv')
    assert not observed.duplicated(['file','mode']).any()
    assert (observed['one'].between(0,1) & observed['six'].between(0,1)).all()
    assert np.allclose(observed.gain_pp, (observed.six - observed.one)*100)
    expected = cases.set_index('file')
    assert observed.file.isin(expected.index).all()
    for f,d in observed.groupby('file'):
        c=expected.loc[f]
        assert set(d['mode']) == REQUIRED[c.split], f
        for field, target in [('n',c.n),('window',c.period),('split',c.split),('group',c.group)]:
            assert (d[field] == target).all(), (f,field)
        assert len(d.positives.unique())==1
    if not partial:
        assert set(observed.file)==set(expected.index)
    df=observed.merge(cases[['file','sha256']],on='file',validate='many_to_one')
    for _, block in df.groupby(['sha256','mode']):
        if len(block)>1:
            assert np.max(block.gain_pp)-np.min(block.gain_pp)<1e-7
    df['one_pp']=100*df.one
    df['six_pp']=100*df.six
    df['rec_gain_pp']=100*(df.recall_six-df.recall_one)
    return df

def summaries(data):
    aggregates=[]
    comparisons=[]
    paired=[]
    for split in ('U','M'):
        base=data[data.split==split]
        if base.empty:
            continue
        unique=base.drop_duplicates(['sha256','mode'])
        field='group' if split=='U' else 'source'
        views=['clone','sync','noise'] if split=='U' else ['real']
        chunks=[('all', base),('unique',unique),*((key,g) for key,g in unique.groupby(field))]
        for label,d in chunks:
            for variant,block in d.groupby('mode'):
                aggregates.append(dict(split=split,group=label,variant=variant,n=len(block),one=block.one_pp.mean(),
                    six=block.six_pp.mean(),gain=block.gain_pp.mean(),median=block.gain_pp.median(),
                    better=int((block.gain_pp>0).sum()),recall_gain=block.rec_gain_pp.mean(),
                    logit_mae=block.logit_mae.mean(),fused_mae=block.fused_mae.mean()))
            for var in views:
                a=d.pivot(index='file',columns='mode',values=['one_pp','six_pp','gain_pp','rec_gain_pp'])
                terms={}
                for name,hi,lo in [('total',var,'single'),('route',var,var+'_off'),('other',var+'_off','single')]:
                    effect={k:a[k][hi]-a[k][lo] for k in ('one_pp','six_pp','gain_pp','rec_gain_pp')}
                    values=effect['gain_pp'].to_numpy()
                    terms[name]=values
                    seed=int(hashlib.sha256((split+label+var+name).encode()).hexdigest()[:8],16)
                    rng=np.random.default_rng(seed)
                    samples=values[rng.integers(len(values),size=(10000,len(values)))].mean(axis=1)
                    lower, upper=np.quantile(samples,[.025,.975])
                    comparisons.append(dict(split=split,group=label,variant=var,term=name,n=len(values),
                        one=effect['one_pp'].mean(),six=effect['six_pp'].mean(),gain=values.mean(),
                        low=lower,high=upper,median=np.median(values),increases=int((values>0).sum()),
                        recall_gain=effect['rec_gain_pp'].mean()))
                assert np.allclose(terms['total'],terms['route']+terms['other'])
                if label=='all':
                    for i,f in enumerate(a.index):
                        paired.append(dict(file=f,split=split,variant=var,base=a.gain_pp.single[f],
                                           off=a.gain_pp[var+'_off'][f],on=a.gain_pp[var][f],
                                           **{k:v[i] for k,v in terms.items()}))
    return tuple(map(pd.DataFrame,(aggregates,comparisons,paired)))

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial',action='store_true')
    opt=parser.parse_args()
    d=load(partial=opt.partial)
    grouped, effects, paired=summaries(d)
    if not opt.partial:
        for key,table in [('groups',grouped),('effects',effects),('pairs',paired)]:
            table.to_csv(BASE/(key+'.csv'),index=False,float_format='%.9f')
    print('files',d.file.nunique(),'unique',d.sha256.nunique(),'intervention records',len(d))
    print(grouped.query("group=='unique'")[['split','variant','n','one','six','gain','better','recall_gain','logit_mae']].round(4).to_string(index=False))
    print(effects.query("group=='unique'")[['split','variant','term','gain','low','high','increases']].round(4).to_string(index=False))
