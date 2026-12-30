"""Run the composition, matching and robustness analyses with NumPy and pandas only."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SEED = 1900530
DRAWS = 10000
SCORES = ['single','linear_sp','max12_sp','published','revised','support']
STEPS = {
    'linear':('single','linear_sp'),
    'restore':('linear_sp','max12_sp'),
    'six':('single','max12_sp'),
    'cal':('max12_sp','published'),
    'total':('single','published'),
    'revised_cal':('max12_sp','revised'),
    'updated':('single','revised'),
    'block':('revised','support'),
}
KEY = ['six','cal','total','updated']
ENDS = [0,1,8,32,128,512,np.inf]


def load():
    d = pd.read_csv(HERE/'inputs.csv')
    assert d.groupby('task').size().to_dict() == {'M':180, 'U':350}
    assert d.file.is_unique and d[SCORES].notna().all().all()
    assert ((d[SCORES] >= 0) & (d[SCORES] <= 1.0000001)).all().all()
    d[SCORES] *= 100.
    for key, (start,end) in STEPS.items():
        d[key] = d[end]-d[start]
    assert np.allclose(d.six+d.cal, d.total)
    assert np.allclose(d.six+d.revised_cal, d.updated)
    assert np.array_equal(d.branch=='short', d.n < 16384)
    self_check = {'M':[35.1761,48.7661,55.7915,55.9441,59.8487],
                  'U':[40.5208,50.7021,50.8283,51.1469,58.0537]}
    for task, vals in self_check.items():
        v = d.loc[d.task==task, ['single','max12_sp','published','revised','support']].mean()
        np.testing.assert_allclose(v, vals, rtol=0, atol=.0001)
    d['duration_group'] = pd.cut(d.duration, ENDS, labels=['1','(1,8]','(8,32]','(32,128]','(128,512]','>512'])
    d['length_group'] = pd.cut(d.n,[0,16383,65535,262143,np.inf],labels=['<16k','16k–64k','64k–256k','≥256k'])
    d['prevalence_group'] = pd.cut(d.rate,[0,.01,.05,.2,1],labels=['≤1%','(1%,5%]','(5%,20%]','>20%'])
    d['rel'] = pd.cut(d.duration/d.period,[0,.25,1,4,16,np.inf],labels=['≤0.25','(0.25,1]','(1,4]','(4,16]','>16'])
    d['duration_alt'] = pd.cut(d.duration_weighted,ENDS)
    d['channel_group'] = pd.cut(d.channels,[0,1,4,8,16,32,64,np.inf])
    d['pure_long'] = np.where(d.share128>=.5,'long','short')
    d['all'] = 'all'
    return d


def save(name, rows):
    pd.DataFrame(rows).to_csv(HERE/(name+'.csv'), index=False, float_format='%.10g')


def summarize(d):
    rows = []
    for key in ['all','duration_group','length_group','prevalence_group','source','branch','channel_group','rel','duration_alt','pure_long']:
        for (t,g),v in d.groupby(['task',key], observed=True):
            r = dict(task=t, component=key, category=g, files=len(v), sources=v.source.nunique(),
                     label_sets=v.label_hash.nunique(), distinct_observations=v.obs_sha.nunique(),
                     med_duration=v.duration.median(), med_n=v.n.median(), med_rate=v.rate.median())
            for k in SCORES + list(STEPS):
                r[k] = v[k].mean()
            for k in KEY:
                r[k+'_contribution'] = v[k].sum() / (d.task==t).sum()
                r[k+'_wins'] = int((v[k]>1e-8).sum())
                r[k+'_losses'] = int((v[k]<-1e-8).sum())
                r[k+'_ties'] = int((v[k].abs()<=1e-8).sum())
                r[k+'_median'] = v[k].median()
            rows.append(r)
    save('groups',rows)
    rows = []
    for t,v in d.groupby('task'):
        for name in ['source','obs_sha','group','label_hash']:
            avg = v.groupby(name)[KEY].mean()
            rows.append(dict(task=t,weight=name,n=len(avg),**avg.mean().to_dict()))
        for sources in [[],['Exathlon','GHL'],*[[s] for s in sorted(v.source.unique())]]:
            sub = v[~v.source.isin(sources)]
            avg = sub[KEY].mean()
            rows.append(dict(task=t,weight='drop ' + '+'.join(sources) if sources else 'files',n=len(sub),**avg.to_dict()))
        for branch in ['strong','mild','short']:
            sub=v[v.branch!=branch]
            rows.append(dict(task=t,weight='drop branch '+branch,n=len(sub),**sub[KEY].mean().to_dict()))
    save('sensitivity',rows)


def boot(d, cluster):
    # Identical source weights globally across tasks; resample clusters, retain every observed file.
    ids = sorted(d[cluster].unique())
    rng = np.random.default_rng(SEED)
    b = rng.multinomial(len(ids), np.full(len(ids),1./len(ids)),size=DRAWS)
    reps = {}
    for t,v in d.groupby('task'):
        agg = v.groupby(cluster)[KEY].sum().reindex(ids, fill_value=0).values
        size = v.groupby(cluster).size().reindex(ids, fill_value=0).values
        reps[t] = b@agg/(b@size)[:,None]
    reps['M-U'] = reps['M']-reps['U']
    ref = d.groupby('task')[KEY].mean()
    ref.loc['M-U'] = ref.loc['M']-ref.loc['U']
    rows=[]
    for t,x in reps.items():
        for j,k in enumerate(KEY):
            lo,hi = np.nanpercentile(x[:,j],[2.5,97.5])
            rows.append(dict(cluster=cluster,task=t,metric=k,mean=ref.loc[t,k],lo=lo,hi=hi))
    return rows


def overlap(d):
    # Standardise to common frequencies. Kitagawa is exact only within shared cells.
    diagnostics = []
    for keys in [['duration_group'],['prevalence_group'],['length_group'],['duration_alt'],['rel'],['source'],
                 ['duration_group','prevalence_group'],['duration_group','length_group'],
                 ['duration_group','length_group','prevalence_group'],
                 ['source','duration_group'],['source','duration_group','length_group'],
                 ['source','duration_group','length_group','prevalence_group']]:
        counts = d.groupby(keys+['task'],observed=True).size().unstack('task').dropna()
        p = counts / counts.sum()
        w = counts.min(axis=1)
        common = np.minimum(counts.U/350,counts.M/180).sum()
        for k in KEY:
            scores = d.groupby(keys+['task'], observed=True)[k].mean().unstack('task').loc[counts.index]
            a,b = (p*scores).sum()[['U','M']]
            comp = ((p.M-p.U)*(scores.M+scores.U)*.5).sum()
            within = ((p.M+p.U)*(scores.M-scores.U)*.5).sum()
            assert abs(b-a-comp-within)<1e-9
            m = scores.mul(w,axis=0).sum()/w.sum()
            diagnostics.append(dict(keys='+'.join(keys),metric=k,cells=len(w),
                supported_U=int(counts.U.sum()),supported_M=int(counts.M.sum()),common_mass=common,
                pair_mass=int(w.sum()),shared_U=a,shared_M=b,shared_gap=b-a,composition=comp,within=within,
                matched_U=m.U,matched_M=m.M,matched_gap=m.M-m.U))
    save('overlap',diagnostics)


def pair(d):
    # 1 U signal and >=1 identical M channels, exact same label vector.
    files = d.set_index('file')
    links = pd.read_csv(HERE/'links.csv')
    links = links[links.match].copy()
    for field in ['source','label_hash','n','duration','rate','events']:
        assert np.array_equal(links.U.map(files[field]),links.M.map(files[field]))
    links['same_period'] = links.U.map(files.period) == links.M.map(files.period)
    cells = []
    results = []
    for name,subset in [('channel',links),('channel+period',links[links.same_period])]:
        for (s,h),v in subset.groupby(['source','label_hash']):
            # To avoid overweighting repeated channel pairs, average within group by file first.
            u,m = [files.loc[v[t].unique()] for t in 'UM']
            row=dict(match=name,source=s,label_hash=h,U_n=len(u),M_n=len(m),
                     duration=u.duration.iloc[0],pairs=len(v))
            for k in KEY+['single','published']:
                row['U_'+k] = u[k].mean()
                row['M_'+k] = m[k].mean()
                row['gap_'+k] = row['M_'+k] - row['U_'+k]
            cells.append(row)
        frame=pd.DataFrame([r for r in cells if r['match']==name])
        counts = frame.groupby('source').size()
        rng=np.random.default_rng(SEED)
        ns = len(counts)
        b=rng.multinomial(ns,np.full(ns,1/ns),size=DRAWS)
        for k in KEY:
            reps=b@frame.groupby('source')['gap_'+k].sum().to_numpy()/(b@counts.to_numpy())
            lo,hi=np.percentile(reps,[2.5,97.5])
            results.append(dict(match=name,metric=k,label_sets=len(frame),sources=ns,U_n=frame.U_n.sum(),
                                M_n=frame.M_n.sum(),U=frame['U_'+k].mean(),M=frame['M_'+k].mean(),
                                gap=frame['gap_'+k].mean(),lo=lo,hi=hi))
    save('paired_cells',cells)
    save('paired',results)


def within_source(d):
    rows=[]
    for cutoff in ENDS[1:-1]:
        for t,x in d.groupby('task'):
            for src in ['ALL',*sorted(x.source.unique())]:
                v = x[x.source == src] if src != 'ALL' else x
                left,right = v[v.duration<=cutoff], v[v.duration>cutoff]
                if left.empty or right.empty:
                    continue
                row=dict(task=t,source=src,cutoff=cutoff,short_n=len(left),long_n=len(right))
                for k in KEY:
                    row[k+'_short'] = left[k].mean()
                    row[k+'_long'] = right[k].mean()
                    row[k+'_gap'] = row[k+'_long'] - row[k+'_short']
                rows.append(row)
    save('within_source',rows)



def main():
    d=load()
    save('files',d[['task','file','source','n','period','duration','duration_group','events','channels','rate','branch',*SCORES,*STEPS]])
    summarize(d)
    save('bootstrap',[r for cluster in ['source','label_hash','obs_sha'] for r in boot(d,cluster)])
    within_source(d)
    overlap(d)
    pair(d)
    print(d.groupby('task')[list(STEPS)].mean().round(3).to_string())
    print('OK, all 530 records')


if __name__ == '__main__':
    main()
