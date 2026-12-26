"""Post-hoc diagnostic only. No model choice or replacement scoring.
For each released M stream on the existing high-background branch, inspect
normal and positive-point evidence before/after per-rate adjustment.
No input observations besides the original CSV labels are retained.
"""
from measure import (np,pd,U,H,Q,DATA,read_rows,digest,m_logits,save_rows,io,_softplus,_fuse,_block_stats)
from operators import D,restore
from concurrent.futures import ProcessPoolExecutor

def example(r):
    n=int(r['n']);f=r['file']
    native=m_logits(r['csv_sha'],n)
    raw=(DATA/'TSB-AD-M'/f).read_bytes()
    assert digest(raw)==r['csv_sha']
    y=pd.read_csv(io.BytesIO(raw),usecols=['Label']).Label
    if len(y)!=n or y.isna().any():y=pd.read_csv(io.BytesIO(raw)).dropna().Label
    y=y.to_numpy(bool)
    z=np.stack([restore(s,n,d,'max12') for s,d in zip(native,D)])
    valid=np.array([len(s)>=8*2048 for s in native])
    stats=np.zeros((len(D),3))
    for i in np.flatnonzero(valid):
        stats[i]=np.median([_block_stats(v) for v in np.array_split(z[i],8)],axis=0)
    assert np.mean(np.exp(stats[valid,1]))>1.
    peak=stats[:,0,None]
    energy=(_softplus(stats[:,2])*valid)[:,None]
    adjusted=z-np.maximum(0.,peak)-energy*np.exp(-np.maximum(0.,z-peak))
    b=_softplus(z);a=_softplus(adjusted)
    assert np.allclose(a.mean(axis=0),_fuse(z),rtol=1e-13,atol=1e-13)
    out=[]
    for i,d in enumerate(D):
        neg, pos=~y,y
        out.append(dict(file=f,source=r['source'],n=n,scale=d,supported=int(valid[i]),
                        median_raw_logit=float(np.median(native[i])),median_restored_logit=float(np.median(z[i])),
                        normal_before=b[i,neg].mean(),normal_after=a[i,neg].mean(),
                        positive_before=b[i,pos].mean(),positive_after=a[i,pos].mean(),
                        normal_share_before=b[i,neg].mean()/b[:,neg].mean(1).sum(),
                        normal_share_after=a[i,neg].mean()/a[:,neg].mean(1).sum(),
                        peak=float(peak[i,0]),energy=float(energy[i,0])))
    return out

def main():
    target={r['file'] for r in read_rows(H/'expected.csv') if int(r['self_trigger'])}
    evals=[r for r in read_rows(Q/'eva.csv') if r['task']=='M' and r['file'] in target]
    assert len(evals)==len(target)
    with ProcessPoolExecutor(max_workers=3) as p:
        out=[r for rows in p.map(example,evals) for r in rows]
    save_rows('triggered_rates.csv',out)
    g=pd.DataFrame(out)
    g.groupby(['source','scale']).mean(numeric_only=True).to_csv(Q/'triggered_sources.csv')
    print(g.groupby('source').file.nunique().to_string())
    print(g[g.source=='GHL'].groupby('scale').mean(numeric_only=True).round(5).to_string())

if __name__=='__main__':main()
