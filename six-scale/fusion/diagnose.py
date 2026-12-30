"""Frozen native logits. No labels are passed to score generation.
Dependencies: Python >=3.10, NumPy, pandas, SciPy. Use --help to locate data.
"""
import os
for env in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[env]='1'
import argparse, hashlib, io, json, lzma
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

D=(1,2,4,8,16,32)
ROOT=Path(__file__).resolve().parent

def sha(x):
    return hashlib.sha256(x).hexdigest()

def restore(x, d, n):
    if d==1:
        return x
    v=np.lib.stride_tricks.sliding_window_view(np.pad(x,6,constant_values=-np.inf),12)
    y=np.repeat(v.max(axis=1),d)[d//2:d//2+n]
    if n%d:
        a=max(0,n-(n%d+1)//2-6*d)
        np.maximum(y[a:],x[-1],out=y[a:])
    return y

def calibrated(raw,z):
    # Numerical reproduction of MR-TRACE fuser (331bace4, _mr_trace_support.calibrate).
    z=z.copy()
    keep=[i for i,x in enumerate(raw) if len(x)>=8*2048]
    strong=False
    if not keep:
        s=z.std(1)
        z/=np.maximum(1.,s/max(float(np.median(s)),1e-10))[:,None]
        mode='std'
    else:
        peaks=np.zeros(len(D))
        levels=[]
        for i in keep:
            blocks=np.array_split(z[i],8)
            highs=[b.max() for b in blocks]
            peaks[i]=np.median(highs)
            avg=[]
            for block,hi in zip(blocks,highs):
                off=hi if abs(hi)>=300. else 0.
                avg.append(off+np.log(np.exp(block-off).mean()))
            levels.append(np.median(avg))
        strong=max(levels)>700 or np.exp(levels).mean()>1.
        if strong:
            z-=2.*np.maximum(peaks,0.)[:,None]
            mode='strong'
        else:
            for d,x,a in zip(D,raw,z):
                if d>1:
                    shift=a-np.repeat(x,d)[:a.size]
                    a-=np.median([b.mean() for b in np.array_split(shift,8)])
            mode='offset'
    s=sp(z)
    if strong:
        return mode,s.mean(0)
    s.sort(axis=0)
    return mode,(s[1:5].sum(0)+.5*(s[0]+s[-1]))/5.

def sp(x):
    return np.log1p(np.exp(x)) if x.max()<700. else np.logaddexp(0.,x)

def variants(raw):
    n=raw[0].size
    z=np.stack([restore(x,d,n) for x,d in zip(raw,D)])
    mode,cal=calibrated(raw,z)
    yield mode,'one',raw[0]
    base=sp(raw[0])
    control=base.copy()
    for i,d in enumerate(D[1:],1):
        starts=np.arange(0,n,d)
        proxy=np.add.reduceat(raw[0],starts)/np.minimum(d,n-starts)
        b=np.repeat(raw[i],d)[:n]
        yield mode,'pooled1_'+str(d),np.repeat(proxy,d)[:n]
        yield mode,'native_'+str(d),b
        yield mode,'max12_'+str(d),z[i]
        control+=sp(restore(proxy,d,n))
        base+=sp(b)
    yield mode,'pool_control',control/len(D)
    yield mode,'six_bins',base/len(D)
    yield mode,'six_max12',sp(z).mean(0)
    yield mode,'six_cal',cal

def rank_stats(y,s):
    # AP of exact score levels, including ties. AUC assigns ties half credit.
    p,c=np.unique(s[y],return_counts=True)
    a=np.sort(s[~y])
    l,r=np.searchsorted(a,p,'left'),np.searchsorted(a,p,'right')
    hits=c[::-1].cumsum()[::-1]
    ap=np.average(hits/(hits+len(a)-l),weights=c)
    auc=np.average((l+r)*.5/len(a),weights=c)
    return ap,auc,a

def alarm(a,s,budget):
    # Randomization only at the boundary score, equivalent to interpolation in ROC space.
    n=len(a)
    q=a[n-1-int(n*budget)]
    lo,hi=np.searchsorted(a,q,'left'),np.searchsorted(a,q,'right')
    w=np.clip((budget*n-(n-hi))/(hi-lo),0,1)
    t=(s>q)+w*(s==q)
    return t

def mean(v):
    return float(v.mean()) if v.size else np.nan

def group(x):
    return '1' if x==1 else '1to16' if x<=16 else '16to128' if x<=128 else 'over128'

def analyze(y,raw,info):
    edge=np.diff(y.astype('i1'),prepend=0,append=0)
    starts=np.flatnonzero(edge==1)
    stops=np.flatnonzero(edge==-1)
    lens=stops-starts
    mid_left=starts+lens//4
    mid_right=stops-lens//4
    dist=distance_transform_edt(~y)
    near=(dist>0)&(dist<=16)
    ring=(dist>16)&(dist<=192)
    far=dist>192
    one=None
    cells=[]
    # The same comparator also holds for single events lost in coarse blocks.
    for mode,key,s in variants(raw):
        ap,auc,a=rank_stats(y,s)
        t=alarm(a,s,.05)
        assert abs(t[~y].mean()-.05)<1e-10
        if key=='one': one=t
        csum=np.r_[0.,t.cumsum()]
        coverage=(csum[stops]-csum[starts])/lens
        mid=(csum[mid_right]-csum[mid_left])/(mid_right-mid_left)
        out=dict(**info,variant=key,branch=mode,ap=ap,auroc=auc,
                 tpr_01=mean(alarm(a,s[y],.01)),tpr_05=mean(t[y]),
                 fpr_near_05=mean(t[near]),fpr_ring_05=mean(t[ring]),fpr_far_05=mean(t[far]),
                 fp_near_share=t[near].sum()/t[~y].sum(),fp_ring_share=t[ring].sum()/t[~y].sum(),
                 gain_05=mean(np.maximum((t-one)[y],0.)),
                 loss_05=mean(np.maximum((one-t)[y],0.)),
                 event_cov_05=mean(coverage),mid_cov_05=mean(mid),
                 event_short_05=mean(coverage[lens<=16]),
                 event_long_05=mean(coverage[lens>128]),
                 mid_long_05=mean(mid[lens>128]))
        cells.append(out)
    return cells

def load(row,data,u,m):
    n,h,task,f=row['n'],row['csv_sha'],row['task'],row['file']
    buf=(data/('TSB-AD-'+task)/f).read_bytes()
    assert sha(buf)==h
    df=pd.read_csv(io.BytesIO(buf),usecols=['Label'])
    if len(df)!=n or df.Label.isna().any():
        df=pd.read_csv(io.BytesIO(buf)).dropna()
    assert len(df)==n and set(np.unique(df.Label))=={0,1}
    y=df.Label.to_numpy(bool)
    if task=='U':
        with np.load(u/Path(f).with_suffix('.npz'),allow_pickle=False) as z:
            raw=[z['s'+str(d)].astype('d') for d in D]
    else:
        p=m/Path(f).with_suffix('.npz')
        if p.exists():
            with np.load(p,allow_pickle=False) as z:
                raw=[z['z'+str(d)].astype('d') for d in D]
        else:
            lens=[(n+d-1)//d-i for i in (0,1) for d in D]
            b=np.frombuffer(lzma.decompress((m/(h+'.xz')).read_bytes()),np.uint8).reshape(8,sum(lens)).T.tobytes()
            raw=np.split(np.frombuffer(b,'<f8')[:sum(lens[:6])],np.cumsum(lens[:5]))
    assert sha(b''.join(z.tobytes() for z in raw))==row['native_sha']
    return y,raw

def process(arg):
    row,*paths=arg
    y,raw=load(row,*paths)
    cuts=np.flatnonzero(np.diff(y.astype('i1'),prepend=0,append=0))
    lengths=cuts[1::2]-cuts[::2]
    med=float(np.median(lengths))
    info=dict(task=row['task'],file=row['file'],source=row['file'].split('_')[1],
              duration=group(med),median=med,events=len(lengths),positives=int(y.sum()),n=len(y))
    return analyze(y,raw,info)

def summarize(df,output):
    cols=list(df.columns[df.columns.get_loc('ap'):])
    for col,key in [('duration','by-duration'),('source','by-source'),('branch','by-branch')]:
        rows=[]
        for grouping in [['task',col,'variant'],['task','variant']]:
            agg=df.groupby(grouping,sort=False,as_index=False).agg(files=('file','size'),
                  **{k:(k,'mean') for k in cols},**{k+'_n':(k,'count') for k in cols})
            if col not in agg: agg[col]='all'
            rows.append(agg)
        pd.concat(rows,ignore_index=True).to_csv(output/(key+'.csv'),index=False,float_format='%.9f')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,type=Path,help='contains TSB-AD-U and TSB-AD-M')
    p.add_argument('--u',required=True,type=Path,help='logits/eval/U')
    p.add_argument('--m',required=True,type=Path,help='M directory with per-file NPZ or XZ by csv_sha')
    p.add_argument('--manifest',default=ROOT/'manifest.json',type=Path)
    p.add_argument('--output',default=ROOT,type=Path)
    p.add_argument('--jobs',default=2,type=int)
    p.add_argument('--limit',default=0,type=int)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    rows=json.loads(args.manifest.read_bytes())
    if args.limit:
        rows=[r for task in ['U','M'] for r in [x for x in rows if x['task']==task][:args.limit]]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        all_rows=[]
        for i,part in enumerate(pool.map(process,[(r,args.data,args.u,args.m) for r in rows])):
            all_rows.extend(part)
            if i%25==0:
                print(i+1,len(rows),part[0]['file'],flush=True)
    frame=pd.DataFrame(all_rows)
    frame.to_csv(args.output/'per-file.csv.gz',index=False,float_format='%.12g',compression={'method':'gzip','mtime':0})
    summarize(frame,args.output)
