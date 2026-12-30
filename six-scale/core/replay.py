"""Frozen 19k readout counterfactuals. No labels available to the predictors."""
import argparse, os, hashlib, csv, io, ctypes as ct, json, lzma
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scale import RATES, calibrate, _restore
from vusgrid import grade_many

def digest(x):
    return hashlib.sha256(x).hexdigest()

def load_logits(base,r):
    h, n, stem = r['csv_sha'],int(r['n']),Path(r['file']).stem
    if (base/(h+'.xz')).exists():
        lens=[(n+d-1)//d-i for i in (0,1) for d in RATES]
        buf=lzma.decompress((base/(h+'.xz')).read_bytes())
        flat=np.frombuffer(buf,np.uint8).reshape(8,sum(lens)).T.tobytes()
        v=np.split(np.frombuffer(flat,'<f8')[:sum(lens[:6])],np.cumsum(lens[:5]))
    else:
        with np.load(base/(stem+'.npz'),allow_pickle=False) as z:
            pre='s' if 's1' in z else 'z'
            v=[z[pre+str(d)].astype('<f8') for d in RATES]
    assert digest(b''.join(z.tobytes() for z in v))==r['native_sha']
    return v

def ptr(x):return ct.c_void_p(x.ctypes.data)

def attach(x,models):
    """Cross the *neural* rate choice with 1 or 6 support rates; reuse distances."""
    lib=ct.CDLL(str(Path(__file__).resolve().parent/'kernels.so'))
    for name,sig in [('metric','iiippp'),('restore_pair','iipppp')]:
        fn=getattr(lib,name);fn.argtypes=[ct.c_int if c=='i' else ct.c_void_p for c in sig];fn.restype=None
    n,c=x.shape
    if n<66:return {k+'_'+s:y for k,y in models.items() for s in ('sup1','sup6')}
    ys={};out={};at1={};scratch=np.zeros(n,'f')
    for k,y in models.items():
        b=y.astype('f');b-=b.mean(dtype='d');b/=np.sqrt((b*b).mean(dtype='d')+1.e-8)
        ys[k]=b;out[k]=np.zeros(n,'f');at1[k]=np.zeros(n,'f')
    for row in x.T:
        if row.min()==row.max(): continue
        std=np.sqrt(row.var(dtype='d')+1.e-5)
        z=((row.astype('d')-row.mean(dtype='d'))/std).astype('f')
        for d in RATES:
            m=(n+d-1)//d
            if m<66: break
            if d==1:u=z
            else:
                u=np.add.reduceat(z,np.arange(0,n,d));u[:-1]/=d;u[-1]/=(n-1)%d+1
            if not np.any(u):continue
            v=np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(np.pad(u,(3,3+m%2)),8)[::2])
            ids=np.rint(np.linspace(0,m//2-1,min(768,m//2),dtype='f')).astype('i')
            f=np.empty(len(v),'f')
            lib.metric(len(v),-8,len(ids),ptr(v),ptr(ids),ptr(f))
            for k,y in ys.items():
                lib.restore_pair(n,d,ptr(f),ptr(y),ptr(out[k]),ptr(at1[k] if d==1 else scratch))
    return {k+'_'+s:(ys[k]+a[k]/c).astype('d') for k in ys for s,a in [('sup1',at1),('sup6',out)]}

def sp(z):
    return np.log1p(np.exp(z)) if z.max()<700 else np.logaddexp(0.,z)

def predict(x,raw,with_support=True):
    n=len(raw[0])
    z=np.stack([_restore(v,d,n) for v,d in zip(raw,RATES)])
    a=sp(z)
    result=dict(one=raw[0],one_sp=a[0],six=a.mean(0),cal=calibrate(raw))
    if with_support:
        result.update(attach(x,{k:result[k] for k in ['one_sp','six','cal']}))
    # Reduce the existing 1x logits into bins. No new network context.
    surrogate=[np.add.reduceat(raw[0],np.arange(0,n,d))/np.minimum(d,n-np.arange(0,n,d)) for d in RATES]
    result['sham']=sp(np.stack([_restore(v,d,n) for d,v in zip(RATES,surrogate)])).mean(0)
    result['sham_cal']=calibrate(surrogate)
    # Roll all coarse branches together, after alignment. Their marginal
    # distributions and their mutual alignment are preserved exactly.
    for i,q in enumerate([n//3,2*n//3]):
        result['shift'+str(i)]=(a[0]+np.roll(a[1:].sum(0),q))/6
    result['box']=sp(np.stack([np.repeat(v,d)[:n] for v,d in zip(raw,RATES)])).mean(0)
    result['linear']=sp(np.stack([np.interp(np.arange(n),np.arange(0,n,d)+(np.minimum(d,n-np.arange(0,n,d))-1)*.5,v) for v,d in zip(raw,RATES)])).mean(0)
    for j,d in enumerate(RATES):
        result['only'+str(d)]=a[j]
        result['omit'+str(d)]=np.delete(a,j,axis=0).mean(0)
        if 1<d<32:result['upto'+str(d)]=a[:j+1].mean(0)
    return result

def read(r,config):
    path=config.data/('TSB-AD-'+r['task'])/r['file']
    buf=path.read_bytes();assert digest(buf)==r['csv_sha']
    frame=pd.read_csv(io.BytesIO(buf),dtype=np.float32).dropna()
    assert frame.columns[-1]=='Label' and len(frame)==int(r['n'])
    return frame.to_numpy()[:,:-1],frame.Label.to_numpy(np.uint8),load_logits(config.u if r['task']=='U' else config.m,r)

def run(args):
    r,config=args
    x,y,raw=read(r,config)
    z=predict(x,raw,not config.no_support)
    res=grade_many(y,z,int(r['period']))
    cuts=np.diff(np.r_[0,y.astype(np.int64),0])
    left,right=np.where(cuts==1)[0],np.where(cuts==-1)[0]
    meta=dict(task=r['task'],file=r['file'],source=r['source'],n=len(y),channels=x.shape[1],events=len(left),
              median=float(np.median(right-left)),positive=int(y.sum()),period=int(r['period']))
    for k,key in [('one','single'),('six','max12_sp'),('cal','current'),('linear','linear_sp'),('cal_sup6','full')]:
        if k in res:meta[k+'_err']=abs(res[k]-float(r[key]))
    # Same paired scores, no shoulders. A metric sensitivity check, not the leaderboard metric.
    zero=grade_many(y,{k:z[k] for k in ['one','six','cal']},0)
    return dict(**meta,**res,**{'zero_'+k:v for k,v in zero.items()})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['data','m','u']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--workers',type=int,default=3);p.add_argument('--no-support',action='store_true')
    p.add_argument('--output',type=Path,default=Path('scores.csv'))
    p.add_argument('--manifest',type=Path,default=Path('manifest.csv'))
    args=p.parse_args()
    with args.manifest.open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    with ProcessPoolExecutor(args.workers) as pool,args.output.open('w',encoding='utf8',newline='') as out:
        for i,res in enumerate(pool.map(run,[(r,args) for r in rows])):
            if not i:w=csv.DictWriter(out,fieldnames=res.keys());w.writeheader()
            w.writerow(res);out.flush()
            if i%20==0:print(i+1,res['file'],flush=True)
    print('DONE',len(rows))
