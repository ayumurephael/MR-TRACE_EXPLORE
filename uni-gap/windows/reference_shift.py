"""Input diagnostics independent of model scoring. No outputs are sent to the detector."""
from pathlib import Path
import argparse, hashlib, io
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent

def loc_scale(raw):
    q1,center,q3=np.quantile(raw,[.25,.5,.75],axis=1)
    iqr=q3-q1
    scale=np.where(iqr>=1.e-3,np.maximum(1.e-3,iqr/1.349),1.)
    return center.astype('f'),scale.astype('f'),iqr<1.e-3

def inspect(x,y,width=2048,hop=512):
    w=min(len(x),width)
    idx=list(range(0,len(x)-w+1,hop))
    if idx[-1]!=len(x)-w:idx.append(len(x)-w)
    cnt=np.zeros(len(x),np.int16)
    drift=np.zeros(len(x))
    az=np.zeros(len(x))
    fallback=np.zeros(len(x))
    clip=np.zeros(len(x))
    mu,sd,_=loc_scale(x[None])
    glob=np.clip(abs((x-mu)/sd),0.,30.)
    for i in range(0,len(idx),64):
        ss=idx[i:i+64]
        raw=np.stack([x[j:j+w] for j in ss])
        c,s,f=loc_scale(raw)
        a=abs((raw-c[:,None])/s[:,None])
        for k,j in enumerate(ss):
            sl=slice(j,j+w)
            cnt[sl]+=1
            drift[sl]+=abs(c[k]-mu[0])/sd[0]
            az[sl]+=np.minimum(a[k],30.)
            fallback[sl]+=f[k]
            clip[sl]+=a[k]>30.
    assert cnt.min()>0
    out={}
    for name,z in [('center_drift',drift/cnt),('global_abs',glob),('local_abs',az/cnt),
                   ('fallback',fallback/cnt),('clip',clip/cnt)]:
        for label,m in [('pos',y==1),('neg',y==0)]:
            out[name+'_'+label]=np.mean(z[m],dtype=np.float64)
    out['relative_attenuation']=(out['global_abs_pos']-out['local_abs_pos'])-(out['global_abs_neg']-out['local_abs_neg'])
    return out

def main(a):
    rows=[]
    for r in pd.read_csv(HERE/'manifest.csv').itertuples(index=False):
        raw=(a.data/'TSB-AD-U'/r.file).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==r.sha
        df=pd.read_csv(io.BytesIO(raw)).dropna()
        x=df.iloc[:,0].to_numpy('f')
        y=df.Label.to_numpy(np.int8)
        assert len(y)==r.n and y.sum()==r.positive
        rows.append(dict(file=r.file,**inspect(x,y)))
    pd.DataFrame(rows).to_csv(a.out,index=False,float_format='%.12g')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,default=HERE/'reference_shift.csv')
    main(p.parse_args())
