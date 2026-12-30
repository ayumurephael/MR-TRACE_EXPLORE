"""Descriptive window geometry; never used for inference or model selection.
The CSV stores aggregate label fractions; it contains no raw observations.
"""
from pathlib import Path
import argparse, hashlib, io
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent

def inspect(y,width,hop):
    w=min(len(y),width)
    starts=list(range(0,len(y)-w+1,hop))
    if starts[-1]!=len(y)-w: starts.append(len(y)-w)
    prefix=np.r_[0,y.cumsum()]
    count=np.zeros(len(y),dtype=np.int16)
    majority=np.zeros_like(count)
    full=np.zeros_like(count)
    p=np.zeros(len(y),float)
    for s in starts:
        sl=slice(s,s+w)
        a=prefix[s+w]-prefix[s]
        count[sl]+=1
        majority[sl]+=2*a>=w
        full[sl]+=a==w
        p[sl]+=a/w
    assert count.min()>=1
    a=y.astype(bool)
    return dict(windows=len(starts),
        fraction=np.mean(p[a]/count[a]),
        majority=np.mean(majority[a]/count[a]),
        without_normal=np.mean(full[a]/count[a]),
        blind=np.mean(full[a]==count[a]),
        majority_any=np.mean(majority[a]>0))

def main(a):
    rows=[]
    for r in pd.read_csv(HERE/'manifest.csv').itertuples(index=False):
        raw=(a.data/'TSB-AD-U'/r.file).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==r.sha
        df=pd.read_csv(io.BytesIO(raw)).dropna()
        y=df.Label.to_numpy(np.int8)
        assert len(y)==r.n and y.sum()==r.positive
        d=dict(file=r.file,positive_rate=y.mean())
        for tag,w,h in [('short',2048,2048),('overlap',2048,512),('long',15000,15000)]:
            d.update({tag+'_'+k:v for k,v in inspect(y,w,h).items()})
        rows.append(d)
    pd.DataFrame(rows).to_csv(a.out,index=False,float_format='%.12g')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,default=HERE/'occupancy.csv')
    main(p.parse_args())
