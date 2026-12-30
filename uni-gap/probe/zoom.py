"""Produce quantized display tiles only. Metrics never use the tiles."""
from pathlib import Path
from argparse import ArgumentParser
import pandas as pd,numpy as np,json,hashlib,io
def tiles(a,l,h):
    b=a[l:h]
    edges=np.linspace(0,len(b),min(360,len(b))+1).astype(int)
    return np.add.reduceat(b.astype('d'),edges[:-1])/np.diff(edges)
def plot(s,m,b,l,h):
    return [np.round(tiles(a,l,h),p).tolist() for a,p in [(s,2),(m,3),(b,4)]]
def main():
    p=ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--u',type=Path,default=Path('../../logits/eval/U'))
    args=p.parse_args()
    results={}
    for r in pd.read_csv('manifest.csv').itertuples():
        buf=(args.data/r.file).read_bytes()
        assert hashlib.sha256(buf).hexdigest()==r.csv_sha
        tab=pd.read_csv(io.BytesIO(buf)).dropna()
        y=tab.Label.to_numpy(bool)
        x=tab.iloc[:,0].to_numpy('d')
        runs=np.flatnonzero(np.diff(np.r_[False,y,False])).reshape(-1,2)
        length=runs[:,1]-runs[:,0]
        a,b=runs[np.argmin(abs(length-np.median(length)))]
        w=max(36,b-a)
        l=max(0,a-w);h=min(r.n,b+w)
        with np.load('fresh/'+r.file[:-4]+'.npz') as f,np.load(args.u/(r.file[:-4]+'.npz')) as g:
            val=(x-x.mean())/max(x.std(),1e-12)
            m=g['s1'];t=f['uni']
            results[r.file]=dict(l=int(l),h=int(h),a=int(a),b=int(b),
                        full=plot(val,m,t,0,r.n),zoom=plot(val,m,t,l,h))
    Path('zoom.json').write_text(json.dumps(results,separators=(',',':')),encoding='utf8')
if __name__=='__main__':main()
