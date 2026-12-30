"""Compact, non-raw score envelopes for all evaluation sequences."""
import argparse,csv,base64,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from replay import read,sp
from scale import _restore,RATES,calibrate

def compact(y,lanes,lo,hi):
    # Each column summarizes one interval [edge[j],edge[j+1]).
    edges=np.linspace(lo,hi,min(432,hi-lo)+1,dtype='int64')
    ia=edges[:-1]-lo
    scale=[];data=[]
    for v in lanes:
        z=v[lo:hi]
        top=max(float(z.max()),1e-30)
        scale.append([float('%.7g'%top),float('%.7g'%np.quantile(v[y==0],.95))])
        for a in [np.maximum.reduceat(z,ia),np.add.reduceat(z,ia)/np.diff(edges)]:
            data.append(np.rint(np.clip(a/top,0,1)*255).astype('u1'))
    data.append(np.maximum.reduceat(y[lo:hi],ia).astype('u1'))
    return [int(lo),int(hi),scale,base64.b64encode(b''.join(v.tobytes() for v in data)).decode()]

def run(arg):
    row,args=arg
    x,y,raw=read(row,args)
    a=sp(np.stack([_restore(t,d,len(y)) for t,d in zip(raw,RATES)]))
    box=sp(np.stack([np.repeat(t,d)[:len(y)] for t,d in zip(raw,RATES)])).mean(0)
    lanes=[a[0],a[5],box,a.mean(0),calibrate(raw)]
    v=np.flatnonzero(np.diff(np.r_[0,y.astype(int),0]))
    left,right=v[::2],v[1::2]
    duration=right-left
    j=int(np.argmin(np.abs(duration-np.median(duration))))
    pad=max(64,int(duration[j]))
    lo=max(0,left[j]-pad);hi=min(len(y),right[j]+pad)
    with np.errstate(under='ignore'):
        return row['file'],dict(full=compact(y,lanes,0,len(y)),zoom=compact(y,lanes,lo,hi),
                    event=[int(left[j]),int(right[j])],peaks=[int(z.argmax()) for z in lanes])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['data','m','u']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    with open('manifest.csv',encoding='utf8') as f:rows=list(csv.DictReader(f))
    with ProcessPoolExecutor(args.workers) as pool:
        result=dict(pool.map(run,[(r,args) for r in rows]))
    Path('envelopes.json').write_text(json.dumps(result,separators=(',',':'),allow_nan=False),encoding='utf8')
    print('summaries',len(result))
