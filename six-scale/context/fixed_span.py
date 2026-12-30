"""Additional control. Keep mean-compressed inputs but pin each window to 2048 original points."""
import argparse
from pathlib import Path
import numpy as np
import context
from context import BASE, RATES, torch, mr_trace, calibrate, _restore


def same_span(reader,x,d):
    assert torch.cuda.mem_get_info()[0] >= 8*2**30
    n=len(x)
    size = min(n,2048//d)
    indices=list(range(0,n-size+1,512//d))
    if indices[-1]!=n-size:
        indices.append(n-size)
    batch=min(len(indices),12)
    total=np.zeros(n,dtype=np.float64)
    count=np.zeros(n,dtype=np.int32)
    start=0
    x=x.astype(np.float32).reshape(-1,1)
    while start<len(indices):
        ids=indices[start:start+batch]
        blocks=[x[i:i+size] for i in ids]
        pack=mr_trace.normalize_windows(np.stack(blocks+[blocks[-1]]*(batch-len(ids))))
        logits=reader._predict(pack,False)
        if start==0 and batch>1:
            reference=reader._predict(pack[:1],False)
            if np.max(np.abs(reference[0]-logits[0]))>1.e-6:
                batch//=2
                continue
        for j,s in zip(ids,logits):
            total[j:j+size]+=s
            count[j:j+size]+=1
        start+=len(ids)
    assert np.all(count>0)
    return total/count


def new_views(reader,x):
    n=len(x)
    raw=[]
    for d in RATES:
        a=np.arange(0,n,d)
        count=np.minimum(n-a,d)
        pooled=np.add.reduceat(x,a,dtype=np.float64)/count
        raw.append(same_span(reader,pooled,d))
    yield 'one',raw[0]
    yield 'fixed',calibrate(raw)
    w=np.stack([_restore(l,d,n) for l,d in zip(raw,RATES)])
    yield 'fixed_equal',np.logaddexp(0.,w).mean(axis=0)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--out',type=Path,default=BASE/'fixed.csv')
    context.views=new_views
    context.main(ap.parse_args())
