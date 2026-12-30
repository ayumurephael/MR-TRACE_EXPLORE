"""Exact per-rate Shapley values of the strong-branch logit shifts."""
import argparse,csv,io,itertools,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from replay import read,sp
from scale import RATES,calibrate,_restore
from vusgrid import grade_many

def process(item):
    r,args=item
    x,y,z=read(r,args)
    n=len(y);levels=[];peaks=np.zeros(6)
    a=np.stack([_restore(v,d,n) for d,v in zip(RATES,z)])
    for j,v in enumerate(z):
        if len(v)<16384: continue
        chunks=np.array_split(a[j],8);highs=[b.max() for b in chunks]
        peaks[j]=np.median(highs)
        offsets=[h if abs(h)>=300. else 0. for h in highs]
        levels.append(np.median([o+np.log(np.exp(b-o).mean()) for o,b in zip(offsets,chunks)]))
    assert levels and (max(levels)>700 or np.exp(levels).mean()>1)
    penalty=2*np.maximum(0,peaks)
    raw=sp(a)
    final=sp(a-penalty[:,None])
    assert np.max(abs(final.mean(0)-calibrate(z)))<1e-10
    # Dummies with zero offset have Shapley value 0. Collapse those duplicate runs.
    active=[1<<int(k) for k in np.flatnonzero(penalty>0)]
    masks=[sum(t) for k in range(len(active)+1) for t in itertools.combinations(active,k)]
    w=int(r['period'])
    table={}
    for i in range(0,len(masks),8):
        sc={m:np.where(np.array([bool(m&(1<<j)) for j in range(6)])[:,None],final,raw).mean(0) for m in masks[i:i+8]}
        table.update(grade_many(y,sc,w))
    full=sum(active)
    assert abs(table[0]-float(r['max12_sp']))<1.e-8
    assert abs(table[full]-float(r['current']))<1.e-8
    a0=raw[:,y==0].mean(1);a1=final[:,y==0].mean(1)
    b0=raw[:,y==1].mean(1);b1=final[:,y==1].mean(1)
    meta={'file':r['file'],'source':r['source']}
    rows=[];scores=[]
    for j,d in enumerate(RATES):
        flag=1<<j
        s=0.
        if flag in active:
            for m in masks:
                if not m & flag:
                    s+=(table[m|flag]-table[m])/(len(active)*math.comb(len(active)-1,m.bit_count()))
        rows.append(dict(**meta,d=d,eligible=int(len(z[j])>=16384),shift=penalty[j],shapley=s,
                         single=table[full&flag]-table[0],revert=table[full]-table[full&~flag],
                         normal_before=a0[j],normal_after=a1[j],anomaly_before=b0[j],anomaly_after=b1[j],
                         share_normal_before=a0[j]/a0.sum(),share_normal_after=a1[j]/a1.sum(),
                         share_anomaly_before=b0[j]/b0.sum(),share_anomaly_after=b1[j]/b1.sum()))
    assert abs(sum(v['shapley'] for v in rows)-(table[full]-table[0]))<1e-10
    for m in range(64):
        scores.append(dict(**meta,mask=m,effective=m&full,VUS_PR=table[m&full]))
    return rows,scores
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--m',type=Path,required=True);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    with open('manifest.csv',encoding='utf8') as f:seq=[(r,args) for r in csv.DictReader(f) if r['branch']=='strong']
    assert len(seq)==55
    with ProcessPoolExecutor(args.workers) as pool:
        pieces=list(pool.map(process,seq))
    for col,file in enumerate(['attribution','subsets']):
        df=pd.DataFrame([row for part in pieces for row in part[col]])
        df.to_csv(file+'.csv',index=False)
        if col==0:
            print(df.groupby([df.source.eq('GHL'),'d'])[['shapley','share_normal_before','share_normal_after','share_anomaly_before','share_anomaly_after']].mean().round(4).to_string())
