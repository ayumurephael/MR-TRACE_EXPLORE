"""Matched univariate point, interval and protocol diagnostics. No trainable parameters."""
import argparse,hashlib,json,io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,pandas as pd
from vusgrid import grade_many

def cuts(s,y,alpha):
    neg=s[~y]
    k=len(neg)-1-int(len(neg)*alpha)
    t=np.partition(neg,k)[k]
    frac=(len(neg)*alpha-(neg>t).sum())/(neg==t).sum()
    out=(s>t)+frac*(s==t)
    assert abs(out[~y].mean()-alpha)<1e-9
    return out

def calc(task):
    r,data,u=task
    b=(data/r.file).read_bytes()
    assert hashlib.sha256(b).hexdigest()==r.csv_sha
    y=pd.read_csv(io.BytesIO(b)).dropna().iloc[:,-1].to_numpy().astype(bool)
    name=Path(r.file).stem+'.npz'
    with np.load('fresh/'+name) as z,np.load(u/name) as f:
        vals=dict(mr=f['s1'],uni=z['uni'],multi=z['multi'],margin=z['margin'])
        sub=dict(mr=z['mr_tail'],uni=z['tr_tail'],crop_mr=vals['mr'][r.start:],crop_uni=vals['uni'][r.start:])
    a={'file':r.file,'pos':y.sum(),**grade_many(y,vals,int(r.period))}
    for prefix,w in [('tail_',r.period),('pub_',r.w_pub)]:
        seg=y[r.start:]
        if seg.any() and not seg.all():a.update({prefix+k:v for k,v in grade_many(seg,sub,int(w)).items()})
    bounds=np.flatnonzero(np.diff(np.r_[False,y,False])).reshape(-1,2)
    a['events']=len(bounds)
    ev=[dict(file=r.file,i=j,start=l,stop=h,length=h-l,phase=l%16) for j,(l,h) in enumerate(bounds)]
    edges=np.linspace(0,len(y),min(len(y),560)+1).astype(int)[:-1]
    trace=[np.maximum.reduceat(y,edges).astype(int).tolist()]
    for key in ('mr','uni','multi'):
        s=vals[key].astype(float)
        a[key+'_ties']=1-len(np.unique(s))/len(y)
        neg=np.sort(s[~y])
        q=(np.searchsorted(neg,s,'left')+np.searchsorted(neg,s,'right'))/(2*len(neg))
        trace.append(np.rint(1000*np.maximum.reduceat(q,edges)).astype(int).tolist())
        a[key+'_auc']=q[y].mean()
        hit=cuts(s,y,.05)
        a[key+'_cov']=hit[y].mean()
        a[key+'_cov1']=cuts(s,y,.01)[y].mean()
        for z,(l,h) in zip(ev,bounds):
            k=(h-l)//4
            z[key+'_rank']=q[l:h].mean()
            z[key+'_peak']=hit[l:h].max()
            z[key+'_near']=hit[max(0,l-8):h+8].max()
            z[key+'_cov']=hit[l:h].mean()
            if k:
                z[key+'_mid']=hit[l+k:h-k].mean()
                z[key+'_edge']=.5*(hit[l:l+k].mean()+hit[h-k:h].mean())
    return a,ev,trace
def work(task):
    r,d,u=task
    return calc((argparse.Namespace(**r),d,u))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--u',type=Path,default=Path('../../logits/eval/U'))
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    rows=pd.read_csv('manifest.csv')
    out=[];events=[];traces={}
    with ProcessPoolExecutor(args.workers) as pool:
        for a,ev,trace in pool.map(work,[(r,args.data,args.u) for r in rows.to_dict('records')]):
            out.append(a);events.extend(ev);traces[a['file']]=trace
            if len(out)%25==0:print(len(out),len(events),flush=True)
    f=pd.DataFrame(out)
    print(f.mean(numeric_only=True))
    f.to_csv('paired.csv',index=False)
    pd.DataFrame(events).to_csv('events.csv.gz',index=False,float_format='%.8g',compression={'method':'gzip','mtime':0})
    Path('traces.json').write_text(json.dumps(traces,separators=(',',':')),encoding='utf8')
