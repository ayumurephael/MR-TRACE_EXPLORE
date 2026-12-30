"""Point localization probes. Readout training is confined to synthetic injections."""
import torch,numpy as np,pandas as pd,time,hashlib,io
from inject import inputs
from run_models import get_args,setup
from shifted_attention.evaluation import mr_trace as mr
from vusgrid import grade_many

def collect(m,z):
    # Capture the actual decoder's inputs and outputs, before the output projection.
    b=len(z);streams={}
    def hook(name):
        def fn(module,args,res):
            streams.setdefault(name,[]).append(res.reshape(b,-1,1024 if name=='pool' else 512).float())
        return fn
    handles=[v.register_forward_hook(hook(k)) for k,v in
             [('unpatch',m.unpatch),('pool',m.point_pool),('final',m.point_score[0])]]
    try:s=m(z)
    finally:
        for h in handles:h.remove()
    return {k:torch.cat(v,1)[:,:s.size(1)] for k,v in streams.items()}|{'logit':s[:,:,None]}

def fit(x,t):
    # Reduce background-specific intercepts; fit ONE weight vector per layer.
    x=x-x.mean(1,keepdims=True)
    pos=np.arange(8)[None,:]==t[:,None]
    y=(pos.astype(float)-1/8).ravel()
    a=x.reshape(len(y),-1).astype('d')
    gram=a.T@a
    reg=.01*np.trace(gram)/len(gram)
    return np.linalg.solve(gram+np.eye(len(gram))*reg,a.T@y)

def hit(v,t):
    top=v==v.max(1,keepdims=True)
    return top[np.arange(len(t)),t]/top.sum(1)

def injection(m):
    samples=[(d,s) for d,s in inputs() if d['length']==1]
    z=pd.DataFrame(d for d,s in samples)
    t=z.phase.to_numpy()%8
    bins={}
    for k in range(0,len(samples),8):
        tile=samples[k:k+8]
        zz=mr.normalize_windows(np.stack([s for d,s in tile])[:,:,None])
        a=768+tile[0][0]['phase']//8*8
        out=collect(m,torch.from_numpy(zz).cuda())
        for key,s in out.items():bins.setdefault(key,[]).append(s[:,a:a+8].cpu().numpy().copy())
    heads={}
    for key,vs in bins.items():
        x=np.concatenate(vs)
        if key=='logit':z[key]=hit(x[:,:,0],t);continue
        z[key]=np.nan
        heads[key]=fit(x,t)
        for bg in z.bg.unique():
            te=(z.bg==bg).to_numpy()
            w=fit(x[~te],t[~te])
            z.loc[te,key]=hit(x[te]@w,t[te])
    print(z.groupby('bg')[['unpatch','pool','final','logit']].mean(),flush=True)
    z.to_csv('point_probe.csv',index=False)
    np.savez('probe_coeff.npz',**heads)
    return {k:torch.as_tensor(w,device='cuda',dtype=torch.float32) for k,w in heads.items()}

def path(m,x,heads):
    w=min(len(x),2048)
    ids=list(range(0,len(x)-w+1,512))
    if ids[-1]!=len(x)-w:ids.append(len(x)-w)
    scores={k:np.zeros(len(x)) for k in ['logit',*heads]};counts=np.zeros(len(x))
    for a in range(0,len(ids),8):
        tile=ids[a:a+8];xx=np.stack([x[j:j+w] for j in tile])
        b=collect(m,torch.from_numpy(mr.normalize_windows(xx)).cuda())
        loc={k:(v[...,0] if k=='logit' else v@heads[k]).cpu().numpy() for k,v in b.items()}
        for i,j in enumerate(tile):
            for k,v in loc.items():scores[k][j:j+w]+=v[i]
            counts[j:j+w]+=1
    return {k:v/counts for k,v in scores.items()}

@torch.inference_mode()
def main():
    setup()
    args=get_args()
    m=mr.build_model(mr.load_weights(str(args.mr)),univariate=True).to('cuda')
    assert all(p.dtype==torch.float32 for p in m.parameters())
    heads=injection(m)
    start=time.time()
    rows=[];events=[]
    for i,r in enumerate(pd.read_csv('manifest.csv').itertuples()):
        if torch.cuda.mem_get_info()[0]<6*2**30:raise RuntimeError('low headroom')
        buf=(args.data/r.file).read_bytes()
        assert hashlib.sha256(buf).hexdigest()==r.csv_sha
        tab=pd.read_csv(io.BytesIO(buf)).dropna()
        x=tab.iloc[:,:1].to_numpy('f');y=tab.Label.to_numpy(bool)
        out=path(m,x,heads)
        rows.append(dict(file=r.file,fp32_ties=1-len(np.unique(out['logit']))/r.n,**grade_many(y,out,int(r.period))))
        with np.load('fresh/'+r.file[:-4]+'.npz') as z:out['uni']=z['uni']
        for a,h in np.flatnonzero(np.diff(np.r_[False,y,False])).reshape(-1,2):
            start8=a//8*8
            if h-a!=1 or start8+8>len(x) or y[start8:start8+8].sum()!=1:continue
            # Eight original-time candidates for every model, including Time-RCD.
            event={'file':r.file,'a':a}
            for key,s in out.items():
                v=s[start8:start8+8]
                event[key]=float(v.max()==s[a])/(v==v.max()).sum()
            events.append(event)
        if i%25==0:print(i,len(events),round(time.time()-start,2),torch.cuda.max_memory_reserved()//2**20,flush=True)
    pd.DataFrame(rows).to_csv('precision.csv',index=False)
    pd.DataFrame(events).to_csv('local8.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(pd.DataFrame(rows).mean(numeric_only=True),pd.DataFrame(events).mean(numeric_only=True))
    print('complete',len(rows),len(events),time.time()-start,torch.cuda.max_memory_reserved()//2**20)
if __name__=='__main__':main()
