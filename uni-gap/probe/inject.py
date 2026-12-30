"""Repeatable one-window interventions. No TSB labels or series enter this probe."""
from run_models import get_args,setup,load_pair
from shifted_attention.evaluation.mr_trace import normalize_windows
import numpy as np, pandas as pd,torch,time
from pair import cuts

def inputs():
    rng=np.random.default_rng(1701)
    t=np.arange(2048)
    for rep in range(8):
        e=rng.normal(size=len(t)); f=e.copy()
        for i in range(1,len(t)):f[i]+=.9*f[i-1]
        for bg,s in [('white',e),('ar',f),('periodic',.15*e+np.sin(2*np.pi*t/83+rep))]:
            # All paired phases share the same background up to a circular shift.
            base=(s-s.mean())/s.std()
            for length in [1,4,16,64,256,768]:
                for amp in [3,6]:
                    for phase in (range(16) if length<=4 else (0,4,8,12)):
                        a=768+phase
                        x=base.copy()
                        x[768:768+length]+=(-1)**rep*amp
                        yield dict(bg=bg,rep=rep,length=length,amp=amp,phase=phase),np.roll(x,phase)

def score(model,z):
    x=torch.from_numpy(np.ascontiguousarray(z)).cuda()
    m=torch.ones(x.shape[:2],device=x.device,dtype=torch.bool)
    l=model.model.anomaly_head(model.model(time_series=x,mask=m)).mean(-2)
    return l.softmax(-1)[...,1].cpu().numpy()
@torch.inference_mode()
def main():
    setup()
    one,second,mr=load_pair(get_args())
    samples=list(inputs()); events=[]
    start=time.perf_counter()
    for j in range(0,len(samples),12):
        block=samples[j:j+12]
        x=np.stack([b[1] for b in block]).astype('f')[:,:,None]
        z=(x-x.mean(1,keepdims=True))/x.std(1,keepdims=True)
        robust=normalize_windows(x)
        vs=dict(mr=mr._predict(robust,False),mr_z=mr._predict(z,False),uni=score(one,z),uni_iqr=score(one,robust),multi=score(second,z))
        for k,(r,_) in enumerate(block):
            a=768+r['phase'];b=a+r['length']
            y=np.zeros(2048,bool);y[a:b]=True
            for kind,s0 in vs.items():
                s=s0[k].astype('d')
                assert s.shape==y.shape and np.isfinite(s).all()
                s1=cuts(s,y,.01);s5=cuts(s,y,.05)
                arg=s.argmax()
                seg=s[y]
                n=np.sort(s[~y])
                q=(np.searchsorted(n,seg,'left')+np.searchsorted(n,seg,'right'))/(2*len(n))
                events.append(dict(**r,model=kind,rank=q.mean(),cover1=s1[y].mean(),cover5=s5[y].mean(),peak1=s1[y].max(),near1=s1[a-8:b+8].max(),top=int(y[arg]),dist=max(0,a-arg,arg-b+1)))
        if j%240==0:print(j,len(samples),time.perf_counter()-start,flush=True)
    d=pd.DataFrame(events)
    d.to_csv('injections.csv.gz',index=False,float_format='%.9g',compression={'method':'gzip','mtime':0})
    print(d.groupby(['length','model'])[['cover1','top']].mean())
    print('complete',len(d),time.perf_counter()-start,torch.cuda.max_memory_reserved()//2**20)
if __name__=='__main__':main()
