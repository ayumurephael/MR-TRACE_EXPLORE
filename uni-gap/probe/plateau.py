"""Counterfactual reference loss. A long constant offset on the same clean background."""
import numpy as np,torch,pandas as pd,time
from run_models import get_args,setup,load_pair
from pair import cuts
from shifted_attention.evaluation.mr_trace import normalize_windows

def norm(x,kind):
    if kind=='iqr':return normalize_windows(x)
    return (x-x.mean(1,keepdims=True))/x.std(1,keepdims=True)
def experiment(clean,shift,steps,kind,global_ref,reader,uni):
    both=np.stack([clean,shift])[:,:,None].astype('f')
    starts=np.arange(0,len(shift)-steps+1,512)
    windows=lambda a:np.stack([a[:,j:j+steps] for j in starts])
    if global_ref:
        x=windows(norm(both,kind))
    else:x=norm(windows(both).reshape(-1,steps,1),kind).reshape(len(starts),2,steps,1)
    x=np.ascontiguousarray(x)
    interior=(starts>=4096)&(starts+steps<=8192)
    mx=float(np.max(np.abs(x[interior,1]-x[interior,0]))) if interior.any() else np.nan
    zz=x.reshape(-1,steps,1)
    pred=[]
    for a in range(0,len(zz),8):
        tile=zz[a:a+8]
        mr=reader._predict(tile,False)
        z=torch.from_numpy(tile).cuda()
        m=torch.ones(z.shape[:2],device='cuda',dtype=torch.bool)
        h=uni.model.anomaly_head(uni.model(time_series=z,mask=m)).mean(-2)
        tr=(h[...,1]-h[...,0]).cpu().numpy()
        pred.append(np.stack([mr,tr],-1))
    p=np.concatenate(pred).reshape(len(starts),2,steps,2)
    sums=np.zeros((2,len(shift),2))
    n=np.zeros(len(shift))
    for i,j in enumerate(starts):
        sums[:,j:j+steps]+=p[i]
        n[j:j+steps]+=1
    assert n.min()>=1
    return sums/n[None,:,None],mx

@torch.inference_mode()
def main():
    setup()
    uni,_,reader=load_pair(get_args())
    t=np.arange(12288); y=(t>=4096)&(t<8192)
    rng=np.random.default_rng(1703)
    rows=[];st=time.time()
    for rep in range(8):
        w=rng.normal(size=len(y)); ar=w.copy()
        for i in range(1,len(w)):ar[i]+=.9*ar[i-1]
        for bg,x in [('white',w),('ar',ar),('periodic',.15*w+np.sin(2*np.pi*t/83+rep))]:
            clean=(x-x.mean())/x.std()
            shifted=clean+(-1)**rep*6*y
            for steps,g in [(2048,False),(2048,True),(12288,True)]:
                for kind in ['z','iqr']:
                    scores,mx=experiment(clean,shifted,steps,kind,g,reader,uni)
                    for j,model in enumerate(['mr','uni']):
                        s=scores[1,:,j]
                        h=cuts(s,y,.05)
                        inclusion=(t>=5632)&(t<6656)
                        # With 512-point hops all windows covering the central 1024 rows are fully offset.
                        delta=s[inclusion]-scores[0,inclusion,j]
                        rows.append(dict(rep=rep,bg=bg,steps=steps,scope='global' if g else 'local',norm=kind,
                                     model=model,window_max_delta=mx,middle=h[inclusion].mean(),
                                     boundary=h[y&((t<4608)|(t>=7680))].mean(),coverage=h[y].mean(),
                                     relative=(s[inclusion].mean()-s[~y].mean())/s.std(),
                                     response=abs(delta).mean(),signed=delta.mean()))
        print(rep,round(time.time()-st,1),flush=True)
    df=pd.DataFrame(rows)
    df.to_csv('plateau.csv',index=False)
    print(df.groupby(['model','steps','scope','norm'])[['boundary','middle','coverage','response']].mean())
    print('complete',len(df),time.time()-st)
if __name__=='__main__':main()
