"""Where is a point's position still distinguishable? Counterfactual phase classification."""
from run_models import setup,get_args
from shifted_attention.evaluation import mr_trace as mr
from probe import hit
import torch,numpy as np,pandas as pd,time

@torch.inference_mode()
def main():
    setup();args=get_args()
    m=mr.build_model(mr.load_weights(str(args.mr)),univariate=True).to('cuda')
    rng=np.random.default_rng(1704)
    samples=[];out={}
    t=np.arange(2048)
    for rep in range(24):
        w=rng.normal(size=len(t));ar=w.copy()
        for i in range(1,len(w)):ar[i]+=.9*ar[i-1]
        for bg,x in [('white',w),('ar',ar),('periodic',.15*w+np.sin(2*np.pi*t/83+rep))]:
            clean=(x-x.mean())/x.std()
            for amp in [3,6]:
                start=int(rng.integers(32,224))*8
                raw=np.tile(clean,(9,1))
                raw[np.arange(8),start+np.arange(8)]+=(-1)**rep*amp
                z=mr.normalize_windows(raw[:,:,None])
                cache={}
                def remember(name):
                    def hook(mod,args,result):
                        if name in cache:return
                        h=result[0] if isinstance(result,tuple) else result
                        cache[name]=h.reshape(9,256,-1)[:,start//8].cpu().numpy()
                    return hook
                hooks=[obj.register_forward_hook(remember(n)) for n,obj in
                       [('token',m.tokenizer),('b1',m.blocks[0]),('b4',m.blocks[3]),('b8',m.t_final),('atf',m.atf)]]
                # Run the same decoder in one patch tile around the selected time.
                try:score=m(torch.from_numpy(z).cuda())[:,start:start+8].cpu().numpy()
                finally:
                    for h in hooks:h.remove()
                h=torch.from_numpy(cache['atf']).cuda().view(9,1,1,256)
                u=m.unpatch(h).view(9*8,1,512)
                p=m.point_pool(u,torch.ones((9*8,1),dtype=torch.bool,device='cuda'))
                q=m.point_score[0](m.point_compress(p.flatten(1)))
                check=m.point_score[1](q).view(9,8).cpu().numpy()
                np.testing.assert_allclose(check,score,atol=3e-5,rtol=2e-5)
                cache.update(unpatch=u.view(9,-1).cpu().numpy(),pool=p.view(9,-1).cpu().numpy(),
                             final=q.view(9,-1).cpu().numpy(),logits=score)
                for k,v in cache.items():
                    # L2-normalized absolute response to an intervention vs the clean counterfactual.
                    diff=np.abs(v[:8]-v[8:])
                    out.setdefault(k,[]).append(diff/(np.linalg.norm(diff,axis=1,keepdims=True)+1e-12))
                for pos in range(8):
                    p0=score[pos]
                    best=np.flatnonzero(p0==p0.max())
                    samples.append(dict(bg=bg,rep=rep,start=start,amp=amp,offset=pos,
                                        original=float(pos in best)/len(best),span=np.ptp(p0),own=p0[pos]-score[-1,pos],
                                        others=np.delete(p0-score[-1],pos).mean()))
    d=pd.DataFrame(samples);test=d.rep>=12
    y=d.offset.to_numpy()
    for k,vs in out.items():
        x=np.concatenate(vs)
        cents=np.stack([x[(~test)&(y==i)].mean(0) for i in range(8)])
        dist=2*x[test]@cents.T-(cents**2).sum(1)
        d.loc[test,k]=hit(dist,y[test.to_numpy()])
    d.to_csv('phase.csv',index=False)
    print(d[test].groupby('bg').mean(numeric_only=True).T,flush=True)
    print('complete',len(d),test.sum())
if __name__=='__main__':main()
