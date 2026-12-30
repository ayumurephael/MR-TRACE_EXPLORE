"""MR-TRACE 19k. One external rate. Frozen interventions only, no label access in prediction."""
from pathlib import Path
import argparse, hashlib, io, time
import numpy as np
import pandas as pd
import torch
from shifted_attention.evaluation import mr_trace
from shifted_attention.evaluation import _mr_trace as mod
from vusgrid import grade_many
HERE=Path(__file__).resolve().parent
KEYS=['reference','full_1c','fine_only','no_32','no_8','zero_stats','zero_fine_stats',
      'zero_coarse_stats','shared_seed','no_seed','no_pool_ff','skip_pool','skip_correction','swap_seed']
SHA='85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324'

def decode(m,h,seen,mode):
    if mode=='base':return m._decode(h,seen)
    b,n,p,_=h.shape
    a=m.unpatch(h).reshape(b,n,p*8,512).transpose(1,2).reshape(-1,n,512)
    visible=seen.transpose(1,2).reshape(-1,n)
    pool=m.point_pool
    if mode=='skip_pool':
        s=a.expand(-1,2,-1)
    elif mode in ('no_seed','shared_seed','no_pool_ff'):
        base=pool.attention(pool.kv_norm(a),visible)
        seeds=pool.seeds
        if mode=='no_seed':seeds=torch.zeros_like(seeds)
        if mode=='shared_seed':seeds=seeds.mean(0,keepdim=True).expand_as(seeds)
        s=seeds[None]+base
        if mode!='no_pool_ff':s=s+pool.ff(pool.ff_norm(s))
        s=mod.masked_rows(s,visible)
    else:
        s=pool(a,visible)
        if mode=='swap_seed':s=s.flip(1)
    summary=(m.point_compress.skip if mode=='skip_correction' else m.point_compress)(s.flatten(1))
    ok=visible.any(-1).reshape(b,p,8)
    points=mod.masked_rows(m.point_score[0](summary).reshape(b,p,8,512),ok)
    return torch.where(ok,m.point_score[1](points).squeeze(-1),0.).flatten(1)

def special(m,z):
    # Reuse the identical encodings for every ATF / feature intervention.
    b,t,c=z.shape
    x=z.transpose(1,2)
    seen=torch.ones_like(x,dtype=torch.bool)
    clock=torch.arange(t,dtype=torch.float64,device=x.device).expand(b,-1)
    rows=torch.ones_like(clock,dtype=torch.bool)
    feats,masks,clocks,valid,obs,nost={},{},{},{},{},{}
    for d in (1,8,32):
        feats[d],masks[d],obs[d]=m._encode(x,seen,clock,rows,d)
        clocks[d],valid[d]=mod.centers(clock,rows,d*8)
        # Stats occupy the final eight coordinates at every scale.
        def zero_stats(_,args):
            u=args[0]
            return (torch.cat([u[...,:24],torch.zeros_like(u[...,24:])],-1),)
        handle=m.tokenizer.register_forward_pre_hook(zero_stats)
        try:nost[d]=m._encode(x,seen,clock,rows,d)[0]
        finally:handle.remove()
    def fuse(v,disabled=None):
        # Simultaneously block the direct value and the logit path into ATF
        # by masking this scale, including the first fine-middle update.
        ok={k:torch.zeros_like(q) if k==disabled else q for k,q in masks.items()}
        return m.atf(dict(v),ok,clocks,valid)
    h=fuse(feats)
    states=[h,feats[1],fuse(feats,32),fuse(feats,8),fuse(nost),
            fuse({1:nost[1],8:feats[8],32:feats[32]}),
            fuse({1:feats[1],8:nost[8],32:nost[32]})]
    step=min(mod.PATCH_TILE,max(1,8192//(b*c*8)))
    def tiled(v,mode):
        return torch.cat([decode(m,v[:,:,i:i+step],obs[1][:,:,i*8:(i+step)*8],mode)
                          for i in range(0,v.shape[2],step)],1)[:,:t]
    return [tiled(state,'base') for state in states]+[tiled(h,k) for k in KEYS[8:]]

class Combined:
    def __init__(self,ck):
        self.uni=mr_trace.load_reader('cuda',str(ck),True)
        self.full=mr_trace.load_reader('cuda',str(ck),False)
        self.device=self.uni.device
        self.program=mr_trace._Executions()
        self.program.limit=1
        self.program.budget=1100*2**20
        self.program.seen.clear()
        assert all(b.channel_attention is None for b in self.uni.model.blocks)
    def _call(self,x):
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            values=special(self.uni.model,x)
            values.insert(1,self.full.model(x))
            return torch.stack(values,1)
    def predict(self,pack):
        t=torch.from_numpy(pack)
        if t.shape[0]==12 and t.shape[1]==2048:
            return self.program.forward(self,t,True)
        return self._call(t.cuda()).float().cpu().numpy()
    def apply(self,x):
        n,c=x.shape
        w=min(n,2048)
        starts=list(range(0,n-w+1,512))
        if starts[-1]!=n-w:starts.append(n-w)
        batch=min(len(starts),12)
        sums=np.zeros((len(KEYS),n),float)
        counts=np.zeros(n,int)
        i=0
        while i<len(starts):
            idx=starts[i:i+batch]
            v=[x[j:j+w] for j in idx]
            pack=mr_trace.normalize_windows(np.stack(v+[v[-1]]*(batch-len(v))))
            out=self.predict(pack)
            if i==0 and batch>1 and abs(self.uni._predict(pack[:1],False)[0]-out[0,0]).max()>1e-6:
                batch//=2
                continue
            for j,u in zip(idx,out):
                sums[:,j:j+w]+=u
                counts[j:j+w]+=1
            i+=len(idx)
        return {k:v/counts for k,v in zip(KEYS,sums)}

@torch.inference_mode()
def main(args):
    torch.set_num_threads(1)
    assert hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()==SHA
    torch.cuda.set_per_process_memory_fraction(4*(1<<30)/torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    print(torch.cuda.get_device_name(0),torch.__version__)
    model=Combined(args.checkpoint)
    # A separate eager reference, with no reuse of the diagnostic graph.
    if not args.reuse_graph: model.uni._predict=lambda pack,_:model.uni._call(torch.from_numpy(pack).cuda()).float().cpu().numpy()
    cases=pd.read_csv(args.cases)
    finished=pd.read_csv(args.out).to_dict('records') if args.out.exists() else []
    done={r['file'] for r in finished}
    start=time.time()
    for r in cases.itertuples(index=False):
        if r.file in done:continue
        assert torch.cuda.mem_get_info()[0]>7*2**30,'Insufficient shared GPU headroom'
        payload=(args.data/'TSB-AD-U'/r.file).read_bytes()
        assert hashlib.sha256(payload).hexdigest()==r.sha256
        frame=pd.read_csv(io.BytesIO(payload)).dropna()
        x=frame.iloc[:,:-1].to_numpy(np.float32)
        y=frame.Label.to_numpy(int)
        assert x.shape==(r.n,1)
        scores=model.apply(x)
        ref=model.uni.view(x)
        err=abs(ref-scores['reference']).max()
        assert err<1e-6,(r.file,err)
        metrics=grade_many(y,scores,r.period)
        row=dict(file=r.file,source=r.source,band=r.band,n=r.n,period=r.period,reference_mae=err,
                 route_max=abs(ref-scores['full_1c']).max())
        for name,v in scores.items():
            row[name]=metrics[name]
            row['mae_'+name]=np.mean(abs(v-ref))
            neg=np.sort(v[y==0])
            pos=v[y==1]
            row['hit_'+name]=np.mean((np.searchsorted(neg,pos,'left')+np.searchsorted(neg,pos,'right'))/(2*len(neg))>=.95)
        finished.append(row)
        temp=args.out.with_suffix('.tmp')
        pd.DataFrame(finished).to_csv(temp,index=False)
        temp.replace(args.out)
        print(len(finished),r.file,round(time.time()-start,2),round(torch.cuda.max_memory_reserved()/2**20),err,row['route_max'],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--cases',type=Path,default=HERE/'cases.csv')
    ap.add_argument('--out',type=Path,default=HERE/'scores.csv')
    ap.add_argument('--reuse-graph',action='store_true',help='Allow independent reference to capture CUDA graphs too')
    main(ap.parse_args())
