"""Controlled U inference. Uses one frozen view per model, no external rates or support."""
from pathlib import Path
import argparse, csv, hashlib, io, os, time
import numpy as np
import pandas as pd
import torch
from TSB_AD.models.Time_RCD import Time_RCD
from shifted_attention.evaluation import mr_trace as MR
from vusgrid import grade_many
HERE=Path(__file__).resolve().parent

def guard():
    if torch.cuda.mem_get_info()[0] < 7*2**30:
        raise RuntimeError("Shared GPU headroom below 7 GiB")

def blocks(x,width,hop):
    size=min(len(x),width)
    ids=list(range(0,len(x)-size+1,hop))
    if ids[-1]!=len(x)-size:ids.append(len(x)-size)
    return size,ids

def pair(reader,tr,x,width,hop):
    """No padding of the signal. Final right-aligned window can overlap."""
    size,indices=blocks(x,width,hop)
    mu=x.mean(axis=0,keepdims=True)
    std=x.std(axis=0,keepdims=True)
    z=(x-mu)/np.where(std<1.e-8,1.,std)
    out={k:np.zeros(len(x),dtype='d') for k in ('mr_r','mr_z','tr_r','tr_z')}
    counts=np.zeros(len(x),dtype='i')
    batch=2 if size>8192 else 12
    for i in range(0,len(indices),batch):
        starts=indices[i:i+batch]
        raw=np.stack([x[a:a+size] for a in starts])
        inp=np.concatenate([MR.normalize_windows(raw),np.stack([z[a:a+size] for a in starts])])
        # Keep 2048-point MR batches at the released batch limit. Both normalizations
        # in a single tensor are independent across batch items.
        def predict(pack):
            if len(pack)>batch:
                return np.concatenate([predict(pack[:batch]),predict(pack[batch:])],axis=0)
            mr=reader._predict(pack,False)
            val=torch.from_numpy(pack).cuda()
            vec=tr.model(time_series=val,mask=torch.ones(val.shape[:2],device='cuda',dtype=torch.bool))
            logits=tr.model.anomaly_head(vec).mean(dim=-2)
            odds=(logits[...,1]-logits[...,0]).cpu().numpy()
            return np.stack([mr,odds],axis=1)
        pred=predict(inp)
        guard()
        for k,a in enumerate(starts):
            for j,model in enumerate(['mr','tr']):
                out[model+'_r'][a:a+size]+=pred[k,j]
                out[model+'_z'][a:a+size]+=pred[k+len(starts),j]
            counts[a:a+size]+=1
    return {k:v/counts for k,v in out.items()}

@torch.inference_mode()
def main(args):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.cuda.set_per_process_memory_fraction((4*2**30)//(2**20)/(torch.cuda.get_device_properties(0).total_memory/(2**20)))
    guard()
    for p,s in [(args.tr,'be8906c6a62f16cedd8fe0fe48ef11c4363099633ed6ba8780af819337f7ffaa'),(args.mr,'85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324')]:
        assert hashlib.sha256(p.read_bytes()).hexdigest()==s
    print(torch.cuda.get_device_name(0),torch.__version__)
    tr=Time_RCD(win_size=15000,batch_size=4,input_c=1,device='cuda',checkpoint=str(args.tr))
    mr=MR.load_reader('cuda',str(args.mr),True)
    mr.hopper=False
    rows=pd.read_csv(HERE/'manifest.csv')
    results=[]
    if args.out.exists():
        results=pd.read_csv(args.out).to_dict('records')
    done={r['file'] for r in results}
    t0=time.monotonic()
    for row in rows.itertuples(index=False):
        if row.file in done:continue
        guard()
        buf=(args.data/'TSB-AD-U'/row.file).read_bytes()
        assert hashlib.sha256(buf).hexdigest()==row.sha
        frame=pd.read_csv(io.BytesIO(buf)).dropna()
        x=frame.iloc[:,0:1].to_numpy('f')
        y=frame.Label.to_numpy(np.int8)
        assert x.shape==(row.n,1) and y.sum()==row.positive
        scores=dict(tr_native=tr.decision_function(x),mr_native=mr.view(x))
        cache={}
        for name,w,h in [('long',15000,15000),('short',2048,2048),('overlap',2048,512)]:
            size,starts=blocks(x,w,h)
            key=(size,tuple(starts))
            if key not in cache:cache[key]=pair(mr,tr,x,w,h)
            scores.update({k+'_'+name:v for k,v in cache[key].items()})
        metrics=grade_many(y,scores,int(row.period))
        res=dict(file=row.file,**metrics,raw_diff=np.max(abs(scores['mr_native']-scores['mr_r_overlap'])))
        results.append(res)
        temp=args.out.with_suffix('.tmp')
        pd.DataFrame(results).to_csv(temp,index=False)
        temp.replace(args.out)
        print(len(results),row.file,round(metrics['mr_native'],6),round(metrics['tr_native'],6),round(time.monotonic()-t0,1),round(torch.cuda.max_memory_reserved()/2**20),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for a in ['mr','tr','data']:p.add_argument('--'+a,type=Path,required=True)
    p.add_argument('--out',type=Path,default=HERE/'results.csv')
    main(p.parse_args())
