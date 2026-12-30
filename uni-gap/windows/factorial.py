"""Paired short-view normalization controls. Uses frozen models only."""
from windows import MR, Time_RCD, HERE, blocks, guard, np, pd, torch, io, argparse, hashlib, time, Path,grade_many
from math import ceil

def z(x):
    mu=x.mean(axis=1,keepdims=True)
    std=x.std(axis=1,keepdims=True)
    return np.ascontiguousarray((x-mu)/np.where(std<1.e-8,1.,std))

def infer(mr,tr,x):
    cfg=['local_z','global_z','local_iqr','global_iqr']
    out={f'{m}_{k}':np.zeros(len(x),'d') for k in cfg for m in ['mr','tr']}
    size,ids=blocks(x,2048,512)
    count=np.zeros(len(x),'i')
    gx=z(x[None])[0]
    gr=MR.normalize_windows(x[None])[0]
    for i in range(0,len(ids),3):
        guard()
        starts=ids[i:i+3];n=len(starts)
        def pack(a):return np.stack([a[j:j+size] for j in starts])
        raw=pack(x)
        v=np.concatenate([z(raw),pack(gx),MR.normalize_windows(raw),pack(gr)])
        mr_logits=mr._predict(v,False)
        a=torch.from_numpy(v).cuda()
        h=tr.model(time_series=a,mask=torch.ones(a.shape[:2],device='cuda',dtype=torch.bool))
        logits=tr.model.anomaly_head(h).mean(dim=-2)
        tr_logits=(logits[...,1]-logits[...,0]).cpu().numpy()
        for j,b in enumerate(starts):
            count[b:b+size]+=1
            for m,k in enumerate(cfg):
                out['mr_'+k][b:b+size]+=mr_logits[m*n+j]
                out['tr_'+k][b:b+size]+=tr_logits[m*n+j]
    return {k:r/count for k,r in out.items()}

@torch.inference_mode()
def main(args):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.cuda.set_per_process_memory_fraction(1.25*2**30/torch.cuda.get_device_properties(0).total_memory)
    guard()
    for p,s in [(args.tr,'be8906c6a62f16cedd8fe0fe48ef11c4363099633ed6ba8780af819337f7ffaa'),(args.mr,'85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324')]:
        assert hashlib.sha256(p.read_bytes()).hexdigest()==s
    print(torch.cuda.get_device_name(0),torch.__version__)
    tr=Time_RCD(win_size=15000,batch_size=4,input_c=1,device='cuda',checkpoint=str(args.tr))
    mr=MR.load_reader('cuda',str(args.mr),True)
    mr.hopper=False
    rows=pd.read_csv(HERE/'cases.csv')
    results=[]
    if args.out.exists():results=pd.read_csv(args.out).to_dict('records')
    done={r['file'] for r in results}
    t0=time.monotonic()
    for row in rows.itertuples(index=False):
        if row.file in done:continue
        buf=(args.data/'TSB-AD-U'/row.file).read_bytes()
        assert hashlib.sha256(buf).hexdigest()==row.sha256
        df=pd.read_csv(io.BytesIO(buf)).dropna()
        x=df.iloc[:,0:1].to_numpy('f')
        assert x.shape==(row.n,1)
        y=df.Label.to_numpy(np.int8)
        values=infer(mr,tr,x)
        scores=grade_many(y,values,int(row.period))
        results.append(dict(file=row.file,band=row.band,**scores))
        tmp=args.out.with_suffix('.tmp')
        pd.DataFrame(results).to_csv(tmp,index=False)
        tmp.replace(args.out)
        print(len(results),row.file,round(time.monotonic()-t0,2),round(torch.cuda.max_memory_reserved()/2**20),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for a in ['mr','tr','data']:p.add_argument('--'+a,type=Path,required=True)
    p.add_argument('--out',type=Path,default=HERE/'factor.csv')
    main(p.parse_args())
