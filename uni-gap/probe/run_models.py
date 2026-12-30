"""Recompute two strictly controlled one-channel paths and the MR test suffix."""
from pathlib import Path
import os, argparse,hashlib,time,io,json
import pandas as pd,numpy as np,torch
from TSB_AD.models.Time_RCD import Time_RCD,TimeRCDWindowDataset
from torch.utils.data import DataLoader
from shifted_attention.evaluation import mr_trace
SHA={'uni':'be8906c6a62f16cedd8fe0fe48ef11c4363099633ed6ba8780af819337f7ffaa','multi':'a497ac910f24f8fb347d690a21b60d74bc04785ebc777880553c158dea4434d0'}
def load_pair(args):
    uni=args.weights/'pretrain_checkpoint_best_uni.pth'
    multi=args.weights/'pretrain_checkpoint_best_multi.pth'
    assert all(hashlib.sha256(k.read_bytes()).hexdigest()==SHA[t] for k,t in [(uni,'uni'),(multi,'multi')])
    one=Time_RCD(win_size=15000,batch_size=4,device='cuda',input_c=1,checkpoint=str(uni))
    second=Time_RCD(win_size=15000,batch_size=4,device='cpu',input_c=1,checkpoint=str(uni))
    second.device=torch.device('cuda')
    ck=torch.load(multi,weights_only=True,map_location='cpu')['model_state_dict']
    ck={k.removeprefix('module.'):v for k,v in ck.items()}
    keys=set(one.model.state_dict())
    assert keys.issubset(ck)
    extras=sorted(set(ck)-keys)
    assert len(extras)==8 and all('binary_attention_bias' in k and ck[k].numel()==16 for k in extras)
    # In one channel the "same" bias is row-constant. Deleting it does not change a softmax in real arithmetic.
    second.model.load_state_dict({k:ck[k] for k in keys},strict=True)
    second.model.to('cuda').eval()
    print('omitted',extras,flush=True)
    mr=mr_trace.load_reader('cuda',str(args.mr),True)
    mr.hopper=False
    return one,second,mr
def trscores(model,x):
    ds=TimeRCDWindowDataset(x,min(15000,len(x)),normalize=True)
    probs=[];margins=[]
    for v,mask in DataLoader(ds, batch_size=4,shuffle=False):
        z=model.model.anomaly_head(model.model(time_series=v.cuda(),mask=mask.cuda())).mean(-2)
        probs.append(z.softmax(-1)[...,1].cpu().numpy()[mask.numpy()])
        margins.append((z[:,:,1]-z[:,:,0]).cpu().numpy()[mask.numpy()])
    return np.concatenate(probs),np.concatenate(margins)
def setup():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.cuda.set_per_process_memory_fraction(3800*2**20/torch.cuda.get_device_properties(0).total_memory)
    print(torch.cuda.get_device_name(0),torch.__version__,flush=True)
def get_args():
    p=argparse.ArgumentParser()
    for arg in ['data','weights','mr']:p.add_argument('--'+arg,type=Path,required=True)
    return p.parse_args()
@torch.inference_mode()
def main():
    setup()
    args=get_args()
    one,second,mr=load_pair(args)
    root=Path('fresh');root.mkdir(exist_ok=True)
    start=time.perf_counter()
    rows=pd.read_csv('manifest.csv').sort_values('file')
    for i,r in enumerate(rows.itertuples()):
        dest=root/(Path(r.file).stem+'.npz')
        if dest.is_file():continue
        if torch.cuda.mem_get_info()[0]<6*2**30:raise RuntimeError('low headroom')
        buf=(args.data/r.file).read_bytes()
        assert hashlib.sha256(buf).hexdigest()==r.csv_sha
        d=pd.read_csv(io.BytesIO(buf)).dropna()
        x=d.iloc[:,:-1].to_numpy('f')
        assert x.shape==(r.n,1)
        uni,margin=trscores(one,x)
        multi,_=trscores(second,x)
        tr_tail=one.decision_function(x[r.start:])
        mr_tail=mr.view(x[r.start:])
        if i in [0,5,30]:
            control=one.decision_function(x)
            np.testing.assert_allclose(uni,control,rtol=0,atol=0)
        assert len(tr_tail)==len(mr_tail)==r.n-r.start
        tmp=dest.with_suffix('.tmp')
        with tmp.open('wb') as stream:np.savez(stream,uni=uni,multi=multi,margin=margin,tr_tail=tr_tail,mr_tail=mr_tail)
        tmp.replace(dest)
        if i%10==0:print(i+1,r.file,round(time.perf_counter()-start,2),torch.cuda.max_memory_reserved()//2**20,flush=True)
    print('complete',len(list(root.glob('*.npz'))),round(time.perf_counter()-start,2),torch.cuda.max_memory_reserved()//2**20)
if __name__=='__main__':main()
