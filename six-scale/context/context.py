"""U same-weight temporal controls. No labels enter the model or score fusion."""
import argparse, hashlib, io, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from TSB_AD.evaluation.basic_metrics import basic_metricor
from shifted_attention.evaluation import mr_trace
from shifted_attention.evaluation._mr_trace_support import RATES, calibrate, _restore
from metric_tiles import volume

BASE = Path(__file__).resolve().parent


def predict(reader,x):
    if torch.cuda.mem_get_info()[0] < 8*2**30:
        raise RuntimeError('Insufficient shared GPU headroom')
    return reader.view(np.asarray(x,dtype='f4').reshape(-1,1))


def views(reader,x):
    one=predict(reader,x)
    paths={k:[one] for k in ('mean','center','repeat','output')}
    n=len(x)
    for d in RATES[1:]:
        a=np.arange(0,n,d)
        count=np.minimum(n-a,d)
        mid=a+(count-1)//2
        def pool(signal):
            return np.add.reduceat(signal,a,dtype='f8')/count
        avg=pool(x)
        paths['mean'].append(predict(reader,avg))
        paths['center'].append(predict(reader,x[mid]))
        paths['repeat'].append(pool(predict(reader,np.repeat(avg,count))))
        paths['output'].append(pool(one))
    yield 'one',one
    for k,z in paths.items():
        yield k,calibrate(z)
        w=np.stack([_restore(l,d,n) for l,d in zip(z,RATES)])
        yield k+'_equal',np.logaddexp(0.,w).mean(axis=0)


@torch.inference_mode()
def main(args):
    torch.cuda.set_per_process_memory_fraction(2*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(17)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    print(torch.cuda.get_device_name(0),torch.__version__,flush=True)
    assert 'H100' in torch.cuda.get_device_name(0)
    reader=mr_trace.load_reader('cuda',str(args.checkpoint),True)
    reader.hopper=False
    reader._predict=lambda pack,capture: reader._call(torch.from_numpy(pack).to(reader.device)).float().cpu().numpy()
    rows=pd.read_csv(args.out).to_dict('records') if args.out.exists() else []
    done={r['file'] for r in rows}
    t0=time.time()
    for r in pd.read_csv(BASE/'cases.csv').itertuples():
        if r.file in done:
            continue
        src=(args.data/'TSB-AD-U'/r.file).read_bytes()
        assert hashlib.sha256(src).hexdigest()==r.csv_sha
        arr=pd.read_csv(io.BytesIO(src)).dropna()
        x=arr.iloc[:,0].to_numpy('f4')
        y=arr.Label.to_numpy(int)
        assert arr.shape==(r.n,2)
        row=dict(file=r.file,source=r.source,band=r.band,duration=r.duration,n=r.n,period=r.period)
        for key,score in views(reader,x):
            assert score.shape==y.shape and np.isfinite(score).all()
            row[key]=float(volume(basic_metricor(),y,score,int(r.period))[-1])
            noise=np.sort(score[y==0])
            pos=score[y==1]
            rank=(np.searchsorted(noise,pos,'left')+np.searchsorted(noise,pos,'right'))/(2*len(noise))
            row['hit05_'+key]=np.mean(rank>=.95)
        rows.append(row)
        tmp=args.out.with_suffix('.tmp')
        pd.DataFrame(rows).to_csv(tmp,index=False)
        tmp.replace(args.out)
        print(len(rows),r.file,round(time.time()-t0,2),round(torch.cuda.max_memory_reserved()/2**20),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--out',type=Path,default=BASE/'scores.csv')
    main(ap.parse_args())
