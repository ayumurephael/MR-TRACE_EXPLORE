"""Predeclared long controls: first two evaluation Exathlon file IDs; both routing states.
Force each calibration branch on the exact same frozen raw logits; no support readout.
"""
from intervene import observations, toggle, evaluate, BASE, mr_trace, RATES, calibrate
from shifted_attention.evaluation._mr_trace_support import _restore
from pathlib import Path
import torch, time, argparse, numpy as np, pandas as pd

def branch(raw):
    n = len(raw[0])
    levels = []
    peaks = np.zeros(len(raw))
    aligned = np.stack([_restore(x,d,n) for x,d in zip(raw,RATES)])
    weak = aligned.copy()
    for j,(d,x,z) in enumerate(zip(RATES,raw,aligned)):
        if len(x)>=8*2048:
            chunks = np.array_split(z,8)
            maxima = np.array([c.max() for c in chunks])
            peaks[j] = np.median(maxima)
            levels.append(np.median([np.log(np.exp(chunk).mean()) for chunk in chunks]))
        if d>1:
            rise = z-np.repeat(x,d)[:n]
            weak[j] -= np.median([part.mean() for part in np.array_split(rise,8)])
    assert len(levels)>0 and np.max(np.abs(aligned))<300
    strength = np.exp(levels).mean()
    strong = aligned-2*np.maximum(peaks,0)[:,None]
    sp = np.log1p(np.exp(strong)).mean(axis=0)
    wp = np.sort(np.log1p(np.exp(weak)),axis=0)
    wp = (wp[1:5].sum(axis=0)+.5*(wp[0]+wp[-1]))/5.
    native = calibrate(raw)
    assert np.array_equal(native,sp if strength>1 else wp)
    return native, sp, wp, strength

@torch.inference_mode()
def run(args):
    torch.manual_seed(17)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.cuda.set_per_process_memory_fraction(4*2**30/torch.cuda.get_device_properties(0).total_memory)
    reader=mr_trace.load_reader('cuda',str(args.checkpoint),False)
    reader._predict=lambda pack,capture: reader._call(torch.from_numpy(pack).to(reader.device)).float().cpu().numpy()
    records=pd.read_csv(args.out).to_dict('records') if args.out.exists() else []
    t0=time.time()
    for r in pd.read_csv(BASE/'long_manifest.csv').itertuples(index=False):
        x,y=observations(r,args.data)
        for active in [True,False]:
            if any(v['file']==r.file and v['on']==active for v in records):
                continue
            toggle(reader,active)
            raw=[]
            for d in RATES:
                if torch.cuda.mem_get_info()[0]<8*2**30:
                    raise RuntimeError('Pause for shared GPU headroom')
                starts=np.arange(0,len(x),d)
                counts=np.minimum(starts+d,len(x))-starts
                obs=(np.add.reduceat(x,starts,axis=0,dtype=np.float64)/counts[:,None]).astype(np.float32)
                raw.append(reader.view(obs))
                print(r.file[:3],active,d,round(time.time()-t0,2),round(torch.cuda.max_memory_reserved()/2**20),flush=True)
            native,sp,wp,level=branch(raw)
            row=dict(file=r.file,on=active,n=r.n,channels=r.channels,period=r.period,
                     exposure=level,selected='strong' if level>1 else 'weak')
            for k,s in [('one',raw[0]),('six',native),('strong',sp),('weak',wp)]:
                row[k], row[k+'_recall'] = evaluate(y,s,r.period)
            row['gain_pp']=100*(row['six']-row['one'])
            records.append(row)
            tmp=args.out.with_suffix('.tmp')
            pd.DataFrame(records).to_csv(tmp,index=False)
            tmp.replace(args.out)
            print(row,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','data'):
        p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--out',type=Path,default=BASE/'long.csv')
    run(p.parse_args())
