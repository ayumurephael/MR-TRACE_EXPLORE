"""Controlled channel interventions on frozen MR-TRACE. No training or tuning."""
from pathlib import Path
import argparse, hashlib, time, sys
import numpy as np
import pandas as pd
import torch
from TSB_AD.evaluation.basic_metrics import basic_metricor
from shifted_attention.evaluation import mr_trace
from shifted_attention.evaluation._mr_trace_support import RATES, calibrate
from metric_tiles import volume

BASE = Path(__file__).resolve().parent

def observations(r, data):
    path = data / ('TSB-AD-' + r.split) / r.file
    assert hashlib.sha256(path.read_bytes()).hexdigest() == r.sha256, path
    table = pd.read_csv(path).dropna()
    x = table.iloc[:, :-1].to_numpy(dtype=np.float32)
    y = table.iloc[:, -1].to_numpy(dtype=int)
    assert x.shape == (r.n,r.channels) and 0 < y.sum() < len(y)
    return x,y

def views(x):
    """U gets three-channel controls. On M, retain the real co-recorded sensors."""
    a = x[:,0]
    yield 'single', a[:,None], True
    if x.shape[1] == 1:
        center = np.median(a)
        scale = max(float(a.std()), 1.e-8)
        z = (a - center) / scale
        sync = np.column_stack((a, np.arcsinh(z), np.tanh(z)))
        clone = np.repeat(a[:,None], 3, axis=1)
        rng = np.random.default_rng(17)
        noise = np.column_stack((a, rng.normal(size=(len(a),2)))).astype(np.float32)
        yield 'clone', clone, True
        yield 'sync', sync, True
        yield 'noise', noise, True
        yield 'clone_off', clone, False
        yield 'sync_off', sync, False
        yield 'noise_off', noise, False
    else:
        yield 'real', x, True
        yield 'real_off', x, False

def zero_messages(z, prev, visible):
    return torch.zeros_like(z)

def toggle(reader, on):
    """Intervene before residual addition. Do not disturb PMA, ATF or temporal blocks."""
    for block in reader.model.blocks:
        layer = block.channel_attention
        if layer is None:
            continue
        if on:
            if 'forward' in layer.__dict__:
                del layer.forward
        else:
            layer.forward = zero_messages

def scores(x, reader):
    raw = []
    for d in RATES:
        starts = np.arange(0, len(x), d)
        counts = np.minimum(starts + d, len(x)) - starts
        pooled = np.add.reduceat(x, starts, axis=0, dtype=np.float64) / counts[:,None]
        raw.append(reader.view(pooled.astype(np.float32)))
    return raw[0], calibrate(raw)

def evaluate(y, s, w):
    assert s.shape == y.shape and np.isfinite(s).all()
    v = float(volume(basic_metricor(),y,s,int(w))[-1])
    noise = np.sort(s[y==0])
    pos = s[y==1]
    rank = (np.searchsorted(noise, pos, 'left') + np.searchsorted(noise, pos, 'right')) / (2*len(noise))
    return v, float(np.mean(rank>=0.95))

@torch.inference_mode()
def main(args):
    torch.set_num_threads(1)
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.device=='cuda':
        torch.cuda.set_per_process_memory_fraction(4*2**30 / torch.cuda.get_device_properties(0).total_memory)
        print(torch.cuda.get_device_name(0), torch.__version__)
    readers = {u:mr_trace.load_reader(args.device,str(args.checkpoint),u) for u in [False,True]}
    for reader in readers.values():
        # Graphs capture function pointers, so disable all graph reuse across interventions.
        reader.hopper = False
    manifest = pd.read_csv(BASE/'cases.csv')
    if args.split:
        manifest = manifest[manifest.split==args.split]
    results = pd.read_csv(args.out).to_dict('records') if args.out.exists() else []
    done = {row['file'] for row in results}
    begin = time.time()
    for r in manifest.itertuples(index=False):
        if r.file in done:
            continue
        x,y = observations(r, args.data)
        for name,obs,active in views(x):
            reader = readers[obs.shape[1]==1]
            toggle(reader,active)
            if args.device=='cuda':
                if torch.cuda.mem_get_info()[0]<8*2**30:
                    raise RuntimeError('Pause for shared GPU headroom')
                reader.plans.disabled.clear()
                reader.plans.graphs.clear()
                # Disable even size-dependent captures on very long records.
                reader._predict = lambda pack, capture: reader._call(torch.from_numpy(pack).to(reader.device)).float().cpu().numpy()
            one, six = scores(obs, reader)
            if name=='single':
                ref1, ref6 = one, six
            v1,p1 = evaluate(y,one,r.period)
            v6,p6 = evaluate(y,six,r.period)
            row = dict(file=r.file,split=r.split,source=r.file.split('_')[1],group=r.group,mode=name,
                channels=obs.shape[1],n=len(y),window=r.period,positives=int(y.sum()),one=v1,six=v6,
                gain_pp=100*(v6-v1),recall_one=p1,recall_six=p6,
                logit_mae=float(np.mean(abs(one-ref1))),fused_mae=float(np.mean(abs(six-ref6))))
            results.append(row)
        tmp = args.out.with_suffix('.tmp')
        pd.DataFrame(results).to_csv(tmp,index=False)
        tmp.replace(args.out)
        mem = torch.cuda.max_memory_reserved()/2**20 if args.device=='cuda' else 0
        print(len(results), r.file, round(time.time()-begin,2), round(mem),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',required=True,type=Path)
    ap.add_argument('--checkpoint',required=True,type=Path)
    ap.add_argument('--out',type=Path,default=BASE/'scores.csv')
    ap.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    ap.add_argument('--split',choices=['U','M'])
    main(ap.parse_args())
