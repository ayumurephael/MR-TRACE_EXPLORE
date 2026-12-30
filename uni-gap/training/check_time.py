"""Read public TimeRCD training receipts without unpickling arbitrary classes."""
import argparse, hashlib, json
from pathlib import Path
import torch

def inspect(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    x=torch.load(p,map_location='cpu',weights_only=True)
    cfg=x['config']['ts_config']
    state=x['model_state_dict']
    opt=x['optimizer_state_dict']
    counters=sorted(set(int(row['step']) for row in opt['state'].values() if 'step' in row))
    groups=[{k:r[k] for k in ['lr','weight_decay','betas','eps','initial_lr'] if k in r} for r in opt['param_groups']]
    return dict(file=p.name,sha256=h.hexdigest(),epoch=x['epoch'],config=cfg,optimizer_steps=counters,
        optimizer_groups=groups,shapes={k:list(v.shape) for k,v in state.items() if k.startswith(('ts_encoder.embedding_layer','anomaly_head','reconstruction_head'))})

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument('weights',type=Path)
    a=ap.parse_args()
    result=[inspect(a.weights/f'pretrain_checkpoint_best_{key}.pth') for key in ['uni','multi']]
    Path('time_receipts.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    for y in result:print(y['file'],y['epoch'],y['optimizer_steps'][:10],y['config'],y['optimizer_groups'][:1])
