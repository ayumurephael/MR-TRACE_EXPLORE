"""No recorded scores required. The sensor CSV is evaluated as a complete offline sequence."""
from pathlib import Path
import argparse,json,hashlib
import torch
import numpy as np
import pandas as pd
from .integrated import load
from .trust_head import PhaseTrust
from .vusgrid import grade_many

@torch.inference_mode()
def evaluate(path,checkpoint,device='cpu'):
    base=Path(__file__).resolve().parent
    files=json.loads((base.parent/'results/files.json').read_bytes())
    item=next(v for v in files if path.name==v[2] and v[0]=='eval')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=item[3]:raise ValueError('CSV SHA-256 mismatch')
    raw=pd.read_csv(path).dropna().to_numpy()
    x=torch.as_tensor(raw[:,:-1],device=device,dtype=torch.float32)
    if x.shape!=(item[4],item[5]):raise ValueError('unexpected shape')
    model=load(base/'reference',checkpoint,device=device)
    compressed,native=model(x,return_native=True)
    dense=PhaseTrust(model.backbone)(x,native.float())
    arrays={k:v.cpu().numpy()for k,v in [('block_support',compressed),('trust',dense),('baseline',native)]}
    metrics=grade_many(raw[:,-1].astype(int),arrays,item[6])
    return arrays,dict(file=path.name,task=item[1],period=item[6],reference_native=item[-1],metrics=metrics)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--csv',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    data,record=evaluate(args.csv,args.checkpoint,args.device)
    args.out.mkdir(exist_ok=True,parents=True)
    stem=args.csv.stem
    np.savez_compressed(args.out/(stem+'.npz'),**data)
    (args.out/(stem+'.json')).write_text(json.dumps(record,indent=2))
    print(record)