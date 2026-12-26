"""Reference score check on 18 small series. Requires an external TSB-AD checkout."""
import argparse
import hashlib
import inspect
import json
import sys
import zipfile
import numpy as np
import torch
import model
from experiments.poly import Polyphase
from model.trust_head import PhaseTrust
from model.integrated import BlockSupport
from model.vusgrid import grade_many
from experiments.run import ROOT, get_csv, Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--official', type=Path)
    p.add_argument('--data', type=Path)
    p.add_argument('--native-dir', type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    local=ROOT/'outputs'
    local.mkdir(exist_ok=True)
    net=model.load(a.checkpoint)
    m=net.backbone
    torch.manual_seed(17)
    checks=[]
    for t,c in [(18,1),(19,3),(125,8),(211,4),(769,1)]:
        u=torch.randn(t,c,requires_grad=True)
        r=torch.rand(t,requires_grad=True)
        ref=Polyphase(m)(u,r)['trust']
        mod=PhaseTrust(m)
        result=mod(u,r)
        delta=float((result-ref).abs().max().detach())
        d1=torch.autograd.grad(ref.square().mean(),(u,r))
        d2=torch.autograd.grad(result.square().mean(),(u,r))
        err=max(float((v-w).abs().max()) for v,w in zip(d1,d2))
        perm=float((mod(u.flip(1),r)-result).abs().max().detach())
        assert max(delta,err,perm)<1.e-4,(delta,err,perm)
        checks.append(dict(t=t,c=c,delta=delta,grad=err,perm=perm))
    (local/'trust-checks.json').write_text(json.dumps(checks))
    print('tests',checks)
    if not a.data:
        return
    if not a.official:
        p.error('--official is required for official scoring')
    sys.path.insert(0,str(a.official.resolve()))
    from TSB_AD.evaluation.basic_metrics import generate_curve
    sha=hashlib.sha256(Path(inspect.getsourcefile(generate_curve)).read_bytes()).hexdigest()
    assert sha=='6996e2eaa4cfe585f97217d9748f386a92deade54db10d9945da35d3dba140e4'
    jobs=sorted(json.loads((ROOT/'results/files.json').read_bytes()),key=lambda o:o[4]*o[6])
    selected={}
    for q in jobs:
        if q[0]=='eval' and q[4]*q[6]<=2000000 and q[4]*q[5]<300000:
            selected.setdefault(q[1]+'-'+q[2].split('_')[1],q)
    out=[]
    for _,task,name,h,n,c,w,old in selected.values():
        raw=get_csv(a.data/('TSB-AD-'+task)/name,('eval',task,name,h,n,c,w,old))
        z=torch.tensor(raw[:,:-1],dtype=torch.float32)

        with torch.inference_mode():
            if a.native_dir:
                scores=np.load(a.native_dir/'eval'/task/(name[:-4]+'.npy'),allow_pickle=False)
                nscore=torch.tensor(scores.reshape(-1),dtype=torch.float32)
            else:
                nscore=net.native(z).float()
            for tag,k,op in [('transport','block_support',BlockSupport),('poly','trust',PhaseTrust)]:
                v=op(m)(z,nscore).numpy()
                y=raw[:,-1].astype(int)
                tab=grade_many(y,{k:v},w)[k]
                orig=float(generate_curve(y,v,w,'opt',250)[-1])
                with zipfile.ZipFile(ROOT/'results'/tag/'records.zip') as archive:
                    saved=json.loads(archive.read('eval/'+name+'.json'))['measures'][k]
                assert abs(tab-orig)<1e-9,(name,k,tab,orig)
                out.append(dict(task=task,file=name,key=k,period=w,official=orig,fast=tab,cached_eval=saved))
        print(name)
        (local/'slice.json').write_text(json.dumps(out))
    print('verified',len(out),max(abs(v['official']-v['fast']) for v in out))
if __name__=='__main__':main()
