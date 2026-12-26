"""Single-network inference. Replace just the final readout with the development-chosen trust operator."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from .integrated import load as detector, RATES, _center
from .slots import metric,attn,unit

class PhaseTrust(nn.Module):
    def __init__(self,model,cap=768):
        super().__init__()
        if cap<18: raise ValueError('use 18 or more keys')
        self.cap=cap
        object.__setattr__(self,'_backbone',model)

    def energy(self,z,g):
        c,t=z.shape
        q=F.pad(z,(3,4)).unfold(-1,8,1)
        ids=torch.linspace(0,t-1,min(t,self.cap),device=z.device).round().long()
        k=q[:,ids]
        d=attn(k,k,g)
        mask=(ids[:,None]-ids).abs()<8
        a=(-d/.08).masked_fill(mask,-torch.inf).softmax(-1)
        burden=unit(((a*d).sum(-1)+1.e-8).sqrt())
        step=max(1,3072//c)
        costs=[]
        for i in range(0,t,step):
            u=q[:,i:i+step]
            D=attn(u,k,g)
            block=(torch.arange(i,i+u.size(1),device=z.device)[:,None]-ids).abs()<8
            weights=(-D/.08-burden[:,None]).masked_fill(block,-torch.inf).softmax(-1)
            costs.append((weights*D).sum(-1))
        e=torch.cat(costs,1)/8
        return unit(e/((e+1e-8).sqrt()+1.e-4))

    def forward(self,values,native):
        t,c=values.shape
        if t<18:return native
        g=metric(self._backbone)
        z=F.layer_norm(values.T,(t,))
        y=_center(native)
        # Accumulate one rate at a time, rather than keeping multiple controls alive in parallel.
        field=torch.zeros_like(y)
        for d in RATES:
            if (t+d-1)//d<18:break
            h=F.avg_pool1d(z[None],d,d,ceil_mode=True)[0]
            e=torch.cat([self.energy(v,g) for v in h.split(8)],0)
            if d!=1:e=F.interpolate(e[None],scale_factor=d,mode='linear',align_corners=False)[0,:,:t]
            h=_center(e)
            field=field+((h@y)/t).relu()@h
        return y+field/c

def load(official,checkpoint,device='cpu',trainable_tokenizer=False):
    net=detector(official,checkpoint,device=device,trainable_tokenizer=trainable_tokenizer)
    net.readout=PhaseTrust(net.backbone)
    return net.eval()
