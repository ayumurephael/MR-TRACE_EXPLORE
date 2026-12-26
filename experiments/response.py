"""Contrastive attention energy over virtual MR-TRACE tokens.
All weights frozen. Six original levels. No external period estimator or additional model.
"""
import torch,torch.nn as nn,torch.nn.functional as F
import json,sys
from model.slots import unit,metric,attn
from .transport import center
from pathlib import Path

def pullback(m):
    # Induce a value-slot metric from the full 8-block semantic map.
    # Use paired, centered perturbations for the reference, at fixed synthetic probes only.
    gen=torch.Generator(device='cpu').manual_seed(17)
    x=torch.randn(16,128,1,generator=gen).to(m.tokenizer.skip.weight.device)
    x=torch.cat((x,x.expand(-1,-1,1).flip(1)),0)
    ops=[]
    def record(module,inputs,out):
        ops.append(out.detach())
    handle=m.atf.register_forward_hook(record)
    D=torch.eye(8,device=x.device)[:,None,:,None]
    h=.125
    saved=[]
    try:
        for X in x.split(2):
            b,t,c=X.shape
            z=X[None].expand(16,-1,-1,-1).clone()
            z[:,:,64:72,:]+=torch.cat((h*D,-h*D),0)
            result=m(z.flatten(0,1))[:,64:72].reshape(16,b,8)
            repr_=ops.pop()[:,0,8,:].reshape(16,b,-1)
            saved.append([((v[:8]-v[8:])/(2*h)).double() for v in (repr_,result)])
    finally:handle.remove()
    g=[]
    for tr in zip(*saved):
        Z=torch.cat(tr,1).flatten(1)
        H=Z@Z.T
        g.append((H/H.diag().mean()).float())
    return g

def support(eq,native):
    # Signed coordinates are retained; only positive affinities transmit evidence.
    y=center(native)
    x=center(eq.flatten(0,1))
    q=(x@y/y.numel()).relu()
    return y+(q@x)/eq.size(1)

class ResponseAttention(nn.Module):
    def __init__(self,model,metrics):
        super().__init__()
        self.model=model
        self.metrics=metrics
    def cost(self,z,g,cap=384):
        c,t=z.shape
        v=F.pad(z,(3,3+t%2)).unfold(-1,8,2)
        p=v.size(1)
        idx=torch.linspace(0,t//2-1,min(cap,t//2),device=z.device).round().long()
        k=v[:,idx]
        out=[]
        chunk=max(1,6144//c)
        for j in range(0,p,chunk):
            q=v[:,j:j+chunk]
            loc=torch.arange(j,j+q.size(1),device=z.device)
            exclude=(loc[:,None]-idx).abs()<4
            dist=attn(q,k,g)
            li=(-dist/.08).masked_fill(exclude,-torch.inf)
            prob=li.softmax(-1)
            # A mean dissimilarity vs a free energy with the identical visibility prior.
            expected=(prob*dist).sum(-1)
            prior=(~exclude).sum(-1).to(q.dtype).log()
            free=.08*(prior-torch.logsumexp(li,-1)).relu()
            # Center-limited vs all positions, to avoid over-counting smooth neighbours.
            residual=.5*sum((prob*(q[...,i,None]-k[:,None,:,i]).square()).sum(-1) for i in (3,4))
            out.append(torch.stack((expected/8,free/8,residual)))
        d=torch.cat(out,2).repeat_interleave(2,dim=-1)[...,:t]
        return d/((d+1e-8).sqrt()+1e-4)

    def forward(self,x,native):
        t,c=x.shape
        v=F.layer_norm(x.T,(t,))
        out={}
        for name,g in self.metrics.items():
            rows=[]
            for d in (1,2,4,8,16,32):
                if (t+d-1)//d<18:break
                z=F.avg_pool1d(v[None],d,d,ceil_mode=True)[0]
                e=unit(torch.cat([self.cost(s,g) for s in z.split(32)],1))
                if d!=1:e=F.interpolate(e,scale_factor=d,mode='linear',align_corners=False)[:,:,:t]
                rows.append(e)
            if not rows:return {'native':native}
            for k,h in zip(['mean','free','center'],torch.stack(rows,1)):
                out[name+'_'+k]=support(h,native)
                if k=='mean':out[name+'_uniform']=center(native)+unit(h.mean((0,1)))
            del h,rows
        return out
