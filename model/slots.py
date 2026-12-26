"""Frozen MR-TRACE. Counterfactual slot attention, no neighbours stored, no new detector fit.
Inputs are [T,C] and the native MR-TRACE trace [T]. No labels/metadata."""
import torch
from torch import nn
import torch.nn.functional as F

def unit(a,dim=-1):
    return a * torch.rsqrt(a.square().mean(dim,keepdim=True)+1.e-8)

def metric(m):
    # Exact local Jacobian wrt 8 value slots, at visible null token with auxiliary input fixed.
    p=m.tokenizer
    ref=p.skip.weight.new_zeros(32)
    ref[8:24]=1
    h=p.hidden(ref)
    dg=.5*(1+torch.erf(h/2**.5))+h*torch.exp(-h*h/2)/(2*torch.pi)**.5
    J=p.skip.weight[:,:8]+(p.correction.weight*dg)@p.hidden.weight[:,:8]
    gram=J.T@J
    return gram/gram.diag().mean().clamp_min(1.e-8)

def attn(q,k,gram):
    x=q@gram
    return ((x*q).sum(-1,keepdim=True)+((k@gram)*k).sum(-1)[:,None]-2*(x@k.transpose(1,2))).clamp_min(0)

class SlotAttention(nn.Module):
    def __init__(self,model,cap=384):
        super().__init__()
        self.model=model
        if cap<9:raise ValueError('cap must be at least 9')
        self.cap=cap

    def phase(self,x,teacher,g):
        c,t=x.shape
        # Injective pair readout. Each query predicts two hidden slots from its six-slot halo.
        v=F.pad(x,(3,3+t%2)).unfold(-1,8,2)
        p=v.size(1)
        if t<18:
            return x.new_zeros(5,c,t)
        kt=torch.linspace(0,t//2-1,min(self.cap,t//2),device=x.device).round().long()
        k=v[:,kt]
        y=k[...,3:5]
        gate=-unit(teacher[:t//2*2].view(-1,2).mean(1))[kt]
        m=x.new_ones(8)
        m[3:5]=0
        mask=m[:,None]*m
        blind=mask*g
        iso=torch.diag(m)
        pred=[]
        for j in range(0,p,max(1,12288//c)):
            q=v[:,j:j+max(1,12288//c)]
            ij=torch.arange(j,j+q.size(1),device=x.device)
            invalid=(ij[:,None]-kt).abs()<4
            center=q[...,3:5]
            def energy(distance,bias=None):
                logit=distance.neg()/.08
                if bias is not None:logit=logit+bias
                a=torch.softmax(logit.masked_fill(invalid,-torch.inf),-1)
                return torch.stack([(a*(center[...,idx,None]-y[:,None,:,idx]).square()).sum(-1) for idx in range(2)],-1)
            dist=attn(q,k,blind)
            counter=energy(dist)
            conditioned=energy(dist,gate)
            visible=energy(attn(q,k,g))
            flat=energy(attn(q,k,iso))
            # Censored vs uncensored attention energy. The two terms use identical candidate keys.
            gap=(counter-visible).relu()
            pred.append(torch.stack([counter,conditioned,visible,flat,gap]))
        e=torch.cat(pred,2).flatten(2)[:,:,:t]
        return e/((e+1e-8).sqrt()+1e-4)

    def forward(self,values,native):
        t,c=values.shape
        x=F.layer_norm(values.T,(t,))
        g=metric(self.model)
        # Streaming across channels and rate grids for fixed device memory.
        acc=[]
        peaks={}
        for a in range(0,c,32):
            z=x[a:a+32]
            mean=fin=None
            for d in (1,2,4,8,16,32):
                if (t+d-1)//d<18:break
                u=F.avg_pool1d(z[None],d,d,ceil_mode=True)[0]
                v=F.avg_pool1d(native[None,None],d,d,ceil_mode=True).flatten()
                e=unit(self.phase(u,v,g))
                # Pool channels after conditioning. Across channels and rates we retain amplitude and support.
                if d==1:fin=e.sum(1)[0]
                w=e.sum(1)
                h=e[0].amax(0)
                peaks[d]=torch.maximum(peaks[d],h) if d in peaks else h
                def lift(b):
                    if d==1:return b
                    return F.interpolate(b[None],scale_factor=d,mode='linear',align_corners=False)[0,:,:t]
                mean=lift(w) if mean is None else mean+lift(w)
            if fin is not None:acc.append((mean,fin))
        if not acc:return native.new_zeros(7,t)
        mean=sum(a[0] for a in acc)/c
        peak=sum(h if d==1 else F.interpolate(h[None,None],scale_factor=d,mode='linear',align_corners=False)[0,0,:t] for d,h in peaks.items())
        fine=sum(a[1] for a in acc)/c
        return unit(torch.cat([mean,peak[None],fine[None]]))

def outputs(values,native,module):
    q=module(values,native)
    r=unit(native)
    scores={}
    for name,z in zip(['blind','semantic','visible','isotropic','gap','peak','fine'],q):
        scores[name]=z
        scores[name+'+']=z+r
        scores[name+'*']=(z+1)*(r+1)
    return scores
