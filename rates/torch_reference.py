"""CPU-compatible end-to-end PyTorch reference. Handles one unpadded series per call.
Its input is a list of six 1D tensors in native rate order, with undetached logits.
Use the implementation as a correctness oracle rather than a fused training kernel.
"""
from pathlib import Path
import json,math
import torch
from operators import D,VARIANTS
from torch.nn import functional as F

def restore(v,n,d,how):
    if d==1:return v
    device=v.device
    # Integer geometry in half-ticks, avoiding fp16 time-coordinate drift.
    i=torch.arange(0,n,d,device=device)
    c=i+torch.minimum(i+d,i.new_tensor(n))-1
    if how=='linear':
        t=2*torch.arange(n,device=device)
        r=torch.searchsorted(c,t)
        a=(r-1).clamp(min=0)
        b=r.clamp(max=len(v)-1)
        frac=(t-c[a]).clamp(min=0).to(v.dtype)/(c[b]-c[a]).clamp(min=1).to(v.dtype)
        return torch.lerp(v[a],v[b],frac.clamp(0,1))
    cuts=torch.unique(torch.cat([c-12*d,c+12*d,c.new_tensor([0,2*n])]).add(1).div(2,rounding_mode='floor').clamp(0,n))
    left=torch.searchsorted(c,2*cuts[:-1]-12*d,right=True)
    right=torch.searchsorted(c,2*cuts[:-1]+12*d,right=True)
    idx=left[:,None]+torch.arange(13,device=device)
    assert ((right>left)&(right-left<=13)).all()
    values=v[idx.clamp(max=len(v)-1)].masked_fill(idx>=right[:,None],-torch.inf)
    if how=='max12':pooled=values.amax(1)
    else:pooled=values.logsumexp(1)-(right-left).to(v.dtype).log()
    return pooled.repeat_interleave(cuts.diff())

def decode(native,recipe):
    assert recipe in VARIANTS
    n=len(native[0])
    assert len(native)==6 and all(tuple(x.shape)==((n+d-1)//d,) for x,d in zip(native,D))
    # Preserve fp64 verification, promote reduced precision for nonlinear operations.
    z=[x.float() if x.dtype in (torch.float16,torch.bfloat16) else x for x in native]
    def align(xs,how):return torch.stack([restore(x,n,d,how) for x,d in zip(xs,D)])
    def sp(x):return torch.logaddexp(x,torch.zeros_like(x))
    if recipe=='single':return z[0]
    if recipe in ('convolve','cross','residual'):
        local=[F.conv1d(F.pad(x[None,None],(1,1),mode='replicate'),x.new_tensor([[[.25,.5,.25]]]))[0,0] for x in z]
        k=align(local,'linear')
        if recipe=='convolve':return sp(k).mean(0)
        v=sp(align(z,'soft12'))
        if recipe=='cross':return (k.softmax(0)*v).sum(0)
        return (sp(k).mean(0)+v.mean(0))*.5
    how,readout=recipe.split('_')
    a=align(z,how)
    if readout=='raw':return a.mean(0)
    if readout=='sp':return sp(a).mean(0)
    if readout=='lme':return a.logsumexp(0)-math.log(6)
    if readout=='or':return a.amax(0)
    if readout=='pair':
        p=math.log(2.)-torch.logaddexp(-a[:-1],-a[1:])
        return p.logsumexp(0)-math.log(5)
    if readout=='pool':return a.sigmoid().mean(0)
    if readout=='evidence':return .5*(sp(a[0])+sp(a).mean(0))
    if readout=='support':w=a.new_tensor([min(1.,len(v)/2048.) for v in z])
    else:w=a.new_tensor(D).rsqrt()
    return (w[:,None]*sp(a)).sum(0)/w.sum()

def test():
    from operators import models
    import numpy as np
    torch.set_num_threads(1)
    g=torch.Generator().manual_seed(17)
    out={'torch':torch.__version__,'seed':17,'cases':0,'max_abs_forward_error':0.,'gradchecks':{}}
    for n in (1,2,3,16,31,32,33,99,337,1024,2067):
        xs=[(torch.randn((n+d-1)//d,generator=g,dtype=torch.float64)*4).requires_grad_() for d in D]
        expected=dict(models([x.detach().numpy() for x in xs]))
        for r in VARIANTS:
            z=decode(xs,r)
            out['max_abs_forward_error']=max(out['max_abs_forward_error'],abs(z.detach().numpy()-expected[r]).max().item())
            z.sum().backward()
            assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in xs[:1 if r=='single' else 6])
            for x in xs:x.grad=None
            out['cases']+=1
        if n==99:
            for r in ('residual','cross','soft12_pair','max12_sp','linear_lme'):
                out['gradchecks'][r]=torch.autograd.gradcheck(lambda *v:decode(v,r),xs,fast_mode=True)
    assert out['max_abs_forward_error']<2e-12
    print(out)
    return out
if __name__=='__main__':test()
