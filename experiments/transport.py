"""Differentiable token-space residual transport on the MR-TRACE detector.
No parameter updates, external training records, reference prefix, or test labels.
Bridge rows = (rate, channel). Temporal positions are feature coordinates here.
"""
import torch
from torch import nn
import torch.nn.functional as F
from model.slots import SlotAttention,metric,unit,attn

def center(x):
    return unit(x-x.mean(-1,keepdim=True))

def read(e,native):
    # e: [scales, channels, T]. Learn agreement from the same trace with no labels.
    s,c,t=e.shape
    x=center(e.reshape(-1,t))
    y=center(native)
    q=x@y/t
    gram=(x@x.T)/t
    ridge=torch.eye(len(x),dtype=x.dtype,device=x.device)
    w=torch.linalg.solve(gram+ridge,q)
    diag=q.relu()
    # Repeated evidence competes only once. This is a regularized projector, not a top-k lookup.
    projection=w@x
    raw=diag@x
    heads={'vote':center(x.mean(0)), 'signed':projection, 'positive':w.relu()@x,
           'affinity':raw,'phase':(diag**2)@x}
    # Learn a direction on one half, apply it to the other. No labels or parameter writes.
    def cross(a,b):
        u=x[:,a]
        z=torch.linalg.solve((u@u.T)/u.size(1)+ridge,(u@y[a])/u.size(1))
        return z@x[:,b]
    a=slice(None,t//2);b=slice(t//2,None)
    heads['cross']=torch.cat((cross(b,a),cross(a,b)))
    # Block-diagonal projection is invariant to channel order and does not mix unrelated sensors.
    h=x.reshape(s,c,t).transpose(0,1)
    A=h@h.transpose(1,2)/t
    u=torch.linalg.solve(A+ridge[:s,:s],q.reshape(s,c).T[...,None])
    private=(h*u).sum(1)
    heads['private']=private.mean(0)
    # A null key pays the same budget as one perfect agreement for each sensor.
    heads['null']=raw/(q.numel()/s+diag.sum())
    # Each independent phase votes once. Unsupported paths get the mean field (zero after centering).
    heads['support']=raw/c
    scores={}
    for k,v in heads.items():
        scores[k]=y+v
        if k in ('signed','positive','cross','affinity','phase'):
            scores[k+'Unit']=y+unit(v)
    scores['fixed']=y+unit(e.mean((0,1)))
    scores['projected']=projection
    return scores

class Bridge(SlotAttention):
    def relations(self,x,g):
        c,t=x.shape
        v=F.pad(x,(3,3+t%2)).unfold(-1,8,2)
        p=v.size(1)
        kt=torch.linspace(0,t//2-1,min(self.cap,t//2),device=x.device).round().long()
        k=v[:,kt]
        L=[]
        for j in range(0,p,max(1,12288//c)):
            q=v[:,j:j+max(1,12288//c)]
            ij=torch.arange(j,j+q.size(1),device=x.device)
            invalid=(ij[:,None]-kt).abs()<4
            cost=attn(q,k,g)
            a=torch.softmax((-cost/.08).masked_fill(invalid,-torch.inf),-1)
            res=torch.stack([(a*(q[...,i,None]-k[:,None,:,i]).square()).sum(-1) for i in (3,4)],-1)
            blk=(a*cost).sum(-1,keepdim=True)/8
            L.append(torch.stack((res,blk.expand_as(res))))
        e=torch.cat(L,2).flatten(2)[:,:,:t]
        return e/((e+1e-8).sqrt()+1e-4)

    def forward(self,x,native):
        t,c=x.shape
        x=F.layer_norm(x.T,(t,))
        g=metric(self.model)
        rows=[]
        for d in (1,2,4,8,16,32):
            if (t+d-1)//d<18:break
            z=F.avg_pool1d(x[None],d,d,ceil_mode=True)[0]
            e=unit(torch.cat([self.relations(u,g) for u in z.split(32)],1))
            if d!=1:e=F.interpolate(e,scale_factor=d,mode='linear',align_corners=False)[:,:,:t]
            rows.append(e)
        if not rows:return {'native':native}
        a,b=torch.stack(rows,1)
        out={}
        for name,h in [('slot',a),('block',b)]:
            for k,v in read(h,native).items():out[name+'_'+k]=v
        return out
