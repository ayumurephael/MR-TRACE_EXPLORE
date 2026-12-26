"""Phase equivariance, bidirectional density and time-misaligned controls.
No class labels or filenames are passed to this module.
"""
import torch
from torch import nn
import torch.nn.functional as F
from model.slots import unit,metric,attn
from .transport import center
from .response import support

class Polyphase(nn.Module):
    def __init__(self,m,cap=768):
        super().__init__()
        self.model=m
        self.cap=cap

    def cost(self,z,g):
        c,t=z.shape
        # Every position is a query. Use disjoint patches as keys, including both parities.
        v=F.pad(z,(3,4)).unfold(-1,8,1)
        idx=torch.linspace(0,t-1,min(self.cap,t),device=z.device).round().long()
        k=v[:,idx]
        step=max(1,3072//c)
        out=[]
        # A key with no independent explanation should not dominate a round trip.
        kd=attn(k,k,g)
        mask=(idx[:,None]-idx).abs()<8
        kp=(-kd/.08).masked_fill(mask,-torch.inf).softmax(-1)
        reliability=unit(((kd*kp).sum(-1)+1e-8).sqrt())
        del kd,kp
        for j in range(0,t,step):
            q=v[:,j:j+step]
            ids=torch.arange(j,j+q.size(1),device=z.device)
            invalid=(ids[:,None]-idx).abs()<8
            dist=attn(q,k,g)
            w=(-dist/.08).masked_fill(invalid,-torch.inf)
            a=w.softmax(-1)
            regular=(a*dist).sum(-1)
            weighted=((w-reliability[:,None,:]).softmax(-1)*dist).sum(-1)
            # Pull the attended patch error to all eight original slots, including off-center evidence.
            pred=a@k
            spread=(q-pred).square()
            expected=(q.square()-2*q*pred+a@k.square()).relu()
            out.append((torch.stack((regular,weighted)),spread,expected))
        r,err,expected=zip(*out)
        r=torch.cat(r,2)/8
        def pull(seq):
            s=torch.cat(seq,1)
            return sum(F.pad(s[...,k],(k,7-k))[:,3:3+t] for k in range(8))/8
        energy=torch.cat([r,pull(err)[None],pull(expected)[None]],0)
        return energy/((energy+1e-8).sqrt()+1.e-4)

    def forward(self,x,native):
        t,c=x.shape
        z=F.layer_norm(x.T,(t,))
        g=metric(self.model)
        y=center(native)
        levels=[]
        for d in (1,2,4,8,16,32):
            if (t+d-1)//d<18:break
            v=F.avg_pool1d(z[None],d,d,ceil_mode=True)[0]
            h=unit(torch.cat([self.cost(b,g) for b in v.split(8)],1))
            if d!=1:h=F.interpolate(h,scale_factor=d,mode='linear',align_corners=False)[:,:,:t]
            levels.append(h)
        if not levels:return {'native':native}
        out={}
        for key,arr in zip(['all','trust','meanFold','varFold'],zip(*levels)):
            x=center(torch.stack(arr))
            flat=x.flatten(0,1)
            agreement=(flat@y)/t
            w=agreement.relu()
            elem=w@flat
            out[key]=y+elem/c
            out[key+'_null']=y+elem/(c+w.sum())
            out[key+'_swap']=y+((flat@torch.roll(y,t//2))/t).relu()@flat/c
            # A true ablation of gain assignment. Preserve total gain while exchanging source and rate identity.
            out[key+'_reverse']=y+w.flip(0)@flat/c
            out[key+'_flat']=y+w.mean()*flat.sum(0)/c
            # Multi-level readout compares a rate only to its adjacent resolutions.
            if x.size(0)>1:
                vectors=[]
                for i in range(len(x)):
                    u=unit((x[max(0,i-1)]+x[min(i+1,len(x)-1)])+x[i])
                    v=center(u)
                    vectors.append((v@y/t).relu()@v)
                out[key+'_coherent']=y+sum(vectors)/c
                del vectors,u,v
            # Expected score in a kernel conditioned on the posterior. One normalized gate per channel.
            shaped=agreement.view(-1,c)
            p=shaped.softmax(0)
            att=(p*shaped.relu()).flatten()
            out[key+'_token']=y+(att@flat)/(att.sum()+1.)
            del x,flat
        return out
