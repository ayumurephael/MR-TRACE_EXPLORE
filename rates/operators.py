"""Model-only rate decoders. Inputs: six *native* vectors of raw logits only.
No labels, input observations, domain/reference statistics or dataset IDs.
All computations are per-time or fixed local operations with a Torch analogue.
"""
import numpy as np
from scipy.special import expit
from scipy.ndimage import convolve1d
D = (1, 2, 4, 8, 16, 32)
DECODERS = ('raw', 'sp', 'lme', 'or', 'pair', 'pool', 'support', 'detail', 'evidence')
VARIANTS = ('single',) + tuple(h + '_' + k for h in ('linear', 'max12', 'soft12') for k in DECODERS)

def centers(n,d):
    i=np.arange(0,n,d)
    return (i+np.minimum(i+d,n)-1)*.5

def restore(z,n,d,how):
    if d==1:
        return z
    c=centers(n,d)
    if how=='linear':
        return np.interp(np.arange(n),c,z)
    # A block contributes on [center - 6d, center + 6d). Truncate at both edges.
    cuts=np.unique(np.clip(np.ceil(np.r_[0,c-6*d,c+6*d,n]),0,n).astype(int))
    a=np.searchsorted(c,cuts[:-1]-6*d,side='right')
    b=np.searchsorted(c,cuts[:-1]+6*d,side='right')
    assert (b>a).all()
    v=z[a]
    operation={'max12':np.maximum,'soft12':np.logaddexp}[how]
    for j in range(1,(b-a).max()):
        operation(v,z[np.minimum(a+j,len(z)-1)],out=v,where=a+j<b)
    if how=='soft12':
        v-=np.log(b-a)
    return np.repeat(v,np.diff(cuts))

def smooth_evidence(q):
    # [1,2,1]/4 on each native grid; length and sample coordinates preserved.
    return convolve1d(q,[.25,.5,.25],mode='nearest')

def decode(z,support,detail):
    e=np.logaddexp(0.,z)
    yield 'raw',z.mean(0)
    yield 'sp',e.mean(0)
    yield 'lme',np.logaddexp.reduce(z,axis=0)-np.log(len(z))
    yield 'or',np.max(z,axis=0)
    # Adjacent-rate conjunction as smooth minimum of raw logits, then smooth maximum.
    s=np.log(2.)-np.logaddexp(-z[1:],-z[:-1])
    yield 'pair',np.logaddexp.reduce(s,axis=0)-np.log(len(s))
    yield 'pool',expit(z).mean(0)
    # Context coverage, only a geometric function of length (no fitted statistics).
    yield 'support',np.average(e,axis=0,weights=support)
    yield 'detail',np.average(e,axis=0,weights=detail)
    # Equal skip for the finest rate and positive evidence across all rates.
    yield 'evidence',(e[0]+e.mean(0))*.5

def models(native):
    n=len(native[0])
    assert len(native)==len(D)
    assert all(v.shape==((n+d-1)//d,) and np.isfinite(v).all() for v,d in zip(native,D))
    yield 'single',native[0]
    support=np.minimum(1.,np.array([len(z) for z in native])/2048.)
    detail=1./np.sqrt(D)
    for how in ('linear','max12','soft12'):
        z=np.stack([restore(v,n,d,how) for d,v in zip(D,native)])
        for name,w in decode(z,support,detail):
            yield how+'_'+name,w
        if how=='max12':
            yield 'max12_tensor',z  # for comparison to published decoder only
    # Local convolution before interpolation favors sustained evidence. Alternately extend
    # sharp detections by the soft radius-6 path while retaining half linear detail.
    loc=np.stack([restore(smooth_evidence(v),n,d,'linear') for d,v in zip(D,native)])
    yield 'convolve',np.logaddexp(0.,loc).mean(0)
    yield 'residual',(np.logaddexp(0.,loc).mean(0)+np.logaddexp(0.,z).mean(0))*.5
    # Soft attention over six rates with linear/convolution evidence as K, soft support as V.
    a=np.exp(loc-loc.max(0))
    yield 'cross',np.sum(a*np.logaddexp(0.,z),axis=0)/a.sum(0)
VARIANTS+=('convolve','residual','cross')
