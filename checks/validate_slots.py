"""CPU-only, deterministic checks of slots.py against direct equations and frozen 19k weights.

No benchmark labels, no GPU, no network. Set --official and --checkpoint when
the original local directory layout is unavailable. Writes outputs/checks.json.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch
from model import slots

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1]
MODEL_HASH = 'a99e29d9105d351f285fafc3c5f38feb1bd349c2c20d80f669599cd1e41f362d'
WEIGHT_HASH = '85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324'
RATES = (1, 2, 4, 8, 16, 32)
NAMES = ('blind', 'semantic', 'visible', 'isotropic', 'gap', 'peak', 'fine')
DT = torch.float64
REPORT = {'device': 'cpu', 'torch': str(torch.__version__), 'seed': 17, 'tests': {}}


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check(name, ok, **fields):
    REPORT['tests'][name] = dict(passed=bool(ok), **fields)


def compare(name, actual, expected, atol, rtol=0.):
    a = actual.detach().double()
    b = expected.detach().double()
    diff = (a-b).abs()
    check(name, torch.all(diff <= atol+rtol*b.abs()), atol=atol, rtol=rtol,
          max_abs=diff.max().item(), rms=diff.square().mean().sqrt().item())


def rms(x):
    return x / (x.square().mean(-1, keepdim=True) + 1.e-8).sqrt()


def down(x, d):
    # Last partial bin uses only real samples.
    return torch.stack([b.mean(-1) for b in x.split(d, dim=-1)], -1)


def lift(x, d, n):
    # Linear interpolation at bin centers, constant extension at endpoints.
    pos = ((torch.arange(n, dtype=x.dtype)+.5)/d-.5).clamp(0, x.shape[-1]-1)
    frac = pos-pos.floor()
    return x[..., pos.floor().long()]*(1-frac)+x[..., pos.ceil().long()]*frac


def direct_phase(x, teacher, gram, cap, padding):
    """Independent pairwise computation, including censored slots and teacher-conditioned readout."""
    c, n = x.shape
    p = (n+1)//2
    full = n//2
    if full < 9:
        return x.new_zeros(5, c, n)
    idx = torch.arange(p)[:, None]*2 + torch.arange(-3, 5)
    valid = (idx >= 0) & (idx < n)
    tokens = x[:, idx.clamp(0, n-1)]
    if padding!='zero':
        raise ValueError('Only zero extension preserves the blind halo at endpoints')
    tokens = tokens*valid
    count = min(cap,full)
    keys = torch.tensor([round(i*(full-1)/(count-1)) for i in range(count)])
    keep = (torch.arange(p)[:, None]-keys).abs() >= 4
    if not torch.all(keep.any(1)):
        raise AssertionError('Key set empty after exclusion')
    pairs = down(teacher[:2*full], 2)
    halo = torch.tensor([0,1,2,5,6,7])
    delta = tokens[:, :, None] - tokens[:, None, keys]
    blind = delta[..., halo]
    errors = delta[..., 3:5].square()

    def read(d, penalty=None):
        energy = d/.08
        if penalty is not None:
            energy = energy+penalty
        weights = torch.softmax(-torch.where(keep, energy, torch.inf), -1)
        return (weights[..., None]*errors).sum(-2)

    d = torch.einsum('...i,ij,...j->...', blind, gram[halo][:,halo], blind)
    e = read(d)
    cond = read(d, rms(pairs)[keys])
    visible = read(torch.einsum('...i,ij,...j->...', delta, gram, delta))
    flat = read(blind.square().sum(-1))
    value = torch.stack([e, cond, visible, flat, torch.relu(e-visible)]).reshape(5,c,-1)[...,:n]
    return value / ((value+1.e-8).sqrt()+1.e-4)


def direct(x, teacher, gram, cap, padding):
    n, c = x.shape
    residual = x-x.mean(0, keepdim=True)
    standardized = (residual/torch.sqrt(residual.square().mean(0)+1.e-5)).T
    means, peaks = [], []
    for d in RATES:
        if math.ceil(n/d)<18:
            continue
        phase = direct_phase(down(standardized, d), down(teacher, d), gram, cap, padding)
        unit = rms(phase)
        means.append(lift(unit.mean(1),d,n))
        peaks.append(lift(unit[0].max(0).values,d,n))
    if not means:
        return teacher.new_zeros(7,n)
    return rms(torch.cat([sum(means), sum(peaks)[None], means[0][:1]]))


def load(a):
    sys.path.insert(0, str(a.official/'TSB_AD'/'models'))
    import _mr_trace as mr
    import _mr_trace_weights as loader
    REPORT.update(model_sha256=digest(mr.__file__), weights_sha256=digest(a.checkpoint),
                  slots_sha256=digest(slots.__file__), validation_sha256=digest(__file__))
    if REPORT['model_sha256']!=MODEL_HASH or REPORT['weights_sha256']!=WEIGHT_HASH:
        raise RuntimeError('Unexpected model source or weights')
    model = mr.build_model(loader.load_weights(a.checkpoint)).eval()
    check('19k.frozen', not model.training and not any(p.requires_grad for p in model.parameters()),
          n_params=sum(p.numel() for p in model.parameters()))
    return model


def reference_gram(model):
    # Differentiate the actual 32 -> 256 tokenizer while holding the 24 auxiliary slots fixed.
    token = model.tokenizer
    ref = torch.cat([torch.zeros(8,dtype=DT),torch.ones(16,dtype=DT),torch.zeros(8,dtype=DT)])
    f = lambda z: token(torch.cat([z, ref[8:]]))
    J = torch.autograd.functional.jacobian(f, ref[:8].clone())
    u = torch.eye(8,dtype=DT)*1e-5
    fd = ((token(torch.cat([u,ref[None,8:].expand(8,-1)],1))-
           token(torch.cat([-u,ref[None,8:].expand(8,-1)],1)))/2.e-5).T
    compare('tokenizer.jacobian_vs_central_difference', J, fd, 2.e-9)
    g = J.T@J
    g /= g.trace()/8
    compare('tokenizer.analytic_gram_vs_autograd', slots.metric(model), g, 1.e-12)
    spectrum=torch.linalg.eigvalsh(g)
    check('tokenizer.positive_metric', spectrum.min()>0 and abs(float(g.trace())-8.)<1.e-12,
          eigenvalues=spectrum.tolist(), condition_number=float(spectrum.max()/spectrum.min()))
    return g


def smoke(model):
    observed=[]
    hook=model.tokenizer.register_forward_pre_hook(lambda _,args: observed.append(args[0].clone()))
    with torch.no_grad():
        y=model(torch.zeros(1,48,2))
    hook.remove()
    zero=torch.zeros(32)
    zero[8:24]=1
    compare('19k.actual_visible_zero_reference',observed[0][0,0,0],zero,0.)
    x=torch.randn(65,3)
    with torch.no_grad():
        native=torch.nn.functional.softplus(model(x[None])[0])
        out=slots.outputs(x,native,slots.SlotAttention(model))
    check('19k.small_detector_and_21_scores',y.shape==(1,48) and torch.isfinite(y).all() and
          len(out)==21 and all(z.shape==(65,) and torch.isfinite(z).all() for z in out.values()))
    return x,native


def gradients(model, g, padding):
    cap=11
    m=slots.SlotAttention(model,cap)
    x=torch.randn(45,3,dtype=DT,requires_grad=True)
    t=torch.rand(45,dtype=DT,requires_grad=True)
    z=m(x,t)
    w=torch.randn_like(z)
    zr=direct(x,t,g,cap,padding)
    gx,gt=torch.autograd.grad((z*w).sum(),(x,t))
    rx,rt=torch.autograd.grad((zr*w).sum(),(x,t))
    compare('backward.values_vs_direct',gx,rx,1.e-8,1.e-8)
    compare('backward.teacher_vs_direct',gt,rt,1.e-8,1.e-8)
    check('backward.live_inputs_frozen_weights',gx.norm()>0 and gt.norm()>0
          and all(p.grad is None for p in model.parameters()),
          grad_values_norm=float(gx.norm()),grad_teacher_norm=float(gt.norm()))
    ux=torch.randn_like(x)
    ut=torch.randn_like(t)
    ux/=ux.norm()
    ut/=ut.norm()
    tangent=(gx*ux).sum()+(gt*ut).sum()
    eps=1.e-6
    with torch.no_grad():
        central=((m(x+eps*ux,t+eps*ut)-m(x-eps*ux,t-eps*ut))*w).sum()/(2*eps)
    compare('backward.directional_fd',tangent,central,4.e-5,1.e-5)
    q=torch.randn(2,13,8,dtype=DT,requires_grad=True)
    k=torch.randn(2,7,8,dtype=DT,requires_grad=True)
    metric=g.detach().clone().requires_grad_()
    a=slots.attn(q,k,metric)
    delta=q[:,:,None]-k[:,None,:]
    b=torch.einsum('...i,ij,...j->...',delta,metric,delta)
    compare('distance.forward',a,b,1.e-12)
    r=torch.randn_like(a)
    actual=torch.autograd.grad((a*r).sum(),(q,k,metric))
    ref=torch.autograd.grad((b*r).sum(),(q,k,metric))
    for key,v,u in zip(('queries','keys','metric_symmetric'),actual,ref):
        if key=='metric_symmetric':
            v=(v+v.T)*.5
            u=(u+u.T)*.5
        compare('distance.backward_'+key,v,u,1.e-11)


@torch.no_grad()
def controls(model,g,padding):
    cap=9
    s=slots.SlotAttention(model,cap)
    try:
        slots.SlotAttention(model,8)
    except ValueError:
        check('boundary.cap8_rejected',True)
    else:
        check('boundary.cap8_rejected',False)
    cases=[1,2,7,8,15,16,17,18,19,31,32,33,34,35,36,68,69,70,136,137,138,272,273,274,544,545,546]
    for n in cases:
        x=torch.randn(n,2,dtype=DT)
        t=torch.rand(n,dtype=DT)
        exact=direct(x,t,g,cap,padding)
        y=s(x,t)
        compare(f'boundary.t{n}',y,exact,3.e-7,3.e-8)
        if n==69:
            out=slots.outputs(x,t,s)
            for k,v in zip(NAMES,exact):
                compare('output.'+k,out[k],v,3.e-7)
                compare('output.'+k+'+',out[k+'+'],v+rms(t),3.e-7)
                compare('output.'+k+'*',out[k+'*'],(v+1)*(1+rms(t)),2.e-6)
    for n,c in ((79,1),(36,33),(769,35)):
        x=torch.randn(n,c,dtype=DT)
        t=torch.rand(n,dtype=DT)
        perm=torch.randperm(c)
        a=s(x,t)
        b=s(x[:,perm],t)
        compare(f'permutation.t{n}.c{c}',a,b,1.e-9,2.e-8)
        compare(f'permutation.peak.t{n}.c{c}',a[5],b[5],1.e-9,2.e-8)
        if c==33:
            compare('cross_chunk_max_vs_direct',a,direct(x,t,g,cap,padding),3.e-7)
    n=37
    v=torch.randn(2,n,dtype=DT)*.3
    t=torch.rand(n,dtype=DT)
    compare('phase.small',s.phase(v,t,g),direct_phase(v,t,g,cap,padding),1.e-8)
    # Censoring is tested on phase inputs, not through layer normalization.
    for index in (0,14,n-1):
        a=v.clone()
        b=v.clone()
        b[:,index]+=.27
        c=v.clone()
        c[:,index]-=.27
        # For fixed attention, the squared residual has exactly unit quadratic coefficient.
        def err(x):
            z=s.phase(x,t,g)[0,:,index]
            return z.square()+.0002*z
        compare(f'blind.fixed_weights_t{index}',err(b)+err(c)-2*err(a),
                torch.full((2,),2*.27**2,dtype=DT),1.e-8)
    # At 771 points there are 386 queries but only 385 complete pairs and 384 retained keys.
    long_x=torch.randn(771,1,dtype=DT)
    long_t=torch.rand(771,dtype=DT)
    compare('default.cap384_direct', slots.SlotAttention(model)(long_x,long_t),
            direct(long_x,long_t,g,384,padding),3.e-7)


@torch.no_grad()
def precision(model,g,padding,small):
    model.float()
    m=slots.SlotAttention(model)
    compare('tokenizer.fp32_gram',slots.metric(model),g,3.e-6)
    x,t=small
    compare('19k.real_teacher_vs_direct_fp64',m(x,t),direct(x.double(),t.double(),g,384,padding),.002)
    n=257
    j=torch.arange(n)
    for label,v in [('constant',torch.ones(n)),('periodic_binary',(j%7==2).float()),
                    ('sinusoid',torch.cos(j*.25)),('random',torch.randn(n))]:
        x=v[:,None]
        t=torch.rand(n)
        pred=m(x,t)
        ref=direct(x.double(),t.double(),g,384,padding)
        err=(pred.double()-ref).abs()
        check('fp32.'+label,torch.all(err<.002),atol=.002,
              max_by_branch=dict(zip(NAMES,err.amax(-1).tolist())),rms_by_branch=dict(zip(NAMES,err.square().mean(-1).sqrt().tolist())))
    x=torch.randn(81,43)
    t=torch.rand(81)
    compare('fp32.channel_permutation',m(x,t),m(x[:,torch.randperm(43)],t),1.e-5)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    args=p.parse_args()
    REPORT['reference_padding']='zero'
    torch.set_num_threads(1)
    torch.manual_seed(17)
    model=load(args)
    small=smoke(model)
    model.double()
    g=reference_gram(model)
    gradients(model,g,'zero')
    controls(model,g,'zero')
    precision(model,g,'zero',small)
    bad=[k for k,v in REPORT['tests'].items() if not v['passed']]
    REPORT.update(passed=len(REPORT['tests'])-len(bad),failed=bad)
    if digest(slots.__file__)!=REPORT['slots_sha256']:
        raise RuntimeError('slots.py changed during validation, run again')
    (HERE.parent/'outputs').mkdir(exist_ok=True)
    (HERE.parent/'outputs/checks.json').write_text(json.dumps(REPORT,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print('passed',REPORT['passed'],'failures',len(bad))
    for k in bad:
        print(k,REPORT['tests'][k])
    return bool(bad)

if __name__=='__main__':
    sys.exit(main())
