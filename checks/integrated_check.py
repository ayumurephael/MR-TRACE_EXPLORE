"""Offline CPU verification. Only synthetic inputs and the real 19k model are used."""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
import torch
from model import integrated as it
from experiments import transport
from model import slots

HERE=Path(__file__).resolve().parent
RUNS=HERE.parents[1]
R={'device':'cpu','seed':17,'torch':str(torch.__version__),'numpy':np.__version__,'tests':{}}

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def check(k,ok,**kw):
    R['tests'][k]={'passed':bool(ok),**kw}

def diff(k,a,b,atol=1e-12,rtol=0.):
    if not isinstance(b,torch.Tensor):
        b=torch.as_tensor(b.copy() if isinstance(b,np.ndarray) else b)
    a,b=a.detach().double(),b.detach().double()
    assert a.shape==b.shape
    e=(a-b).abs()
    check(k,torch.all(e<=atol+rtol*b.abs()),atol=atol,rtol=rtol,max_abs=float(e.max()),
          rms=float(e.square().mean().sqrt()))

def primitive_checks(det):
    for n in (1,2,3,5,8,29,513,2048):
        a=torch.randn(2,n,3)
        a[:,:,1]=3.
        a[:,:,2]*=5.e-4
        diff(f'normalize.n{n}',it.normalize(a),det.normalize_windows(a.numpy()),0.)
    for d in it.RATES:
        worst=0.
        for n in sorted(set((1,d,d+1,2*d-1,12*d,13*d+1,17*d+3,4357))):
            starts=np.arange(0,n,d)
            centers=(starts+np.minimum(starts+d,n)-1)*.5
            z=torch.randn(len(starts),dtype=torch.float64,requires_grad=True)
            actual=it.restore(z,n,d)
            expected=det._restore(z.detach().numpy(),centers,n,d)
            worst=max(worst,float((actual.detach()-torch.from_numpy(expected)).abs().max()))
            # Maxima of distinct logits must receive exactly the count of their selected timestamps.
            grad,=torch.autograd.grad(actual.sum(),z)
            _,counts=np.unique(expected,return_counts=True)
            assert np.array_equal(np.sort(grad[grad>0].numpy()),np.sort(counts))
        check(f'12d.rate{d}',worst==0.,max_abs=worst)
    for n,mu,branch in [(1,-2.,'short'),(16383,1.,'below'),(16384,-4.,'sd'),
                        (16387,2.,'one'),(32767,2.,'multiple'),(32775,800.,'extreme')]:
        z=(torch.randn(6,n,dtype=torch.float64)+mu).requires_grad_()
        a=it.calibrate(z)
        b=det._fuse(z.detach().numpy())
        diff('calibrate.'+branch,a,b,3.e-12)
        probe=torch.randn_like(a)
        grad,=torch.autograd.grad(a@probe,z)
        check('calibration_grad.'+branch,grad.isfinite().all() and grad.norm()>0)
        if branch in ('sd','one','multiple'):
            direction=torch.randn_like(z)
            eps=1.e-6
            x=z.detach().numpy()
            u=direction.numpy()
            external=(det._fuse(x+eps*u)-det._fuse(x-eps*u))@probe.numpy()/(2*eps)
            diff('calibration_external_fd.'+branch,(grad*direction).sum(),external,2.e-5,1.e-6)
    assert it.windows(2593)==(2048,[0,512,545])
    check('windows',it.windows(2048)==(2048,[0]) and it.windows(2049)==(2048,[0,1])
          and it.windows(2560)==(2048,[0,512]),tail_2593=it.windows(2593)[1])

def bridge_tests(model):
    original=transport.Bridge(model.backbone)
    for n,c in [(17,1),(18,2),(45,3),(137,33),(771,2)]:
        x=torch.randn(n,c,requires_grad=True)
        teacher=torch.rand(n,requires_grad=True)
        target=original(x,teacher)['block_support' if n>=18 else 'native']
        value=model.readout(x,teacher)
        diff(f'bridge.n{n}.values',value,target,5.e-6)
        weight=torch.randn(n)
        gs=torch.autograd.grad(target@weight,(x,teacher),allow_unused=True)
        vs=torch.autograd.grad(value@weight,(x,teacher),allow_unused=True)
        for label,u,v in zip(('x','teacher'),gs,vs):
            if u is None:
                check(f'bridge.n{n}.{label}_unused',v is None)
            else:
                diff(f'bridge.n{n}.grad_{label}',v,u,2.e-4,1.e-4)

def pipeline(model,det,weights):
    published=det._Reader('cpu',str(weights))
    bridge=transport.Bridge(model.backbone)
    R['shapes']=[]
    # An odd remainder at 2593 hits full windows, stride 512 and a shifted tail.
    for n,c in [(1,1),(17,2),(67,3),(2593,1)]:
        x=torch.randn(n,c)
        if c==3:
            x[:,1]=0
            x[2::11,1]=3
        baseline=published.score(x.numpy())
        with torch.no_grad():
            score,native=model(x,True)
            teacher=torch.from_numpy(baseline).float()
            reference=bridge(x,teacher)['block_support' if n>=18 else 'native']
        diff(f'pipeline.n{n}.native',native,baseline,2.e-7,1.e-6)
        diff(f'pipeline.n{n}.readout',score,reference,5.e-5,2.e-5)
        R['shapes'].append([n,c])

    # Two separate graphs: integrated output versus original full Bridge with the
    # differentiable native teacher. The released NumPy wrapper itself has no autograd.
    x=torch.randn(71,3,requires_grad=True)
    w=torch.randn(71)
    result,native=model(x,True)
    a,=torch.autograd.grad(result@w,x)
    teacher=model.native(x).float()
    target=bridge(x,teacher)['block_support']
    b,=torch.autograd.grad(target@w,x)
    diff('composite.gradient_vs_original_bridge',a,b,5.e-4,1.e-4)
    check('composite.live_and_frozen',a.isfinite().all() and a.norm()>0
          and not any(p.grad is not None or p.requires_grad for p in model.backbone.parameters()),
          input_gradient_norm=float(a.norm()))
    # Exercise torch stitching with overlapping windows and a simple analytic backbone.
    class Probe(torch.nn.Module):
        def forward(self,u):
            return u[:,:,0]*.75+u[:,:,1]*.25
    alt=it.Integrated(Probe(),readout=lambda values,base:base)
    x=torch.randn(2593,2,requires_grad=True)
    out=alt._view(x)
    v=torch.randn_like(out)
    grad,=torch.autograd.grad(out@v,x)
    check('overlap_add.gradient',grad.isfinite().all() and grad.norm()>0)
    with torch.no_grad():
        ref=alt(x)
        diff('pluggable.readout',ref,alt.native(x).float(),0.)

def tokenizer_gradients(a):
    # No optimizer is constructed. Fixed teachers isolate the metric branch.
    m=it.load(a.official,a.checkpoint,trainable_tokenizer=True)
    params=dict(m.backbone.tokenizer.named_parameters())
    check('tokenizer.only',all(p.requires_grad==k.startswith('backbone.tokenizer.')
                              for k,p in m.named_parameters()),
          trainable=sum(p.numel() for p in m.parameters() if p.requires_grad))
    x=torch.randn(51,2)
    probe=torch.randn(51)
    original=transport.Bridge(m.backbone)
    def collect(z):
        gradients=torch.autograd.grad(z@probe,list(params.values()),allow_unused=True)
        return {k:g for k,g in zip(params,gradients) if g is not None}
    # q=0 suppresses the branch exactly. Then pick a supported, detached synthetic
    # teacher by using one of the reference block energy trajectories.
    zero=collect(m.readout(x,torch.zeros(51)))
    check('tokenizer.zero_support',bool(zero) and all(g.abs().max()==0 for g in zero.values()))
    with torch.no_grad():
        z=torch.nn.functional.layer_norm(x.T,(51,))
        native=original.relations(z,slots.metric(m.backbone))[1,0]
    actual=collect(m.readout(x,native))
    ref=collect(original(x,native)['block_support'])
    expected={'skip.weight','hidden.weight','hidden.bias','correction.weight'}
    check('tokenizer.isolated_metric',set(actual)==set(ref)==expected and
          all(g.isfinite().all() and g.norm()>0 for g in actual.values()),
          norms={k:float(v.norm()) for k,v in actual.items()})
    for name,g in actual.items():
        diff('tokenizer.metric_vjp.'+name,g,ref[name],2.e-4,1.e-4)
    full=collect(m(x))
    check('tokenizer.whole_pipeline',set(full)==set(params) and
          all(g.isfinite().all() and g.norm()>0 for g in full.values()),
          norms={k:float(v.norm()) for k,v in full.items()})

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--official',type=Path,required=True)
    ap.add_argument('--checkpoint',type=Path,required=True)
    a=ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(17)
    sys.path.insert(0,str(a.official.resolve()))
    from TSB_AD.models import MR_TRACE as det
    model=it.load(a.official,a.checkpoint)
    R['sha256']={Path(k).name:sha(k) for k in [it.__file__,__file__,det.__file__,
        a.official/'TSB_AD/models/_mr_trace.py',a.checkpoint,transport.__file__,slots.__file__]}
    primitive_checks(det)
    bridge_tests(model)
    pipeline(model,det,a.checkpoint)
    tokenizer_gradients(a)
    failed=[k for k,v in R['tests'].items() if not v['passed']]
    R.update(failed=failed,passed=len(R['tests'])-len(failed))
    (HERE.parent/'outputs').mkdir(exist_ok=True)
    (HERE.parent/'outputs/integrated_checks.json').write_text(json.dumps(R,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print('passed',R['passed'],'failed',failed)
    for k in failed: print(k,R['tests'][k])
    return bool(failed)

if __name__=='__main__':
    sys.exit(main())
