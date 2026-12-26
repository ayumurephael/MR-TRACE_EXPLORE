"""Offline MR-TRACE(ZS) 19k and a pluggable block-support readout, entirely in torch.

Input [T,C], optional [T] for one channel. No labels, score files, or external bank.
The frozen detector implementation and checkpoint must already be on disk.
"""
from pathlib import Path
import hashlib
import importlib.util
import sys
import torch
from torch import nn
import torch.nn.functional as F

if __package__:
    from .slots import metric, unit, attn
else:
    from slots import metric, unit, attn

RATES = (1, 2, 4, 8, 16, 32)
WINDOW = 2048
STRIDE = 512
SOURCE_SHA = 'a99e29d9105d351f285fafc3c5f38feb1bd349c2c20d80f669599cd1e41f362d'
CHECKPOINT_SHA = '85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324'


def windows(n):
    """Cover [0,n) once or more, with the last full window ending at n."""
    width = min(n, WINDOW)
    starts = list(range(0, n-width+1, STRIDE))
    if starts[-1] != n-width:
        starts.append(n-width)
    return width, starts


def pool(x, d):
    if d == 1:
        return x
    n, c = x.shape
    z = F.pad(x.double(), (0,0,0,(-n)%d)).reshape(-1,d,c)
    count = (n-torch.arange(0,n,d,device=x.device)).clamp_max(d)
    return (z.sum(1)/count[:,None]).float()


def normalize(x):
    """Match NumPy linear quartiles in FP64, then release normalization in FP32."""
    # x: [batch, local time, channels]
    ordered = x.sort(1).values
    def quantile(k):
        i, frac = divmod((x.size(1)-1)*k,4)
        a = ordered[:,i:i+1]
        if not frac:
            return a.double()
        b = ordered[:,i+1:i+2]
        # NumPy computes the difference in the array dtype before FP64 interpolation.
        delta = (b-a).double()
        return (a.double()+delta*.25 if frac==1 else b.double()-delta*((4-frac)*.25))
    low, med, high = [quantile(k) for k in (1,2,3)]
    span = high-low
    scale = torch.where(span>=1e-3, (span/1.349).clamp_min(1e-3), 1.).float()
    return ((x-med.float())/scale).clamp(-30,30).contiguous()


def restore(z,n,d):
    """A bin j contributes at integer t if c_j - 6d <= t < c_j + 6d.

    Twice-center integer coordinates handle the shorter final bin, including
    half-integral centers. A 12d interval can include at most 13 bin centers.
    """
    if d == 1:
        return z
    a = torch.arange(0,n,d,device=z.device)
    center2 = a + (a+d).clamp_max(n) - 1
    edges = (center2+1)//2
    cuts = torch.cat((a.new_tensor([0,n]),edges-6*d,edges+6*d)).clamp(0,n).unique(sorted=True)
    left = torch.searchsorted(center2,2*cuts[:-1]-12*d,right=True)
    right = torch.searchsorted(center2,2*cuts[:-1]+12*d,right=True)
    j = left[:,None] + torch.arange(13,device=z.device)
    y = z[j.clamp_max(z.numel()-1)].masked_fill(j>=right[:,None],-torch.inf).amax(1)
    return torch.repeat_interleave(y,cuts.diff(),output_size=n)


def _median(x):
    v = x.sort(dim=0).values
    return (v[(len(v)-1)//2]+v[len(v)//2])*.5


def calibrate(aligned):
    """Original MR-TRACE(ZS) per-trace decision, without reference metadata."""
    z = aligned.double()
    n = z.size(1)
    valid = sum((n+d-1)//d>=8*WINDOW for d in RATES)
    softplus = lambda a: torch.logaddexp(a,torch.zeros_like(a))
    if valid:
        stats = []
        # tensor_split matches numpy.array_split, including the remainder.
        for part in z[:valid].tensor_split(8,dim=1):
            peak = part.amax(1)
            shift = torch.where(peak.abs()>=300,peak,0.)
            u = (part-shift[:,None]).exp()
            stats.append(torch.stack([peak,shift+u.mean(1).log(),2*shift+u.square().mean(1).log()],1))
        peak, log_mean, log_second = _median(torch.stack(stats)).unbind(1)
        # Deliberately discrete release decision. Only the selected branch contributes derivatives.
        if (log_mean.max()>700) or (log_mean.exp().mean()>1.):
            discount = (-(z[:valid]-peak[:,None]).relu()).exp()
            corrected = z[:valid]-peak[:,None].relu()-softplus(log_second)[:,None]*discount
            return softplus(torch.cat([corrected,z[valid:]],dim=0)).mean(0)
    sd = z.std(1,correction=0)
    divisor = (sd/_median(sd).clamp_min(1.e-10)).clamp_min(1.)
    scores = softplus(z/divisor[:,None]).sort(0).values
    return (scores[1:-1].sum(0)+.5*(scores[0]+scores[-1]))/5.


def _center(x):
    return unit(x-x.mean(-1,keepdim=True))


class BlockSupport(nn.Module):
    """Just transport.Bridge(...)(x, native)['block_support'] for n>=18."""
    def __init__(self, model, cap=384):
        super().__init__()
        if cap<9:
            raise ValueError('cap must be at least nine')
        self.cap = cap
        # The parent already owns the backbone. Avoid duplicate registrations and
        # state_dict keys. Always evaluate the Jacobian from the current parameters.
        object.__setattr__(self,'_metric_source',model)

    def relation(self,x,gram):
        c,t = x.shape
        v = F.pad(x,(3,3+t%2)).unfold(-1,8,2)
        indices = torch.linspace(0,t//2-1,min(self.cap,t//2),device=x.device).round().long()
        k = v[:,indices]
        energies = []
        step = max(1,12288//c)
        for j in range(0,v.size(1),step):
            q = v[:,j:j+step]
            ids = torch.arange(j,j+q.size(1),device=x.device)
            invalid = (ids[:,None]-indices).abs()<4
            cost = attn(q,k,gram)
            a = (-cost/.08).masked_fill(invalid,-torch.inf).softmax(-1)
            energies.append((a*cost).sum(-1)/8)
        e = torch.cat(energies,1).repeat_interleave(2,dim=1)[:,:t]
        return e/((e+1.e-8).sqrt()+1.e-4)

    def forward(self,values,native):
        t,c = values.shape
        if t<18:
            return native
        gram = metric(self._metric_source)
        x = F.layer_norm(values.T,(t,))
        rows = []
        for d in RATES:
            if (t+d-1)//d<18:
                break
            u = F.avg_pool1d(x[None],d,d,ceil_mode=True)[0]
            e = unit(torch.cat([self.relation(chunk,gram) for chunk in u.split(32)],0))
            if d!=1:
                e = F.interpolate(e[None],scale_factor=d,mode='linear',align_corners=False)[0,:,:t]
            rows.append(e)
        h = _center(torch.cat(rows,0))
        y = _center(native)
        q = h@y/t
        return y+q.relu()@h/c


class Integrated(nn.Module):
    """Torch input -> frozen backbone -> aligned logits -> native score -> user readout."""
    def __init__(self,model,readout=None,trainable_tokenizer=False):
        super().__init__()
        self.backbone = model.requires_grad_(False).eval()
        if trainable_tokenizer:
            self.backbone.tokenizer.requires_grad_(True)
        self.readout = BlockSupport(model) if readout is None else readout

    @staticmethod
    def _input(x):
        if x.ndim==1:
            x=x[:,None]
        if x.ndim!=2 or min(x.shape)<1 or not torch.isfinite(x).all():
            raise ValueError('Expected finite [T,C] or univariate [T]')
        return x.float()

    def _view(self,x):
        n = len(x)
        width,starts = windows(n)
        total = x.new_zeros(n,dtype=torch.float64)
        count = x.new_zeros(n,dtype=torch.int32)
        # Keep the notebook and benchmark independent of available memory.
        # Single-window calls preserve the reference CPU order and bound inference memory.
        bf16 = x.is_cuda and torch.cuda.get_device_capability(x.device)[0]>=8
        for i in starts:
            v = normalize(x[None,i:i+width])
            with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=bf16,cache_enabled=False):
                logits = self.backbone(v)
            total[i:i+width] += logits[0].float().double()
            count[i:i+width] += 1
        return total/count

    def aligned(self,values):
        x = self._input(values)
        return torch.stack([restore(self._view(pool(x,d)),len(x),d) for d in RATES])

    def native(self,values):
        return calibrate(self.aligned(values))

    def forward(self,values,return_native=False):
        x = self._input(values)
        native = self.native(x)
        # Bridge was evaluated with an FP32 teacher. Preserve FP64 for baseline reporting.
        result = self.readout(x,native.float())
        return (result,native) if return_native else result


def _check(path,expected):
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
            raise ValueError(f'Unexpected SHA-256 for {path.name}')


def load(official,checkpoint,device='cpu',readout=None,trainable_tokenizer=False):
    """Use the release detector class without importing its NumPy score wrapper.

    trainable_tokenizer=True enables gradients through both the detector path
    and the Jacobian metric. It performs no updates. The evaluation default is frozen.
    """
    source = Path(official)/'TSB_AD/models/_mr_trace.py'
    checkpoint = Path(checkpoint)
    _check(source,SOURCE_SHA)
    _check(checkpoint,CHECKPOINT_SHA)
    spec = importlib.util.spec_from_file_location('_mr_trace_torch_reference',source)
    module = importlib.util.module_from_spec(spec)
    # Use a private module instance, leaving imported benchmark modules untouched.
    # Its optional inference-only Triton reductions do not implement backward.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name,None)
    module.triton = None
    detector = module.build_model(torch.load(checkpoint,map_location='cpu',weights_only=True))
    return Integrated(detector,readout,trainable_tokenizer).eval().to(device)
