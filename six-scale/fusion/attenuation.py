"""Event-level screening: orthogonal block projection of observed contrasts.
pass identical --data, --u, --m arguments to diagnose.py and this script.
"""
from diagnose import (ROOT, D, load, alarm, restore, calibrated, group, sha,
                      np, pd, Path, ProcessPoolExecutor, argparse, json)

def retention(residual,starts,lengths):
    # Mean fraction of energy left across nonconstant channels when comparing
    # a signal to its event-replaced counterpart. Outside-event residual is 0.
    total=(residual**2).sum(0)
    valid=total>0
    if not valid.any():
        return np.nan
    sums=np.add.reduceat(residual,starts,axis=0)
    energy=np.sum((sums*sums)/lengths[:,None],axis=0)
    value=np.mean(energy[valid]/total[valid])
    assert 0<=value<=1+1e-8
    return value

def one_file(arg):
    row,data,u,m=arg
    y,raw=load(row,data,u,m)
    n=len(y)
    x=pd.read_csv(data/('TSB-AD-'+row['task'])/row['file'],dtype=np.float32).dropna().to_numpy()
    assert len(x)==n and np.array_equal(y,x[:,-1])
    x=x[:,:-1]
    cuts=np.flatnonzero(np.diff(y.astype('i1'),prepend=0,append=0))
    a,b=cuts[::2],cuts[1::2]
    z=np.stack([restore(t,d,n) for d,t in zip(D,raw)])
    mode,cal=calibrated(raw,z)
    def cov(v):
        neg=v[~y]
        # Equivalent to diagnose.alarm with interpolation at the boundary.
        k=len(neg)-1-int(.05*len(neg))
        q=np.partition(neg,k)[k]
        mass=(.05*len(neg)-(neg>q).sum())/(neg==q).sum()
        pred=(v>q)+np.clip(mass,0.,1.)*(v==q)
        c=np.r_[0.,pred.cumsum()]
        return (c[b]-c[a])/(b-a)
    base=cov(raw[0])
    fused=cov(cal)
    pre=[cov(np.repeat(v,d)[:n]) for d,v in zip(D,raw)]
    post=[cov(v) for v in z]
    for_file=[]
    for i,(l,r) in enumerate(zip(a,b)):
        length=r-l
        ok=l>0 and r<n
        out=dict(file=row['file'],task=row['task'],start=l,stop=r,duration=group(length),
                 has_two_ends=int(ok),before=base[i],after=fused[i])
        if ok:
            left=x[l-1].astype('d')
            right=x[r].astype('d')
            hold=x[l:r]-left
            diff=hold-(right-left)*((np.arange(length)+1)/(length+1))[:,None]
        for j,d in enumerate(D[1:],1):
            # Aligned original time bins, partial cells at the right edge.
            grid=np.arange(l//d*d,r,d)
            starts=np.maximum(grid-l,0)
            lengths=np.minimum(d,n-grid)
            count=np.diff(np.r_[starts,length])
            rect=np.sum(count**2/lengths)/length
            out['rect_'+str(d)]=rect
            out['linear_'+str(d)]=retention(diff,starts,lengths) if ok else np.nan
            out['hold_'+str(d)]=retention(hold,starts,lengths) if ok else np.nan
            out['pre_'+str(d)]=pre[j][i]
            out['post_'+str(d)]=post[j][i]
        for_file.append(out)
    return for_file

def summarize(df):
    result=[]
    for (task,duration),g in df.groupby(['task','duration']):
        for d in D[1:]:
            cols=['before','after']+[k+'_'+str(d) for k in ('rect','linear','hold','pre','post')]
            fg=g.groupby('file')[cols].mean()
            rec=dict(task=task,duration=duration,d=d,files=len(fg),events=len(g),
                     linear_events=g[cols[3]].count(),linear_files=fg[cols[3]].count(),
                     hold_events=g[cols[4]].count(),hold_files=fg[cols[4]].count())
            result.append({**rec,**dict(zip(('one','six_cal','rect','linear','hold','native','max12'),fg.mean().tolist()))})
    return pd.DataFrame(result)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','u','m'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--manifest',default=ROOT/'manifest.json',type=Path)
    p.add_argument('--output',default=ROOT,type=Path)
    p.add_argument('--jobs',default=2,type=int)
    args=p.parse_args()
    rows=json.loads(args.manifest.read_bytes())
    args.output.mkdir(parents=True,exist_ok=True)
    events=[]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i,part in enumerate(pool.map(one_file,[(r,args.data,args.u,args.m) for r in rows])):
            events.extend(part)
            if i%50==0:
                print(i+1,len(rows),len(events),flush=True)
    df=pd.DataFrame(events)
    df.to_csv(args.output/'events.csv.gz',index=False,float_format='%.12g',compression={'method':'gzip','mtime':0})
    summarize(df).to_csv(args.output/'by-event.csv',index=False,float_format='%.9f')
