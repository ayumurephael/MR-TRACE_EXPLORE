"""Two single-event stress cases. Rank-exact VUS adapts the official 250-rank integration, as a sensitivity check only."""
from diagnose import D, ROOT, np, pd, json, Path, argparse, load, restore, sp, calibrated, rank_stats
import sys, importlib.util

def grades(y,s,width):
    """For one event, existence is 1 whenever TP>0. Every unique score is a full tie group."""
    n=len(y)
    pos=np.flatnonzero(y)
    assert len(pos)==pos[-1]-pos[0]+1
    order=np.argsort(-s,kind='stable')
    score=s[order]
    hits=np.cumsum(y[order])
    dist=np.maximum(0,np.maximum(pos[0]-order,order-pos[-1]))
    exact=np.flatnonzero(np.r_[score[1:]!=score[:-1], True])
    grid=np.linspace(0,n-1,250).astype(int)
    grid=exact[np.searchsorted(exact,grid)]
    points=np.arange(1,n+1)
    values=np.zeros(2)
    for w in range(width+1):
        extra=np.zeros(n)
        if w>1:
            mask=(dist>0)&(dist<=w//2)
            extra[mask]=np.sqrt(1.-dist[mask]/w)
            extra=np.cumsum(extra)
        precision=(hits+extra)/points
        recall=np.minimum(1.,(hits+extra)/(len(pos)+.5*extra))
        for j,idx in enumerate((grid,exact)):
            values[j]+=np.sum(np.diff(recall[idx],prepend=0.)*precision[idx])
    return values/(width+1)

def investigate(row,args,support,grade_many):
    y,raw=load(row,args.data,args.u,None)
    n=len(y)
    pos=np.flatnonzero(y)
    series=pd.read_csv(args.data/'TSB-AD-U'/row['file'],dtype=np.float32).dropna()
    x=series.to_numpy()[:,:-1]
    cells=np.stack([np.repeat(x,d)[:n] for x,d in zip(raw,D)])
    z=np.stack([restore(x,d,n) for d,x in zip(D,raw)])
    mode,cal=calibrated(raw,z)
    assert mode=='std'
    mix=sp(z)
    sd=z.std(1)
    scaled=sp(z/np.maximum(1.,sd/max(float(np.median(sd)),1e-10))[:,None])
    weights=np.ones_like(scaled)
    # Stable argsort gives weights for one exact decomposition, even under ties.
    idx=np.argsort(scaled,axis=0,kind='stable')
    for j in [0,-1]:
        weights[idx[j],np.arange(n)]=.5
    term=scaled*weights/5.
    assert np.allclose(cal,term.sum(0))
    methods={'one':raw[0],'six_bins':sp(cells).mean(0),'six_max12':mix.mean(0),
             'six_std_only':scaled.mean(0),'six_cal':cal}
    if support:
        methods.update({'one_sp_sup6':support(x,sp(raw[0])),'cal_sup6':support(x,cal)})
    for j,d in enumerate(D[1:],1):
        methods['native_'+str(d)]=cells[j]
        methods['max12_'+str(d)]=z[j]
        methods['upto_'+str(d)]=mix[:j+1].mean(0)
        methods['omit_'+str(d)]=np.delete(mix,j,axis=0).mean(0)
        ablate=mix.copy()
        ablate[j]=sp(cells[j])
        methods['undo_max_'+str(d)]=ablate.mean(0)
    reference=grade_many(y,methods,row['period'])
    rows=[]
    for key,s in methods.items():
        score250,scoreexact=grades(y,s,row['period'])
        assert abs(score250-reference[key])<1e-10
        tp=pos[np.argmax(s[pos])]
        fp=np.flatnonzero(~y)[np.argmax(s[~y])]
        outrank=s>s[tp]
        tied=s==s[tp]
        dist=np.maximum(0,np.maximum(pos[0]-np.arange(n),np.arange(n)-pos[-1]))
        v=dict(file=row['file'],variant=key,event_start=pos[0],event_stop=pos[-1]+1,
               vus_pr_250=score250,vus_pr_exhaustive=scoreexact,point_ap=rank_stats(y,s)[0],
               tp_idx=tp,fp_idx=fp,fp_distance=dist[fp],tp_score=s[tp],fp_score=s[fp],
               best_pos_rank=1+np.sum(outrank),ties_at_best_pos=tied.sum(),
               ties_at_max=np.sum(s==s.max()),higher_neg_outside_radius=np.sum(outrank & (dist>row['period']//2)),
               first_250_count=np.sum(s>=tp_threshold(s,s[tp])),normal_before=np.sum(outrank & (np.arange(n)<pos[0])),
               normal_after=np.sum(outrank & (np.arange(n)>pos[-1])))
        neg=np.sort(s[~y])
        upper=len(neg)-np.searchsorted(neg,s[pos],side='right')
        v.update(median_normal_higher=float(np.median(upper)), rate_top5pct=float(np.mean(upper<=.05*len(neg))))
        for d in D:
            v['contribution_gap_'+str(d)]=np.nan
        if key in ('six_cal','six_max12','six_bins'):
            comp={'six_cal':term,'six_max12':mix/6.,'six_bins':sp(cells)/6.}[key]
            for j,d in enumerate(D):
                v['contribution_gap_'+str(d)]=comp[j,tp]-comp[j,fp]
            assert abs((comp[:,tp]-comp[:,fp]).sum()-(s[tp]-s[fp]))<1e-10
        rows.append(v)
    return rows

def tp_threshold(s,value):
    sorted_scores=np.sort(-s)
    grid=sorted_scores[np.linspace(0,len(s)-1,250).astype(int)]
    return -grid[np.searchsorted(grid,-value)]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','u'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--core',type=Path,default=ROOT.parent/'core')
    p.add_argument('--support',type=Path,help='Optional release _mr_trace_support.py adds two CPU support diagnostics')
    p.add_argument('--output',type=Path,default=ROOT/'extremes.csv')
    args=p.parse_args()
    sys.path.insert(0,str(args.core))
    from vusgrid import grade_many
    support=None
    if args.support:
        spec=importlib.util.spec_from_file_location('support',args.support)
        lib=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lib)
        support=lib.support_scores
    rows=[]
    for row in json.loads((ROOT/'manifest.json').read_bytes()):
        if row['task']=='U' and row['file'].startswith(('806_YAHOO_','140_MSL_')):
            rows.extend(investigate(row,args,support,grade_many))
    assert len(rows)==(64 if support else 60)
    frame=pd.DataFrame(rows)
    frame.to_csv(args.output,index=False,float_format='%.12g')
    print(frame[frame.variant.isin(['one','six_bins','six_max12','six_cal','cal_sup6'])].iloc[:,:18].to_string(index=False))
if __name__=='__main__':
    main()
