"""Complete the 2 x 2 normalization factorial and attach post hoc window geometry."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from summarize import HERE, BANDS, EDGES, groups, summary, factor_contrasts

def analyze(a):
    p=a.out
    p.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(a.results)
    base=pd.read_csv(HERE/'manifest.csv')
    geo=pd.read_csv(HERE/'occupancy.csv')
    pilot=pd.read_csv(a.factor)
    extra=pd.read_csv(a.extended)
    assert not set(pilot.file)&set(extra.file)
    assert len(pilot)==75 and len(base)==350
    norms=pd.concat([pilot[extra.columns],extra],ignore_index=True)
    if not a.partial:
        assert set(raw.file)==set(norms.file)==set(geo.file)==set(base.file)
    norm=base.merge(geo,on='file',validate='1:1').merge(norms,on='file',validate='1:1').merge(raw,on='file',validate='1:1')
    norm['band']=pd.cut(norm.duration,EDGES,labels=BANDS)
    for m in ['mr','tr']:
        norm[m+'_global_z']=norm[m+'_z_overlap']
        norm[m+'_local_iqr']=norm[m+'_r_overlap']
    keep=['file','source','n','band','overlap_majority']+[m+'_'+k for k in ['local_z','global_z','local_iqr','global_iqr'] for m in ['mr','tr']]
    assert norm[keep].notna().all().all()
    norm[keep].to_csv(p/'normalization.csv',index=False)
    def grouped(x):
        yield from groups(x)
        majority=x.overlap_majority>0
        yield 'any_half',x[majority]
        yield 'never_half',x[~majority]
        yield 'new_any_half',x[majority&~x.file.isin(pilot.file)]
        yield 'new_never_half',x[~majority&~x.file.isin(pilot.file)]
        yield 'any_fully_abnormal',x[x.overlap_without_normal>0]
        yield 'half_none_fully_abnormal',x[majority&(x.overlap_without_normal==0)]
        yield 'gt2048_never_half',x[~majority&(x.n>2048)]
        yield 'gt2048_any_half',x[majority&(x.n>2048)]
    def contrasts():
        yield from factor_contrasts()
        yield 'native','tr_native','mr_native'
        for m in ('mr','tr'):
            for norm_tag in ('z','r'):
                key=m+'_'+norm_tag
                yield key+'_long_minus_overlap',key+'_long',key+'_overlap'
    out=pd.DataFrame(row for name,g in grouped(norm) if len(g) for row in summary(name,g,contrasts()))
    out.to_csv(p/'normalization_pairs.csv',index=False,float_format='%.9f')
    cols=['group','contrast','n','sources','left_mean','right_mean','delta','cluster_ci025','cluster_ci975']
    select=out.group.isin(['all','any_half','never_half','new_any_half','new_never_half'])&out.contrast.str.contains('mr_(?:z|iqr)_global_minus_local|tr_z_global_minus_local',regex=True)
    print(out[select][cols].round(3).to_string(index=False))
    # Source-specific paired changes. Report only sources represented in each stratum.
    per=[]
    for (s,has),g in norm.groupby([norm.source,norm.overlap_majority>0]):
        row=dict(source=s,any_half=has,n=len(g))
        for m in ['mr','tr']:
            for k in ['z','iqr']:
                row[m+'_'+k+'_global_minus_local']=100*(g[m+'_global_'+k]-g[m+'_local_'+k]).mean()
        per.append(row)
    pd.DataFrame(per).to_csv(p/'normalization_by_source.csv',index=False,float_format='%.9f')
    # A counterexample where the global/local intervention must do nothing: files <= W.
    equal=norm[norm.n<=2048]
    for m in ['mr','tr']:
        for k in ['z','iqr']:
            print('N<=2048',m,k,len(equal),'max pp',100*(equal[m+'_global_'+k]-equal[m+'_local_'+k]).abs().max())

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=HERE/'results.csv')
    p.add_argument('--factor',type=Path,default=HERE/'factor.csv')
    p.add_argument('--extended',type=Path,default=HERE/'extended.csv')
    p.add_argument('--out',type=Path,default=HERE)
    p.add_argument('--partial',action='store_true')
    analyze(p.parse_args())
