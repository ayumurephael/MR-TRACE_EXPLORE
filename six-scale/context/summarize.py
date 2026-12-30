"""Per-band means and paired contrast checks over the 24 U samples."""
from pathlib import Path
import numpy as np
import pandas as pd
p=Path(__file__).resolve().parent
d=pd.read_csv(p/'scores.csv')
cases=pd.read_csv(p/'cases.csv')
assert d.file.tolist()==cases.file.tolist() and len(d)==24
assert (d.groupby('band').size()==6).all()
f=pd.read_csv(p/'fixed.csv')
assert f.file.tolist()==d.file.tolist() and (f.one-d.one).abs().max()<1e-10
d=d.join(f[['fixed','fixed_equal','hit05_fixed','hit05_fixed_equal']])
summary=[]
contrasts=[]
for band in ['all','<=32','>128','single','short','long','sustained']:
    a=d if band=='all' else d[d.duration<=32] if band=='<=32' else d[d.duration>128] if band=='>128' else d[d.band==band]
    for measure,pre in [('VUS-PR',''),('recall05','hit05_')]:
        for k,post in [('calibrated',''),('equal','_equal')]:
            values={name:100*a[pre+name+('' if name=='one' else post)] for name in ['one','mean','center','repeat','output','fixed']}
            meta=dict(band=band,count=len(a),metric=measure,fusion=k)
            summary.append(dict(**meta,**{name:x.mean() for name,x in values.items()}))
            for lhs,rhs in [('mean','one'),('mean','center'),('center','one'),('mean','repeat'),
                            ('repeat','output'),('repeat','one'),('output','one'),('mean','fixed'),('fixed','one')]:
                gap=values[lhs]-values[rhs]
                contrasts.append(dict(**meta,contrast=lhs+'-'+rhs,mean=gap.mean(),median=gap.median(),
                                      wins=(gap>1e-8).sum(),ties=(gap.abs()<=1e-8).sum(),losses=(gap< -1e-8).sum()))
pd.DataFrame(summary).to_csv(p/'summary.csv',index=False)
pd.DataFrame(contrasts).to_csv(p/'contrasts.csv',index=False)
print(pd.DataFrame(summary).query("metric=='VUS-PR'").round(3).to_string(index=False))
