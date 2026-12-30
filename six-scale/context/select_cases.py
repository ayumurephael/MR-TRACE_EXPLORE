"""Fixed 24-file U diagnostic; never read any model scores while selecting."""
from pathlib import Path
import hashlib
import pandas as pd

base=Path(__file__).resolve().parent
cols=['task','source','file','duration','n','period','channels','csv_sha','obs_sha']
d=pd.read_csv(next(p for p in base.parents if (p/'duration'/'inputs.csv').exists())/'duration'/'inputs.csv',usecols=cols)
d=d[(d.task=='U') & d.n.between(2048,65000)].copy()
d['key']=d.file.map(lambda name:hashlib.sha256(('190024/'+name).encode()).hexdigest())
d=d.sort_values('key').drop_duplicates('obs_sha')
out=[]
for name,lo,hi in [('single',0,1),('short',1,32),('long',128,512),('sustained',512,1e8)]:
    q=d[(d.duration>lo)&(d.duration<=hi)].copy()
    q['depth']=q.groupby('source').cumcount()
    q=q.sort_values(['depth','key']).head(6).copy()
    assert len(q)==6
    q['band']=name
    q['order']=range(6)
    out.append(q)
v=pd.concat(out).sort_values(['order','band'])[['file','source','band','duration','n','period','csv_sha']]
v.to_csv(base/'cases.csv',index=False)
print(v[['band','source','duration','n']].to_string(index=False))
