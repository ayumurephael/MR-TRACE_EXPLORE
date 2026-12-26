from pathlib import Path
import json,sys,numpy as np
p=[json.loads(q.read_bytes()) for q in Path(sys.argv[1]).glob('*.json')]
assert len(p)==59
K=list(p[0]['measures'])
out={}
for task in ['U','M']:
 rows=[x for x in p if x['task']==task]
 tab=np.array([[x['measures'][k] for k in K] for x in rows])
 src=np.asarray([r['source']for r in rows])
 out[task]=np.stack([tab.mean(0),np.mean([tab[src==s].mean(0) for s in sorted(set(src))],0)],1)
n=np.column_stack([out['U'],out['M']])*100
print('Name U file/macro M file/macro')
for k,v in zip(K,n):print(k,*v.round(3))
sel=(n-n[K.index('baseline')]).reshape(len(K),2,2).mean(-1).min(1)
for i,k in enumerate(K):
 if k.endswith(('_swap','_reverse','_flat')):sel[i]=-np.inf
choice=K[int(sel.argmax())]
print('precommit',choice)
Path(sys.argv[1]+'-choice.json').write_text(json.dumps(dict(criterion='max min across U,M of mean delta(file,source)',choice=choice,grid=K,dev_score=n.tolist())))