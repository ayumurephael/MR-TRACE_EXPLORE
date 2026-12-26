"""Rebuild stage comparisons and source-disjoint sensitivity from frozen per-file records."""
from pathlib import Path
import hashlib, json, csv
import numpy as np
import os
root=Path(os.environ["EXPLORE_WORKSPACE"]).resolve()
phases=['slotclean','transport','response','poly']
def csvout(name,rows):
    with (root/name).open('w',encoding='utf-8-sig',newline='') as w:
        dw=csv.DictWriter(w,fieldnames=list(rows[0]));dw.writeheader();dw.writerows(rows)
def go():
    l=[];files=[];allrows=[];controls=[];sensitivity=[]
    for phase in phases:
        lock=json.loads((root/phase/'dev-choice.json').read_bytes())
        pool=[z for z in lock['grid'] if not z.endswith(('_reverse','_flat','_swap'))]
        rows=[dict(split=s,**json.loads(f.read_bytes())) for s in ('dev','eval') for f in sorted((root/phase/s).glob('*.json'))]
        assert len(rows)==589 and len(set((r['split'],r['name']) for r in rows))==589
        dy=[r for r in rows if r['split']=='dev']
        ev=[r for r in rows if r['split']=='eval']
        assert not set(q['sha'] for q in dy)&set(q['sha'] for q in ev)
        allrows.extend(dict(stage=phase,source=r['source'],file=r['name'],split=r['split'],task=r['task'],n=r['n'],channels=r['c'],metric_period=r['period'],sha256=r['sha'],choice=lock['choice'],native=r['measures']['baseline'],score=r['measures'][lock['choice']]) for r in rows)
        def choose(held):
            objectives=[]
            for task in 'UM':
                g=[z for z in dy if z['task']==task and z['source']!=held]
                src=np.array([r['source'] for r in g])
                v=np.array([[r['measures'][j]-r['measures']['baseline'] for j in pool] for r in g])
                objectives.append((v.mean(0)+np.mean([v[src==k].mean(0) for k in np.unique(src)],0))/2)
            z=np.min(np.stack(objectives),axis=0)
            return pool[int(z.argmax())],z
        full,objective=choose(None)
        assert full==lock['choice']
        selected={s:choose(s)[0] for s in sorted(set(y['source'] for y in ev))}
        for t in 'UM':
            rv=[r for r in ev if r['task']==t]
            def table(k):return np.array([r['measures'][k]for r in rv])
            native=table('baseline')
            chosen=table(full)
            withheld=np.array([r['measures'][selected[r['source']]]for r in rv])
            src=np.array([r['source'] for r in rv])
            mask=~np.isin(src,[r['source'] for r in dy])
            sensitivity.append(dict(stage=phase,task=t,choice=full,development_objective=objective.max(),mean=chosen.mean(),baseline=native.mean(),delta=(chosen-native).mean(),dev_reselect_after_source_exclusion=withheld.mean(),withheld_gain=(withheld-native).mean(),absent_in_dev_files=int(mask.sum()),absent_in_dev_gain=(chosen-native)[mask].mean(),min_loso=min((chosen-native)[src!=k].mean()for k in set(src)),same_choice=sum(selected[s]==full for s in set(src)),nsrc=len(set(src))))
            for k in sorted(set(src)):
                m=src==k
                l.append(dict(stage=phase,task=t,source=k,n=int(m.sum()),held_choice=selected[k],native=native[m].mean(),held=withheld[m].mean(),gain=(withheld-native)[m].mean()))
            # Aggregate matched intervention effects, with source-cluster paired bootstrap.
            pairs={'transport':[('block_support','block_fixed'),('block_support','block_affinity'),('block_support','block_vote'),('block_support','slot_support')], 'response':[('tok_mean','iso_mean'),('tok_mean','atf_mean'),('tok_mean','score_mean')], 'slotclean':[('visible+','blind+'),('blind+','isotropic+')], 'poly':[('trust','all'),('trust','trust_swap'),('trust','trust_flat'),('trust','trust_reverse'),('varFold_null','trust')]}
            ids=sorted(set(src))
            N=np.asarray([(src==k).sum() for k in ids]);rng=np.random.default_rng(17)
            idx=rng.integers(0,len(ids),size=(20000,len(ids)))
            for a,b in pairs[phase]:
                d=table(a)-table(b)
                S=np.array([d[src==k].sum()for k in ids])
                lo,hi=np.percentile(S[idx].sum(1)/N[idx].sum(1),[2.5,97.5])
                controls.append(dict(stage=phase,task=t,arm=a,reference=b,delta=d.mean(),low=lo,high=hi,positive=int((S>1e-12).sum()),sources=len(ids)))
    csvout('paired-controls.csv',controls)
    csvout('source-withheld.csv',l)
    csvout('summary-withheld.csv',sensitivity)
    csvout('per-file.csv',allrows)
    for rec in sensitivity:print(rec['stage'],rec['task'],rec['choice'],*(round(100*rec[i],3)for i in ['development_objective','withheld_gain','absent_in_dev_gain','min_loso']))
if __name__=='__main__':go()
