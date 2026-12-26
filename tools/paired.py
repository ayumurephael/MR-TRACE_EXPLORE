"""Paired VUS-PR report, conditioned on a previously saved development choice.
Usage: python paired.py slots [--split eval|dev|both] [--draws 20000] [--seed 17]
Default: evaluate available complete splits, never rank or select on held-out files.
Reports are siblings of the input folder. Scores in CSV and JSON are fractions.
"""
from __future__ import annotations
import os
for v in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np

BASE=Path(os.environ["EXPLORE_WORKSPACE"]).resolve()
EPS=1e-12
COUNTS={'dev':{'U':47,'M':12},'eval':{'U':350,'M':180}}

def require(ok,msg):
    if not ok:raise ValueError(msg)

def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def read_split(folder,split,lock,manifest):
    files=sorted((folder/split).glob('*.json'))
    hashset=hashlib.sha256()
    vals=[];seen=set();keys=None
    for p in files:
        b=p.read_bytes()
        hashset.update(p.name.encode('utf8')+b'\0'+hashlib.sha256(b).digest())
        r=json.loads(b)
        row=(split,r['task'],r['name'])
        require(row not in seen and row in manifest,f'{p}: repeated or absent in files.json')
        seen.add(row)
        h,n,c,w,old=manifest[row]
        require((r['sha'],r['n'],r['c'])==(h,n,c) and (w<0 or w==r['period']),f'{p}: SHA, shape or period differs')
        require(r['source']==r['name'].split('_')[1],f'{p}: source mismatch')
        measures=r['measures']
        if keys is None:keys=list(measures)
        require(set(measures)==set(keys),f'{p}: inconsistent arms')
        require('baseline' in measures and lock['choice'] in measures,f'{p}: missing locked or baseline arm')
        require(all(math.isfinite(q) and 0<=q<=1 for q in measures.values()),f'{p}: invalid value')
        if split=='eval':require(abs(measures['baseline']-old)<1e-7,f'{p}: baseline mismatch')
        vals.append(r)
    require(Counter(r['task'] for r in vals)==COUNTS[split],f'{split}: incomplete, expected {COUNTS[split]}')
    require(seen=={k for k in manifest if k[0]==split},f'{split}: incomplete manifest')
    grid=lock.get('grid') or keys
    arm_order=list(dict.fromkeys([m for m in grid if m in keys]+keys))
    return vals,arm_order,hashset.hexdigest()

def grouped(x,index,num):
    count=np.bincount(index,minlength=num)
    out=np.zeros((num,x.shape[1]),np.float64)
    np.add.at(out,index,x)
    return out/count[:,None],count

def source_ci(source_means,weights,boot):
    # Sample S entire sources with replacement. Each draw shares its multiplicities
    # across all arms, both sides of every pair and the three aggregation schemes.
    w=boot*weights[None,:]
    d=(w@source_means)/w.sum(axis=1,keepdims=True)
    return np.quantile(d,[.025,.975],axis=0,method='linear')

def compute(rows,arms,choice,split,t,draws,seed):
    r=[x for x in rows if x['task']==t]
    x=np.asarray([[a['measures'][m] for m in arms] for a in r],np.float64)
    base=arms.index('baseline')
    src,si=np.unique([a['source'] for a in r],return_inverse=True)
    sha,first,hi=np.unique([a['sha'] for a in r],return_index=True,return_inverse=True)
    require(np.array_equal(si[first][hi],si),'identical CSV found in multiple sources; review clustering')
    hmeans,hcount=grouped(x,hi,len(sha))
    sm,scount=grouped(x,si,len(src))
    hs,hscount=grouped(hmeans,si[first],len(src))
    # Source clusters are the resampling units even for file and unique-SHA estimands.
    rng=np.random.default_rng(np.random.SeedSequence([seed,int(split=='eval'),int(t=='M')]))
    boot=rng.multinomial(len(src),np.full(len(src),1./len(src)),size=draws)
    aggregations={}
    for key,matrix,cmeans,cweights in [('file',x,sm,scount),('source',sm,sm,np.ones(len(src))),('sha',hmeans,hs,hscount)]:
        delta=matrix-matrix[:,base,None]
        scores=matrix.mean(0)
        d=delta.mean(0)
        cluster_delta=cmeans-cmeans[:,base,None]
        ci=source_ci(cluster_delta,cweights,boot)
        require(np.allclose(d,np.average(cluster_delta,axis=0,weights=cweights),rtol=0,atol=2e-14),'grouping mismatch')
        require(np.allclose(scores-scores[base],d,rtol=0,atol=2e-14),'paired arithmetic mismatch')
        aggregations[key]=(scores,d,ci,delta)
    summary=[];sources=[]
    for j,arm in enumerate(arms):
        fixed=dict(split=split,task=t,arm=arm,locked=int(arm==choice))
        line=dict(**fixed,files=len(r),sources=len(src),exact_sha=len(sha))
        for key,(scores,d,ci,delta) in aggregations.items():
            col=delta[:,j]
            for label,value in [('mean',scores[j]),('baseline',scores[base]),('delta',d[j]),
                     ('delta_lo95',ci[0,j]),('delta_hi95',ci[1,j])]:
                line[key+'_'+label]=float(value)
            for label,value in [('wins',col>EPS),('ties',abs(col)<=EPS),('losses',col< -EPS)]:
                line[key+'_'+label]=int(value.sum())
        summary.append(line)
        for i,s in enumerate(src):
            d=float(sm[i,j]-sm[i,base])
            n=int(scount[i])
            sources.append(dict(**fixed,source=str(s),files=n,exact_sha=int(hscount[i]),
                file_mean=float(sm[i,j]),file_baseline=float(sm[i,base]),file_delta=d,
                file_contribution=d*n/len(r),file_delta_without_source=float((len(r)*line['file_delta']-n*d)/(len(r)-n)),
                sha_mean=float(hs[i,j]),sha_baseline=float(hs[i,base]),sha_delta=float(hs[i,j]-hs[i,base])))
    return summary,sources

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',help='Experiment name, e.g. slotclean or transport')
    parser.add_argument('--split',choices=('auto','dev','eval','both'),default='auto')
    parser.add_argument('--seed',type=int,default=17)
    parser.add_argument('--draws',type=int,default=20000)
    args=parser.parse_args()
    folder=(BASE/args.folder).resolve()
    require(folder.parent==BASE and folder.is_dir(),'expected a direct subfolder of neural')
    require(args.draws>=1000 and args.seed>=0,'need >=1000 bootstrap draws and non-negative seed')
    out=BASE/(folder.name+'-paired')
    require(not out.is_symlink() and out.resolve().parent==BASE,'refusing redirected output')
    b=(folder/'dev-choice.json').read_bytes()
    lock=json.loads(b)
    choice=lock['choice']
    require(isinstance(choice,str) and choice,'dev-choice.json must supply a single arm name')
    raw=(BASE/'files.json').read_bytes()
    entries=json.loads(raw)
    manifest={(sp,t,f):tuple(rest) for sp,t,f,*rest in entries}
    require(len(manifest)==len(entries),'repeated row in files.json')
    for task in 'UM':
        dev,ev=[{v[0] for k,v in manifest.items() if k[:2]==(s,task)} for s in ('dev','eval')]
        require(not dev&ev,f'{task}: exact duplicate across development and evaluation')
    splits=['dev','eval'] if args.split in ('auto','both') else [args.split]
    if args.split=='auto':splits=[s for s in splits if any((folder/s).glob('*.json'))]
    require(splits,'neither dev nor eval available')
    report={'experiment':folder.name,'choice':choice,'criterion':lock.get('criterion'),
            'choice_sha256':hashlib.sha256(b).hexdigest(),'manifest_sha256':hashlib.sha256(raw).hexdigest(),
            'seed':args.seed,'draws':args.draws,'numpy':np.__version__,'measure':'VUS-PR fraction',
            'interval':'95% paired percentile, resampling whole sources with replacement within task. Shared draws per split/task. No adjustment for multiplicity.',
            'weights':{'file':'equal files','source':'equal source means','sha':'equal unique CSV SHA means'},
            'splits':{}}
    rows=[];sources=[]
    for split in splits:
        values,arms,checksum=read_split(folder,split,lock,manifest)
        results={'checksum':checksum,'arms':arms}
        for task in ('U','M'):
            lines,by=compute(values,arms,choice,split,task,args.draws,args.seed)
            rows.extend(lines);sources.extend(by)
            results[task]=next(x for x in lines if x['locked'])
        report['splits'][split]=results
        if split=='dev' and 'dev_score' in lock and set(lock.get('grid',[]))==set(arms):
            # Audit the saved development table. Do not reselect an arm here.
            lookup={(x['arm'],x['task']):x for x in rows if x['split']=='dev'}
            replay=[[100*lookup[m,t][k+'_mean'] for t in 'UM' for k in ('file','source')] for m in lock['grid']]
            require(np.allclose(replay,lock['dev_score'],rtol=0,atol=1e-8),'dev table inconsistent with lock')
            results['saved_dev_table_verified']=True
    rows.sort(key=lambda x:x['split']!='eval')
    sources.sort(key=lambda x:x['split']!='eval')
    md=[f'# {folder.name} · 开发集锁定 \x60{choice}\x60','',
        '下表给出 VUS-PR ↑ 的文件均值和配对变化。均值为百分数，变化与方括号内的 95% 区间为百分点。正式集沿用 dev-choice.json，未重新选臂。','',
        '| 分区 | 文件 / 来源 / 唯一 SHA | 基线 | 锁定臂 | 文件 Δ [95%] | 来源 Δ [95%] | SHA Δ [95%] |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if not r['locked']:continue
        p=[r['split']+' '+r['task'],f"{r['files']} / {r['sources']} / {r['exact_sha']}",f"{100*r['file_baseline']:.4f}",f"{100*r['file_mean']:.4f}"]
        for k in ('file','source','sha'):
            a,b,c=[100*r[k+'_'+m] for m in ('delta','delta_lo95','delta_hi95')]
            p.append(f'{a:+.4f} [{b:+.4f}, {c:+.4f}]')
        md.append('| '+' | '.join(p)+' |')
    md.extend(['',f"每个分区和任务按来源有放回整组抽样 {args.draws:,} 次，种子 {args.seed}。每次原臂和基线使用相同样本。文件统计保留所有重复行，来源统计先在来源内求均值，SHA 统计对同一 CSV 内容取均值后各组等权。不同文本格式但观测相同的文件可能有不同 SHA。区间为配对差的百分位数，不含开发选型或多重比较校正。来源较少时仅作敏感性描述。",'',
               '[逐臂汇总](summary.csv) · [来源贡献与移除该来源后的差值](sources.csv) · [锁定配置和校验摘要](summary.json)。CSV 和 JSON 中分数与增量均以 0–1 量纲记录。'])
    out.mkdir(exist_ok=True)
    write_csv(out/'summary.csv',rows)
    write_csv(out/'sources.csv',sources)
    (out/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    (out/'README.md').write_text('\n'.join(md)+'\n',encoding='utf8')
    print('\n'.join(md))
if __name__=='__main__':main()
