"""Paired U/M frozen native-logit replay. All outputs local to this directory."""
import os
for each in ('OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[each]='1'
import ast,sys,json,time,csv,io,hashlib,lzma,zipfile,platform
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import scipy,pandas as pd
from operators import D,VARIANTS,models
Q=Path(__file__).resolve().parent
R=Q.parents[1]
U=R/'2026-12-25-mrtrace-19k-single-route/tsb-u'
M=R/'2026-12-18-gw19-publication/clean-release-v1/results/logits'
K=R/'2026-12-19-tsb-adaptation'
H=R/'2026-12-21-mr-trace-zs'
DATA=R/'2026-11-26-implementation/ops/benchmark-cache'
sys.path[:0]=[str(U/'stat-tests'),str(K)]
def digest(buf):return hashlib.sha256(buf).hexdigest()
def sha(p):return digest(p.read_bytes())
def jread(p):return json.loads(p.read_bytes())
def jd(name,x):(Q/name).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def read_rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save_rows(name,rows):
    with (Q/name).open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)

assert sha(U/'stat-tests/vusgrid.py')=='5f8f5e50af03edd9a4bba70382694b22def930cd4b0e814794635b5d0060f7a8'
from vusgrid import grade_many
from cache_data import dev_period

src=H/'official/TSB_AD/models/MR_TRACE.py'
assert sha(src)=='2a768d3ac51a4b2aaf127660366f87ba9224f5dafde1d79bb7a0388798de998e'
tree=ast.parse(src.read_text(encoding='utf8'))
tree.body=[k for k in tree.body if (isinstance(k,ast.FunctionDef) and k.name in ['_softplus','_block_stats','_fuse']) or (isinstance(k,ast.Assign) and getattr(k.targets[0],'id','')=='SCALES')]
exec(compile(tree,str(src),'exec'))
assert SCALES==D
meta=jread(M/'index.json')
def fixed_split():
    rows=[]
    ob=jread(K/'disjoint.json')
    expected={r['file']:r for r in read_rows(H/'expected.csv')}
    for mode in ['dev','eva']:
        for r in read_rows(U/'stat-tests'/('eval_audit.csv' if mode=='eva' else 'dev_audit.csv')):
            if r.get('reason','keep')!='keep':continue
            rows.append(dict(task='U',split=mode,file=r['file'],source=r['source'],n=int(r['n']),period=int(r['period']),
                             csv_sha=r['sha_csv'],obs_sha=r['sha_x'],group=r['shape_sha'],ref=float(r['ref']) if mode=='eva' else ''))
        for r in jread(K/(mode+'.json')):
            f=r['file']; h,o,s=ob[f]
            assert h==r['source_sha']
            if mode=='eva':assert h==expected[f]['sha']
            rows.append(dict(task='M',split=mode,file=f,source=s,n=r['n'],period=int(expected[f]['period']) if mode=='eva' else 0,
                             csv_sha=h,obs_sha=o,group=o,ref=float(expected[f]['self']) if mode=='eva' else ''))
    for task,lens in [('U',(47,350)),('M',(12,180))]:
        a,b=[[r for r in rows if r['task']==task and r['split']==m] for m in ('dev','eva')]
        assert (len(a),len(b))==lens
        for key in ('csv_sha','obs_sha','group'):
            assert not ({r[key] for r in a}&{r[key] for r in b})
            assert len({r[key] for r in a})==len(a)
    return rows

def m_logits(h,n):
    info=meta[h]
    assert info['rows']==n
    lens=[(n+d-1)//d-i for i in (0,1) for d in D]
    assert lens==info['lengths']
    raw=(M/(h+'.xz')).read_bytes()
    assert digest(raw)==info['encoded_sha256']
    payload=np.frombuffer(lzma.decompress(raw),np.uint8).reshape(8,sum(lens)).T.tobytes()
    assert digest(payload)==info['payload_sha256']
    return np.split(np.frombuffer(payload,'<f8')[:sum(lens[:6])],np.cumsum(lens[:5]))

def process(r):
    f=r['file'];h=r['csv_sha'];n=r['n'];stem=Path(f).stem
    raw=(DATA/('TSB-AD-'+r['task'])/f).read_bytes()
    assert digest(raw)==h
    if not r['period']:
        frame=pd.read_csv(io.BytesIO(raw)).dropna()
        r['period']=int(dev_period(frame.iloc[:,0]))
    else:
        frame=pd.read_csv(io.BytesIO(raw),usecols=['Label'])
        if len(frame)!=n or frame.Label.isna().any():frame=pd.read_csv(io.BytesIO(raw)).dropna()
    y=frame.Label.to_numpy(np.uint8)
    assert len(y)==n and np.array_equal(np.unique(y),[0,1])
    del raw,frame
    if r['task']=='U':
        t=U/'probe'/r['split']/stem
        cfg=jread(t.with_suffix('.json'))
        assert cfg['sha256']==h and cfg['checkpoint']=='85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324'
        with np.load(t.with_suffix('.npz')) as z:
            native=[z['s'+str(d)].astype('d') for d in D]
        if r['split']=='dev':
            ref=np.load(U/'probe/dev_scores'/(stem+'.npy'))
        else:
            with zipfile.ZipFile(U/'predictions.zip') as archive:ref=np.load(io.BytesIO(archive.read('scores/'+stem+'.npy')))
    else:
        native=m_logits(h,n);ref=None
    r['native_sha']=digest(b''.join(x.tobytes() for x in native))
    vals=dict(models(native))
    release=_fuse(vals.pop('max12_tensor'))
    assert tuple(vals)==VARIANTS
    r['release_max_point_diff']=float(abs(release-ref).max()) if ref is not None else ''
    if ref is not None:assert r['release_max_point_diff']<1e-10
    result=grade_many(y,{'published':release,**vals},r['period'])
    r['release_vus_diff']=float(result['published']-r['ref']) if r['ref']!='' else ''
    if r['ref']!='' and abs(r['release_vus_diff'])>1e-9:raise ValueError((f,r['release_vus_diff']))
    return {**r,**result}

def choose(rows):
    assert all(r['split']=='dev' for r in rows)
    dev=pd.DataFrame(rows)
    summaries=[]
    for rule in VARIANTS:
        q={'recipe':rule}
        for t in ('U','M'):
            b=dev[dev.task==t]
            q[t+'_source_gain']=float((b[rule]-b.published).groupby(b.source).mean().mean())
            q[t+'_file_gain']=float((b[rule]-b.published).mean())
        q['worst_source_gain']=min(q['U_source_gain'],q['M_source_gain'])
        q['balanced_file_gain']=(q['U_file_gain']+q['M_file_gain'])/2
        summaries.append(q)
    summaries.sort(key=lambda v:(-v['worst_source_gain'],-v['balanced_file_gain'],v['recipe']))
    return summaries

def main():
    start=time.monotonic()
    rows=fixed_split()
    save_rows('manifest.csv',rows)
    plan=dict(code={str(p.relative_to(R)):sha(p) for p in [Q/'measure.py',Q/'operators.py',src,U/'stat-tests/vusgrid.py',K/'cache_data.py',M/'index.json',Q/'manifest.csv']},
              python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
              methods=VARIANTS,criterion='Maximize min(U,M) source-macro paired VUS-PR gain vs the archived published readout. Break ties with equal-weight U/M file-mean gain, then lexicographic name. No evaluation reranking.',
              decision='Use as deployment candidate only with positive source and file-macro gains on both development tasks. Otherwise retain the published reference and evaluate the top model-only candidate as an ablation.')
    jd('plan.json',plan)
    with ProcessPoolExecutor(max_workers=int(os.getenv('N_JOBS',5))) as pool:
        for stage in ('dev','eva'):
            if stage=='eva':assert jread(Q/'selection.json')['plan_sha']==sha(Q/'plan.json')
            subset=[r for r in rows if r['split']==stage]
            jobs={pool.submit(process,r):r for r in sorted(subset,key=lambda r:-r['n'])}
            results=[]
            for f in as_completed(jobs):
                try:results.append(f.result())
                except Exception:
                    print('ERROR',jobs[f]['file'],flush=True);raise
                if len(results)%25==0 or len(results)==len(jobs):
                    print(stage,len(results),'/',len(jobs),round(time.monotonic()-start,1),'s',flush=True)
                    save_rows('partial_'+stage+'.csv',results)
            results.sort(key=lambda r:(r['task'],r['file']))
            save_rows(stage+'.csv',results)
            if stage=='dev':
                order=choose(results)
                save_rows('dev_order.csv',order)
                top=order[0]
                locked=dict(top=top,retain_published=any(top[t+'_'+m+'_gain']<=0 for t in 'UM' for m in ('source','file')),
                            plan_sha=sha(Q/'plan.json'),dev_sha=sha(Q/'dev.csv'))
                jd('selection.json',locked)
                print(locked,flush=True)
            for task in 'UM':
                z=[r for r in results if r['task']==task]
                print(stage,task,[(k,np.mean([r[k] for r in z])) for k in ['published','max12_sp',top['recipe']]],flush=True)
if __name__=='__main__':main()
