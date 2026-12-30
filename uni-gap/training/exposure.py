"""Audit a TRUSTED production checkpoint and training index. Reads no training values."""
import argparse,hashlib,io,json,zipfile,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from shifted_attention.data import DTYPE,consumption_order
GROUPS=['1','1to8','8to32','32to128','128to512','over512']
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()
def label_counts(data):
    rows,folder,shards=data
    out=[]
    for sid,group in rows.groupby('shard'):
        with (folder/shards[int(sid)]).open('rb') as h:
            for row in group.itertuples(index=False):
                h.seek(int(row.io))
                with np.load(io.BytesIO(h.read(int(row.il))),allow_pickle=False) as z:
                    seen=(z['observed']&z['channel_valid'][None,:])
                h.seek(int(row.to))
                with np.load(io.BytesIO(h.read(int(row.tl))),allow_pickle=False) as z:
                    valid=seen.any(1)&z['Y_known']
                    y=(z['Y']==1)&valid
                    roots=(seen.any(0)&z['R_known']&z['E']).sum()
                edge=np.flatnonzero(np.diff(y.astype(np.int8),prepend=0,append=0))
                start,end=edge[::2],edge[1::2]
                lengths=end-start
                assert len(y)==row.t
                rec=dict(idx=row.idx,valid=valid.sum(),positive=y.sum(),root_eligible=roots,visible=seen.sum(),
                         events=len(start),median=float(np.median(lengths)) if len(lengths) else 0,
                         censored=int(y[0])+int(y[-1]))
                bins=np.searchsorted([1,8,32,128,512],lengths,side='left')
                for k,band in enumerate(GROUPS):
                    lens=lengths[bins==k]
                    rec['events_'+band]=len(lens);rec['points_'+band]=int(lens.sum())
                # Event sizes can fragment wherever labels or inputs are missing.
                rec['interior1']=((lengths==1)&(start>0)&(end<len(y))&valid[(start-1).clip(0)]&valid[end.clip(max=len(y)-1)]).sum()
                out.append(rec)
    return out

def run(a):
    ds=a.train;torch.set_num_threads(1)
    meta=json.loads((ds/'reader-index-v4.json').read_bytes())
    path=ds/meta['data']
    assert sha(path)==meta['index_sha256']
    arr=np.memmap(path,mode='r',dtype=DTYPE,shape=(meta['count'],))
    assert len(arr)==2016000
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    p=saved['contract'];idx=np.asarray(saved['consumed_indices'])
    assert p['dataset'][0]==meta['manifest_sha256']
    assert saved['step']==19000 and len(idx)==saved['cursor']==19000*24
    assert not saved['reconstructed_prefix'] and saved['empty']==0
    assert len(np.unique(idx))==len(idx)
    full=consumption_order(arr,p['seed'],p['steps']*p['global_batch'])
    assert (idx==full[:len(idx)]).all()
    print('Schedule check',len(idx),p['model_config'].keys(),flush=True)
    def id_digest(inds):return hashlib.sha256(b'\n'.join(arr['id'][inds].tolist())+b'\n').hexdigest()
    complete=hashlib.sha256(np.asarray(full[:720000],dtype="<u4").tobytes()).hexdigest()
    assert complete=='bb264ad0f95454cd56e5dede029b217f2d29caa36adc2d1829d61240f088849d'
    receipt={k:p[k] for k in ['seed','global_batch','steps','world','warmup','model_config','loss_version','loss_weights','loss_denominators','training_edition','sampler_version']}
    receipt.update(train_manifest_sha256=meta['manifest_sha256'],checkpoint_sha256=sha(a.checkpoint),index_sha256=meta['index_sha256'],id_sequence_sha256=id_digest(idx),budget_sequence_sha256=complete,step=saved['step'],cursor=saved['cursor'],empty=saved['empty'],reconstructed_prefix=saved['reconstructed_prefix'])
    Path('receipt.json').write_text(json.dumps(receipt,indent=2,default=str)+'\n',encoding='utf8')
    tab=pd.DataFrame.from_records(arr[idx][['shard','io','il','to','tl','n','t','w','k','recipe','mode','duration_bin']])
    tab['idx']=np.arange(len(idx))
    tab['step']=tab.idx//24
    tab['nominal_share']=tab.t/tab.groupby('step').t.transform('sum')
    tab['nominal_cells']=tab.t.astype('int64')*tab.n
    tab['nominal_recon_share']=tab.nominal_cells/tab.groupby('step').nominal_cells.transform('sum')
    tab.groupby(['n','recipe','mode','w','duration_bin']).agg(windows=('idx','size'),rows=('t','sum'),cells=('nominal_cells','sum'),nominal_share=('nominal_share','sum'),nominal_recon_share=('nominal_recon_share','sum')).reset_index().to_csv('schedule.csv',index=False)
    # Take every U training window. Include a reproducible subset of entire updates
    # for all-channel, mask-aware denominator measurements.
    subset=np.random.default_rng(17).choice(19000,a.updates,replace=False)
    take=tab[(tab.n==1)|tab.step.isin(subset)].sort_values(['shard','io'])
    print('Read labels',len(take),'windows',int((take.il+take.tl).sum()),'bytes',flush=True)
    jobs=[(chunk,ds,meta['shards']) for chunk in [take.iloc[j:j+1024] for j in range(0,len(take),1024)]]
    rows=[]
    with ProcessPoolExecutor(a.workers) as pool:
        for j,result in enumerate(pool.map(label_counts,jobs)):
            rows.extend(result)
            if j%10==0:print('read',len(rows),flush=True)
    res=pd.DataFrame(rows).merge(tab,on='idx',validate='1:1',how='left')
    all_u=res[res.n==1]
    assert len(all_u)==(tab.n==1).sum()
    sampled=res[res.step.isin(subset)].copy()
    assert len(sampled)==a.updates*24
    for kind,key in [('tsad','valid'),('rca','root_eligible'),('visible_scalars','visible')]:
        sampled[kind+'_share']=sampled[key]/sampled.groupby('step')[key].transform('sum').clip(lower=1)
    sampled['anomaly_weight']=sampled.positive/sampled.groupby('step').valid.transform('sum').clip(lower=1)
    sampled['singleton_weight']=sampled.points_1/sampled.groupby('step').valid.transform('sum').clip(lower=1)
    sampled['short_weight']=sampled[['points_1','points_1to8','points_8to32']].sum(axis=1)/sampled.groupby('step').valid.transform('sum').clip(lower=1)
    keep=['n','recipe','mode','w','t','valid','positive','events','median','censored','interior1']+[s+g for s in ['events_','points_'] for g in GROUPS]
    all_u[keep].to_csv('univariate.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    sampled[['step',*keep,'root_eligible','visible','tsad_share','rca_share','visible_scalars_share','anomaly_weight','singleton_weight','short_weight']].to_csv('updates.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print('DONE',len(all_u),len(sampled),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--updates',type=int,default=1024)
    p.add_argument('--workers',type=int,default=2)
    run(p.parse_args())
