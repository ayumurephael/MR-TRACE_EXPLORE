"""Produce reusable summaries and report from the locked measurements only."""
import argparse,csv,hashlib,json
from pathlib import Path
import pandas as pd
from operators import VARIANTS

Q=Path(__file__).resolve().parent
def jread(p):return json.loads(p.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,help="Write reconstructed summary files to another folder. By default only print a preview.")
    target=parser.parse_args().out
    if target:
        if target.resolve()==Q:parser.error('Please keep the original results.')
        target.mkdir(parents=True,exist_ok=True)
    def save_rows(filename,rows):
        if not target:return
        with (target/filename).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    def jd(filename,values):
        if target:(target/filename).write_text(json.dumps(values,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    selected=jread(Q/'selection.json')
    assert selected['dev_sha']==sha(Q/'dev.csv') and selected['plan_sha']==sha(Q/'plan.json')
    task=pd.concat([pd.read_csv(Q/(s+'.csv'),float_precision='round_trip') for s in ('dev','eva')],ignore_index=True)
    assert task.release_vus_diff.abs().max()<1e-9
    methods=['published',*VARIANTS]
    blocks = []
    bysource=[]
    for (split,t),g in task.groupby(['split','task']):
        assert not g[methods].isna().any().any()
        for m in methods:
            d=g[m]-g.published
            blocks.append(dict(split=split,task=t,recipe=m,files=len(g),sources=g.source.nunique(),
                     file_mean=g[m].mean(),source_macro=g[m].groupby(g.source).mean().mean(),
                     unique_macro=g[m].groupby(g.obs_sha).mean().mean(),unique_groups=g.obs_sha.nunique(),
                     file_gain=d.mean(),source_gain=d.groupby(g.source).mean().mean(),unique_gain=d.groupby(g.obs_sha).mean().mean(),
                     wins=int((d>1e-12).sum()),ties=int((d.abs()<=1e-12).sum()),losses=int((d< -1e-12).sum())))
        for src,b in g.groupby('source'):
            q=dict(split=split,task=t,source=src,files=len(b),unique=b.obs_sha.nunique())
            q.update(b[methods].mean().to_dict())
            bysource.append(q)
    save_rows('summary.csv',blocks);save_rows('sources.csv',bysource)
    e=task[(task.task=='M')&(task.split=='eva')].copy()
    high=set(pd.read_csv(Q/'triggered_rates.csv')['file'])
    assert len(high)==55 and high<=set(e.file)
    e['self_trigger']=e.file.isin(high).astype(int)
    rows=[]
    for title,g in [('all',e),('triggered',e[e.self_trigger==1]),('not_triggered',e[e.self_trigger==0]),('GHL',e[e.source=='GHL']),('without_GHL',e[e.source!='GHL'])]:
        d=g.published-g.max12_sp
        rows.append(dict(group=title,count=len(g),max12_sp=g.max12_sp.mean(),published=g.published.mean(),delta=d.mean(),official_contribution=d.sum()/len(e),share=d.sum()/(e.published-e.max12_sp).sum()))
    save_rows('attribution.csv',rows)
    au=pd.DataFrame(blocks)
    metrics=au.pivot(index='recipe',columns=['split','task'],values='file_mean')
    lines=['| 解码器 | 开发 U | 开发 M | 正式 U | 正式 M | ΔU | ΔM |','|---|---:|---:|---:|---:|---:|---:|']
    for m in methods:
        values=[metrics.loc[m,(split,t)]*100 for split in ('dev','eva') for t in 'UM']
        gains=[(metrics.loc[m,('eva',t)]-metrics.loc['published',('eva',t)])*100 for t in 'UM']
        lines.append('| '+m+' | '+' | '.join(f'{v:.4f}' for v in values)+' | '+' | '.join(f'{v:+.4f}' for v in gains)+' |')
    if target:(target/'tables.md').write_text('# 19k 全部解码器 VUS-PR ↑\n\n列间差异为相应正式集相对 published 的百分点增量。排序遵循预先登记的算子表，开发选择为 '+selected['top']['recipe']+'。\n\n'+'\n'.join(lines)+'\n',encoding='utf8')
    checks=dict(files=len(task),n_official=int(task[task.split=='eva'].n.sum()),max_u_score_error=float(task.release_max_point_diff.abs().max()),max_replayed_vus_error=float(task.release_vus_diff.abs().max()),candidate_count=len(VARIANTS),simultaneous_u_m_wins=[m for m in VARIANTS if all(metrics.loc[m,('eva',t)]>metrics.loc['published',('eva',t)] for t in 'UM')],max_precision='float64 CPU')
    jd('verification.json',checks)
    print(checks)
    print(pd.DataFrame(rows).round(7).to_string(index=False))
    print(au[(au.split=='eva')&au.recipe.isin(['published','residual','max12_sp'])].round(6).to_string(index=False))
if __name__=='__main__':main()
