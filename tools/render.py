from pathlib import Path
import json,csv,math,html
import numpy as np
import os
repo=Path(__file__).resolve().parents[1]
root=Path(os.environ['EXPLORE_WORKSPACE']).resolve()
p=root
def load(path):return json.loads(path.read_bytes())
def rows(path):return list(csv.DictReader(path.open(encoding='utf-8-sig')))
def sim(v):return float(v)*100
def fp(v):return f'{sim(v):.2f}'
def fs(v):return f'{sim(v):+.2f}'
def table(head,R):
 return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+v+'</th>' for v in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>'for v in r)+'</tr>'for r in R)+'</tbody></table></div>'
sets=['slotclean','transport','response','poly']
S={(tag,r['task'],r['arm']):r for tag in sets for r in rows(p/(tag+'-paired/summary.csv')) if r['split']=='eval'}
L=[(tag,k) for tag in sets for _,t,k in S if _==tag and t=='U' and k!='baseline']
assert len(L)==101
def a(t,k,m='file_mean'):return [S[t,s,k][m]for s in 'UM']
def controls():
 R=[]
 for stage,k,label in [('slotclean','visible+','直接叠加中心位置误差'),('transport','block_vote','所有通道投票后等幅叠加'),('transport','block_affinity','支持度门控，直接求和'),('transport','block_support','支持度门控，按通道数归一'),('response','iso_mean','相同门控，改用单位矩阵'),('response','atf_mean','相同门控，改用 ATF 扰动度量'),('response','score_mean','相同门控，改用末层扰动度量'),('poly','all','逐点查询，不抑制孤立键'),('poly','trust','逐点查询，抑制孤立键'),('poly','trust_swap','负对照 · 门控输入错开半条序列'),('poly','trust_flat','负对照 · 总权重不变，均分到每行'),('poly','trust_reverse','负对照 · 行权重倒序')]:
  R.append([label,'<code>'+k+'</code>']+[fp(u) for u in a(stage,k)])
 return table(['单个统一读出','索引','U ↑','M ↑'],R)
def grade():
 R=[]
 for task in ['U','M']:
  for tag,k in [('transport','block_support'),('poly','trust')]:
   r=S[tag,task,k]
   R.append([task+' · '+k,fp(r['file_mean']),fs(r['file_delta']),f"[{fs(r['file_delta_lo95'])}, {fs(r['file_delta_hi95'])}]",fs(r['source_delta']),fs(r['sha_delta']),'/'.join(r['file_'+z]for z in ('wins','ties','losses'))])
 return table(['数据与读出','VUS-PR ↑','文件 Δ','95% 区间','来源 Δ','去重 Δ','升 / 平 / 降'],R)
def bars(t):
 src=sorted([r for r in rows(p/'poly-paired/sources.csv') if r['arm']=='trust' and r['task']==t and r['split']=='eval'],key=lambda r:-float(r['file_delta']))
 out=[]
 for r in src:
  d=sim(r['file_delta']);length=abs(d)*2.45;side=50 if d>0 else 50-length
  out.append(f"""<div class="bar" title="基线 {fp(r['file_baseline'])} → {fp(r['file_mean'])}，总分贡献 {fs(r['file_contribution'])} pp"><span>{r['source']} <small>· {r['files']}</small></span><div><i style="left:{side}%;width:{length}%;background:{'#007c73' if d>0 else '#be563c'}"></i></div><b class="{'neg' if d<0 else ''}">{d:+.2f}</b></div>""")
 return ''.join(out)
def data():
 R=[]
 for f in rows(p/'per-file.csv'):
  if f['stage']!='poly' or f['split']!='eval':continue
  k=f['file']
  u=load(p/'transport/eval'/(k+'.json'))['measures']['block_support']
  R.append([f['task'],f['source'],k,int(f['n']),int(f['channels']),*[round(sim(z),5)for z in (f['native'],u,f['score'])]])
 assert len(R)==530
 return json.dumps(R,ensure_ascii=False)
def allrows():
 out=[]
 h=['实验组','规则','U ↑','M ↑','U Δ','M Δ']
 for tag,k in L:
  out.append([tag,k,*[fp(v) for v in a(tag,k)],*[fs(v)for v in a(tag,k,'file_delta')]])
 runs=rows(repo/'rates/summary.csv')
 for u in runs:
  if u['task']!='U' or u['split']!='eva' or u['recipe']=='published':continue
  v=next(r for r in runs if r['task']=='M' and r['split']=='eva' and r['recipe']==u['recipe'])
  out.append(['rates',u['recipe'],fp(u['file_mean']),fp(v['file_mean']),fs(u['file_gain']),fs(v['file_gain'])])
 assert len(out)==132
 with (p/'summary-132.csv').open('w',encoding='utf-8-sig',newline='') as stream:
  w=csv.writer(stream);w.writerow(h);w.writerows(out)
 return table(h,out)
template=(repo/'tools/reader.html.in').read_text(encoding='utf-8')
for key,v in [('GRADES',grade()),('CONTROL',controls()),('BU',bars('U')),('BM',bars('M')),('DATA',data()),('ALL',allrows())]:template=template.replace('@@'+key+'@@',v)
assert '@@' not in template
(root/'report.html').write_bytes(template.encode('utf-8'))
