"""Build the stand-alone report using the archived aggregates and display bins."""
import json,re,html
import pandas as pd
from pathlib import Path
P=Path(__file__).resolve().parent
def text(p):return (P/p).read_text(encoding='utf8')
def csv(p):return pd.read_csv(P/p,keep_default_na=False)
def fmt(v):return f'{100*v:.2f}'
def delta(v):return f'<span class="{"neg" if v<0 else "pos"}">{v*100:+.2f}</span>'
def table(cols,rows,em=()):
    a='<div class="scroll"><table><thead><tr>'+''.join('<th>'+s+'</th>' for s in cols.split('|'))+'</tr></thead><tbody>'
    for i,row in enumerate(rows):
        assert len(row)==len(cols.split('|'))
        a+=('<tr class="hi">' if i in em else '<tr>')+''.join(f'<td>{v}</td>' for v in row)+'</tr>'
    return a+'</tbody></table></div>'
def begin(w,h,title):
    return f'<div class="scroll"><svg class="chart" role="img" aria-label="{title}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" font-family="system-ui, sans-serif">'
def txt(x,y,s,c='#28474a',a='middle',size=15):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" text-anchor="{a}">{s}</text>'
def line(x,y,u,v,c='#dfe8e5',sz=1):return f'<line x1="{x}" x2="{u}" y1="{y}" y2="{v}" stroke="{c}" stroke-width="{sz}"/>'
colors={'U':'#086d68','M':'#4558a0'}
def dot(x,y,c):return f'<circle cx="{x}" cy="{y}" r="5" stroke="white" stroke-width="2" fill="{c}"/>'
def legend():return dot(188,15,colors['U'])+txt(199,20,'U 单变量',colors['U'],'start')+dot(303,15,colors['M'])+txt(314,20,'M 多变量',colors['M'],'start')
end='</svg></div>'
g=csv('core/groups.csv');f=csv('core/files.csv');m=csv('core/manifest.csv')
t=g[g.by=='all'].set_index('task').loc[['U','M']]
sub={}
s=begin(530,278,'逐步加入六倍率、校准和支持度后的两组平均得分')+legend()
X=[84,211,342,471];Y=lambda v:238-(v-30)*6.2
for i in [30,40,50,60]:s+=line(42,Y(i),510,Y(i))+txt(36,Y(i)+4,str(i)+'%',a='end',size=13)
for x,n in zip(X,['1×','六路均值','校准','局部支持度']):s+=txt(x,266,n)
for task,c in colors.items():
    vals=[t.loc[task,k]*100 for k in ('one','six','cal','cal_sup6')]
    for i in range(3):s+=line(X[i],Y(vals[i]),X[i+1],Y(vals[i+1]),c,3)
    for i,(x,v) in enumerate(zip(X,vals)):
        dy=(-11 if task=='U' else 20) if i<=1 else (20 if task=='U' else -11)
        s+=dot(x,Y(v),c)+txt(x,Y(v)+dy,f'{v:.2f}',c,size=16)
sub['slope']=s+end
a=[]
for k,label in [('', '无'),('_sup1','仅 1×'),('_sup6','六倍率')]:
    for tag,r in t.iterrows():
        one=r['one_sp'+k] if k else r.one
        a.append([tag+' · '+label,fmt(one),fmt(r['six'+k]),fmt(r['cal'+k]),delta(r['cal'+k]-one)])
sub['cross']=table('拆分 · 支持度|1× ↑|六路 ↑|六路校准 ↑|净增益',a,[4,5])
sub['base']=table('神经倍率与分数恢复|U 均值 ↑|M 均值 ↑|U 相对 1×|M 相对 1×',[[label,fmt(u),fmt(v),delta(u-t.loc['U','one']),delta(v-t.loc['M','one'])] for label,u,v in [
    (label,*t[key].tolist()) if key else (label,*m.groupby('task').published.mean().loc[['U','M']].tolist()) for label,key in [
    ('1×，无支持度','one'),('逐格六路均值','box'),('线性插值六路均值','linear'),('12d 六路均值','six'),('12d 旧版动态校准',''),('12d 现行校准','cal'),('现行校准 + 六倍率局部支持度','cal_sup6')]]],[3,5])
s=begin(540,390,'分时长的 VUS-PR 增益')+legend()
b=g[g.by=='band'].set_index(['task','group']);base=199
for v in (-10,0,10,20,30,40,50):
    x=base+5.6*v
    s+=line(x,31,x,360,'#637e7c' if v==0 else '#e2e9e6')+txt(x,383,str(v))
for i,(band,name) in enumerate([('1','1'),('2–8','(1,8]'),('9–32','(8,32]'),('33–128','(32,128]'),('129–512','(128,512]'),('>512','>512')]):
    y=52+55*i
    s+=txt(4,y+4,name,a='start',size=16)+txt(4,y+21,f"({b.loc[('U',band),'count']} / {b.loc[('M',band),'count']})",'#6c7d7a','start',12)
    for j,(task,c) in enumerate(colors.items()):
        v=b.loc[(task,band),'gain']*100;x=base+5.6*v;yy=y-6+18*j
        s+=line(base,yy,x,yy,c,10)+txt(x+6 if v>0 else x-5,yy+5,f'{v:+.2f}',c,'start' if v>0 else 'end',14)
sub['duration']=s+end
sub['match']=table('比较对象|U 增益|M 增益|M − U',[['全量文件等权','+10.63','+20.77','+10.14'],['按完全相同的观测去重','+8.73','+17.05','+8.32'],['去掉 GHL 和 Exathlon','+6.47','+8.55','+2.08'],['来源、时长、长度、占比共同配平 · 30 格','+20.18','+19.97','−0.21'],['同一列观测与标签 · 32 组','+12.17','+13.77','+1.60'],['同一列观测、标签与评分容差 · 28 组','+12.73','+11.16','−1.57']],[5])
def link(r):return f'<a class="jump" data-source="{r.group}" data-task="{r.task}" href="#">{r.task} · {r.group}</a>'
sub['sources']=table('拆分与来源|文件|1× ↑|逐格 ↑|12d ↑|校准 ↑|加支持度 ↑|校准前后差|主对照增益|退化数',[[link(r),r['count'],*[fmt(r[k]) for k in ['one','box','six','cal','cal_sup6']],delta(r.correction),delta(r.gain),r.losses] for _,r in g[g.by=='source'].sort_values(['task','gain']).iterrows()])
sub['controls']=table('输入或输出操作|U ↑|M ↑',[[label,*map(fmt,t[k])] for label,k in [('1×','one'),('从 1× 分数生成六路','sham'),('粗尺度错位 · 两次均值','shift'),('对真实输入分别推理','six')]], [3])
sub['rates']=table('倍率|单路 U ↑|单路 M ↑|累计 U ↑|累计 M ↑',[[str(d)+'×',*map(fmt,t['only'+str(d)]),*map(fmt,t['one' if d==1 else 'six' if d==32 else 'upto'+str(d)])] for d in [1,2,4,8,16,32]])
ct=csv('context/summary.csv')
sub['time']=table('时长分组 · 每组 12 条|1× ↑|均值压缩 ↑|中心抽取 ↑|均值后重复 ↑|仅处理输出 ↑',[[label,*[f'{v:.2f}' for v in ct[(ct.band==band)&(ct.metric=='VUS-PR')&(ct.fusion=='calibrated')].iloc[0][['one','mean','center','repeat','output']]]] for label,band in [('≤32 点','<=32'),('>128 点','>128')]])
sub['span']='<div class="note"><b>把原始时间跨度锁回 2048 点。</b> 在相同的压缩输入上，改用 2048/d 的窗口和 512/d 的步长。长组从 67.99% 下降到 44.43%，12/12 条都下降。短组从 46.30% 变成 46.70%。这个干预支持更长视野对持续异常有帮助，但也同时减少了 token 数，改变了窗口边界、归一化与内部尺度可用性。这里不能把 23.56 点全部归给上下文长度。<a href="context/README.md">两轮 H100 对照</a></div>'
e=csv('fusion/by-event.csv')
sub['energy']=table('事件长度|事件|保留率|1× ↑|32× ↑|六路 ↑',[[r.task+' · '+('1' if r.duration=='1' else '>128'),r.events,fmt(r.linear),fmt(r.one),fmt(r.native),fmt(r.six_cal)] for _,r in e[(e.d==32)&e.duration.isin(['1','over128'])].sort_values(['duration','task'],ascending=[True,False]).iterrows()])
sub['gates']=table('分支|文件|六路 ↑|校准 ↑|增益',[[r.task+' · '+{'short':'方差缩放','mild':'背景扣减','strong':'强校准'}[r.group],r['count'],fmt(r.six),fmt(r.cal),delta(r.correction)] for _,r in g[g.by=='branch'].sort_values('task',ascending=False).iterrows()]+[['U · 强校准',0,'无触发','无触发','无样本']])
a=csv('core/attribution.csv')
sub['shap']=table('扣减对象|原背景份额 %|校准后 %|校准贡献',[[str(d)+'×',fmt(v.share_normal_before),fmt(v.share_normal_after),delta(v.shapley)] for d,v in a[a.source=='GHL'].groupby('d').mean(numeric_only=True).iterrows()])
q=csv('channels/groups.csv');q=q[q.group=='unique'].set_index(['split','variant'])
rows=[]
for s,v,title in [('U','single','原单通道'),('U','clone','复制成三列'),('U','clone_off','复制三列并关路由'),('U','sync','同步非线性变换'),('U','noise','原值与两列噪声'),('M','single','第一列'),('M','real','全通道'),('M','real_off','全通道关路由')]:
    r=q.loc[(s,v)]
    rows.append([s+' · '+title,int(r.n),f'{r.one:.2f}',f'{r.six:.2f}',delta(r.gain/100),int(r.better)])
sub['channels']=table('冻结模型的输入|去重后文件|1× ↑|六路校准 ↑|增益|获益文件',rows,[0,2,6])
f['id']=f.task+f.file.str[:3];assert f.id.is_unique
sub['data']=json.dumps(dict(rows=json.loads(f.to_json(orient='records',double_precision=9)),traces=json.loads(text('core/envelopes.json'))),ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('</','<\\/')
sub['js']=text('cases.js')
s=text('report.in')+text('analysis.in')
assert set(re.findall(r'@@(\w+)@@',s))==set(sub)
s=re.sub(r'@@(\w+)@@',lambda x:sub[x[1]],s)
(P/'index.html').write_text(s,encoding='utf8')
print(len(s),'chars')
