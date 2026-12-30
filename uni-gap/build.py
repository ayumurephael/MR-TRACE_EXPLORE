"""Self-contained Chinese research report. Run from any directory."""
from analyze import R,P,merge,read,compile
from html import escape
import json
import numpy as np,pandas as pd

d=compile()
e=read('probe/events.csv.gz')
sources=read('groups.csv').set_index('group')
effects=read('network/effects.csv')
scores=read('network/scores_all.csv')
inj=read('probe/injections.csv.gz')
train=json.loads((R/'training/summary.json').read_text())
phase=read('probe/phase.csv').query('rep>=12')
loc=read('probe/local8.csv.gz')
plateau=read('probe/plateau.csv')
out=[]
def add(s):out.append(s)
def section(k,n,h):
    if out:add('</section>')
    add(f'<section id="{k}"><div class="tag">{n}</div><h2>{h}</h2>')
def table(columns,rows,wrap=False):
    html='<div class="scroll'+(' wrap' if wrap else '')+'"><table><thead><tr>'+''.join('<th>'+s+'</th>' for s in columns.split('|'))+'</tr></thead><tbody>'
    for row in rows:
        html+='<tr>'
        assert len(row)==len(columns.split('|')),row
        for v in row:
            v=str(v);cl='plus' if v.startswith('+') else 'minus' if v.startswith('−') else ''
            html+='<td class="'+cl+'">'+v+'</td>'
        html+='</tr>'
    add(html+'</tbody></table></div>')
def f(x):return f'{x:.2f}'
def p(x):return f(x*100)
def sig(x):return f'{x:+.2f}'.replace('-','−')
def bars(data,scale=100,div=False):
    add('<div class="chart'+('' if div else ' phase')+'">')
    for key,x in data:
        start=50+min(0,49*x/scale) if div else 0
        w=abs(x)*(49 if div else 100)/scale
        color='var(--p)' if x>0 and div else 'var(--t)'
        add(f'<div class="barline"><span>{key}</span><div><i style="left:{start:.3f}%;width:{w:.3f}%;background:{color}"></i></div><b>{sig(x) if div else f(x)+"%"}</b></div>')
    add('</div>')
def note(x):add('<p class="note">'+x+'</p>')
def call(x):add('<div class="call">'+x+'</div>')
def effect(group,arm,col='mean_pp'):
    return effects[(effects.group==group)&(effects.arm==arm)][col].item()
def row(n):return d[d.file.str.startswith(str(n)+'_')].iloc[0]
section('protocol','01　/　先对齐分母','最初看到的 11.72 点，包含了不同的评分区间')
add('<p>本次只研究 MR-TRACE 19k 的原始 1×。保留模型内部 1、8、32 倍的特征计算，去掉外部多倍率输入、分数恢复、校正和局部支持度。Time-RCD 使用 TSB-AD 适配器与作者发布的单变量权重。指标为每个文件独立计算的 VUS-PR，再按文件等权平均。下文得分以百分数表示，差值为 <b>Time-RCD 减 MR-TRACE</b>，单位为百分点。干预表另标相对基线的变化。</p>')
protocol=[['原问题的两个数字','不同',p(d.mr.mean()),p(d.tr_published.mean()),sig(100*(d.tr_published-d.mr).mean())]]
for text,m,t in [('整条输入，整条评分 · 主对照','mr','uni'),('整条输入，裁分数至后缀 · 整段周期','tail_crop_mr','tail_crop_uni'),('仅输入后缀 · 整段周期','tail_mr','tail_uni'),('仅输入后缀 · 提交文件周期','pub_mr','pub_uni')]:
    protocol.append([text,d[m].count(),p(d[m].mean()),p(d[t].mean()),sig(100*(d[t]-d[m]).mean())])
table('输入与计分方式|文件|MR-TRACE ↑|Time-RCD ↑|差值',protocol)
note('官方逐文件 CSV 中的 350 行输出长度均为全长减去训练前缀。277_NEK 的后缀没有正例，提交记 0，配对后缀实验统一剔除。若同样补 0，两者为 44.57% 和 52.31%。独立重测与原提交的细小差异保留，未将重测值替换为榜单值。周期指 VUS 的范围参数，与模型窗口长度分开控制。')
call('同为整段时差距为 8.55 点，双方独立读取后缀并使用相同提交周期时为 7.77 点。因而计分口径能解释部分表面差距，余下的差距在两套配对条件下都存在。')
section('sources','02　/　350 条序列 · 23 个来源','Exathlon 和 YAHOO 集中了大部分净差距')
s=sources.loc[sorted(d.source.unique())].sort_values('contribution',ascending=False)
add('<p>每个来源的贡献等于该来源所有文件的差值之和除以 350。紫色向右表示 Time-RCD 领先，绿色向左表示 MR-TRACE 领先。正负项会抵消，因此单组对净差值的占比不代表因果解释率。</p>')
bars([(k,g.contribution) for k,g in s.iterrows() if abs(g.contribution)>.3],5.6,True)
call('Exathlon 贡献 +5.48 点，YAHOO 贡献 +2.76 点。两者之外的 290 条净差仅 +0.37 点。这个均值仍掩盖了 UCR、OPPORTUNITY 的劣势和 SMD、WSD、SMAP 的优势。')
add('<details><summary>展开 23 个来源的分数、胜场和净贡献</summary>')
table('来源|文件|独立观测＋标签|MR ↑|Time-RCD ↑|Time-RCD 胜|均差|净贡献',[[k,int(g.files),int(g.uniq),f(g.mr),f(g.uni),int(g.tr_wins),sig(g.gap),sig(g.contribution)] for k,g in s.iterrows()])
add('</details>')
a=sources.loc['all'];b=sources.loc['unique']
note(f'观测值与标签联合去重后有 336 个组合，取每组清单第一条的差距为 {sig(b.gap)} 点。按组合内均值再等权聚合为 {sig(d.groupby(["obs_sha","label_hash"]).gap.mean().mean())} 点。23 个来源等权为 {sig(s.gap.mean())} 点。按来源整簇有放回抽取 10,000 次并保留各簇文件量，主差距的 95% 百分位区间为 [{f(a.lo)}, {f(a.hi)}]，跨过零。不能据此断言新来源一定有相同优势。')
add('<h3>按每个文件的异常持续时长中位数拆分</h3>')
table('时长 / 点|文件|MR ↑|Time-RCD ↑|差值|对总体贡献|MR 覆盖 ↑|Time-RCD 覆盖 ↑',[[k,int(g.files),f(g.mr),f(g.uni),sig(g.gap),sig(g.contribution),f(g.mr_cov),f(g.uni_cov)] for k,g in zip(['1','>1 至 32','>32 至 128','>128 至 512','>512'],[sources.loc[x] for x in ['1','(1,32]','(32,128]','(128,512]','>512']])])
note('覆盖率在每个文件的正常点上固定 5% 误报预算，阈值并列时按剩余预算分摊，再按文件等权。标签只用于评分、干预解释和分组。按事件等权的结果见 intervals.csv，密集标注文件会改变加权方向。')
section('model','03　/　结构与参数','单通道时，两个模型真正执行了哪些计算？')
table('计算位置|MR-TRACE · 19k|Time-RCD · U',[
['输入与位置','逐窗中位数与 IQR，截断到 ±30。2,048 点，步长 512，末窗右对齐。','整条输入 z 标准化。至多 15,000 点，互不重叠，末窗复制末点并掩码。'],
['表示','8 点一块，拼观测位、行掩码和统计量，带非线性修正的投影进入 256 维时间流。','16 点一块，线性投影到 512 维。发布实现使用旋转位置编码。'],
['骨干','8 层、8 头。内部三尺度共享编码器，再用 ATF 回到细尺度。单通道精简路径删去无效关系计算。','8 层、8 头。单一网格；单通道没有可区分的身份偏置。'],
['读出','每块展开为 8×512，双种子池化后拼接、压缩、归一化、标量投影。重叠区取 logit 均值。','每块展开为 16×256，逐点 256→128→2，取类别 1 概率。'],
['权重','单、多变量混合训练，检测、根因与掩码重建共同优化。','适配器按通道数选择不同权重。U 快照配置为 1 个变量，M 快照为 8 个。']],True)
add('<h3>保留 Time-RCD 的单变量推理图，只替换参数</h3>')
table('完整 350 条|VUS-PR ↑|正常误报 1% 覆盖 ↑|正常误报 5% 覆盖 ↑',[[label,p(d[k].mean()),p(d[k+'_cov1'].mean()),p(d[k+'_cov'].mean())] for label,k in [('MR-TRACE 1×','mr'),('Time-RCD · M 参数转入单通道','multi'),('Time-RCD · U 参数','uni')]])
call('同一个 Time-RCD 单通道网络，只换权重就从 43.33% 升到 49.07%，差 5.74 点。这证明训练得到的参数很重要。不能将 5.74 点全算给单变量语料，两个快照还存在训练进度、目标和生成分布等未控制差异。')
note('严格加载单通道图的所有同名参数。M 多出的 8 个二值通道偏置张量共 128 个标量，在单通道时每头只给同一行的有效键加同一个常数，在 softmax 中抵消。转入 M 参数只用于诊断。该对照与后面的窗口分解有重叠，数值不能相加。')
add('<h3>14 条冻结前向路径，逐项隔离结构</h3>')
names=['原生精简单通道','完整网络单通道','直接使用细尺度，绕开 ATF','屏蔽 8×','屏蔽 32×','清空全部统计量','清空细尺度统计量','清空中粗统计量','两个种子取同一均值','种子归零','移除池化 FFN','绕开整个池化模块','移除压缩的非线性修正','交换两种子输出']
arms=['reference','full_1c','fine_only','no_8','no_32','zero_stats','zero_fine_stats','zero_coarse_stats','shared_seed','no_seed','no_pool_ff','skip_pool','skip_correction','swap_seed']
table('冻结干预|VUS-PR ↑|相对原生|时长 ≤32 的变化|时长 >128 的变化',[[n,f(effect('all',k)),*[sig(effect(gr,k,'delta_pp')) for gr in ['all','up_to_32','over_128']]] for n,k in zip(names,arms)])
add('<p><b>单变量时，PMA 只能给唯一的有效值权重 1。</b> 两个查询仍经种子残差与前馈变换。完整和单通道路径在 18,160,361 个点上的最大 logit 差为 0。共享、清零或交换种子都改变不到 0.013 点。直接去掉整个 PMA 又会破坏下游已学会的输入分布，所以 7.85% 无法预测重新训练的直连头表现。</p>')
note('本表内部重推基线为 40.5217%，历史缓存为 40.5208%。各项消融只相对同批重推。屏蔽 8× 对短组有帮助，对长组有损。两个持续中位数都为 1 的 YAHOO 实例中，绕开 ATF 使 657 从 46.99 升到 100.00，806 从 100.00 跌到 2.78。')

section('window','04　/　交叉干预','长异常需要多长的参照？')
add('<p>保持权重冻结，让两个模型分别使用同一输入、归一化和窗口网格。以下网格均补一个右端对齐的末窗，重叠 logit 等权平均。Time-RCD 使用正负类 logit 差，单独核对概率与末窗补齐的影响。实验同时改变了模型能看到的跨度和输入的统计参照，必须分开解释。</p>')
table('窗口 / 步长|标准化|MR ↑|Time-RCD ↑|同网格差值',[[name,desc,p(d['mr_'+z+'_'+k].mean()),p(d['tr_'+z+'_'+k].mean()),sig(100*(d['tr_'+z+'_'+k]-d['mr_'+z+'_'+k]).mean())] for k,name in [('overlap','2,048 / 512'),('short','2,048 / 2,048'),('long','15,000 / 15,000')] for z,desc in [('r','逐窗 IQR'),('z','全局 z')]])
add('<h3>从 MR 原生到 Time-RCD 原生，每次只换一个因素</h3>')
cs=['checkpoint_stack','window_grid','normalization','native_execution']
cn=['模型和权重一起换','换窗口网格','换标准化规则','原生实现残差']
table('分组|文件|模型与权重|窗口网格|标准化|实现残差|合计',[[label,len(g),*[sig(g[k].mean()) for k in cs],sig(g[cs].sum(axis=1).mean())] for label,g in [('全体',d),('单点中位数',d[d.duration==1]),('中位数 >512',d[d.duration>512]),('Exathlon',d[d.source=='Exathlon']),('YAHOO',d[d.source=='YAHOO'])]])
note('对三个二值因素的六种替换顺序取平均边际变化，即 2³ 全因子 Shapley 分摊。加上末窗处理、核函数和输出表示等原生实现残差，逐文件还原两原生路径的差距。模型项共同包含结构、训练和权重，无法从中单独识别注意力的贡献。该分摊依赖所选起终点。')
add('<div class="pair"><div><h3>持续中位数 &gt;512 · 59 条</h3>原生差距 +40.60 点。统一为长窗全局 z 后只剩 +4.64 点，统一为短窗逐窗 IQR 后为 −0.95 点。只改变 MR 的窗口网格、保留逐窗 IQR，得分从 25.36% 升至 63.18%。</div><div><h3>持续中位数为 1 · 46 条</h3>原生重推差距 +27.47 点。同长窗全局 z 仍为 +29.91 点，同短窗逐窗 IQR 仍为 +27.43 点。MR 保持逐窗 IQR 改长窗，反而损失 2.18 点。这个问题需要检查时间分辨率和监督。</div></div><p>整组平均分摊中，换窗口网格占 +6.76 点；统一短窗逐窗 IQR 时 MR 领先 3.89 点，统一长窗全局 z 时 Time-RCD 领先 5.30 点。这种反转说明模型和输入存在交互，不能把 +0.37 点的模型项解读成两套架构等价。</p>')
add('<h3>固定短窗和统计量，只改变估计参照的范围</h3>')
table('是否有异常占至少半窗|文件|逐窗 IQR ↑|全局 IQR ↑|Δ IQR|逐窗 z ↑|全局 z ↑|Δ z',[[k,len(g),p(g.mr_local_iqr.mean()),p(g.mr_global_iqr.mean()),sig(g.scope_iqr.mean()),p(g.mr_local_z.mean()),p(g.mr_global_z.mean()),sig(g.scope_z.mean())] for k,g in [('全部',d),('有',d[d.dense]),('无',d[~d.dense])]])
note('固定 2,048 / 512。全局统计可使用整条待测序列，适用于离线反事实分析。分组用真实标签，只检查参照漂移。非因果在线部署需另测仅使用过去的版本。')
add('<p>在存在半窗异常的 65 条序列中，异常点相对全局中心的逐窗中位数漂移明显更大。按文件计算异常点绝对幅度均值后取中位数，该值由全局 IQR 下的约 3.64 降至局部 IQR 下的 1.48。只有 8 条存在整窗全异常。漂移、信号衰减和最终排名变化要分开看。仅比较两组都有样本的 10 个来源，先计算来源内效应差再等权，IQR 的组间差距缩小到约 1.21 点。</p>')
add('<h3>把同一段背景整体抬高，追踪中部为什么没有报警</h3>')
add('<p>对白噪声、AR(1) 与带噪周期各生成 8 条背景。12,288 点中间 4,096 点加上 ±6 个背景标准差，再与干净输入逐点配对。对完全落入平台的窗口，中心化满足 <b>norm(x + c) = norm(x)</b>。两路窗口归一化后最大差仅 1.91×10⁻⁶。若所有可见窗口都在平台内部，单靠这些输入就无法识别常数偏移。</p>')
v=plateau[plateau.norm=='iqr']
table('模型|输入 / 归一化|边缘覆盖 ↑|中部覆盖 ↑|全事件覆盖 ↑|中部响应幅度',[[label,text,p(z.boundary.mean()),p(z.middle.mean()),p(z.coverage.mean()),f'{z.response.mean():.3g}'] for model,label in [('mr','MR-TRACE'),('uni','Time-RCD')] for w,scope,text in [(2048,'local','短窗 · 逐窗'),(2048,'global','短窗 · 全局'),(12288,'global','整段 · 全局')] for z in [v[(v.model==model)&(v.steps==w)&(v.scope==scope)]]])
note('上述表统一用 IQR。边缘为首尾各 512 点，中部为居中 1,024 点，覆盖的误报预算为 5%。响应是干预前后 logit 或正负类差值的平均绝对变化，只在模型内部比较。全局归一化恢复了输入差异，但 MR-TRACE 的平台中部覆盖仍很低。模型如何解释稳定状态也是瓶颈。z 对照见 plateau.csv。')
section('point','05　/　从合成干预回到真实事件','模型发现了异常块，能指出块内哪一点吗？')
add('<p>用同样的 2,048 点窗口和同样的背景，在固定位置注入持续 1 到 768 点的 ±3σ 或 ±6σ 偏移，改变块内相位。对每种白噪声、AR(1) 和带噪周期背景使用 8 个重复，短注入做 16 个相位，其余做 4 个。共 2,304 个配对样本，5 条路径，11,520 行结果。相位复用背景，不把它们当作独立统计样本。</p>')
table('注入长度|情形数|MR · IQR ↑|MR · z ↑|Time · z ↑|Time · IQR ↑|Time M 权重 · z ↑',[[int(k),len(g)//5,*[p(g[g.model==h].cover1.mean()) for h in ['mr','mr_z','uni','uni_iqr','multi']]] for k,g in inj.groupby('length')])
note('指标为 1% 正常点误报预算下的正点覆盖率，不是 VUS-PR。单点实验中，MR 放宽至前后各 8 点后的命中均值从 47.0% 升至 59.7%，仍低于 Time-RCD 精确命中的 89.1%。仅有错位无法解释全部漏检。')
add('<h3>在同一块内轮流改变 8 个位置，沿网络解码位置</h3>')
add('<p>每个背景都保留一份干净对照。对块内 8 个不同位置逐一注入单点，记录各层相对干净输入的绝对激活变化，展平并做 L2 归一化。用前 12 个重复估计 8 个位置各自的中心，在后 12 个独立重复上按最近中心识别位置。共 576 条拟合、576 条留出。橙色细线为随机八选一的 12.5%。</p>')
bars([(label,100*phase[k].mean()) for k,label in [('token','输入投影'),('b1','第 1 层'),('b4','第 4 层'),('b8','第 8 层'),('atf','ATF 融合后'),('unpatch','展开到点'),('pool','PMA 后'),('final','最终线性层前'),('logits','8 维分数')]])
add('<div class="call"><b>位置信息在编码器里已经变得难以读出。</b> 这个简单探针在输入投影后能识别 99.83%，第八层只剩 40.28%。在同一批留出样本上，直接取预测最高点命中 14.76%。异常点 logit 平均抬高 1.035，另 7 个点平均抬高 1.025。因而需要同时检查编码与点级监督，单改 PMA 查询不足以处理这个现象。</div>')
note('这是对特定探针可读性的测量。各层维度与特征几何不同，探针下降不能证明信息不可逆消失。干净对照仅用于定位机制，实际检测无法访问该对照。')
add('<h3>真实单点与读出替换</h3>')
add('<p>只使用合成单点训练一个线性诊断头。每个块的 8 个位置特征减去块内均值，目标为独热标签减 1/8。岭系数固定为 0.01 × trace(XᵀX) / 特征维数。对每个特征层独立拟合，迁移到 TSB-AD-U 时直接对特征取线性分数，未用真实数据重拟合。</p>')
probe=read('probe/point_probe.csv')
table('读出|合成跨背景定位 ↑|真实事件等权 ↑|真实文件等权 ↑|全 350 条 VUS-PR ↑',[[name,p(probe[k].mean()),p(loc[k].mean()),p(loc.groupby('file')[k].mean().mean()),p(d[k].mean())] for k,name in [('logit','MR 原头 · FP32'),('unpatch','展开处线性探针'),('pool','池化后线性探针'),('final','最终隐藏态线性探针')]]+[['Time-RCD 原头','未做该线性拟合',p(loc.uni.mean()),p(loc.groupby('file').uni.mean().mean()),p(d.uni.mean())]])
note('真实定位使用从时间 0 对齐的 8 点候选区，要求区内只有一个单点异常且 8 点齐全。47 个文件共 6,865 例，Stock 占 5,041 例。两模型比较相同 8 个时刻，Top-1 并列均分。合成跨背景为轮流留出一类背景，真实迁移前用所有合成单点拟合。实际投影可能跨窗口错位，因此描述的是输出定位能力。')
call('展开处线性探针对块内定位有改善，代价是全序列 VUS-PR 掉到 28.53%。在知道哪一个块异常的前提下定位，与从整条序列筛出这个块，是两个不同的任务。还需保留整段正常参照和跨块分数排序。')
add(f'<p>原 1× 缓存中每文件平均的重复值占比为 {p(d.mr_ties.mean())}%，使用原始参数全 FP32 前向后降到 {p(d.fp32_ties.mean())}%。VUS-PR 仅由 40.52% 变成 {p(d.logit.mean())}%。Time-RCD 改用正负类 logit 差为 {p(d.margin.mean())}%。输出量化和激活饱和都解释不了本次主差距。</p>')
section('train','06　/　实际已见训练样本','单变量窗口采到了，孤立点得到的监督却很少')
add('<p>从第 19,000 步的训练账本逐项核对 456,000 次窗口访问。65,250 个单变量窗口占 14.31%，接近七种通道宽度均分。读取每个 U 窗的有效标签，并随机抽 1,024 个完整更新核算损失分母。下面的分母统一是各自有效的异常正点数。</p>')
table('样本|正点数|左右均有效正常的孤立点|占正点比例|测试 ÷ 训练',[
 ['训练 · 全部 U 窗','8,988,882','2,097','0.02333%','61.17×'],['训练 · 仅整窗有效','2,454,907','638','0.02599%','54.91×'],['TSB-AD-U · 完整序列','808,453','11,536','1.42692%','参照']])
add('<p>训练中外观看似单点的 28,379 段里，绝大多数邻接缺失、未知或边界。严格单点只在 1,024 个抽样更新的 103 个中出现，占全部检测 BCE 系数约 3.98 ppm。这个比例衡量损失权重，不能直接当作梯度占比。也没有证据能从 Time-RCD 权重反推其训练时的对应比例。</p>')
call('28 条完全由单点组成的序列上，MR-TRACE 为 44.78%，Time-RCD 为 86.77%，贡献 3.36 点总差距。但它们来自 YAHOO 与 UCR 两个来源。在持续中位数为 1 的 46 条中，剔除 YAHOO 后均差从 27.45 点降至 9.49 点。监督稀缺是需要验证的训练假设，无法单独解释所有来源。')

section('cases','07　/　可检索的完整案例库','回到分数曲线，检查相反的例子')
add("""<p>默认放大持续时长最接近本文件中位数的事件，同长取第一起。显示事件和分数均基于原始 1×。下方三项干预显示整条文件的 VUS-PR，便于判断同一例对延长窗口、扩大标准化范围和绕过 ATF 的响应。</p>
<div class="tools"><button data-case="788">788 · 单点漏检</button><button data-case="815">815 · 长窗恢复</button><button data-case="859">859 · 两模型依赖长窗</button><button data-case="534">534 · MR 领先</button><button data-case="657">657 · 绕开 ATF 改善</button><button data-case="806">806 · 绕开 ATF 退化</button></div>
<div class="tools"><select aria-label="来源" id="src"></select><select aria-label="排序" id="order"><option value="tr">Time-RCD 领先优先</option><option value="mr">MR 领先优先</option><option value="both">共同低分优先</option><option value="id">按编号</option></select><input id="search" placeholder="搜索文件名或编号" aria-label="搜索"><span id="num"></span></div>
<div class="tools"><select aria-label="文件" id="file"></select><button id="prev">上一条</button><button id="next">下一条</button></div>
<div id="card"><h3 id="name"></h3><small id="brief"></small>
<div class="quad"><div>MR 原始 ↑<b class="mr" id="caseMr"></b></div><div>Time-RCD ↑<b class="tr" id="caseTr"></b></div><div>两者差值<b id="caseDiff"></b></div><div>Time M 权重 ↑<b id="caseMulti"></b></div></div>
<div class="tools"><button id="zoom"></button><button id="mode"></button></div>
<div class="scroll"><svg id="curves" role="img" aria-label="异常时间段、观测与两个模型的逐点分数" viewBox="0 0 1040 392"></svg></div><small id="chartnote"></small>
<p id="caseText"></p>
<div class="tools"><span>MR 整段 VUS-PR 对照 ↑　</span>长窗 IQR <b id="caseLong"></b>　短窗全局 IQR <b id="caseGlobal"></b>　绕开 ATF <b id="caseAtf"></b></div></div>""")
add('<div class="pair"><div><h3>788 · 单点</h3>全长只有 1,680，两个模型都能看完整条输入。MR 的 IQR 与 z 分数都不到 0.14%，Time-RCD 在两种标准化下都达到 100%。加长窗口对它没有帮助。</div><div><h3>815 · 持续异常</h3>MR 保持逐窗 IQR，将窗口网格从 2,048 / 512 换为 15,000 / 15,000，得分由 14.80% 上升到 89.78%。只把短窗改为全局 IQR，反而降到 7.11%。长上下文与全局统计量不能互相替代。</div></div>')
section('decision','08　/　结论与可证伪的下一步','先找回参照，再把异常压回正确的时间点')
table('优先级|现有证据|下一步独立对照|什么结果会推翻判断',[
['1　长期参照','长异常对时间网格高度敏感。常数平台的中段会被局部中心化抹掉。','保留原 8 点细流，额外让同一编码器读取更长上下文。固定更新点数，分别改变时间跨度和归一化范围。','在独立背景上，中段覆盖与正常点误报没有同步改善，或收益完全由标签容忍区提供。'],
['2　点级定位','输入投影能读出位置，最终分数给块内 8 点几乎相同的增量。','比较原头、重拟合的直连头、保留早期特征的逐点残差头。将块级证据加上块内零均值残差，单独验证块间排序和块内定位。','块内命中提高但文件 VUS-PR 下降，或只有见过的背景获益。现有线性探针已显示这类风险。'],
['3　有效监督','真实消费的监督中，左右都正常的孤立点稀少。','固定 seed、窗口预算与更新数，交叉控制严格单点注入比例和点级/事件均衡损失。保持总正类权重，保留长段。','按背景及来源留出后，只有 YAHOO 提升，或牺牲长段与多变量性能。'],
['4　训练专门化','Time-RCD 同一推理图换参数相差 5.74 点。','同一初始化比较混合训练、U 曝光提高、U 轻量读出适配。控制总样本量和 U 正点分布，分别报告 U 与 M。','改变 U 曝光后增益消失，或仅训练过的来源提高。']],True)
add('<p class="call orange">本次没有改写模型权重，也没有根据测试集标签选择推理规则。诊断读出只拟合合成注入。窗口反事实仅用于定位问题，未向榜单提交。新架构是否改进，仍需独立验证集、配平训练和未用于本次分析的测试数据。</p>')
add("""<h3>证据与复现入口</h3><p><a href="README.md">运行顺序与环境</a> · <a href="files.csv">350 条配对结果</a> · <a href="groups.csv">分组与来源</a> · <a href="probe/events.csv.gz">16,308 个事件</a> · <a href="windows/README.md">窗口与归一化</a> · <a href="network/README.md">14 路消融</a> · <a href="training/README.md">训练审计</a></p>
<p class="note">实现核对使用 <a href="https://github.com/ayumurephael/Multi-resolution-TRACE/tree/331bace4fc8f5f7aaabbd5bf4ab4abbc4c2c2678/shifted_attention/evaluation">MR-TRACE 推理源码</a>、<a href="https://github.com/ayumurephael/TSB-AD/blob/5ede87ac45a10b3154580a6158f57c2c0774aa3d/TSB_AD/models/Time_RCD.py">Time-RCD 适配器快照</a> 和 <a href="https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/benchmark_exp/leaderboard_results/Uni_Time_RCD.csv">TSB-AD 逐文件提交</a>。训练设计可参见 <a href="https://proceedings.mlr.press/v306/lan26b.html">Time-RCD 论文</a>。这里的 15,000 是评测适配器推理上限，和论文描述的预训练长度分别核对。主表中的配对数值均取自本研究。</p></section>""")
z=json.loads((P/'zoom.json').read_text())
traces=json.loads((P/'traces.json').read_text())
atf=scores.set_index('file').fine_only
events={name:g[['start','stop']].to_numpy(int).tolist() for name,g in e.groupby('file')}
records=[]
for r in d.itertuples():
    rr=lambda v:round(v*100,6)
    records.append(dict(**z[r.file],file=r.file,id=r.file[:3],src=r.source,ev=r.events,n=r.n,med=r.duration,period=r.period,
                   mr=rr(r.mr),tr=rr(r.uni),cov=rr(r.mr_cov),tc=rr(r.uni_cov),dense=r.dense,atf=rr(atf[r.file]),
                   multi=rr(r.multi),global_iqr=rr(r.mr_global_iqr),long=rr(r.mr_r_long),runs=events[r.file],ranks=traces[r.file][1:3]))
s=(R/'report.in').read_text(encoding='utf8').replace('@@BODY@@','\n'.join(out)).replace('@@DATA@@',json.dumps(records,separators=(',',':'),allow_nan=False).replace('</','<\\/')).replace('@@JS@@',(R/'cases.js').read_text(encoding='utf8').rstrip())
(R/'index.html').write_bytes((s.rstrip()+'\n').encode('utf8'))
