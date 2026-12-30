# 单倍率交叉控制的复现协议

## 比较口径

本目录的结果仅适用于 TSB-AD-U 的 350 个完整文件。每个文件读入后先执行 dropna()，使用第一个数据列和 Label，保留整段，包括文件名所示的训练前段。先在每条序列上单独算 VUS-PR，再对文件等权平均。与只在后缀计分或仅输入后缀的实验分开解读。没有使用外部六倍率、分数校准、邻域支持或微调。原模型内部的多分辨率计算保持不变。长窗变体为机制探针，未按效果择优。

- manifest.csv 固定 350 文件、23 个来源、18,160,361 个时间点。sha 为原始 CSV 的 SHA-256。period 是既有 TSB-AD 整段滑动指标半径参数，对同文件所有分数共用。positive 和 duration 仅用于校验、分组及事后诊断，后者是连续异常段长度的中位数，单位为采样点。短序列来源的同一序列可能与其他序列高度依赖。
- cases.csv 取自并行的网络探针，按 duration 取五层各 15 个文件，界限为等于 1、(1,32]、(32,128]、(128,512] 以及大于 512。这个 75 文件集用来先分离归一化作用范围和估计方法。其余 275 文件通过 extend.py 补齐。两部分不重叠。分层用到真实标签，模型输入与分数均不使用标签。
- baseline.csv 的 single、tr_full 是此前逐文件存档，分别来自 19k MR 1× 和 Time-RCD Uni 完整序列。它们仅供重放误差比较。独立重跑的主对照采用 results.csv。
- 所有推理都是离线双向方式。整段统计量使用整条未标注输入。在在线预警里，包含未来输入的统计量不可直接采用。

## 模型与执行

|项目|MR-TRACE 19k|Time-RCD Uni|
|---|---|---|
|推理代码|[Multi-resolution-TRACE](https://github.com/ayumurephael/Multi-resolution-TRACE/tree/331bace4fc8f5f7aaabbd5bf4ab4abbc4c2c2678/shifted_attention/evaluation)|[TSB-AD/Time_RCD.py](https://github.com/ayumurephael/TSB-AD/blob/5ede87ac45a10b3154580a6158f57c2c0774aa3d/TSB_AD/models/Time_RCD.py)|
|权重|[MR-TRACE-19k](https://huggingface.co/ayumurephael/MR-TRACE-19k)|[Time-RCD](https://huggingface.co/thu-sail-lab/Time-RCD/tree/main/best_model) 中 pretrain_checkpoint_best_uni.pth|
|权重 SHA-256|85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324|be8906c6a62f16cedd8fe0fe48ef11c4363099633ed6ba8780af819337f7ffaa|
|原生读出|单通道特化模型的 reader.view，直接输出 logit|decision_function 输出二分类 softmax 的正类概率|
|原生时间窗|最多 2,048 点，步长 512，末端另补右对齐窗，重叠平均 logit|最多 15,000 点，步长等于窗长，末段复制最后一点并用 mask 排除填充|
|原生归一化|逐窗稳健归一化|全序列 z-score|
|数值路径|H100 BF16 autocast，保留发布版权重精度，禁用 CUDA Graph 捕获|H100 FP32，原生分批大小 4，官方 HP_list 中的 64 只改分批大小|

执行环境为 NVIDIA H100 PCIe、PyTorch 2.10.0+cu128。关闭 TF32 和 cuDNN 非确定性卷积。Time_RCD.py 的 SHA-256 为 5f6ae891cb7275e580825937edb9f9e04f10a2d242096a49f1f790003ea33314。mr.hopper=False 在 reader 构建后设置，仅跳过图捕获。长窗的统一控制每批最多 2 窗，短窗最多 12 窗。每个新窗口只参与一次同组分数，分批不会决定归一化参数。原生日志最后一列为 PyTorch 最大保留显存 MiB，不含 CUDA 上下文，不是端到端速度榜单。

## 控制变量

固定任一模型、任一窗口和任一归一化，直接将标准化后相同的 float32 张量输入两个检查点。模型内部原有 patch 拆分不变。Time-RCD 控制读出为同一位置正类 logit 减负类 logit，等于对数几率。MR 控制读出为标量 logit。各窗口对同一点的有限 logit 算术平均，累加器 float64。这样避免先转概率导致饱和和重叠前非线性。原生读出与该控制读出分别保留。

每个文件长 n，指定上限 W、步长 H，令 w=min(n,W)。从 0 开始每 H 移动，保留能完整读到 w 点的起点。若最后起点不是 n−w，再补这个起点。因此 short 和 long 也允许最末两个窗口重叠。所有控制窗口没有输入级补齐，模型内部自身的 patch 补齐仍生效。三种几何为 long=15000/15000，short=2048/2048，overlap=2048/512。long 与 short 隔离指定窗口长度，short 与 overlap 隔离步长和覆盖。对 n≤2048 的文件三种输入几何相同。

归一化在单条序列或单个窗口内执行，统计量均不跨文件。IQR 操作先算中位数 m 与四分位距 q，若 q≥0.001 则除数为 max(0.001, q/1.349)，否则为 1。取 (x−m)/除数 并截断到 [−30,30]。z 操作为总体标准差，低于 1e−8 时除数为 1，不截断。符号 r 表示逐窗 IQR，z 表示全局 z。两者同时改变估计量、统计范围和截断，因此另外在 overlap 中交叉 local/global 与 iqr/z。用 global_iqr−local_iqr 或 global_z−local_z 才能单独解释作用范围。在相同范围下比较 IQR 与 z 仍包括截断和低方差回退的影响。

results.csv 的列由模型 mr 或 tr、归一化 r 或 z、窗口 long / short / overlap 组成，例如 mr_z_long。两个 native 列另记。raw_diff 是 MR 原生与统一 r_overlap 每个点的 logit 最大绝对差。factor.csv 记录 75 个文件的四组短窗归一化、两种模型。extended.csv 记录另 275 个文件的两组补充归一化。normalization.csv 将 350 文件统一合并，重合的两格优先采用主实验。所有原始文件中的 VUS-PR 都是 0 至 1 小数；汇总表中水准乘 100，差值为百分点。

## 分解及统计边界

从 MR、overlap、逐窗 IQR 三个因素出发，逐步换成 Time-RCD、long、全局 z。枚举因素的六个次序，每次取前后两格的同文件 VUS-PR 差，再对次序平均，得到顺序平均的边际贡献。三项和严格等于 tr_z_long−mr_r_overlap。再加 tr_native−tr_z_long 和 mr_r_overlap−mr_native 两部分形成的 native_execution，得到 tr_native−mr_native。脚本按文件验证恒等式。贡献值可能为负。窗口因素同时包含长度、步长与覆盖，逐步对照可进一步分清。模型因素包含网络、训练目标、数据、检查点和精度路径等，不能将其单独归因为结构差异。非线性交互由顺序平均分摊，没有唯一的物理因果分配。

paired.csv、factor_pairs.csv、normalization_pairs.csv 的 delta 为左列减右列。按来源整组有放回抽取与原来源数相同的组，组内文件随来源重数一起进入均值，10,000 次、种子 1702，取 2.5% 与 97.5% 分位。区间描述对来源构成的敏感性。来源少、同源重复或仅单来源时区间不能当成独立泛化保证。没有因显著性筛选结果。by_source.csv 和 normalization_by_source.csv 用于追踪来源集中性。

occupancy.py 只读取标签做事后几何解释。对每个真实异常点，先平均所有覆盖该点窗口，再在文件内平均。fraction 是所见窗口的平均异常占比，majority 是占比至少一半的窗口权重，without_normal 是占比为 1 的权重，blind 是所有覆盖窗都不含正常点的异常点比例，majority_any 是至少一窗占比过半或相等的异常点比例。以 overlap_majority>0 标记存在至少一个过半或恰半异常短窗，依据是中位数的 50% 破坏点。异常必须分布相对分离时才更可能拉动局部中位数。该事后分组绝不用于选模型或输出分数。new_any_half 和 new_never_half 是去除 75 文件先导集后的描述性复核，不能视为外部验证集。

reference_shift.py 沿每个点的同一组覆盖窗计算局部中位数相对全局中位数的绝对偏移，除以全局 IQR 规则给出的尺度，随后按正负标签分开取均值。global_abs 和 local_abs 为两种标准化后 |输入| 的平均值。relative_attenuation 为全局的异常−正常幅值差减去局部的同一差。fallback 与 clip 是局部除数回退和裁剪触发的频率。这些数值测量输入变化，不使用任何额外统计分数代替模型输出。异常持续时长、目标领域和信号形态会同时影响窗口占比及性能，分组间的差不能直接视为纯因果效应。

## 复跑

将 MR 和 TSB-AD 上述版本源码根目录置于 PYTHONPATH。准备 Python、PyTorch、NumPy、pandas、scikit-learn 和两仓库依赖。DATA 是包含 TSB-AD-U 子目录的数据根，MR 与 TR 为本地权重路径。以下为 Bash 复现实例，使用一个可用 GPU，新建空目录以免触发续跑机制。

~~~bash
export CUDA_VISIBLE_DEVICES=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NVIDIA_TF32_OVERRIDE=0
mkdir -p replica
python -Bu windows.py --data "$DATA" --mr "$MR" --tr "$TR" --out replica/results.csv > replica/run.log
python -Bu factorial.py --data "$DATA" --mr "$MR" --tr "$TR" --out replica/factor.csv > replica/factor.log
python -Bu extend.py --data "$DATA" --mr "$MR" --tr "$TR" --out replica/extended.csv > replica/extended.log
python occupancy.py --data "$DATA"
python reference_shift.py --data "$DATA"
python summarize.py --results replica/results.csv --factor replica/factor.csv --out replica
python normalize_summary.py --results replica/results.csv --factor replica/factor.csv --extended replica/extended.csv --out replica
~~~

只重算归档汇总可直接执行 python summarize.py 与 python normalize_summary.py。三份推理脚本按文件断点续跑，改配置或权重时请另用空路径。vusgrid.py 实现 250 阈值下的 VUS-PR 多向量并行计算。可用 python verify_grid.py --data "$DATA" --cache "$CACHE" 做独立对照，CACHE 指仓库 logits/eval/U。metric_parity.csv 取按长度乘 (period+1) 最小的 8 个真实缓存及两个含边界、重复分数和重合扩展区间的构造测试，逐一调用官方 generate_curve 的 opt 版本。该检查验证实现的一部分，不冒充 350 条全部逐值检验。
补充检查使用 python sensitivity.py。groups.csv 对齐主项目清单中的 obs_sha 和 label_hash。duplicate_control.csv 先在重复组内取均值，再按 336 个输入和标签组合或 335 个输入等权求平均。以文件为单位的 350 条主结果保持不变。sensitivity.csv 同时给出文件均值、中位数、按来源等权均值、逐次去掉一个来源后的最小值与最大值，以及输入相对衰减与效果差之间的 Spearman 等级相关。within_source.csv 中的效应为每个来源内部“至少半窗异常组的平均变化减去没有此类窗口组的平均变化”，只保留两组均有样本的来源。
