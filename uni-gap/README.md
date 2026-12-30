# 单变量 1× 差距诊断

[下载离线 HTML，保存后用浏览器打开](https://raw.githubusercontent.com/ayumurephael/MR-TRACE_EXPLORE/main/uni-gap/index.html) · [逐文件](files.csv) · [分组与来源](groups.csv) · [真实事件](probe/events.csv.gz) · [窗口控制](windows/README.md) · [网络干预](network/README.md) · [训练审计](training/README.md)

研究对象为 MR-TRACE 19k 原始单倍率读出与 Time-RCD 的单变量推理。这里没有外部六倍率、后校正或局部支持度。原模型内部 ATF 及三尺度特征保留，除非主动干预。既往外部多倍率研究在 [six-scale](../six-scale/README.md)。

## 结果速览

VUS-PR 按文件等权，分数按百分数显示。正差表示 Time-RCD 领先。两种原生路径对窗口、归一化、输出表示的选择不同。

|条件|文件|MR-TRACE ↑|Time-RCD ↑|差值 / 点|
|:--|--:|--:|--:|--:|
|原生，完整序列|350|40.52|49.07|+8.55|
|统一测试后缀，使用提交中的周期，剔除一个无正例后缀|349|44.69|52.46|+7.77|
|统一 2,048 / 512、逐窗 IQR|350|40.52|36.63|−3.89|
|统一 15,000 / 15,000、逐窗 IQR|350|45.60|46.11|+0.51|
|统一 15,000 / 15,000、全局 z|350|44.55|49.85|+5.30|

- Time-RCD 的原提交均值 52.24% 来自测试后缀。整段配对后，去掉 Exathlon 和 YAHOO 的 290 条净差变为 +0.37 点。按来源重采样的全体差距区间跨零。文件构成会影响方向，测试标签只用于诊断，不用于选择推理路径。
- 59 条异常时长中位数超过 512 点的文件中，MR 保持逐窗 IQR、换成长窗网格提高 37.82 点。46 条中位数为 1 的文件同样操作下降 2.18 点。对前者应检验正常参照与持续状态，对后者应检验位置保真与监督。
- 单变量完整与精简路径逐点差为零。交换、清零或共享 PMA 种子影响小于 0.013 点。真实单点的八选一定位只有 12.73%，Time-RCD 为 48.14%。在已知正确块时，展开层线性探针略有帮助，但其全文件 VUS-PR 降至 28.53%。
- 训练中严格孤立点占正点的比例只有测试的约 1/61。替换同一 Time-RCD 单通道图的参数能改变 5.74 点。二者提示关注监督与训练分配，尚未用控制训练识别单独因果效应。窗口分解、来源分解、换权重实验彼此重叠，不能相加。

## 不需要模型或网络的复核

在本目录使用 Python 3.11+、NumPy、pandas。运行 `python -B verify.py`，它会在临时副本中重建并对比逐组和逐文件表，并检查图表数据、路径和计数。用 Node.js 运行 `node check-ui.cjs`，覆盖 350 条记录、1,050 次 SVG 切换、首尾翻页、空搜索和筛选。该检查不依赖浏览器，未模拟字体或屏幕布局。运行 `python -B build.py` 可在当前目录重建三个 CSV 与独立 HTML。单独下载 HTML 也可以筛选和绘图，打开附属 CSV、Markdown 链接需保留文件夹。

|位置|内容与口径|
|:--|:--|
|[analyze.py](analyze.py) · [build.py](build.py)|所有主统计、来源簇区间、六种顺序替换量的合并、表格生成。report.in 与 cases.js 为页面模板。files.csv 的原始得分为 0–1，gap、weight、other、scope 和贡献列为百分点。groups.csv 的得分与差值已乘 100。|
|[windows](windows/PROTOCOL.md)|350 条全量，2 模型 × 2 种标准化 × 3 个网格，以及原生路径。全量短窗下还拆分标准化的范围与统计量。75 条预分层先导 + 275 条补齐。包括评分器与官方实现的对照。|
|[network](network/README.md)|全部 350 条的 14 路前向，含单通道精简、ATF、两种子池化、统计量和压缩头。冻结切除检验现有依赖，不能预测重新训练的上限。|
|[training](training/README.md)|训练索引、实际标签、监督权重与两种公开参数的快照审计。原始训练快照和预训练集不在这里分发。|
|[probe/paired.csv](probe/paired.csv)|mr 为仓库逐点 s1，uni、multi 为同一 Time-RCD 单通道结构两套权重，margin 为类别差。tail 使用整段周期，pub 使用提交周期，crop 为对整段分数切片。cov 与 cov1 为固定误报 5%、1% 的正点覆盖，按阈值并列比例分配。|
|probe/events.csv.gz · intervals.csv|[start,stop) 为零起点半开区间。peak 为事件内最大命中，near 放宽到两边各 8 点，邻近其他事件可能贡献；mid 和 edge 按去掉两端各 floor(L/4) 划分。intervals 按事件等权，与按文件等权的主表分开。|
|probe/injections.csv.gz · plateau.csv|输入干预，固定独立合成背景。联合比较偏移幅度、持续时长、相位和参照范围。注入位置与尺度均在脚本中给出。top 对并列取最早位置，主报告采用分数阈值并列分摊的 cover1。|
|probe/phase.csv · point_probe.csv · local8.csv.gz · precision.csv|八位置干预的留出重复、留背景线性探针、真实定位与 FP32 全文件迁移。phase 前 12 个重复仅用于拟合，分类列留空。MR 真实定位和线性探针用全 FP32，Time-RCD 用原生输出。|
|probe/zoom.json · traces.json|整段和代表事件的绘图数据。普通模式最多 360 格，观测按序列标准化，仅保留四舍五入后的箱均值。排名模式最多 560 格，使用正常点中位秩的箱最大值。两者均未用于计算指标。|

## 重新前向

在独立副本运行，保留已归档的 CSV 供对照。使用 H100 PCIe、PyTorch 2.10.0+cu128、NumPy 和 pandas。安装两个固定版本的推理依赖，将两仓库根目录加入 PYTHONPATH。建议 OMP_NUM_THREADS、OPENBLAS_NUM_THREADS、MKL_NUM_THREADS 取 1，关闭 TF32。实验脚本对云端 GPU 设有显存余量检查。

- [MR-TRACE 源码](https://github.com/ayumurephael/Multi-resolution-TRACE/tree/331bace4fc8f5f7aaabbd5bf4ab4abbc4c2c2678) 与 [MR-TRACE-19k.pt](https://huggingface.co/ayumurephael/MR-TRACE-19k)。[Time-RCD 适配器](https://github.com/ayumurephael/TSB-AD/blob/5ede87ac45a10b3154580a6158f57c2c0774aa3d/TSB_AD/models/Time_RCD.py) 和 [作者权重](https://huggingface.co/thu-sail-lab/Time-RCD/tree/main/best_model)。MR 权重哈希与各脚本环境见 [PROTOCOL.md](windows/PROTOCOL.md)，两个 Time-RCD 权重哈希见 [run_models.py](probe/run_models.py)。
- 数据目录下的 350 份 U CSV 必须与 [manifest.csv](probe/manifest.csv) 中的文件哈希一致。该表由 [历史清单](../six-scale/duration/inputs.csv) 中 task=U 的输入统计和 [前次配对记录](https://github.com/ayumurephael/Multi-resolution-TRACE/blob/331bace4fc8f5f7aaabbd5bf4ab4abbc4c2c2678/docs/timercd/paired/length.csv) 中 tsb=1 的行按文件名合并，start、w_pub、tr_published 对应 [官方提交记录](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/benchmark_exp/leaderboard_results/Uni_Time_RCD.csv)。主分析从头评分，不用历史聚合值替代本次重测。
- 在 probe 目录下运行以下 shell 命令。U 是直接存放 CSV 的目录，TRDIR 内含 pretrain_checkpoint_best_uni.pth 和 pretrain_checkpoint_best_multi.pth，MR 指向推理权重。fresh 为本地生成的中间分数，复现时从空目录开始。MR 原始 s1 取自仓库 [logits/eval/U](../logits/eval/U)，独立重推在 windows 中完成。原始数据、训练参数及重复的大型缓存不随本研究上传。

```sh
cd probe
python -B run_models.py --data "$U" --weights "$TRDIR" --mr "$MR"
python -B pair.py --data "$U" --workers 5
python -B zoom.py --data "$U"
for script in inject plateau phase probe
do
    python -B "$script.py" --data "$U" --weights "$TRDIR" --mr "$MR"
done
cd ..
python -B build.py
python -B verify.py
node check-ui.cjs
```

后三个子目录各自的复现命令详见其中的说明。模型权重不更新。诊断探针只使用合成干预拟合，无真实测试标签参与拟合或推理流程。
