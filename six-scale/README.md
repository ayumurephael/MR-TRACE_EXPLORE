# MR-TRACE 19k 外部六倍率失败案例分析

[下载独立 HTML](https://raw.githubusercontent.com/ayumurephael/MR-TRACE_EXPLORE/main/six-scale/index.html) · [逐条结果](core/files.csv) · [全量对照](core/scores.csv) · [归因](core/attribution.csv)

下载后用浏览器打开 index.html。曲线和表格都已嵌入，无需联网。需要从页面跳转到数据和代码时请保留整个目录。主指标为 TSB-AD 的逐文件 VUS-PR，整段评分，先按文件计算再等权平均。增益使用百分点。主干是固定的 [MR-TRACE 19k](https://huggingface.co/ayumurephael/MR-TRACE-19k)，[源码 331bace](https://github.com/ayumurephael/Multi-resolution-TRACE/tree/331bace4fc8f5f7aaabbd5bf4ab4abbc4c2c2678)，内部多分辨率和所有参数保持不变。

| 切换推理步骤 | U 350 条 | M 180 条 |
|---|---:|---:|
| 1× | 40.52% | 35.18% |
| 六路直接平均（Softplus，12d） | 50.70% | 48.77% |
| 六路现行校准 | 51.15% | 55.94% |
| 1× 模型与六倍率局部支持度 | 51.05% | 44.51% |
| 六路现行校准与六倍率局部支持度 | 58.05% | 59.85% |

从 1× 到校准六路，U / M 的提升为 10.63 / 20.77 点。固定六倍率局部支持度后为 7.00 / 15.34 点。完整支持度和无支持度分别比较。旧校准 50.83 / 55.79 只作历史对照。没有在测试集逐文件选择输出，也没有重新训练。标签用于评分、分组、找案例和估计诊断指标，个别反事实得分不可当作可部署性能。

## 从问题定位到证据

| 问题 | 复核材料 |
|---|---|
| 哪个步骤导致损失，固定支持度是否改变结论 | [读出对照](core/replay.py) · [汇总](core/groups.csv) · [每一条曲线的显示数据](core/envelopes.json) |
| 控制标签、来源、传感器和时间容差后是否还有差距 | [构成、配平与置信区间](duration/README.md) |
| 短异常在分桶和恢复时丢失了什么 | [逐事件留存、固定误报预算与两个极端反例](fusion/README.md) |
| 抑噪和扩大时间跨度的区别 | [真实单变量 H100 干预](context/README.md) |
| 重复通道、噪声、关闭 GW-SRSA 和校准分支 | [真实通道 H100 干预](channels/README.md) |
| GHL 哪一路的校准改变了排序 | [55 × 64 个子集](core/subsets.csv) · [逐文件分解](core/gates.py) |

## 使用归档结果，不需要原始观测或 GPU

在本目录安装 Python 3.11+、NumPy、pandas、SciPy 后执行以下命令。校验脚本在临时副本内重建汇总，不修改已归档数据。单独构建报告会更新本目录 index.html。

~~~bash
python verify.py
python build.py
# 可选 · Node 18+ 离线检查
node check-ui.cjs
~~~

## 使用原始数据重放

1. 准备授权 TSB-AD 原版 CSV。环境变量 DATA 指向内含 TSB-AD-U 和 TSB-AD-M 的目录，U 指向本仓库 logits/eval/U，M 指向 [另一份 19k 归档的 results/logits](https://github.com/ayumurephael/EXP_GW_SRSA_261218/tree/main/results/logits) 或同名 NPZ 缓存。NPZ 每个文件存六个一维数组，U 键为 s1 … s32，M 键为 z1 … z32。core/manifest.csv 固定文件清单与评分周期。程序核对原始 CSV 字节和按倍率顺序拼接的小端 float64 logit 的 SHA-256。
2. 从本目录进入 core。建议先在独立副本运行，脚本会写同名结果。以下为 Linux x86-64 参考命令。支持度 CPU 优化使用 C++17。加 --no-support 可跳过动态库，届时不生成带支持度的列，不能直接覆盖完整表使用。完整支持度对照由 C++ 重放，同存档发布得分逐文件比较，神经分数直接读取缓存。
3. 真实主干干预需要 H100、冻结权重和固定源码。命令见 context、channels 的说明。控制实验使用同次实时 1× 基线。GPU 和历史缓存并非逐位一致，context 中报告了差异，不能交叉混用基线。

~~~bash
cd core
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
g++ -shared -fPIC -O3 -ffast-math -march=native -mprefer-vector-width=512 -fopenmp-simd -std=c++17 kernels.cpp -o kernels.so
python replay.py --data "$DATA" --u "$U" --m "$M" --workers 6
python gates.py --data "$DATA" --m "$M"
python traces.py --data "$DATA" --u "$U" --m "$M"
python summarize.py
cd ..
python build.py
# 可选 · Node 18+ 离线检查
node check-ui.cjs
~~~

## 口径和有效范围

- core 的分数和差值以 0–1 为单位。duration/files.csv、channels/groups.csv 与 context/summary.csv 用百分数。core/files.csv 的 band 对应时长中位数的右闭区间，以 (1,8]、(8,32] 等定义为准。largest_drop 仅在校准后退化的文件中，按固定三步的最负变化归因，第一步同时包含新增输入和六路聚合。它不能单独识别某个子算子。
- one 为 1× logit，one_sp 为 Softplus 版本，排序得分相同。box 使用每格原长回填，linear 在实际分桶中心插值，six 为 12d 后等权 Softplus，cal 为现行完整校准。后缀 sup1 和 sup6 控制局部支持度自身的倍率。每路的支持度加权系数随被校正分数重新估计。only、upto、omit 分别表示单独使用、累计至该路和去掉该路。sham 从 1× logit 模拟分桶再恢复。shift0 与 shift1 在恢复后同步滚动全部五个粗尺度，步数为原长的 1/3 与 2/3 向下取整。zero 固定 VUS 窗口为 0。不同反事实均使用同一文件的原标签。
- core/scores.csv 中各 err 是对应列与清单独立存档值的绝对偏差。当前校准对照为 current，旧发布表为 published。1× 与线性恢复对照逐文件复现，12d 等权与旧表达式的最大差小于 0.000001，当前校准和完整读出误差小于 0.00000001。阶段分解用新重放值计算，duration 下另用历史值交叉核对。
- core/subsets.csv 中 mask 的最低位表示 1×，其余依次为 2、4、8、16、32。固定已有强分支判断，开关每一行原有的正峰扣减。没有正偏移的路视为零作用，计算相同 effective 只需一次。对每一路，把加入它之前与之后的 VUS-PR 差，按其前驱集合在均匀随机排列中出现的概率加权，得到 Shapley 值。它只衡量扣减本身。
- 样本选择、路由替换和阈值穷举均属事后诊断。未校准和校准结论分别给出。时长分解、逐来源留一、匹配和模型干预是不同角度，不可把归因份额相加。新的模型设计需在独立数据上验证。
