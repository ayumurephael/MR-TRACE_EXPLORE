# MR-TRACE 19k · 异常检测架构探索

[下载完整仓库](https://github.com/ayumurephael/MR-TRACE_EXPLORE/archive/refs/heads/main.zip) · [离线报告](report.html) · [132 行对照](results/summary-132.csv) · [逐文件结果](results/per-file.csv) · [复现实验](REPRODUCE.md)

在同一组冻结的 MR-TRACE 19k 权重上，我们检验了一个问题。主干已经输出了异常分数，模型还能从哪些时间位置、哪些通道和哪些尺度找回有用的证据？

## MR-TRACE 1× 与 Time-RCD 的单变量差距

[下载离线 HTML](https://raw.githubusercontent.com/ayumurephael/MR-TRACE_EXPLORE/main/uni-gap/index.html) · [复现与证据](uni-gap/README.md) · [350 条配对结果](uni-gap/files.csv) · [14 路架构干预](uni-gap/network/README.md) · [训练审计](uni-gap/training/README.md)

统一完整序列后，原生 MR-TRACE 1× 与 Time-RCD 的 VUS-PR 分别为 40.52% 和 49.07%。长异常对模型能看到的上下文敏感，孤立点的定位差距在统一窗口后仍存在。报告提供 350 条可切换案例、窗口与归一化交叉干预、同图换权重、逐层位置探针和 19k 实际训练监督审计。这里的 1× 与下方的六倍率研究分开统计。

## 外部六倍率失败案例分析

[下载离线 HTML](https://raw.githubusercontent.com/ayumurephael/MR-TRACE_EXPLORE/main/six-scale/index.html) · [对照与复现](six-scale/README.md) · [逐文件结果](six-scale/core/files.csv) · [H100 时间跨度干预](six-scale/context/README.md) · [通道干预](six-scale/channels/README.md)

在相同 19k 权重下，外部 1× 切换到现行六倍率校准，U / M 的平均 VUS-PR 分别提升 10.63 / 20.77 个百分点。固定六倍率局部支持度后，对应提升 7.00 / 15.34 点。报告覆盖 530 条文件与 28,504 个事件，区分原版校准、现行校准和局部支持度，包含可检索的逐序列对照。后文保留早期架构探索的原始基线和配置。

## TSB-AD-U 恢复前六路 logits

[正式集 350 条](logits/eval/U) · [开发集 47 条](logits/dev/U) · [索引](logits/index.csv) · [读取与时间对齐](logits/README.md)

新校准实验请读取 `logits/`。每条序列对应一个 NPZ，内含 `s1、s2、s4、s8、s16、s32` 六路原生 logit，保留各自的时间长度。

## 原版逐点分数缓存

[正式集 350 条](native/eval/U) · [开发集 47 条](native/dev/U) · [文件索引和 SHA-256](native/index.csv) · [读取方法](native/README.md)

MR-TRACE(ZS) 19k 的六倍率融合后原版分数，保留原始 float64 精度。正式集共 18,160,361 点，逐文件平均 VUS-PR 为 50.8283%。

## 两种可直接运行的读出

| 模型或读出 | TSB-AD-U ↑ · 350 条 | 相对原版 | TSB-AD-M ↑ · 180 条 | 相对原版 |
|---|---:|---:|---:|---:|
| MR-TRACE 发布版 | 50.83% | — | 55.79% | — |
| [Block Support](model/integrated.py) | 56.26% | +5.43 pp | **59.87%** | **+4.08 pp** |
| [Phase Trust](model/trust_head.py) | **56.91%** | **+6.08 pp** | 59.86% | +4.06 pp |

数值为逐文件平均 VUS-PR，差值用未舍入的原值计算。两种读出分别由各自实验组的开发集选出，同一配置用于单变量与多变量。**建议从 Block Support 开始**，它每两个位置发出一次查询，最多使用 384 个键。Phase Trust 逐点查询，最多使用 768 个键。

两种方法都用输入投影的局部导数度量片段差异，排除与查询重叠的键，再用原模型的时间响应控制每个通道与倍率对最终分数的贡献。没有增加独立统计检测器、外部参考库或目标域训练。沿用发布版已经包含的统计输入、六倍率恢复及校准。完整评测复用原模型的冻结预测缓存。整网 PyTorch 实现另做了前向、梯度和真实序列检查。本仓库存放离线研究结果，尚未联合重训或经榜单验证。

## 研究结论

- **时间对齐影响最大。** 只将计算支持度的原生响应平移半条序列，Phase Trust 在 U、M 上分别损失 6.09 和 3.88 个百分点。移除孤立键惩罚，两边变化都小于 0.03 个百分点。[成对干预与区间](results/paired-controls.csv)
- **暂不能把收益归给训练出的投影。** 在 Block Support 中将局部度量换为单位阵，U 提高 0.64 个百分点，M 下降 0.08 个百分点。[表示层对照](results/response/README.md)
- **改善并不均匀。** M 中 SVDB 单独贡献了 Phase Trust 增益的 2.59 个百分点，移除该来源后仍提高 1.75 个百分点。U 中 OPPORTUNITY 平均下降 15.44 个百分点。U 尚未达到 60%。[逐来源结果](results/poly/sources.csv) · [去同源重选](results/summary-withheld.csv)

## 按用途进入

| 想做什么 | 从这里开始 |
|---|---|
| 查看 530 条序列和失败样本 | 解压整仓，浏览器打开根目录的 `report.html`。按来源、文件名、读出和升降幅筛选 |
| 在自己的信号上推理 | [模型接口、公式与梯度](model/README.md) · [单文件评测](model/infer_one.py) |
| 查某一组实验的代码和数据 | [实验索引](results/README.md) · [干预说明](experiments/README.md) |
| 复算表格、选择规则和区间 | [复现说明](REPRODUCE.md) · [离线核验程序](tools/verify.py) |
| 检查前向、反向和官方评分一致性 | [验证项目](checks/README.md) · [原始回执](checks/evidence/) |

## 快速运行

Python 3.11 及以上。在仓库根目录安装依赖，使用本地的 [MR-TRACE-19k.pt](https://huggingface.co/ayumurephael/MR-TRACE-19k/resolve/cff2bb61be856053e5ef4a25f643ea2dd8b5c0e8/MR-TRACE-19k.pt)。模型加载时校验权重和主干 SHA-256。

```bash
python -m pip install -r requirements.txt
```

```python
import torch
import model

net = model.load("MR-TRACE-19k.pt", readout="block_support")  # 也可选 "trust"
x = torch.randn(512, 3)  # 演示输入，实际使用时传入 [时间, 通道]
with torch.inference_mode():
    score, native = net(x, return_native=True)
print(score.shape)  # torch.Size([512])
```

只复核已归档的逐文件结果时，安装 NumPy 后执行 `python tools/verify.py`。这一步不需要 GPU、模型权重或原始数据。

仓库采用 [Apache-2.0](LICENSE)。[主干代码](model/reference/TSB_AD/models/_mr_trace.py) 保留原文件署名。原始数据及模型权重请按各自许可取得。
