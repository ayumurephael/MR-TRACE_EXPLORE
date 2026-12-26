# 数值检查与原实验回执

[一键离线核验](../tools/verify.py) 复算归档结果。下面的检查需要原版 19k 权重，部分还需要带有 MR_TRACE.py 和相应依赖的 TSB-AD 源码。原回执保存在 [evidence](evidence/)，重跑默认写入本地 `outputs/`。检查代码在本仓库改用了包导入和显式路径参数，历史回执的脚本摘要对应重组前版本。

| 证据 | 覆盖 |
|---|---|
| [82 项槽位检查](evidence/checks.json) | Jacobian、遮挡、首尾点、键采样、常数输入及通道置换 |
| [65 项整网检查](evidence/integrated_checks.json) | 原生序列恢复、校准、双点读出和 tokenizer 梯度 |
| [5 种逐点形状](evidence/trust-checks.json) | 参考版与精简版前向、梯度和通道置换 |
| [18 文件 × 2 读出](evidence/slice.json) | 同一组输入分数与官方 generate_curve 对比，最大误差 2.22 × 10⁻¹⁶ |
| [实际整网样例](evidence/forward/) | NAB 010 与 TAO 116，包含分数和指标，不含原始时序 |
| [表示扰动矩阵](evidence/metrics.json) | 输入、单位阵、ATF 与最终读出的局部度量 |
| [运行日志](evidence/run-logs.zip) | 四组历史开发、正式评测以及补算记录，已省略含进程细节的显存失败日志 |

在仓库根目录执行。请将 `/path/to/TSB-AD` 换成含 `TSB_AD/` 的基准目录。

```bash
python -m checks.validate_slots --checkpoint MR-TRACE-19k.pt --official /path/to/TSB-AD
python -m checks.integrated_check --checkpoint MR-TRACE-19k.pt --official /path/to/TSB-AD
python -m checks.official_cpu --checkpoint MR-TRACE-19k.pt
```

第三条只测逐点读出。追加 `--data /path/to/benchmarks --official /path/to/TSB-AD` 可按原先选出的计算量受限子集对照官方函数。指定 `--native-dir` 可读本地原始分数缓存，否则用 CPU 重新计算。评测器会核对历史 `basic_metrics.py` 的哈希，请保留与原实验匹配的发行版本。

原报告中逐点组的 SWaT 172 触及 5 GiB 单进程上限，随后在 CPU 以相同键数量和候选分块计算。历史 GPU 日志不包含这一个成功结果，最终记录见 [poly/records.zip](../results/poly/records.zip) 及日志中的 `case172.log`。
