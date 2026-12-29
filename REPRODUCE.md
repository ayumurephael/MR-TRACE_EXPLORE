# 复现路径

所有命令在仓库根目录执行。建议 Python 3.12，使用新环境。历史机器的用户名、共享目录和 GPU 编号已从启动逻辑中移除。

## 1　不下载权重，重建分析

```bash
python -m pip install numpy
python tools/verify.py
```

程序先校验已跟踪文件的字节摘要，再在临时目录逐组读出 ZIP。核验逐文件清单与匹配参考分数、重算配对表和按来源重采样的区间、按开发集重选、验证 132 行对照与离线 HTML。倍率组通过 [独立核验器](rates/verify.py) 校验已有逐文件表格。命令不调用 GPU，不写入原实验目录，不重新生成原始预测。重采样使用 NumPy，测试版本为 2.5.4。

需要浏览时打开 [report.html](report.html)。若修改结果用于自己的研究，请一并更新模板中的叙述和校验清单，原报告的文字只解释本次冻结实验。

## 2　运行一次完整推理

```bash
python -m pip install -r requirements.txt
python -m model.infer_one --checkpoint MR-TRACE-19k.pt --csv /path/to/116_TAO_id_1_Environment_tr_500_1st_3.csv --out outputs
```

此命令读取[正式清单](results/files.json)中的一条 CSV，校验文件 SHA-256，产生原生、双点、逐点三条分数及 VUS-PR。最后一列作为真值，只在评测时使用。任意无标签信号请使用[模型 API](README.md#快速运行)。

- [权重下载](https://huggingface.co/ayumurephael/MR-TRACE-19k/resolve/cff2bb61be856053e5ef4a25f643ea2dd8b5c0e8/MR-TRACE-19k.pt) 的 SHA-256 为 `85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324`。
- [主干实现](model/reference/TSB_AD/models/_mr_trace.py) 的 SHA-256 为 `a99e29d9105d351f285fafc3c5f38feb1bd349c2c20d80f669599cd1e41f362d`。
- 原模型使用 2,048 点窗口、512 步长，并覆盖最后完整窗口。单序列前向使用整条信号的时间上下文。重算时 CPU 浮点归约和 CUDA BF16 的差别可引起少量排名变化，详情见[核对记录](checks/README.md)。

## 3　对照多个架构

[统一入口](experiments/run.py) 可运行 `slotclean`、`transport`、`response`、`poly`。各组含全部历史干预和相同的原生对照。默认 CPU，指定 `--device cuda:0` 可用已分配的 GPU。用 `--csv` 跑单文件时，分区由清单决定。

```bash
python -m experiments.run transport --checkpoint MR-TRACE-19k.pt --csv /path/to/010_NAB_id_10_WebService_tr_500_1st_271.csv
python -m experiments.run poly --checkpoint MR-TRACE-19k.pt --csv /path/to/172_SWaT_id_2_Sensor_tr_23700_1st_23800.csv --stream
```

全量运行时，数据根目录下应有 `TSB-AD-U/` 和 `TSB-AD-M/`，其中直接放置原始 CSV。先跑开发集，再冻结选择，最后跑正式集。下例生成独立的 `outputs/transport`。

```bash
python -m experiments.run transport --checkpoint MR-TRACE-19k.pt --data /path/to/benchmarks --split dev
python tools/choose.py outputs/transport/dev
python -m experiments.run transport --checkpoint MR-TRACE-19k.pt --data /path/to/benchmarks --split eval
```

对 `poly` 用 `python tools/select_poly.py outputs/poly/dev`，以排除三类负对照。该组的 `--stream` 用逐尺度归约降低内存。应用到长序列时先确认可用资源。

本仓库已包含 [TSB-AD-U 原版分数](native/README.md)。单变量清单内的单文件实验可直接传入 `--native-dir native`。同时处理 U 和 M 的批量实验仍需补齐 M 缓存或省略该参数。

可选的 `--native-dir` 指向用户已有的原版冻结输出，布局为 `<根目录>/<dev 或 eval>/<U 或 M>/<CSV 主文件名>.npy`。每个文件是一条对齐到原始长度的异常分数向量。正式缓存模式复查原生 VUS-PR，容差为 1e−7。未指定缓存时直接用本地权重重算。同一轮比较请固定底层预测来源和设备精度。

历史实验采用共享原版缓存，其中 M 开发文件由原始 logit 按发行规则恢复。这里的可移植入口还允许直接输入恢复后的向量。TSB-AD-U 的[六路恢复前 logits](logits/README.md) 可直接读取。原始观测、19k 权重和多变量逐倍率缓存未再分发。第一轮纯倍率研究独立存放在 [rates](rates/README.md)，仅从 CSV 重建其原始缓存需要另备对应输入。
