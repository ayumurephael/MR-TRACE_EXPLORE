# MR-TRACE(ZS) 19k · TSB-AD-U 逐点原版分数

新校准请使用 [恢复前的六路 logits](../logits/README.md)。本目录保存原版融合后的分数。

| 分区 | 序列数 | 时间点数 |
|---|---:|---:|
| [正式评测](eval/U) | 350 | 18,160,361 |
| [开发](dev/U) | 47 | 2,219,813 |

按[仓库清单](../results/files.json)分区，正式集平均 VUS-PR 为 50.8283%。每个文件是原始六倍率恢复、校准和融合后的最终异常分数，形状为 (T,)，保留 float64 和原始 NPY 字节。按对应 CSV 读入后 dropna() 的行序对齐，分数越大越异常。未使用 Block Support、Phase Trust 或单倍率消融。无原始观测、标签和模型权重。

在仓库根目录读取一条正式序列，只需要 NumPy。

```python
from pathlib import Path
import numpy as np
name = '001_NAB_id_1_Facility_tr_1007_1st_2014.csv'
score = np.load(Path('native/eval/U') / Path(name).with_suffix('.npy'), allow_pickle=False)
print(score.shape)  # (4031,)
```

[index.csv](index.csv) 记录 CSV 名、点数、分区、相对本目录的 NPY 路径以及两种文件各自的 SHA-256。复现单变量读出时向 [experiments.run](../experiments/run.py) 传入 `--native-dir native`。[原版权重](https://huggingface.co/ayumurephael/MR-TRACE-19k) 的 SHA-256 为 `85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324`。
