# MR-TRACE(ZS) 19k · TSB-AD-U 恢复前的六路 logits

[正式集 350 条](eval/U) · [开发集 47 条](dev/U) · [逐文件索引](index.csv)

每个 NPZ 对应一条原始序列，保存六个外部倍率的原生 float64 数组。取自发布版 `_Reader.view` 的输出。每个倍率内部已经对重叠滑窗的 logit 取均值，尚未做 12d 最大值恢复、跨倍率校准、Softplus 或分数融合。文件逐字节保留历史缓存。原版最终分数见 [native](../native/README.md)。

在仓库根目录直接读取，无需模型权重或 GPU。

```python
from pathlib import Path
import numpy as np

path = Path("logits/eval/U/001_NAB_id_1_Facility_tr_1007_1st_2014.npz")
rates = (1, 2, 4, 8, 16, 32)
with np.load(path, allow_pickle=False) as z:
    logits = {d: z[f"s{d}"] for d in rates}
T = len(logits[1])
assert all(x.shape == ((T + d - 1) // d,) for d, x in logits.items())
```

倍率 d 的第 i 个 logit 对应原时间轴的半开区间 [i·d, min((i+1)·d, T))。若左右边界为 a 和 b，中心坐标为 (a+b−1)/2，尾段用实际长度。时间坐标从 0 开始，按原 CSV 执行 dropna 后的行序对齐。各路长度不同，重新校准时可直接使用这些数组。

[index.csv](index.csv) 中 path 相对本目录。npz_sha256 校验整个文件。native_sha 按 1、2、4、8、16、32 顺序拼接小端 float64 数组的原始字节再计算 SHA-256，与历史 [正式集](../rates/eva.csv) 和 [开发集](../rates/dev.csv) 的 native_sha 一致。分区按 [files.json](../results/files.json) 选择。
