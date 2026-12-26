# MR-TRACE 19k 一体推理与反向验证

[实现](integrated.py) · [CPU 验证](../checks/integrated_check.py) · [65 项实测与 SHA-256](../checks/evidence/integrated_checks.json)

给定一条有限的观测序列，模型按需计算六路主干分数、发行版校准结果及时间块支持分数。整个前向使用 PyTorch 张量，无需先生成或读取任何预测文件。读出只使用本条序列及其原生输出，不需要标签、外部参考库或训练段。默认冻结 19k 参数。这里验证了端到端梯度的可用性，未做参数更新，也没有以本脚本重跑榜单。

## 直接调用

在仓库根目录执行。两个路径均可改为本机提前准备好的副本。加载时必须通过官方检测实现 `TSB_AD/models/_mr_trace.py` 及权重的 SHA-256 校验。推理无需安装整个 TSB-AD 包，需本目录的 `slots.py`、PyTorch 及主干源码所导入的 NumPy。建议 Python 3.11 或更新版本。

```python
import torch
from model import integrated

official = "model/reference"
checkpoint = "/path/to/MR-TRACE-19k.pt"
model = integrated.load(official, checkpoint, device="cpu")
x = torch.randn(513, 3)
with torch.inference_mode():
    score, native = model(x, return_native=True)
print(score.shape, native.shape)
```

- `x` 形状为 `[T,C]`，单变量也可传 `[T]`。输入需与模型在同一设备。GPU 环境需关闭 TF32。默认返回 `[T]` 型 FP32 读出，`return_native=True` 额外返回 FP64 发行版分数。`model.aligned(x)` 可单独查看恢复到原时间轴的六路 logit，形状为 `[6,T]`。分别调用这些入口会重新计算主干。
- 传入 `readout=自定义模块` 可改用任意 `forward(values, native)` 接口，两参数分别为 FP32 的 `[T,C]`、`[T]`。例如 `readout=lambda values, native: native` 返回原生 FP32 分数。
- 这是离线整条序列的算法。单窗按序执行，支持长序列推理。启用梯度会保留反向所需的图，序列越长内存代价越大。CUDA 支持 BF16 的设备沿用主干的自动混合精度。为避免调用缺少反向传播的推理内核，私有主干实例关闭可选 Triton 归约。未对 CUDA 速度、逐位一致性或端到端训练稳定性作实测承诺。

## 计算顺序

1. 对原始序列按 1、2、4、8、16、32 倍分块取均值，尾块只统计有效点。各倍率按窗长 2048、步长 512 切窗，最后补到最右端。长度 2593 对应起点 0、512、545。每窗按通道取中位数与 IQR，严格保留发行版的固定阈值、退化除数 1 和 ±30 截断。用原 19k 主干计算逐点 logit，重叠处按覆盖次数平均。
2. 原倍率直接使用。其余倍率以每个实际分桶的首尾样点中点为中心 c，取覆盖时刻 t 的所有 `[c−6d,c+6d)` 区间的 logit 最大值。采用整数二倍坐标，尾桶不按完整长度假设。
3. 当某倍率至少有 8 × 2048 个真实分桶时，将其恢复后的序列等分为八块，计算各块峰值、指数均值的对数以及二阶指数矩的对数，再分别取八块的中位数。若合格倍率的一阶矩代表值均值超过 1，沿用发行版峰值折扣分支，未合格倍率保持原 logit，最后对六路分别 Softplus 后求均值。其余情况按倍率标准差相对中位数缩小过宽分布，再将逐点排序的首尾各计半权，中间四个各计一权，总权重 5。旧分支阈值和零 IQR 的单位敏感性在此仍然存在。
4. `BlockSupport` 独立对每通道全序列做 LayerNorm，在每个下采样后仍至少有 18 点的倍率上，以宽 8、步长 2、端点补零提取块。候选取最多 384 个均匀间隔的完整中心对，剔除相距不足 4 个块的重叠位置。用可见零 token 处固定辅助特征、只对 8 个数值槽求导得到的 Jacobian 构造归一化 Gram。以负二次距离除以 0.08 做 Softmax，计算期望距离除以 8。每对重复为两个点，裁掉超长项。该分支读入完整块，两个中心值参与相似度计算。
5. 对非负块能量 E 取 `E / (sqrt(E + 1e−8) + 1e−4)`，沿时间做均方根归一，线性升采样并裁至 T。每个倍率、通道组成一行。将各行和原生分数分别时间居中并做均方根归一，记为矩阵 H 和向量 y。输出 `y + ReLU(H @ y / T) @ H / C`，除数是通道数 C。T 小于 18 时直接返回原生 FP32 分数。此输出用于排序，可为负值。

## 可训练范围

默认参数完全冻结。传入 `trainable_tokenizer=True` 可单独开放 tokenizer 的 82,688 个参数。每次前向都从当前参数重新计算 Jacobian 与 Gram，不缓存、不截断它们的梯度。下例只求梯度。

```python
trainable = integrated.load(official, checkpoint, trainable_tokenizer=True)
x = torch.randn(51, 2, requires_grad=True)
score = trainable(x)
(score * torch.randn_like(score)).sum().backward()
print(trainable.backbone.tokenizer.skip.weight.grad.norm())
```

局部 Jacobian 对值槽的导数不含线性跳连和修正输出的加性偏置，两者只能通过主干路径收到梯度。在有正支持的独立对照中，四个参与 Gram 的张量均收到非零梯度。若所有支持内积非正，ReLU 会关闭支持路径，零支持对照也验证了这一点。完整前向下，六个 tokenizer 张量在本次样例中均收到有限非零梯度。

序列分桶、离散选键、窗口边界、有效倍率个数以及校准分支条件均为离散选择。截断、最大值、排序分位数、ReLU、支持集变化处只具有分段导数，饱和或未选中的位置可能没有梯度。原主干在求投影支持集时使用无梯度选择。这些限制保留在当前实现中。

## 验证

执行 `python -m checks.integrated_check` 时显式传入 `--official` 与 `--checkpoint`。验证需要发行包的 Python 依赖，请提供含 MR_TRACE.py 的完整 TSB-AD 发行源码路径。直接调用发行版 NumPy 包装器仅用于前向参照，其本身没有反向接口。

|CPU 验证对象|本地结果|
|---|---:|
|真实 19k，输入形状 1×1、17×2、67×3、2593×1，原生分数与发行版最大绝对差|1.45 × 10⁻¹⁵ 以内|
|完整输出对发行原生分数加原始 Bridge|0|
|精简读出与原始 Bridge 在独立输入及 teacher 上的前向与向量雅可比积最大绝对差|0|
|两次独立计算主干，分别接精简读出及原 Bridge 的输入梯度差|0|
|隔离 Jacobian 路径，四个参数张量对原 Bridge 的梯度差|0|
|三种校准场景下，方向导数与发行版中心差分最大绝对差|2.08 × 10⁻⁹ 以内|

测试中另有长序列合成 logit，覆盖校准阈值、单倍率和多倍率合格、极值、部分桶及非整步长尾窗。实测数值对应固定种子和 JSON 列出的源文件版本。大规模真实序列指标需另行验证。
