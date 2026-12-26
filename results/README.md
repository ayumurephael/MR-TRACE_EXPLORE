# 从结果定位到代码

[132 行对照表](summary-132.csv) 展示 U、M 的文件均值与增量，单位分别为百分数和百分点。它统计对照行数，包含不同实验组中相同算法的匹配对照。其余表通常用 0–1 小数记录分数，0.01 表示一个百分点。

| 问题 | 组名与行数 | 实现 | 汇总与选择 | 逐文件记录 |
|---|---|---|---|---|
| 仅改变六倍率分数恢复、卷积和融合够不够 | rates · 31 | [operators](../rates/operators.py) | [配对分析](../rates/README.md) | [开发](../rates/dev.csv) · [正式](../rates/eva.csv) |
| 不让中心位置参与匹配会怎样 | slotclean · 21 | [槽位注意力](../model/slots.py) | [汇总](slotclean/README.md) · [开发锁定](slotclean/dev-choice.json) | [记录](slotclean/records.zip) |
| 如何控制多个通道的累积强度 | transport · 32 | [支持度与投影](../experiments/transport.py) | [汇总](transport/README.md) · [开发锁定](transport/dev-choice.json) | [记录](transport/records.zip) |
| 输入投影、ATF、末层与单位阵的距离度量有什么差别 | response · 20 | [冻结扰动](../experiments/response.py) | [汇总](response/README.md) · [开发锁定](response/dev-choice.json) | [记录](response/records.zip) |
| 逐点查询、抑制孤立键、位置错位与权重交换影响多大 | poly · 28 | [逐点对照](../experiments/poly.py) | [汇总](poly/README.md) · [开发锁定](poly/dev-choice.json) | [记录](poly/records.zip) |

每个 ZIP 含 59 条开发、530 条正式记录，合计 2,356 份 JSON。无需整包解压即可在仓库根目录查询某一文件。示例使用标准库。

```python
import json, zipfile
with zipfile.ZipFile("results/poly/records.zip") as z:
    row = json.loads(z.read("eval/116_TAO_id_1_Environment_tr_500_1st_3.csv.json"))
print(row["measures"]["baseline"], row["measures"]["trust"])
```

- [文件清单](files.json) 记录开发和正式划分、名称、CSV 校验值、长度、宽度、评分周期与原始参考值。开发行参考值 0 是占位符。部分开发行的周期为 −1，实测周期查对应 JSON。
- [逐文件主读出](per-file.csv) 每组只列开发锁定的候选和配对原版。完整候选见各 ZIP 的 `measures`。
- [控制变量](paired-controls.csv) 给出同一输入上的候选间差值和来源重采样区间。[来源留出](source-withheld.csv) 与 [留出汇总](summary-withheld.csv) 使用剔除同名来源后的开发集重新选择候选。
- 四组均对 U、M 各自求文件均值增益和来源宏均值增益，再将二者平均，选择两侧较小值最高的候选。逐点组排除错位、交换和等分三类负对照。第一组纯倍率实验的选择规则见其[独立说明](../rates/README.md)。
- 多变量的倍率研究以原始 logit 档案回放为参照，均值为 55.7914854%。架构研究以发行版重推缓存为参照，均值为 55.7912015%。增量均按本组自身参照计算。
