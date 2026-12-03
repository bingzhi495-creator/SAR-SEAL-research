# 跨模态第二次去重的敏感性

240 m 主方案已经实测发现，在保守 120 m 唯一关联下，有两艘因两个来源之间的第二次去重而失去提议。记录此结果后，另登记 **120 m** 的第二次共同去重作为敏感性。原 RD 和聚焦各自的 240 m 已测提议、互近 120 m 成对规则、代表位、同样本控制、七月空间折外拟合及锁点完全照旧。只允许两路剩余提议在更短距离下竞争，既不重调晚日阈值，也不将它当成独立验证。隔离区照原掩膜与分母，并将重复计入基准额外。

```text
python -B ../study_fusion.py calibrate DATA PROJECT --output-dir . --joint-nms 120
python -B ../study_fusion.py replay DATA PROJECT --output-dir .
python -B ../study_fusion.py verify DATA PROJECT --output-dir . --joint-nms 120
```