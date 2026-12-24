# 纹理引导的多尺度检测与双栅格轮廓恢复在 SAR 舰船实例分割中的应用

中文研究稿，2026-12-24。使用 A4 单栏排版，正文、公式、超链接、参考文献与三线表均为黑色。彩色叠加只用于图。正文共 28 页，有 11 幅图、14 张表、31 个编号公式和 34 条文献。未署作者及单位，不代填基金或投稿声明。

## 阅读顺序

- [摘要、引言与相关工作](front.tex) · [网络方法与推导](methods.tex) · [主路径与大船分支](overview.tex) · [实验设计](protocol.tex)
- [自上而下、自下而上、直接预测、级联及 SAR 专用方法](external.tex) · [消融与效率](ablation.tex) · [HRSID 与 SSDD 逐图定性分析](qualitative.tex) · [Instance-RSDD 的同景及隔离案例](rsdd_qual.tex) · [讨论与结论](conclusion.tex)
- [方法出处](methods_sources.md) · [证据范围](evidence.md) · [外部来源](external_notes.md) · [参考文献](references.tex) · [印刷检查](review.md)

## 结果边界

主配置在 HRSID 采用独立大船分割器、候选筛选和通用掩膜双旋转，整网 101.47 M。历史测试 Mask AP 均值 64.818，AP 大 45.430，192 图同机测时为 5.96 帧/秒。前两项按固定主路与三套大船权重分别评分后取平均。相对仅执行优化的模型，固定预测按 136 个来源前缀做 1500 次配对重采样，本次[估计差值](paired_check.json)为 −0.175 点，95% 区间 [−0.267, −0.035]。第一组[去分支复评](single_branch.json)仅移除整条大船路径，检出从 50/76 降至 4/76。历史测试有开发使用、重复图像和场景重叠，不据此判断独立场景最优。PSeg-SSDD、Instance-RSDD 分别从 HRSID 权重进行本域训练，采用不同于双分支的 50.83 M 版本。

## 编译和复核

本地交付的完整源码包解压后，在源码根目录运行以下两次命令。已使用 Windows 11 上的 MiKTeX、XeLaTeX、ctexart、宋体、黑体、Times New Roman 和 Arial 编译。已有 references.tex，普通阅读不要求 Python。增删引用时先改 core_refs.tex 或 external_refs.tex，再运行 `python order_refs.py` 依正文首引次序排号。

```text
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

公开仓库同步论文源稿、出图及评分代码、汇总。含遥感切片的图、完整 PDF 和定性图逐例跟踪文件留在本地完整交付包，公开源码不附原始数据和逐图预测。若从公开源文件复核，先将[原结构图册](../sar_architecture_20261224/README.md)的 paper_pdf/05_scalenet.pdf、07_query.pdf、08_dualgrid.pdf、09_support.pdf、10_boundary.pdf 放入 figures。再按[定性图说明](qualitative_notes.md)和[共同测试图说明](rsdd_notes.md)从相应实验归档生成五张图和两个跟踪文件。原始数据入口为 [HRSID](https://github.com/chaozhong2010/HRSID)、[SSDD](https://github.com/TianwenZhang0825/Official-SSDD)、[Instance-RSDD 标注](https://github.com/XIDIAN212Lab/SRNet)与 [RSDD-SAR 图像](https://github.com/makabakasu/RSDD-SAR-OPEN)。

新增复核采用已有冻结预测。single_branch.py 使用与 paired_check.py 相同的评分目录参数，指定 test、hrs 和独立的输出路径，不需要 rep。它直接评价进入大船合并前的通用预测，沿用完全相同的原始图号、标注与置信度。三个大船版本和配对抽样的复核流程见[证据索引](evidence.md)。原始训练集和模型不随源码分发。
