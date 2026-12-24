# TG-ShipNet 中文研究稿

[正文入口](main.tex) · [摘要与相关工作](front.tex) · [网络与推导](methods.tex) · [训练和评估](protocol.tex) · [HRSID](external.tex) · [目标域比较](domains.tex) · [消融](ablation.tex) · [定性分析](qualitative.tex) · [跨景分析](rsdd_qual.tex) · [讨论和结论](conclusion.tex)

本文围绕一个问题展开。少数大目标的检出和船体覆盖发生多大变化时，整体实例 AP 才能反映出来？首组固定主路对照中，增设 LSB 后大船检出由 4 增到 50，整体掩膜 AP 增加 0.404 点，全部测试图的虚警增加 32 次。三个配置名分别对应通用主路 TG-ShipNet-G、主模型 TG-ShipNet 和精度扩展版 TG-ShipNet-E。主模型与扩展版还存在输入视图、解码和校准差异。

## 查看稿件

本地 PDF 为 31 页，含 11 幅图、12 张表、31 个编号公式和 38 条文献。第 15、17、18 页分别为 HRSID、PSeg-SSDD 和 Instance-RSDD 主表，每个数据集只用一张表汇集验证、测试及可用的公开对照。第 19 至 23 页给出消融和速度比较。第 24 至 28 页为相同切片的定性对照。未提供作者、单位及基金信息，稿件未填入这些内容。

三张主表合计 76 个配置与划分记录，不能据此计作 76 个独立模型。外部权重缺少同一验证划分时不填入其他实验的验证分数。测试结果注明为复评、直接迁移、本域微调或文献值。速度需结合各自的计时样本和运行条件解读。表格中空缺项以横线表示，CSV 对应空单元格。

- [表 3 至表 5 独立源稿](tables_only.tex) · [18 条表内出处与链接](tables/references.csv) · [引文核对记录](CITATION_AUDIT.md)
- [HRSID 36 行](tables/HRSID.csv) · [PSeg-SSDD 21 行](tables/PSeg-SSDD.csv) · [Instance-RSDD 19 行](tables/Instance-RSDD.csv)
- [HRSID 来源与未舍入值](hrs_metrics.json) · [目标域表格生成程序](domain_metrics.py) · [正文与 PDF 核对程序](audit.py) · [修订与独立审阅记录](review.md)
- [对应的中文注释版模型](../sar_network_zh_20261224/README.md) · [原稿证据索引](../sar_paper_20261224/evidence.md) · [原稿外部方法来源](../sar_paper_20261224/external_notes.md)

## 编译和复核

本地完整源码包包含已生成的所有图。在装有 Windows 中文字体、Times New Roman、Arial、MiKTeX 及 XeLaTeX 的环境中，进入 main.tex 所在目录，执行下列命令。不改动正文及插图时，无需运行实验脚本。

```text
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

三张主表中的 50 行外部对照逐行标注了方法或基础网络来源。表 3 的 11 行公开数值另列数据出处，表 4 和表 5 的本地评估不填外部数值出处。独立表格版沿用正文编号，不依赖原始图像。修改引用后，先按以下顺序重新生成文献清单和表格，再按前面的指令编译主稿。

```text
python -B order_refs.py
python -B table_refs.py
xelatex -interaction=nonstopmode -halt-on-error tables_only.tex
xelatex -interaction=nonstopmode -halt-on-error tables_only.tex
```

用 Python 和 PyMuPDF 运行 `python audit.py . tables` 核对当前定稿版，检查中包含本版的页码和图面位置，页面改版后应重新核查。domain_metrics.py 读取项目内三个目录的实验汇总，重建两个目标域的表格。panels.cjs 从项目已有矢量图生成五幅论文插图，需安装 Playwright 和 Chrome。原始样本、逐图输出、含切片的插图、跟踪记录及成稿 PDF 仅随本机允许的交付材料保留，未纳入公开仓库。公开源码重建定性图时须具备同版数据及预测，方法见[前四幅定性图](../sar_paper_20261224/qualitative_notes.md)与[按景对照](../sar_paper_20261224/rsdd_notes.md)。

数据入口包括 [HRSID](https://github.com/chaozhong2010/HRSID)、[SSDD](https://github.com/TianwenZhang0825/Official-SSDD)、[Instance-RSDD 标注](https://github.com/XIDIAN212Lab/SRNet)和 [RSDD-SAR 图像](https://github.com/makabakasu/RSDD-SAR-OPEN)。
