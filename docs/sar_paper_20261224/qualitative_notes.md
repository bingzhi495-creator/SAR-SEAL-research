# 实例分割定性图复核

四张图均在本机从灰度影像和 COCO 实例掩膜生成。原始影像、逐图预测、含原始像素的成图和逐图跟踪文件保留本机。发布版脚本不含本机路径及图像。没有按测试样例调整模型、阈值或更换主配置。

## 输入与顺序

运行 `python -I -B -X utf8 qualitative.py --root HRSID_JPG --data SSDD --bank EXTERNAL --rebuild REBUILD --cache HULL --prior PRIORITY --light LIGHT --font FONT_TTC --out PRIVATE`。使用已有 CPU 评分环境、Pillow 9.4.0 与微软雅黑。各目录依次对应 HRSID JPG 原始压缩图及标注、PSeg-SSDD 去重划分、外部组预测、SAR 对照预测、大船分支预测、追加尺度预测、轻量化复评预测。脚本校验数值源摘要，按测试图像编号合并。运行后 PRIVATE 下的 figure_trace.json 记录输入摘要、脚本与图像摘要、每行编号、裁窗、逐图虚警及漏警和前景误差。

- HRSID 外部组使用 [Mask R-CNN 本地历史检查点](../sar_compare_20261223/results/replay.json)、[SOLO 原有输出](../sar_compare_20261223/results/archive.json)、[CAT 增强版](../sar_compare_20261223/results/cat_index.json)、[GCBA 作者预测](../sar_rebuild_20261223/results/gcba.json)、[DFSS-A0 多尺度 OS-CFAR](../sar_rebuild_20261223/results/dfss_a0.json)、[UNet++](../sar_rebuild_20261223/results/local_sar.json)。SOLO 旧日志摘要与 archive 中的记录相同，配置类型为 SOLO 与 SOLOHead。DFSS-A0 为同一项目的消融基线。
- [HRSID 第一组主模型](../sar_light_20261224/results/test0.json)采用同一合并函数处理两组降尺度路径，双旋转加候选筛选为 548 次虚警、835 次漏警，逐通道学生为 505、925。[共享头](../sar_light_20261224/results/shared_test.json)为 536、841。去大船分支仅保留双旋转加筛选主预测，计 516、886，属于此次补充的描述性复核。
- PSeg-SSDD 采用 [DACF-Net](../sar_hull_20261224/results/dacf.json)、[LFG-Net](../sar_hull_20261224/results/lfg.json) 的原生单视图以及[本项目首组](../sar_hull_20261224/results/ssdd_test.json)的两个采样配置。虚警与漏警分别核对为 89/31、234/34、37/33、31/33。

## 选例与图面

采用置信度 0.30、掩膜 IoU 0.50，逐图保留最多 100 条。图像编号限定于各自数据集。按脚本 choices 函数的条件从历史测试集中挑选正、反例，按真值并集面积平方根除以显示窗口边长降序，编号升序破除并列。排除空栅格标注所在图。组间可重复展示。结果不能用于估计不同错误的发生率。

每行使用相同窗口覆盖所有列的真值和有效预测，真实前景、正确覆盖、缺失、外溢分别以蓝、绿、红、黄叠加，原灰度占 22%。黑色数字为整图匹配后检出／虚警／漏警。每张图为五列四行，2544 × 2408 像素，按 155 mm 印刷宽度约 417 dpi。四图缩略预览均核验了标题、计数与色标。
