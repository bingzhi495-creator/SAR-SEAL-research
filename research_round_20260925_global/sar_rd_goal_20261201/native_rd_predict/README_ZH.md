# 用聚焦 SAR 训练好的分类器直接读一份公开 RD 裁片

输入为与 OpenSAR Insight 训练资料同定义的一份 VH 裁片，输出分类分数、在聚焦 SAR 校准集上冻结的门槛，以及模型对窗内已知对象的类别判断。分数未经概率校准。研究同时保留两个模型。仅单例聚焦训练的模型在后来 154 个原生 RD 裁片上检出 60/102 个船、错分 18/52 个非船；加入多物体存在性标签的模型检出 30/102 个船、错分 4/52 个非船。[训练与冻结阈值](../native_rd_bag_sar_transfer/RESULT_ZH.md)

在研究源码根目录运行，MODEL_DIR 指向聚焦训练生成的三个种子权重所在文件夹。

```shell
python native_rd_predict/predict.py chip.npy --kind rc-complex --model single --weights MODEL_DIR
python native_rd_predict/predict.py power.npy --kind rd-power --model expanded --weights MODEL_DIR
```

- `rc-complex` 输入为 NumPy complex64，行是实际慢时间脉冲，列是作者重采样后的 512 个斜距点。程序对整段脉冲沿行做矩形孔径变换，得到二维功率。
- `rd-power` 输入为有限、非负的线性功率矩阵；行按 FFT 移位后从负到正的方位频率排列，列是同样的 512 个斜距点。应使用原始频格，至少 64 行。显示截图及已经转为 dB 的图不符合这一强度定义。
- 程序按原谱轴汇聚为 64×64 输入，并读入三个本地模型取平均。已有模型使用 PyTorch、NumPy、SciPy、scikit-learn 和 Shapely 的研究环境。复现权重用[聚焦训练程序](../native_rd_bag_sar_transfer/train_source.py)，参数和阈值随实验公开。原始裁片及权重保留在授权的普通本机缓存。

用 154 个后日观测重新运行，两种模型的分数和分类逐项重现。另从三个后日各抽 5 份公开复数距压文件，直接输入回波和输入其独立变换后的 RD 功率，两条路径得到的模型输入均逐格等于历史实验输入。单文件命令另以一个真实公开裁片实际运行。[入口程序](predict.py) · [匿名复核记录](verification.json)
