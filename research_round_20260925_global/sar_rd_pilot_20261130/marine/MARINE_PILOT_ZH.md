# 独立海事 RD 实测预实验

2026-11-30 完成。目标是确认能否从公开实测海事雷达回波算出一张带物理坐标的 RD 图，为之后验证 SAR 特征能否迁移到独立海事雷达准备数据。这里的多普勒来自雷达脉冲之间的相位变化，径向速度相对于雷达平台。这个传感器没有对应的成像 SAR 图，实测结果只验证数据读入和 RD 计算。

## 实测数据与计算

使用 University of Birmingham STREAM 的 Gosport Marina 前视雷达 `GM2_Lab_240522_160943.h5`，数据仓库标注 CC BY 4.0。脚本用普通公开下载链接的 HTTP Range 请求读取一个切片，禁止完整下载 32.12 GB 的源文件。`/Chn1` 实际形状为 360,000×2,048，`int16`，每个 HDF5 数据块为 64×2,048。读取其前 128 条 chirp，有 261,720 个非零元素（含首列计数器）。连续块时间戳差为 15、16 毫秒。 [STREAM Gosport Marina 数据仓库](https://zenodo.org/records/14215115) · [官方信号处理和数据说明](https://zenodo.org/records/14215115/files/STREAM_Data%20Repository%20Description_RevA.pdf?download=1)

采用一个接收通道与四个交替发射位置中的第二个位置，保留每四条 chirp 中的一条，共 32 条。逐行验证首样点为 1–128 的计数器后去掉该列。对每条 chirp 去快时间均值、加 Hann 窗后做 2,048 点实数 FFT 得距离谱。对同一发射位置的距离谱沿慢时间加 Hann 窗并做复数 FFT 得多普勒谱。保留零多普勒能量。直接使用文件内参数换算坐标。其中 `fs=10 MHz`，`kf=9.764433052606×10¹² Hz/s`，中心频率 77 GHz，同一发射位置的周期采用 `TInt=1 ms`。论文参数表也列出四条 chirp 的 MIMO 帧和 1 ms 帧间隔，与文件 `IsMimoMode=1`、每 64 条 chirp 的时间差相容。 [原论文及参数表](https://doi.org/10.1109/TRS.2025.3581396)

结果是 32×1,025 的复数 RD 谱。距离格间隔为 0.07496 m，多普勒格间隔为 31.25 Hz，对应径向速度格间隔 0.06083 m/s。格间隔表示显示与取样坐标，Hann 窗下的两个散射体分辨能力需要另测。展示 0–45 m，颜色是相对整张 RD 功率峰的 −90 至 0 dB。最强谱点位于约 0.075 m 和零多普勒。对一个真实非零多普勒谱点用直接 DFT 复算，并用已知频率的合成信号独立检查两轴。数值与检查结果见 `stream_rd_summary.json`。

单片结果未应用平台运动补偿、未用同步视频核查目标、未独立确认靠近或远离的符号、未评估任何检测器或跨域模型。图中亮斑只作为回波谱峰。对该切片未作任何训练或划分。

## 复现

需要 Python、NumPy、h5py、Matplotlib 和 Windows 自带的 `curl.exe`。原始数据切片与下载缓存保存在本地 `private_downloads/`。

```powershell
python stream_hdf5_range.py --cache private_downloads/zenodo_cache --max-mib 2 --timeout 38 --extract private_downloads/front_ch1_first128.npz
python stream_rd.py private_downloads/front_ch1_first128.npz --summary stream_rd_summary.json --figure stream_measured_rd.png
```

## 其余候选核查

- STREAM Portsmouth 在公开 ZIP 内提供 `stare_4_radar.mat`。实读 ZIP64 成员和 HDF5 元数据，`rx1` 为 11,136×13,344 的复数阵列。外层 DEFLATE 成员解压后约 4.56 GB，限额内取得的 298,564 字节解压前缀只覆盖元数据，缺 HDF5 索引及数据。 [STREAM Portsmouth 数据仓库](https://edata.bham.ac.uk/626/)
- MTDSP 官网显示需注册后获取下载授权，未获取数据。 [MTDSP 官方入口](https://www.radars.ac.cn/web/data/getData?newsColumnId=7f01133b-5f59-4cec-9d07-abc9946e64ad)
- KuRALS 发布仓库提供下载入口，本次从作者链接访问公开 Google Drive 目录超时，未取得样本。 [KuRALS 作者仓库](https://github.com/lihua199710/KuRALS)
