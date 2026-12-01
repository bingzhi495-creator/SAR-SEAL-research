# 从独立 SAFE 到双极化教师输出

每次采集使用独立工作目录。该流程只读取传入的历史 SAFE、匹配的精密轨道与覆盖范围内的高程资料，可以复用同一个作者模型目录。

1. 丹麦复算可从本目录运行 `python acquire.py safe`、`python acquire.py model` 和 `python prepare_aux.py`。前两项取同一官方 GRD 的文件和作者原权重；最后一项使用同级 range_grid_validation 已获取的同日官方精轨，并下载 SRTM 和 EGM96。如果已有 SNAP 14 的 Linux 或 WSL 环境，可直接使用其中的 gpt；`python acquire.py snap` 另提供经过官方 SHA256 校验的 Linux 安装包。
2. 给 SNAP 传入单次采集的产品和缓存。下例中的变量均应指向调用者自己的绝对路径。轨道缓存的下一层是 Sentinel-1/POEORB；高程缓存的下一层是 SRTM 1Sec HGT 及 egm96。

    ```bash
    bash run_snap.sh --gpt "$gpt_executable" --safe "$safe_dir" --work "$scene_work" \
        --orbit-cache "$orbit_cache" --dem-cache "$dem_cache"
    ```

   脚本先单独写出带有精轨状态向量的 precise.dim，再把它作为后续算子的输入。脚本分别核验该产品和最终 ground.dim 中的轨道文件名和数值。只接受所指向的 POEORB 中每个状态点与独立插值相差不超过 1 米的结果。可用 `--precise-product` 指定同次观测已有的、带相应影像的精轨中间产品。实际影像值由 ground.data 里的 Sigma0_VV.img 和 Sigma0_VH.img 提供。
3. 将 20 米地形校正结果转为分贝，再重投影至 UTM 10 米。使用竞赛生产程序的 10 log₁₀(Sigma0 + 10⁻⁵)、双线性重投影与 Int16 输出，再为检测器转 FP16。UTM 分区依发布脚本从切片中心计算；显式 `--utm-epsg` 须与此值一致。GDAL 以 ENVI 数据文件读取 SNAP 输出。

    ```bash
    python project.py --source-work "$scene_work" --work "$projected_work" --recipe reference
    ```

4. 指定装有 PyTorch CUDA 的 Python 环境。权重目录应包含模型文件、经固定 Git 对象校验的作者推理源码，以及 `networkdeps` 中的 timm 0.4.12。以 `python -m pip install --no-deps --target private/networkdeps timm==0.4.12` 可把依赖安装在单独目录。运行时使用作者全部推理参数，两项无推理输出的历史训练头，按作者加载器规则排除。

    ```bash
    python scan.py --work "$projected_work" --model-cache "$teacher_cache"
    ```

   UTM 仿射变换和格网尺寸写入 image.json，扫描规模写入 scan.json。原始中心与船类别强度保存于当地工作目录的 center.npy 与 vessel.npy。已有符合 xView3 标准的半精度 UTM VV/VH 分贝产品时，可以保持原格网及 NoData，将两通道分别存为 VV_dB.npy 与 VH_dB.npy 后运行此步；地面关联需使用该输入产品自己的 UTM 仿射变换。
5. `evaluate.py` 的命令行仅针对丹麦预定 30 秒、60 秒民船参考和 200 米规则。其他参考集可以复用 `detections(center, vessel, scratch)`；它返回整图行、列、分量平均中心强度、按作者规则判为船的布尔值。大图总体分量跨图块连续，边界与阈值已通过作者函数的对照夹具检查。逐船与逐像元结果保留本地。

每个实际投影输出目录包括 VV_dB.npy、VH_dB.npy 两个 FP16 输入和 VV_physical.npy、VH_physical.npy 两个真假值掩膜；四个数组的形状与格网一致。物理掩膜取自原输入有限且线性 Sigma0 大于零的最近邻。两通道相交可以限定有实测回波支持的像元。单纯依据文件不等于 −32768 的判据会把部分地面网格填充值计作有效。

初版无分贝偏置、最近邻、输出 FP16 的对照见 legacy_no_offset。可在仅提供 Sigma0_VV、Sigma0_VH 的旧式地形校正目录用 `--recipe legacy` 复算。缺省处理图保存竞赛设置指定的高程、纬经度、投影局部入射角等辅助波段。丹麦实测中两种处理图的线性极化波段逐像元一致。[整图核验](linear_parity.json)

在丹麦工作目录内复算整景评分时，先运行 evaluate.py 并明确传入本次影像的 --work、--image-info、--summary，再以 support.py 的 --work、--image-info、--metrics、--output 复核双通道中心及整个 200 米邻域。radiometry.py 与 geocheck.py 接收 --work、--image-info 和 --output；verify_inference.py 另以兼容 GPU 环境运行，传入 --work 与 --output。数据、逐船记录、整图局部输出只保留本地。
