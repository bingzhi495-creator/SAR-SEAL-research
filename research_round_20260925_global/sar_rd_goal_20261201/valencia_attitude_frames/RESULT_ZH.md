# Valencia 实测姿态的坐标核验及两处静态几何投影

从 Sentinel‑1C 绝对轨道 2199 同次 VH GRD 公开标注读取 25 条下传姿态四元数。核出了产品欧拉角表示，并用公开精密轨道、地球定向参数和两处固定地物几何检验机械坐标变换。**更新坐标后，y3、y4 的几何方位角分别只改变约 +0.000352°、+0.000357°。** 这个量级不支持将两个原生窗口的定位对照差异归因于此前的轨道方位近似。电子波束和绝对时延仍需单独约束。[数值回执](frames.json) · [此前两处实测](../valencia_grd_second_locality/RESULT_ZH.md)

## 从产品四元数复算欧拉角

对 GRD XML 的四元数，取末项为实部，以 `(-q0,-q1,q2,q3)` 构建旋转。用内禀 YXZ 顺序分解，然后按 X、Y、Z 重排为 roll、pitch、yaw，复现了 **25 条、75 个**产品角度。最大绝对差 **1.59×10⁻⁵ 度**，均方根差 **5.85×10⁻⁶ 度**。这一检验核对同一产品内部的一致性。S1C/D 原始仪器源包则规定 Q0 为实部。[S1C/D 源包规范 §3.2.3](https://sentiwiki.copernicus.eu/__attachments/1673968/S1CD-IF-ASD-IF01-0005-Sentinel-1C-1D-SAR-Space-Packet-Protocol-Data-Unit-2.0.pdf?inst-v=1d5d1a47-ceec-4a48-8345-fc161fc5e777#page=22) · [ESA L1 姿态标注规范](https://sentiwiki.copernicus.eu/__attachments/1673968/S1-RS-MDA-52-7441-Sentinel-1-Product-Specification-2025-3.16.3.pdf?inst-v=deb3c111-a0cc-4324-9ec7-279c0bf712f8#page=155)

## 机械坐标的物理核验

采用实测 IERS Bulletin B 的极移、UT1−UTC、天极偏差和 IAU 2006/2000A 模型完成地固至 J2000 的旋转。当地零多普勒与速度方向通过公开 POEORB 计算。含岁差章动等项的变换相对前一轮仅用格林威治平恒星时的近似差 **0.353909°**。ASGARD 零多普勒几何的 −Y 向前，+Z 向外。CPOD 的机械定义中，+X 沿名义飞行方向，+Z 指向 SAR 辐射侧。依据公开约定，检验了 GRD 原次序、末项为实部的旋转，组合由 GRD 表示至机械坐标的轴对应 **(−Y, −X, −Z)**。[ASGARD 零多普勒实现](https://geolib.pages.eopf.copernicus.eu/asgard/_modules/asgard/models/attitude.html) · [ASGARD S1 右视及姿态算法](https://geolib.pages.eopf.copernicus.eu/asgard/_modules/asgard/sensors/sentinel1/csar.html) · [CPOD S1 机械定义](https://sentiwiki.copernicus.eu/__attachments/a_a6184f59020921365ccb6d634659069315cb16e019c4e81ed62157a4d785e4a0/GMV-CPOD3-TN-0025-Sentinel-1-Properties-for-GNSS-POD_v2.0.pdf?cb=dee887560f10cf1a2ed9f424d3f3f0c5#page=8) · [IERS 数据及格式](https://maia.usno.navy.mil/products/bulletin-a.htm)

候选在 **25／25** 个时刻通过机械方向检验。+X 与地固相对飞行方向的夹角中位数为 **0.0766°**，与惯性速度的夹角中位数为 **2.982°**。+Z 朝右，离星下方向中位数 **30.035°**。方向对照中的三个直接机械轴解释均未通过。按 ASGARD 的零多普勒转姿态算法复算，滚转中位数 **−30.074°**，俯仰及偏航绝对值均低于 **0.00055°**。电子阵列指向还需要另有扫描码映射及仪器标定。[数值回执](frames.json)

## 投影到既有原生窗口

沿用原来的滞后边界和名义波束几何准入，分别在瓦片 47 和 73 选择 **201、112** 个公开建筑代表位置，按实际窗口起点、中点及终点投影。左视对照将真实视线绕当地轨道—星下平面镜像，保持等距离及相同俯仰量级。这些对照只有几何读数。

| 几何量的中位数 | y3（瓦片 47） | y4（瓦片 73） |
| --- | ---: | ---: |
| 实际右视固定地物偏离机械 +Z | 8.765° | 8.770° |
| 左视镜像偏离机械 +Z | 68.843° | 68.850° |
| 候选机械方位角减此前轨道近似方位角 | +0.000352° | +0.000357° |
| 沿用此前名义扫描中心时的方位角残差 | −0.005086° | −0.017619° |

机械 +Z 为辐射面法向，IW3 地物离该轴约 8.77°，这给出了后续电子波束模型需解释的视线差。程序实际读取 **896,909 字节**标注、轨道、地球定向、地理参考头部与建筑图层，未读取原生回波、AIS 或 GRD 像元。未保存地物坐标或拟合角度，实际可评分海域依旧待验证。[运行源码](probe.py) · [发布清单](RELEASE_FILES.txt)

