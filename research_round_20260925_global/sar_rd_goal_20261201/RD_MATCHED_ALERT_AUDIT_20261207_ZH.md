# 原生 RD 单 VV 与历史 SAR 辅助的等量报警证据

核对三个 Horten 开发过境及两个西非历史开发日的公开匿名回执。在共同斜距域，每景各取 10 条盲排序报警时，单 VV 对单 VH 的增量只在 0C85 得到确认。194F、A8BD 在相同候选数下均持平。西非四期同址 SAR 在特定幅度和同检出点减少了计费，但公开聚合仍不能辨认在完全相同报警数时是否多检到船，也不能证明真位优于错位。所有读数用于开发诊断，独立整景验收仍未评分。

## Horten 三个过境

表为主窗共同斜距域、200 m 一对一匹配的同期已知船数，每个过境正参照分母固定。0C85 有公开前 9 条和前 13 条结果。两者出自各读出同一条去重排名，最大一对一匹配随加入候选单调不降，由此直接夹定前 10 条的匹配数。194F、A8BD 的前 10 条直接由回执读取。两个斜距原点用于一次观测的敏感性检查。

| 过境，已知正参照 | 前 10 条 PDU：VH／VV／同频取较弱 | 前 10 条生产等效：VH／VV／同频取较弱 |
| --- | --- | --- |
| 0C85，3 | 0–1／**2**／1–2 | 1／**2**／1 |
| 194F，1 | 1／1／1 | 1／1／1 |
| A8BD，2 | 1／1／1 | 1／1／1 |

0C85 的前 9→13 条，PDU 为 VH 0→1、VV 2→2、同频合取 1→2，生产等效分别为 1→1、2→2、1→1。0C85 生产等效的 VV 高三频格错位合取在前 9／13 条各能匹配 3 艘，因此现有读数也不足以把匹配增量归因于同频耦合。按三过境仅作描述合计，VV 是 4／6 条已有正参照，VH 是 2–3／6（PDU）或 3／6（生产等效）。已知正参照以渡轮为主，样本单位为过境。不能据此计算全域精度、完整召回或面积误报率。 [三过境公开聚合](native_rd_three_pass_polarisation/results.json) · [固定前缀的生成](horten_311802_native_dualpol_blind/study.py) · [最大一对一匹配](horten_311802_blind_water_rd/association.py)

同一固定 8 dB 门下，主窗 PDU 的 VH→VV 候选数和命中为 14／0→34／3、10／0→26／1、17／1→23／2。生产等效分别为 15／0→38／3、10／0→22／1、16／1→27／2。幅度门三景的已知目标增量伴随报警数量增加。A8BD 的固定稳健主瓣子域是另一条有条件的正例，两原点按 VH 的固定门数量 5 或 4 条各取排名时，VV 均命中 2／2，VH 均为 1／2。全共同域前 10 条仍持平。 [0C85 的输入和输出](horten_311802_native_dualpol_blind/RESULT_ZH.md) · [194F](horten_194f_vv_vh_positive_check/RESULT_ZH.md) · [A8BD 的主瓣子域](horten_a8bd_092712_dualpol_blind/RESULT_ZH.md)

## 历史同址 SAR 的等量证据

Horten 只有 0C85 在现有公开三景对照中有直接历史 GRD 评分。其真位与东、西各移 400 m 共用 1,703 格、16.945872 km²。真位历史和无历史在两个原点的前 9、13 条都分别为 1／9、2／13。两个错位也能等于或超过真位，PDU 前 9 条东西两支均为 2／9，生产等效西移为 2／9、3／13。原固定宽门在 PDU 由 3 艘／141 条到 2 艘／143 条，生产等效从 3 艘／147 条到 3 艘／145 条。这个测试没有使用全量双极化与历史项的交叉组合。 [0C85 历史 GRD 固定读数](horten_311802_history_rerank/results.json)

西非的四期同轨历史用同一幅度 0.5 和同一七月阈值，保留单期基线的 134 个船身份（八月 36、九月 98），计费 365→334，少 1 个明确非船和 30 个未关联。两期同址为 332，四期旋转为 354。按各自七月高召回锁点，四期为 136 艘／430 次计费，单期为 134 艘／367 次。事后以 132 艘为共同召回，幅度 0.5 的单期、两期、四期、旋转计费分别为 219、200、202、213。幅度 1.0 时为 215、272、267、240。四期相对单期的逐日方向也反转，0.5 在八月 64→62、九月 155→140，1.0 在八月 63→72、九月 152→195。该逐日分解在两档均为 35 和 97 艘。 [西非四期历史](west_prejuly_persistent_sites/RESULT_ZH.md) · [公开聚合](west_prejuly_persistent_sites/results.json)

在幅度 0.5 的历史回放中，单期同检 132 艘的前缀恰为 369 条发出报警，其中 219 次计费、18 条忽略。按同一排序内已公布的两个嵌套前缀，可界定各分支在精确 369 条下的船数。对每组完整得分并列采用预先固定的稳定排序时，固定阈值的两个前缀提供夹界，未观测的中间前缀无法恢复。

| 西非分支 | 已观测较短前缀，船／发出报警 | 已观测较长前缀，船／发出报警 | 在 369 条报警时的船数 |
| --- | --- | --- | --- |
| 单期当前聚焦 | 132／369 | 134／520 | 132 |
| 两期同址 | 132／350 | 134／486 | 132–134 |
| 四期同址 | 132／352 | 134／488 | 132–134 |
| 四期旋转 | 132／363 | 134／509 | 132–134 |

固定阈值内已观察的身份保持和同检出少报都有实际价值。等量夹界只支持四期同址在 369 条时至少保有 132 个匹配，真位与旋转的严格排序差未识别。计数包含忽略项以衡量总报警复核量。计费项包含明确非船、未关联和旁邻重复，未关联的身份仍未核定。阈值由跨日汇总选择，不能把这个合计夹界当作两日独立等量结果。较早一期原生 RD 重访属于另一证据路径。在同检 132 艘的事后点，时间正向真位 50 m 唯一规则从 370 降至 336 次计费，200 m 邻域规则为 326，50 m 东、西错位为 369 和 366。该发布也只给出冻结阈值、同检出和面积预算结果，缺精确同报警数的逐日前缀。 [原生 RD 重访](west_causal_unique_revisit/RESULT_ZH.md) · [评分与前缀读数](west_seed_consensus/score.py)

## 从公开汇总复算夹界

在本页所在目录运行以下代码，只读已发布匿名 JSON。

```python
import json
from pathlib import Path

def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))

horten = load("native_rd_three_pass_polarisation/results.json")
for scene, release in horten["per_acquisition"].items():
    for origin, rows in release["main_range_rows"].items():
        bounds = {
            arm: tuple(row[key]["known_matches"] for key in
                       ("preexisting_equal_lower", "preexisting_equal_upper"))
            for arm, row in rows.items()
        }
        assert all(row["preexisting_equal_lower"]["candidate_count"] <= 10
                   <= row["preexisting_equal_upper"]["candidate_count"]
                   for row in rows.values())
        print(scene, origin, bounds)

west = load("west_prejuly_persistent_sites/results.json")["scopes"]["full"]["methods"]

def prefix(row):
    return row["tp"] + row["fp"] + row["breakdown"].get("ignored", 0), row["tp"]

for arm in ("base_current", "two_history", "four_history", "rotated_history"):
    points = west[f"catalogue_{arm}"]["fixed"]["0.5"]
    low = prefix(points["retrospective"]["cal_recall80"])
    high = prefix(points["at_single_current_july_high"])
    assert low[0] <= 369 <= high[0] and low[1] <= high[1]
    print(arm, low, high, (low[1], low[1] if low[0] == 369 else high[1]))
```

## 下一次独立检验

先按原工程目标和公开数据访问确认一景新的 Sentinel-1 IW 过境。要求同 PRI 的 VV、VH 测量，事先圈定且完整可核的水域，覆盖同步独立民用船舶与人工核验的未广播船。若同时检验历史项，要求两期更早的同轨公开 GRD，原位、东移和西移三处实测水掩膜共支撑。先冻结采样域、脉冲窗、唯一候选排序、去重及 200 m 一对一关联，保留同一生产等效原点敏感性检查。正参照及非船身份仅在盲序列承诺后关联。

在共同物理和地理域取每臂前 10 条。VV、VH 各固定四臂，使用无历史、原位两期、东移和西移历史，全部继承原有两期较弱功率及最高十分位扣 3 dB。固定检查 VV 对 VH 的无历史净增量，以及同一极化真位相对无历史和两个错位的差异，报告新增、丢失和保留的船、已知非船、未知及空间暴露。若真位没有相对各对照增益或损失原船身份，则这次数据未支持把该规则用于保护召回的工作点。该等量排序检查与真正的阈值验收各有读数。历史 GRD 辅助属于增量对照，工程纯原生 RD 则继续按独立水域和预先冻结阈值得出 90% 查准、80% 召回和面积误报预算的联合结果。 [工程目标](GOAL_ZH.md)
