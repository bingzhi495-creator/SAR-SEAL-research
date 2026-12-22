"""Render only checked validation snapshots. No model changes, network or scheduling."""
from pathlib import Path
from hashlib import sha256
import argparse,json,statistics

def render(night,stage):
    record=json.loads((night/'last_check.json').read_bytes())
    src=night/record['directory']/'checks.json'
    data=src.read_bytes()
    board=(night/'board.json').read_bytes()
    assert sha256(data).hexdigest()==record['sha256']
    doc=json.loads(data)
    assert doc['board_sha256']==sha256(board).hexdigest()==record['board']
    assert doc['images']==552 and doc['annotations']==1912 and doc['split']=='val'
    table=json.loads(board)
    items={t['name']:t for t in table['runs']}
    assert len(items)==record['runs']
    subtitle='终局复算' if stage=='final' else '阶段复算，队列可能仍在运行'
    out=['# HRSID 舰船实例分割夜间验证','',subtitle+' · '+table['time'],'',
        '训练 3,090 图，验证 552 图，1,912 条原始标注，20 个来源前缀。以下为 COCO segm AP，每图至多 100 个候选。所有组都用 main_quality 评分。未运行官方测试。','']
    for group,title in [('own','自研检测与分割'),('extended','含 RF-DETR 检测的扩展')]:
        out+=['## '+title,'']
        r=doc['families'][group]
        if r.get('status')!='verified':
            out+=['该组缺少可核验的完整结果或对照。','']
            continue
        winner=r['selected'];x=items[winner];change=r['vs_reference']['paired']['AP']
        out+=[f"本组最高 **{x['metrics']['AP']:.3f} AP**，相对 {r['reference']} 的同规则读出 {change['delta']:+.3f} 点，95% 配对区间 [{change['lo']:+.3f}, {change['hi']:+.3f}]。",'']
        if 'vs_original_readout' in r:
            q=r['vs_original_readout']['paired']['AP']
            out += [f"相对上轮扩展原主设置 main_certainty 为 {q['delta']:+.3f} 点。",'']
        out+=['| 配置 | 检测器 | 双栅格 | 细化 | AP | AP50 | AP75 | AP90 | 单轮廓 main_one |',
              '|---|---|---|---|---:|---:|---:|---:|---:|']
        for row in r['ranking']:
            y=items[row['name']];v=y['metrics']
            out.append('| '+' | '.join([row['name'], ' + '.join(y['detectors']),' + '.join(y['heads']),y['polish'],
                      *[f"{v[k]:.3f}" for k in ('AP','AP50','AP75','AP90')],f"{y['readouts']['main_one']:.3f}"])+' |')
        out+=['']
    out+=['## 匹配种子的结构对照','','仅统计已完整评估的配对。差值为前者减后者，单位为 AP 点。','']
    for left,right in [('b_edge','b_base'),('d_detail','d_base'),('m_axis','m_iso'),('d_high','d_local')]:
        pairs=[]
        for key,x in items.items():
            if not key.startswith(left+'_'):continue
            control=right+key[len(left):]
            if control in items:pairs.append((key.split('_')[-1],x['metrics']['AP']-items[control]['metrics']['AP']))
        if pairs:
            text='，'.join(f"种子 {s} 为 {d:+.3f}" for s,d in pairs)
            out.append(f"- {left} 减 {right}，{text}，均值 {statistics.mean(d for s,d in pairs):+.3f}。")
        else:out.append(f"- {left} 与 {right} 暂无完整配对。")
    out+=['','## 证据与局限','',
        '主读出只在验证集选型，包含低分轮廓备选。与单轮廓的差异还包含评分规则。分组最高值可能来自多个模型及更多推理计算。独立读取复算使用相同 pycocotools，按场景前缀重采样 1,000 次，区间未校正重复筛选或不同训练种子。不能据此宣称超过论文的官方测试成绩。','',
        f"已核验 {len(items)} 组结果，错误或跳过记录共 {len(table['errors'])} 条。"]
    for err in table['errors']:out.append(f"- {err['name']} · {err['state']} · {err['reason']}")
    out+=['',f"复算文件 SHA256 为 `{record['sha256']}`。",'']
    return '\n'.join(out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--night',type=Path,required=True)
    p.add_argument('--stage',required=True)
    a=p.parse_args()
    payload=render(a.night,a.stage)
    tmp=a.night/'report.tmp'
    tmp.write_text(payload,encoding='utf8')
    tmp.replace(a.night/'REPORT.md')
    print('verified report written')
