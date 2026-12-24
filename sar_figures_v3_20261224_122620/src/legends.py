"""Generate the three reader-facing Markdown companions from the editable specs."""
import re

from model import INDEX, OUT, read


# The links retain their line numbers even if the drawing package is moved.
SNAPSHOT = 'de7d953e5bf68e346028a63c20158b13a5b219a6'
GITHUB = 'https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/' + SNAPSHOT + '/docs/'
DIRS = {
    'sar_priority_20261224': 'infer.py predictor.py views.py route.py results/followup.json shore.py complete.py balance/settings.py',
    'sar_efficiency_20261223': 'network.py deploy.py fast_detector.py fast_masks.py outline.py ranking.py results/plan.json',
    'sar_design_20261222': 'scale_net.py det_cnn_predict.py phase.py native.py refined.py',
    'sar_hull_20261224': 'deployment.py vessels.py fusion.py completion.py',
    'sar_gain_20261223': 'scale101.py',
    'sar_night_20261223': 'ship_head.py boundary.py',
    'sar_rebuild_20261223': 'query_data.py query_net.py online.py',
}
PARENT = {file: d for d, files in DIRS.items() for file in files.split()}
ENTRY = {
    'infer.py': 'L7–27', 'predictor.py': 'L19–34', 'views.py': 'L19–37',
    'route.py': 'L13–19', 'network.py': 'L12–42', 'deploy.py': 'L17–35',
    'shore.py': 'L62–79', 'complete.py': 'L42–69',
}
DISPATCH = [
    ('deploy.py', 'L17–21'), ('ranking.py', 'L48–59'),
    ('refined.py', 'L21–24'), ('refined.py', 'L76–84'), ('refined.py', 'L99–105'),
    ('outline.py', 'L55–67'),
]


def links(k, anchor):
    for raw in re.split(r'\s*(?:·|;)\s*', anchor):
        path = raw.split()[0]
        file = path.split('/', 1)[1] if path.startswith('sar_') else path
        if path.startswith('sar_'):
            assert path == PARENT[file] + '/' + file
        intervals = re.findall(r'L\d+–\d+', raw)
        if not intervals:
            intervals = ['L475–480' if k == '01' else 'L457–462'] if file == 'results/followup.json' else [ENTRY[file]]
        for interval in intervals:
            yield file, interval
    if k == '11':
        yield from DISPATCH


def anchor_links(file, interval):
    a, b = interval[1:].split('–')
    tail = PARENT[file] + '/' + file
    ref = tail + '#L' + a + '-L' + b
    return f'[docs/{tail}](../../docs/{ref}) | [{interval}]({GITHUB}{ref})'


def escape_cell(value):
    if isinstance(value, list):
        return '<br>'.join(map(escape_cell, value))
    return value.replace('|', r'\|').replace('\n', '<br>')


def annotations(k):
    # Preserve the raw overview annotations, independently of label placement.
    yield '### 图 ' + k + ' 的页外标注'
    yield ''
    yield '| SVG 节点 | 节点文字 | 标注 | 复用说明 | 组会版标注 |'
    yield '|---|---|---|---|---|'
    for n in read('fig' + k)['nodes']:
        if any(n.get(a) for a in ('ann', 'note', 'deck_ann')):
            name = n.get('label') or n.get('cards') or n['id']
            if n.get('label2'):
                name = [name, n['label2']]
            fields = [name] + [n.get(key) or '—' for key in ('ann', 'note', 'deck_ann')]
            yield f'| `node-{n["id"]}` | ' + ' | '.join(map(escape_cell, fields)) + ' |'
    yield ''


def table():
    anchors = read('code_anchors')
    yield '# 逐图源码索引'
    yield ''
    yield f'文件链接指向项目工作区。行号链接指向固定版本 `{SNAPSHOT[:12]}`。图 11 补列了 plain 的实际分派路径。'
    yield ''
    yield '| 图号 | 主题 | 项目文件 | 源码行号 |'
    yield '|---|---|---|---|'
    for k, item in INDEX.items():
        for i, (file, interval) in enumerate(links(k, anchors[k])):
            name = item['title'] if not i else ''
            yield f'| [{k}](paper/fig{k}.svg) | {name} | {anchor_links(file, interval)} |'


def captions():
    data = read('captions')
    yield '# SAR 舰船实例分割图注 · Figure captions'
    yield ''
    yield '[逐图源码索引](code_table.md) · [组会版术语](label_map_zh.md)'
    yield ''
    for k, item in INDEX.items():
        yield f'## {k}　{item["title"]}'
        yield ''
        yield data[k]['zh']
        yield ''
        yield data[k]['en']
        yield ''
        if k in ('01', '02'):
            yield from annotations(k)
        if k == '11':
            yield '### † 阈值核对'
            yield ''
            yield '> plain in-range threshold read from code excerpt; task text states 0.50 — verify'
            yield ''
            yield '摘录中标出的 “plain: M > 0.52 †” 对应孤立阅读 outline.py 的推断。完整调用链显示，plain 在 4 ≤ L ≤ 108 及区间外均采用 **M > 0.50**。deploy.assemble 将 plain 直接交给 ranking.generate，后者调用 refined.build 并选取 main_quality。其阈值在 refined.py 中定义为 0.50。outline.py 的候选模式不含 plain。'
            yield ''
            yield 'The deployed plain decoder uses **M > 0.50** for every L. The quoted 0.52 threshold comes from a different code path. For adapt_diagonal, the threshold is 0.42 when 4 ≤ L < 20, 0.52 when 20 ≤ L ≤ 108 and 0.50 outside 4 ≤ L ≤ 108.'
            yield ''
            yield '[分派与阈值定义见源码索引图 11](code_table.md)。'
            yield ''


def labels():
    yield '# 组会版术语对照'
    yield ''
    yield '| English | 中文 |'
    yield '|---|---|'
    for en, zh in read('labels_zh').items():
        yield '| ' + escape_cell(en) + ' | ' + escape_cell(zh) + ' |'


def generate():
    for name, document in [('captions_zh_en', captions), ('code_table', table), ('label_map_zh', labels)]:
        (OUT / (name + '.md')).write_text('\n'.join(document()).rstrip() + '\n', encoding='utf-8')


if __name__ == '__main__':
    generate()

