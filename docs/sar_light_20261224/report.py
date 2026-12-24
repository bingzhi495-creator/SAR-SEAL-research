"""Build the final same-image speed table and a self-contained, printable report."""
import sys,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from summary import load,pin,sha,dump_csv,compare

def main(out):
    out.mkdir(parents=True,exist_ok=True)
    s=load('summary');t=load('stream');val=load('val')['results']
    assert s['source']==sha(HERE/'summary.py') and all(pin(k)==v for k,v in s['files'].items())
    assert t['source']==sha(HERE/'stream.py') and t['deployment']==sha(HERE/'deployment.py')
    assert t['route']==pin('route0') and t['compare']==pin('compare') and t['test_pred']==pin('test_pred')
    assert (t['pool'],t['quiet_pool'],t['images'],t['quick'])==(1962,319,192,31)
    conversions=load('kernel_val');pred=load('kernel_pred')
    assert conversions['pred']==pin('kernel_pred') and conversions['source']==pred['source']==sha(HERE/'kernel_val.py')
    assert conversions['pin']==load('val')['labels'] and pred['compare']==pin('compare') and pred['val']==pin('val_pred')
    for k in ('dense','dw','partial'):
        tr=load('training')[k]
        assert tr['architecture']==sha(HERE/'student.py') and tr['source']==sha(HERE/'distill.py')
    val.update(conversions['results'])
    val['adaptive']=load('gate')['results']['quiet25']
    labels={'base':'原版 dual2','graph':'执行优化','half_trim':'双旋转＋筛选','adaptive':'按纹理切换','quick':'原尺度快速版'}
    rows=[];table=[];bars=[];students=[]
    for k,title in labels.items():
        v=t['results'][k];m=s['mean'][k];checks=t['matches'][k]
        assert checks['same_images']==192 and checks['live']==checks['replay']==checks['same_rle'] and not checks['max_score_delta']
        assert abs(v['mean_ms']*v['fps']-1000)<.00001
        gain=compare(v,t['results']['base']);delta=m['AP']-s['mean']['base']['AP']
        rows.append(dict(variant=k,name=title,timing_images=192,**v,**gain,validation_AP=val[k]['AP'],test_images=1962,
                  repeats_large_only=3,**m,AP_sample_sd=s['sample_sd'][k]['AP'],delta_AP=delta,**checks))
        table.append(f"""<tr class="{k}"><th>{title}</th><td>{m['AP']:.3f}</td><td>{delta:+.3f}</td><td>{m['APl']:.3f}</td><td>{m['shore_FP']:.1f}</td><td>{m['shore_FN']:.1f}</td><td>{v['mean_ms']:.1f}</td><td>{v['p95_ms']:.1f}</td></tr>""")
        bars.append(f"""<div class="bar {k}"><b>{title}</b><div><span style="width:{v['fps']*10:.3f}%"></span></div><strong>{v['fps']:.2f}</strong><small>+{gain['fps_gain_pct']:.1f}%</small></div>""")
    dump_csv(out/'deployment.csv',rows)
    lite=[]
    for key,name,n in [('half_trim','原通用掩膜头',1),('dw','逐通道卷积',1),('dense','密集卷积',1),('partial','部分通道卷积',1),
                       ('dw','逐通道卷积',2),('bucket','逐通道＋补齐',2),('diagonal','对角展开',2)]:
        r=load('speed' if n==1 else 'compare')['results'][key]
        q=val[key]
        lite.append(dict(round=n,variant=key,name=name,images_timed=64,**r,validation_images=552,**q))
        students.append(f"""<tr><th>{name}</th><td>{n}</td><td>{r['params']/1e6:.2f}</td><td>{r['fps']:.2f}</td><td>{r['p95_ms']:.1f}</td><td>{q['AP']:.3f}</td><td>{q['FP']}</td><td>{q['FN']}</td></tr>""")
    dump_csv(out/'convolutions.csv',lite)
    page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>HRSID · 实例分割的精度与速度</title>
<style>
body{background:#eff4f4;color:#173047;font:15px/1.65 "Microsoft YaHei",sans-serif;margin:0}main{max-width:970px;margin:auto;background:white;padding:40px 5%}h1{font-size:clamp(23px,3vw,34px);margin:6px 0}h2{font-size:20px;margin:26px 0 12px}header,small{color:#466374}header{letter-spacing:1px;font-weight:700;font-size:13px}.lead{padding:14px 18px;background:#e8f6f3;border-left:4px solid #008b7e}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}section{overflow:auto}th,td{text-align:right;padding:8px;border-bottom:1px solid #dde6e9}th:first-child{text-align:left}thead{background:#18364e;color:white;font-size:13px}tr.half_trim{background:#e8f6f3;color:#00695b;font-weight:bold}
.bar{display:grid;grid-template-columns:120px 1fr 55px 70px;align-items:center;gap:8px;padding:4px 0;font-variant-numeric:tabular-nums}.bar div{background:#edf2f3}.bar span{background:#5281a2;display:block;height:16px}.bar small,.bar strong{text-align:right}.bar.half_trim span{background:#008978}.bar.quick span{background:#ba7726}.bar.base span{background:#8fa1af}
a{color:#126b79}footer{font-size:13px;color:#526976;margin-top:22px;border-top:1px solid #adc7ca;padding-top:12px}
@media print{body{font-size:11px;background:white}main{padding:0}h2{font-size:15px;margin:12px 0}th,td{padding:4px}*{print-color-adjust:exact}.bar{padding:1px 0}.bar span{height:11px}section{overflow:visible}footer{font-size:10px}}
</style><main><header>SAR · HRSID JPG　/　2026.12.24　/　RTX 3090 Ti</header>
<h1>舰船实例分割的精度与速度</h1>
<p class="lead">日常建议保留独立大船分支，通用掩膜用两次旋转并先筛选候选。相对原版，吞吐量提高 26.2%，Mask AP 下降 0.175 点。需要维持原评分时，选择仅执行优化。</p>
<h2>同一组 192 张图的吞吐量　<small>FPS，越高越好</small></h2>""" + ''.join(bars) + """
<h2>历史测试精度与在线延迟</h2>
<section><table><thead><tr><th>配置</th><th>Mask AP</th><th>Δ AP</th><th>大目标 AP</th><th>近岸虚警</th><th>近岸漏警</th><th>均值 ms</th><th>P95 ms</th></tr></thead><tbody>""" + ''.join(table) + """</tbody></table></section>
<p>上表均为 101.47 M 参数。按纹理切换增加约 0.35 FPS，近岸虚警比双旋转加筛选多 2 次。快速版比原版少漏报约 11 艘近岸舰船，同时增加 42 次近岸虚警。</p>
<h2>轻量卷积对照　<small>验证 AP 与 64 图测速，按同轮比较</small></h2>
<section><table><thead><tr><th>通用掩膜头</th><th>轮次</th><th>整网 M</th><th>FPS</th><th>P95 ms</th><th>验证 AP</th><th>全图虚警</th><th>全图漏警</th></tr></thead><tbody>""" + ''.join(students) + """</tbody></table></section>
<p>三种学生各训练 2400 步，单种子，沿用原校准。共享通用和大船掩膜头的另一项试验降至 75.66 M，第一组大船检出从 50/76 降到 43/76，故继续保留独立掩膜。</p>
<footer>训练、验证、历史测试为 3090、552、1962 图。测试指标为固定通用路径配三组大船权重分别评分后取均值。虚警、漏警按置信度 0.30 及掩膜 IoU 0.50 统计。历史测试曾参与开发。单图在线计时从内存灰度图至 RLE 输出，排除读盘、模型加载和首次图捕获。每轮预热 8 图。192 图中有 31 张走快速路径。<br>
<a href="deployment.csv">在线对照</a> · <a href="convolutions.csv">卷积实验</a> · <a href="runs.csv">逐组评分</a> · <a href="speed.csv">两轮测速</a></footer></main></html>"""
    (out/'report.html').write_bytes(page.encode('utf-8'))
    print('verified',len(rows),'online profiles and',len(lite),'mask-head rows')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args().out)
