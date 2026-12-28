"""Render comparison tables from aggregate JSON. No Test inputs or raw annotations needed."""
from pathlib import Path
import json
def collect(k,tag):
    return json.loads(Path(k+'_'+tag+'.json').read_text(encoding='utf8'))

def build():
    keys=['washer','screw']
    names=['垫圈','螺钉']
    r=[collect(k,'result') for k in keys]
    a=[i['actions'] for i in r]
    c=[collect(k,'controls') for k in keys]
    b=[collect(k,'budget') for k in keys]
    z=[collect(k,'audit') for k in keys]
    h=[collect(k,'train') for k in keys]
    def interval(row,key='ci95'):
        l,u=row[key]
        effect=row['delta'] if 'delta' in row else row['delta_macro_ap']
        return f"{effect:+.4f} [{l:+.4f}, {u:+.4f}]"
    def show(row):return f"{row['positive_dice']:.4f} ± {row['sd']:.4f}"
    def fp(row):
        return ' / '.join(f'{x:g}' if x%1==0 else f'{x:.1f}' for x in row['clean_false_alarms'])
    def fmt(v):return ' / '.join(f'{x:.4f}' for x in v)
    chunks=[]
    def head(title,opening):
        chunks.append([f'## {title}\n\n{opening}\n'])
    def add(line):chunks[-1].append(line+'\n')
    def table(header,rows):
        add('\n| '+' | '.join(header)+' |')
        add('|'+'---|'*len(header))
        for row in rows:add('| '+' | '.join(row)+' |')
        add('')
    def combos(ix):return '+'.join(str(501+3*i) for i in r[0]['pairs'][ix])
    def lab(v):return ' / '.join(combos(4+max(range(3),key=lambda j:o[j+4])) for o in v['oof_positive_dice'])
    head('同样拍两张，是否值得逐件选灯',
         '主指标是有缺陷工件的全图 Dice。先按种子汇总各件，再列三个种子的均值 ± 样本标准差。阳性件的定位与正常件的误报分别计算。')
    main=[('first','首灯 501'),('free_single','折外最佳单灯'),('fixed','同首灯最佳固定双灯'),('free_pair','不限首灯的最佳固定双灯'),
          ('random','随机方向期望'),('orientation','方向分箱查表'),('ridge','首图亮度岭回归'),('whole','整件收益回归'),
          ('local','局部收益选灯'),('shuffle','选灯频数保留，打乱匹配'),('oracle','事后选灯上限')]
    table(['策略','垫圈 Dice','螺钉 Dice','螺钉召回','螺钉误报 / 19'],
          [[v,show(a[0][k]),show(a[1][k]),f"{a[1][k]['alarm_recall']:.2%}",fp(a[1][k])] for k,v in main])
    add('误报列按种子 17、29、43 顺序列出，每个数的分母均为 19。随机与打乱行是期望误报件数，允许小数。垫圈没有正常件。事后上限可读取真值，只作诊断。')
    add('\n### 配对检验')
    table(['同件差值与 95% 区间','垫圈 · 18 件','螺钉 · 19 件阳性'],
          [[v]+[interval(o['paired_dice'][k]) for o in r] for k,v in [('local-fixed','主方法 − 同首灯固定'),('local-free_pair','主方法 − 任意固定对'),
                      ('fixed-first','固定双灯 − 首灯'),('oracle-fixed','事后上限 − 同首灯固定')]])
    for i,t in enumerate(names):
        q=r[i]['paired_dice']['local-fixed']['win_tie_loss']
        add(f"\n**{t}**　主方法相对固定双灯，按种子平均后有 {q[0]} 件改善、{q[1]} 件持平、{q[2]} 件退步。三个训练种子选出的同首灯固定组合依次为 {lab(r[i])}。")
    head('局部收益分解与选灯消融',
         '每行只改变控制器。一级分割器、十种输入的逐件缓存、首灯、分割阈值、曝光次数和工件集合完全相同。差值大于零表示主方法的 Dice 较高。')
    ab=[('whole','改为整件回归'),('no_axis','去掉方向特征'),('no_mask','去掉首灯分割特征'),('unpaired','去掉灯间中心化'),
        ('direct','按真阳性分配'),('fpfn','按误报和漏报分配'),('shuffle','打乱工件与灯的关联')]
    table(['替换或移除项','垫圈 Dice','螺钉 Dice','螺钉误报 / 19 件'],[[s,show(a[0][k]),show(a[1][k]),fp(a[1][k])] for k,s in [('local','主方法')]+ab])
    table(['主方法减去对照','垫圈 · 差值及 95% 区间','螺钉 · 差值及 95% 区间'],[[s]+[interval(q['paired_dice']['local-'+k]) for q in r] for k,s in ab])
    add('三种块级分配的总效用一致，改变的是误差在空间中的分配。去掉方向特征仍保留块位置。整件回归的有效叶容量与块回归并非完全等价。多项消融用于诊断，不挑测试最高的一行改写预设主方法。')
    add('\n### 方向是否与工件相匹配')
    for i,t in enumerate(names):
        add(f"\n{t}三次分别有 {'、'.join(map(str,z[i]['switched']))} 件阳性改变了固定方向。主方法与事后最优方向的 Dice 差距平均 {sum(z[i]['oracle_regret'])/3:.4f}。按工件 AP 复核，主方法相对固定的差为 {interval(z[i]['paired_ap']['local-fixed'])}。")
    head('额外光照与输入特征各有多少贡献',
         '本页为预先注明的次要对照。按每个阳性工件单独算像素 AP 再取平均，和把全部像素混合的 AP 有区别。各分数均按 256 个概率级别计算，不经分割阈值。')
    labels=[('plain_501','普通输入 · 501'),('contrast_501','局部对比 · 501'),('plain_501_507','普通输入 · 501+507'),
        ('contrast_501_507','局部对比 · 501+507'),('plain_mean_pairs','普通输入 · 六对均值'),
        ('contrast_mean_pairs','局部对比 · 六对均值'),('plain_four_ensemble','普通输入 · 四灯融合'),('contrast_four_ensemble','局部对比 · 四灯融合')]
    table(['分割输入','垫圈逐件 AP','螺钉逐件 AP','垫圈混合 AP','螺钉混合 AP'],
          [[s]+[f"{q['metrics'][k][m]:.4f}" for m in ['positive_macro_ap','pooled_pixel_ap'] for q in c] for k,s in labels])
    add('六对均值是把六个独立双灯的得分平均。四灯融合是先平均六张双灯概率图，再算得分。两者分别代表一对灯的平均水平及四次实拍、六次前向的高预算参考。')
    table(['逐件 AP 差值','垫圈 · 差值及 95% 区间','螺钉 · 差值及 95% 区间'],
          [[s]+[interval(q['paired_macro_ap'][k]) for q in c] for k,s in [
          ('contrast_501_507-minus-plain_501_507','增加局部对比 · 对向灯'),('contrast_mean_pairs-minus-plain_mean_pairs','增加局部对比 · 六对均值'),
          ('contrast_501_507-minus-contrast_501','对向双灯 − 单灯'),('contrast_four_ensemble-minus-contrast_501_507','四灯融合 − 对向双灯')]])
    add('普通输入提供双帧亮度和绝对差；局部对比增加两帧高通残差的和与绝对差。两组均为 227409 个参数，相同种子、数据、顺序和更新步数。比较检验输入表示；额外曝光与模型前向次数同时增加的效果无法拆开归因。')
    head('把补拍额度分给一半工件',
         '两项批处理试验分别限制平均每件 1.5 和 3 次曝光。覆盖整个批次，只有一批测试样本。调度需要能够回访工件，未计实体回访及装卸时间。')
    add('\n### 第一次只看一张，半数工件再拍一张')
    tab1=[('random_fixed','随机排队，固定灯'),('entropy_proxy_fixed','按不确定度，固定灯'),('gain_fixed','按预计收益，固定灯'),
          ('random_local','随机排队，学习选灯'),('entropy_proxy_local','按不确定度，学习选灯'),('gain_local','按预计收益，学习选灯'),('oracle','事后最优分配及方向')]
    table(['分配方式','垫圈 Dice','螺钉 Dice','螺钉误报 / 19 件'],[[s]+[f"{q['schedules'][k]['positive_dice']:.4f}" for q in r]+[fp(r[1]['schedules'][k])] for k,s in tab1])
    add('\n### 先拍对向双灯，再决定是否补齐四灯')
    tab2=[('two','全部双灯','2'),('fixed_triple','最佳固定三灯','3'),('random','随机补齐','3'),('variance','按联合预测不确定度','3'),
          ('disagreement','按两张单灯预测分歧','3'),('no_disagreement','回归只看联合预测','3'),('learned','回归使用预测分歧','3'),('four','全部四灯','4'),('oracle','事后最优分配','3')]
    table(['分配方式','平均曝光','垫圈 Dice','螺钉 Dice','螺钉误报 / 19 件'],[[s,n]+[f"{q['results'][k]['dice']:.4f}" for q in b]+[fp(b[1]['results'][k])] for k,s,n in tab2])
    add('第二项在垫圈主实验后追加。学习调度平均每件运行 5.5 次分割，固定三灯仅 3 次。同摄取预算不等于同计算成本。')
    for q,t in zip(b,names):
        add(f"\n{t}学习调度相对固定三灯的 Dice 差为 {interval(q['paired']['learned-fixed_triple'],'ci95_reranked')}。区间采用分层重抽后重新排序的探索性估计。")
    head('复核记录与固定灯明细','全部 36 次分割器训练均为 900 步。每类各有三个种子，每种子四个留折模型、一个全训练集模型和一个全训练集输入消融模型。控制器的拟合不计入这 36 次。')
    table(['类别','训练记录 / 独立组','测试阳性 / 阴性','分割阈值（0–255）','报警面积（像素）'],
          [[names[i],f"{h[i]['n']} / {h[i]['unique']}",f"{r[i]['positive']} / {r[i]['clean']}",' / '.join(str(v['segment_u8']) for v in r[i]['levels']),' / '.join(str(v['alarm_pixels']) for v in r[i]['levels'])] for i in range(2)])
    add('训练折外阈值锁定后同时用于各个采集策略。原始 Dice 评价分割；门控 Dice 将小于报警面积的预测清空。误报列按种子 17、29、43 顺序记录。')
    table(['实际输入','垫圈 Dice','螺钉 Dice','螺钉门控 Dice','螺钉误报 / 19 件'],
          [[s]+[f"{q[k]['positive_dice']:.4f}" for q in a]+[f"{a[1][k]['gated_dice']:.4f}",fp(a[1][k])] for k,s in [('first','501')]+[('pair'+str(ix),combos(ix)) for ix in range(4,10)]+[('fixed','折外最佳固定'),('local','局部收益选灯')]])
    add('固定对明细用于复核；用测试最高的一对回头选择固定灯会泄漏。')
    add('\n### 重复和计量')
    for i,t in enumerate(names):
        sec=sum(sum(l['seconds'] for l in v['training']['runs']) for v in h[i]['runs'])+sum(u['seconds'] for u in c[i]['training'])
        add(f"\n{t}训练日志累计 {sec/60:.1f} 分钟，含留折预测和模型保存，不含数据获取、二级拟合和盲测。主方法三个种子 Dice 为 {fmt(a[i]['local']['per_seed'])}。独立脚本重算并核对 {z[i]['checked_actions']} 组策略与种子结果。")
    add(f"\n螺钉上，主方法相对固定双灯新增误报件数为 {' / '.join(map(str,z[1]['new_false_alarms']))}，消除误报件数为 {' / '.join(map(str,z[1]['removed_false_alarms']))}。正常件有限，不能由此估计量产误报保证。")
    return '\n\n---\n\n'.join(''.join(x).strip() for x in chunks)+'\n'
if __name__=='__main__':
    Path('tables.md').write_text(build(),encoding='utf8')
