import {FileBlob,SpreadsheetFile,Workbook} from '@oai/artifact-tool'
import fs from 'node:fs/promises'
import assert from 'node:assert/strict'
import path from 'node:path'
const [root,out,cache,mode]=process.argv.slice(2)
const preview=mode==='preview'
const data=async f=>JSON.parse(await fs.readFile(path.join(root,f+'.json'),'utf8'))
const read=f=>data('results/'+f),prev=f=>data('../sar_compare_20261223/results/'+f)
const names=['主结果','虚警漏警','分割缺失','虚警预算','近岸离岸','组合消融','候选查询','检测分支','语义对照','工作点','验证明细','指标与来源']
const wb=Workbook.create({defaultFont:'Helvetica Neue'})
const sheets=names.map(n=>wb.worksheets.add(n))
const L=n=>String.fromCharCode(65+n)
const rng=(s,v)=>s.getRange(v)
const set=(s,v,t)=>rng(s,v).values=[[t]]
const num=(s,v,n)=>rng(s,v).setNumberFormat(n)
const H='#13384C',T='#006A60',ink='#193A4C'
function base(s,widths,title,subtitle){
 const end=L(widths.length)
 s.showGridLines=false
 rng(s,'A1:A88').format.columnWidth=2
 widths.forEach((w,i)=>{rng(s,L(i+1)+'1:'+L(i+1)+'88').format.columnWidthPx=w})
 const r=rng(s,'B2:'+end+'88')
 r.format.font={name:'Helvetica Neue',size:10,color:ink}
 r.format.rowHeight=21
 r.format.verticalAlignment='center'
 rng(s,'B2:'+end+'2').format.borders={bottom:{style:'thin',color:'#6B9B9C'}}
 rng(s,'B2').format.font={size:14,bold:true,color:H}
 rng(s,'B2').format.rowHeight=30
 set(s,'B2',title);set(s,'B3',s.name)
 rng(s,'B3').format.font={color:T,bold:true}
 rng(s,'B4').format.rowHeight=6
 set(s,'B5',subtitle)
 rng(s,'B5').format.font={color:'#405D70',italic:true,size:10}
 rng(s,'B5').format.rowHeight=22
 set(s,'A2','x');rng(s,'A2').format.font={color:'#CDDCE0',size:8}
 s.tabColor=s.name===names[0]||s.name===names[1]?T:H
}
function body(s,headers,rows,id,from=6,filter=true){
 const end=L(headers.length),n=from+rows.length
 const range='B'+from+':'+end+n
 rng(s,range).values=[headers,...rows]
 if(filter){
   const tb=s.tables.add(range,true,id)
   tb.style='TableStyleLight1'
   tb.showFilterButton=true
   s.freezePanes.freezeRows(from)
 }
 let h=rng(s,'B'+from+':'+end+from)
 h.format.fill=H;h.format.font={color:'#FFFFFF',bold:true,size:10};h.format.rowHeight=27
 h.format.horizontalAlignment='center'
 h.format.borders={insideVertical:{style:'thin',color:'#EBF3F3'}}
 for(let i=from+1;i<=n;i++){
   let z=rng(s,'B'+i+':'+end+i)
   z.format.fill=i%2?'#F1F6F7':'#FFFFFF';z.format.rowHeight=22
 }
 return n
}
function foot(s,r,msg){set(s,'B'+r,msg);rng(s,'B'+r).format.font={size:10,color:'#435E6D',italic:true};rng(s,'B'+r).format.rowHeight=21}
function datafmt(s,r,fmt='0.000'){rng(s,r).format.horizontalAlignment='right';num(s,r,fmt)}
function tint(s,v){rng(s,v).format.fill='#DDF3EC';rng(s,v).format.font={color:'#055F54',bold:true,size:10}}

const cases=await read('system_test'),val=await read('crossval'),queries=await read('query_plan')
const disc=await read('discovery_plan'),runs=(await read('query_validation')).results
const sem=(await read('local_sar')).systems,seeds=await read('local_sar_seeds'),direct=await read('direct')
const cfg=(await read('training')).runs
const ag=await data('../sar_gain_20261223/results/historical'),speed=(await prev('speed')).systems
const speednew={query_size:await read('speed_query'),joint_size:await read('speed_joint')}
const remote={...(await read('gcba')).systems,...(await read('dfss_a0')).systems,...(await prev('cat')).systems}
if(!preview)remote.dfss=(await read('dfss')).systems.dfss
const e={},strata={},shore={}
for(const f of ['errors','errors_custom','errors_sar','errors_remote',...preview?[]:['errors_dfss']])Object.assign(e,(await read(f)).systems)
for(const f of ['error_strata_custom','error_strata_remote','error_strata_sar',...preview?[]:['error_strata_dfss']])Object.assign(strata,(await read(f)).systems)
for(const f of ['shore','shore_custom',...preview?[]:['shore_dfss']])Object.assign(shore,(await read(f)).systems)
const label={deep_pair:'原自研组合',deep_opt:'原含 RF 扩展',base_edge:'原自研单路',query:'查询评分',discover:'新增检测分支',joint:'检测 + 查询',query_size:'查询 + 尺度校准',joint_size:'自研完整组合',pair_size:'原组合 + 尺度校准',discover_size:'检测 + 尺度校准',joint_plain:'检测 + 查询 + 单分校准',query_plain:'查询 + 单分校准',pair_plain:'原组合 + 单分校准',discover_plain:'检测 + 单分校准',gcba:'GCBANet',cfar:'OS-CFAR',dfss:'DFSS',cat:'CAT 增强版',cat_base:'CAT 普通版'}
for(let [k,r] of Object.entries(sem))label[k]=r.label
const top=['joint_size','query_size','query','joint','discover','deep_pair','base_edge','deep_opt','cat','cat_base','gcba',...preview?[]:['dfss'],'cfar','sbrf','sbrf_control','unet_clean','freq','unet_edge','freq_edge']
const keys=['AP','AP50','AP75','APs','APm','APl','AR100']
const metrics=k=>cases.results[k]?.metrics||ag.checked[k+'.main_quality']?.metrics||remote[k]?.metrics||sem[k].metrics
const stat=k=>e[k].rows.find(x=>x.score===.30)
const values=(r,keys)=>keys.map(k=>r[k])
const source=k=>sem[k]?'本地语义转实例':k==='gcba'?'作者预测存档':['dfss','cfar'].includes(k)?'作者代码复算':k.startsWith('cat')?'作者权重复算':k==='deep_opt'?'原系统含 RF':'自研系统'
function params(k){
 if(sem[k])return sem[k].parameters/1e6
 if(remote[k])return remote[k].parameters?remote[k].parameters/1e6:null
 if(speed[k])return speed[k].total_parameters/1e6
 return (speed.deep_pair.total_parameters+(['joint','joint_size','discover'].includes(k)?disc.arms[disc.arm].train.parameters:0)+(k!=='discover'?3*cfg['11_9101'].parameters:0))/1e6
}
const head=(s,width,title,info,labels,rows,id,format=[],notes=[])=>{
 base(s,width,title,info)
 const n=body(s,labels,rows,id)
 for(const [a,b,f] of format)datafmt(s,a+'7:'+b+n,f)
 notes.forEach((msg,i)=>foot(s,n+i+2,msg))
 return n
}
let [a,b,c,d,g,h,q,z,u,p,w,r]=sheets
const n=head(a,[210,145,...Array(7).fill(86),118,87,385],'HRSID 舰船实例分割｜主结果','1,962 张历史测试图，5,922 个船舶标注。COCO 掩膜 AP，IoU 0.50 至 0.95，每图最多 100 条。所有 AP 以百分制表示。',
 ['方法','证据',...keys,'参数量 M','FPS','说明'],top.map(k=>[label[k],source(k),...values(metrics(k),keys),params(k),speednew[k]?.fps??speed[k]?.fps??remote[k]?.fps??null,
 k==='joint_size'?'检测分支 + 查询评分 + 尺度校准，不含 RF':k==='query_size'?'保留原检测器，增加查询评分与尺度校准':k==='deep_opt'?'使用 RF-DETR 框，分割与边界头为本地模型':sem[k]?'0.50 二值化，四连通域转换':k==='gcba'?'官方预测按序映射，缺原检查点绑定':k==='cfar'?'DFSS 的 A0 消融基线':k==='dfss'?'作者默认配置，无监督训练':k==='query'?'验证 AP 选出的查询组合':k==='joint'?'新增检测分支与查询头共同使用':k==='discover'?'新增全图候选，其余保持原样':'可查原始实验记录']),'Primary', [['D','L','0.000']],
 ['未重测的速度及缺乏可核验依据的参数量留空。参数量含所有独立神经网络权重，线性校准系数另计。','原系统与 CAT 的 FPS 来自 RTX 3090 Ti 固定验证名单，训练数据、预训练与增强条件并不完全相同。'])
tint(a,'B7:D8')
rng(a,'L7:L'+n).format.horizontalAlignment='center'
body(a,['自研单图在线','平均 ms','中位 ms','P95 ms','显存 MiB','主掩膜 IoU'],Object.entries(speednew).map(([k,m])=>[label[k],m.mean_ms,m.median_ms,m.p95_ms,m.peak_mib,m.check.mean_top_iou]),'',n+5,false)
datafmt(a,'C'+(n+6)+':F'+(n+7),'0.00');datafmt(a,'G'+(n+6)+':G'+(n+7),'0.00000')
foot(a,n+9,'同一 RTX 3090 Ti，batch 1，8 张预热和 64 张计时。主掩膜 IoU 为单图执行与离线拼批的最高分掩膜平均重合度。')
head(b,[205,...Array(14).fill(105)],'实例级诊断｜虚警和漏警','按分数 ≥ 0.30、掩膜 IoU ≥ 0.50 一对一匹配。定位虚警与漏警可以同时出现。虚警占比为所有报出结果中的虚警比例。',
 ['方法','检出 TP','虚警 FP','漏警 FN','检出率 %','漏警率 %','虚警占比 %','虚警/图','F1 %','FoM %','背景虚警','定位虚警','重复虚警','未覆盖漏警','部分覆盖漏警'],
 top.map(k=>[label[k],...values(stat(k),['tp','fp','fn','pd','miss_rate','far','fpi','f1','fom','fp_bg','fp_localization','fp_duplicate','fn_uncovered','fn_overlap'])]),'Alarms',[['F','K','0.000']],
 ['漏警数还含 4 个栅格化为空的标注。重复、定位与背景虚警的归类规则见指标页及诊断说明。'])
if(!preview){
 const df=remote.dfss.fixed_mask_iou50
 body(b,['DFSS 工作点','分数','检出 TP','虚警 FP','漏警 FN','虚警/图','检出率 %','F1 %'],df.filter(x=>x.score===.3||x.score===.76).map(x=>[x.score===.3?'统一阈值':'作者门槛',x.score,x.TP,x.FP,x.FN,x.FA_per_image,x.Pd*100,x.F1*100]),'',n+5,false)
 datafmt(b,'G'+(n+6)+':I'+(n+7),'0.00')
 foot(b,n+9,'DFSS 导出分数在 0.30 以上。应结合作者建议门槛 0.76 查看虚警和漏警，分数门槛不参与上页的 AP 计算。')
}
head(c,[210,...Array(12).fill(129)],'像素与拓扑｜分割缺失与外溢','成功匹配船体和全图前景使用不同分母。空白为该值无法定义。邻船粘连、船体碎裂是几何诊断，和虚警、漏警可重叠。',
 ['方法','匹配缺失 %','匹配外溢 %','全图缺失 %','全图外溢 %','前景 IoU %','粘连对数','碎裂艘数','成对检出 50','成对检出 75','大船检出','大船低分遗漏','大船无合格掩膜'],
 top.map(k=>{let x=strata[k].large;return [label[k],...values(stat(k),['tp_omission','tp_commission','fg_omission','fg_commission','fg_iou','merged_pairs','split_gt','pairs50','pairs75']),x.tp,x.fn_low_only,x.fn_no_support]}),'Omission',[['C','G','0.00']],
 ['共 834 对近邻，外接矩形间距 ≤ 8 像素。大船有 76 艘，标注面积 ≥ 9,216 像素。大船仍可能存在一对一匹配竞争。'])
head(d,[208,...Array(5).fill(145)],'虚警预算｜可达检出率','每列为每图虚警数上限。离线遍历固定预测分数，报告满足预算的最高检出率。该曲线使用测试标签，不能直接用于选部署阈值。',
 ['方法','≤ 0.10 次/图','≤ 0.25 次/图','≤ 0.50 次/图','≤ 1.00 次/图','≤ 2.00 次/图'],top.map(k=>[label[k],...e[k].froc.map(x=>x.pd)]),'Froc',[['C','G','0.000']])
head(g,[205,102,92,92,...Array(9).fill(108)],'近岸和离岸｜同一标注口径','仅按官方场景名单分组。近岸 369 图，离岸 1,593 图。敏感性分析排除 8 张独立离岸标注不一致的图，正式结果保留这些图。',
 ['方法','场景','图像数','标注数','AP','AP50','AP75','虚警 FP','漏警 FN','虚警/图','检出率 %','全图缺失 %','匹配缺失 %'],
 top.filter(k=>shore[k]).flatMap(k=>['inshore','offshore','offshore_consistent'].map((t,j)=>{const v=shore[k][t];return [label[k],['近岸','离岸','离岸剔除8图'][j],v.images,v.gt,...values(v.metrics,keys.slice(0,3)),v.FP,v.FN,v.fa_per_image,v.pd,v.fg_omission,v.tp_omission]})),'Shore',[['F','H','0.000'],['K','N','0.000']])
const order=['ref','discover','query','joint','pair_plain','discover_plain','query_plain','joint_plain','pair_size','discover_size','query_size','joint_size']
const setup=order.map(k=>{
 let t=cases.results[k],delta=t.vs_base.AP,x=stat(k==='ref'?'deep_pair':k)
 return [label[k]||label.deep_pair,/^(joint|discover)/.test(k)?'有':'无',/^(joint|query)/.test(k)?'有':'无',k.endsWith('plain')?'仅分数':k.endsWith('size')?'分数与尺度':'无',val.results[k].metrics.AP,t.metrics.AP,null,delta.lo,delta.hi,x.fp,x.fn,x.fg_omission]})
head(h,[218,118,95,132,114,114,115,112,112,90,90,135],'联合消融｜新增检测、候选评分、尺度校准','同一验证和测试划分，主结果采用同一边界头及备用轮廓策略。校准的验证 AP 来自 5 折交叉拟合。测试使用 552 张验证图拟合的固定系数。',
 ['系统','新增检测器','查询头','校准输入','验证 AP','测试 AP','相对原组合','95% 下限','95% 上限','虚警','漏警','全图缺失 %'],setup,'Systems',[['F','J','0.000'],['M','M','0.00']],
 ['各行与原自研组合配对，以 136 个影像来源前缀为单位重采样 1,000 次。反映固定预测的抽样变化，未覆盖训练随机性。','单分校准在完整测试集保持分数排序，因此可改变 0.30 固定工作点的虚警漏警而保持 AP。'])
set(h,'B22','原自研组合');set(h,'C22','差值参照')
for(let i=7;i<=18;i++)rng(h,'H'+i).formulas=[['=G'+i+'-INDEX($G$7:$G$18,MATCH($B$22,$B$7:$B$18,0))']]
const cmp=direct.results.joint_size.vs_base.AP
body(h,['配对参照','差值','下限','上限'],[['完整组合减查询加尺度',cmp.delta,cmp.lo,cmp.hi]],'',23,false)
datafmt(h,'C24:E24','0.000')
foot(h,26,'此行对两个新系统直接配对重抽样 1,500 次。区间包含零。')
head(q,[115,142,140,105,104,104,104,104,110,126,133],'查询头｜三种子等参数消融','每头 40,817 个参数，统一训练 1,200 步、batch 128。A 比较保护带外局部对比与全窗统计，B 比较邻域交互与仅自身输入。全部为验证 AP。',
 ['组合 AB','A 杂波参照','B 邻域交互','混合强度','种子 9101','种子 9102','种子 9103','三次均值','样本标准差','三头平均输出','相对原组合'],queries.arms.map(x=>['AB '+x.arm,x.arm[0]==='1'?'保护带外':'整窗',x.arm[1]==='1'?'含相邻候选':'仅自身',x.alpha/100,...x.values,x.mean,x.sample_sd,x.ensemble,x.delta]),'QueryAbl',[['F','L','0.000']],
 ['00 是等参数基础头，仍有灰度、几何和检测置信度。无查询头对照为 63.638。三头输出先求平均再计算 AP。'])
const effect=queries.paired_effects['60']
body(q,['效应','种子 9101','种子 9102','种子 9103','均值','标准差'],Object.entries(effect).map(([k,v],i)=>[['A 主效应','B 主效应','交互作用','11 减 00'][i],...v.values,v.mean,v.sd]),'',19,false)
datafmt(q,'C20:G23','0.0000')
foot(q,25,'混合强度 0.60。A、B 主效应对另一个因素取平均，交互作用为两种条件下的效应之差。')
head(z,[130,142,150,133,128,130,120,128,128,126,120],
 '候选发现｜单种子同预算检验','以自研 R50 的 10,500 步检查点为起点，冻结编码器，新增分支续训 1,800 步。512 和 800 尺寸各四个旋转。保留不续训的额外同视角对照。',
 ['配置 SR','训练窗 S','采样 R','新增参数量','单路框 AP','单路框 AR100','合并框 AP','合并候选','掩膜 AP','加查询 AP','续训步数'],['old','00','01','10','11'].map(k=>{let t=disc.arms[k];return [k==='old'?'不续训':'SR '+k,k==='old'?'原模型':k[0]==='1'?'含大窗口':'常规窗口',k==='old'?'无':k[1]==='1'?'框尺度内外':'固定半径',t.train?.fresh??0,t.single.metrics.AP,t.single.metrics.AR100,t.fused.metrics.AP,t.fused.boxes,t.plain.AP,t.joint.AP,t.train?.steps??0]}),'Discover',[['F','H','0.000'],['J','K','0.000']],
 ['本页均为验证集。掩膜 AP 采用原自研检测组合再等权加入该路。未加该路的验证 AP 为 63.638。','新增参数量为该分支内部新初始化的参数，整条新增分支共有 24,868,112 个参数。'])
head(u,[205,110,115,110,120,115,111,122,123,126,116],
 '本地 SAR 语义分割｜历史权重复算','400 像素训练与推理，阈值 0.50。四连通域转实例，按域内平均概率打分后取前 100 条。与原生实例分割的监督、分辨率和后处理不同。',
 ['方法','参数 M','Dice 400','Dice 800','前景 IoU 800','实例 AP','实例 AP50','全图缺失 %','全图外溢 %','近邻粘连对','漏警数'],['unet_clean','freq','unet_edge','freq_edge','sbrf_control','sbrf'].map(k=>{
 const v=sem[k],s=stat(k);return [label[k],params(k),v.native400.dice,v.semantic800.dice,v.semantic800.foreground_iou,v.metrics.AP,v.metrics.AP50,s.fg_omission,s.fg_commission,s.merged_pairs,s.fn]}),'Semantic',[['C','J','0.000']],
 ['训练使用官方 3,642 张训练图，与本项目 552 张验证图有交集。只在共同的 1,962 张测试图上并列复评。'])
body(u,['历史种子','基础 Dice','边界 Dice','边界减基础'],seeds.seeds.map(s=>[s.seed,s.clean.dice,s.boundary.dice,s.delta]).concat([['均值',seeds.stats.clean.mean,seeds.stats.boundary.mean,seeds.stats.delta.mean],['样本标准差',seeds.stats.clean.sample_sd,seeds.stats.boundary.sample_sd,seeds.stats.delta.sample_sd]]),'',17,false)
datafmt(u,'C18:E22','0.000')
foot(u,24,'下表为历史 400 像素语义记录，未重训。附加边界监督的三次变化方向不一致。')
const op=(await read('workpoint_test')).systems
const workrows=[]
for(const k of ['ref','query_size','joint_size'])for(const budget of ['0.25','0.5'])for(const v of ['control','chosen']){
 const t=op[k][budget][v],x=t.metrics
 workrows.push([label[k]||label.deep_pair,+budget,v==='chosen'?'按尺度':'统一',t.gamma,t.threshold,x.fpi,x.fp,x.fn,x.large_hits,x.pd,x.fg_omission,x.fg_commission,x.fom,x.fpi>+budget?'超出':'未超出'])
}
head(p,[195,128,100,86,112,126,82,82,130,108,130,125,102,117],'决策门槛｜验证集选择与测试集迁移','先在验证集约束每图虚警数，按检出率与前景覆盖率的平均值选强度。再将强度与门槛原样用于测试。测试超出预算如实标记。此页不改变主 AP。',
 ['系统','验证预算/图','门槛策略','强度 γ','实际门槛','测试虚警/图','虚警','漏警','大船检出 / 76','检出率 %','全图缺失 %','全图外溢 %','FoM %','预算迁移'],workrows,'Workpoint',[['F','G','0.0000'],['K','N','0.00']],
 ['取掩膜面积平方根除以 32，截到 1 至 6 之间，取 γ 次幂乘原分数，与表内门槛比较。统一策略的 γ 为 0。','按尺度策略偏向大船，可能推高虚警。此页工作点不同于统一分数 0.30 的其他页面。'])
head(w,[194,130,115,112,115,96,106,...Array(7).fill(96)],'60 项验证明细｜候选、边界修正和备用轮廓','固定打分指数。种子行均打开边界修正和备用轮廓，三头平均输出另做两因素交叉。每项使用相同的 552 张验证图。',
 ['记录键','A 杂波参照','B 邻域','混合强度','种子或平均','边界修正','备用轮廓',...keys],Object.entries(runs).map(([k,v])=>{
 let base=k.startsWith('ref'),s=k.match(/_s(\d+)/)
 return [k,base?'无头':k[1]==='1'?'开':'关',base?'无头':k[2]==='1'?'开':'关',base?null:Number(k.split('_')[1])/100,base?'原模型':s?Number(s[1]):'三头平均',k.includes('b0_')?'关':'开',k.endsWith('_x0')?'关':'开',...values(v.metrics,keys)]
 }),'EveryVal',[['I','O','0.000']])
const repo='https://github.com/bingzhi495-creator/SAR-SEAL-research/tree/main/docs/'
const dir=repo+'sar_rebuild_20261223/'
rng(p,'C7:D18').format.horizontalAlignment='center'
rng(p,'O7:O18').format.horizontalAlignment='center'
const info=[
 ['任务','HRSID JPG 单类舰船实例分割，测试图过去已用于开发，结果属于历史测试集再评估。','https://github.com/chaozhong2010/HRSID'],
 ['正确检出与漏警','每图按分数降序取前 100 条，一对一匹配尚未占用、掩膜 IoU ≥ 0.50 的标注。未匹配真值为漏警。检出率为 TP 除以真值总数。',dir+'ERROR_METHOD.md'],
 ['虚警','未匹配预测计虚警。FP / 图数表示每图虚警数。FP / (TP + FP) 是虚警占比，不能解读为单个雷达分辨单元的虚警概率。',dir+'ERROR_INTERVALS.md'],
 ['前景缺失与外溢','缺失按漏分像素占真值像素统计，外溢按多分像素占预测像素统计。匹配船体以成功配对为分母，全图前景先在每图取并集。',dir+'ERROR_METHOD.md'],
 ['邻船与碎裂','邻船掩膜的水平外接框间距不超过 8 像素。粘连要求同一预测覆盖每艘至少一半。碎裂按多块纯度、覆盖和重叠条件诊断。',dir+'diagnostics.py'],
 ['场景','按同名 JPG 分配近岸与离岸标签，统一用项目 test2017.json。',dir+'SHORE.md'],
 ['自研系统','通用 ImageNet 骨干与自研检测、候选交互、双栅格分割和原图边界头。完整组合含新增检测器。',dir+'README.md'],
 ['原系统','原扩展使用本地微调的 RF-DETR，未向新系统传入其参数、候选框或训练标签。',repo+'sar_gain_20261223/README.md'],
 ['GCBANet','作者 HRSID 预测按图像顺序对齐，另有错位负对照。存档缺逐图文件名及精确权重。','https://github.com/TianwenZhang0825/GCBANet'],
 ['OS-CFAR 和 DFSS','来自同一开源项目。OS-CFAR 是传统基线，DFSS 为完整流程。','https://github.com/sezginercelik/DFSS'],
 ['CAT Mask R-CNN','两套公开 HRSID 权重。仓库原报告与本地复评可能不同。','https://github.com/yeliudev/CATNet'],
 ['语义模型','本地历史检查点，四连通域和平均概率影响实例分割排名。',dir+'LOCAL_SAR.md'],
 ['其他公开方法','LFG-Net、DACF-Net 等参见资料页，缺少可验证逐图预测的方案只做文献参照。',dir+'SAR_MODELS.md']]
head(r,[184,670,790],'指标定义和可核查来源','所有结果来自固定数据导出，程序、数据摘要和研究范围可在链接中核对。未核实数值不作估计。',['项目','范围或定义','出处'],info,'Sources')
rng(r,'B7:D19').format.wrapText=true;rng(r,'B7:D19').format.rowHeight=45
rng(r,'D7:D19').format.font={size:9,color:'#126896',underline:'single'}
wb.recalculate()
const fn=path.join(out,'SAR_Ablations.xlsx')
await (await SpreadsheetFile.exportXlsx(wb)).save(fn)
const opened=await SpreadsheetFile.importXlsx(await FileBlob.load(fn))
for(const [i,name] of names.entries()){
 const s=opened.worksheets.getItem(name)
 assert.equal(s.getRange('B3').values[0][0],name)
 assert(s.tables.items.length===1)
 const cols=[M(13),M(15),M(13),M(6),M(13),M(12),M(11),M(11),M(11),M(14),M(14),M(3)]
 function M(n){return L(n)}
 const render=await opened.render({sheetName:name,range:'A1:'+cols[i]+(i<2?'35':i===5||i===6||i===8?'27':'23'),scale:.82,format:'png'})
 await fs.writeFile(path.join(cache,'sar'+i+'.png'),new Uint8Array(await render.arrayBuffer()))
}
const diffs=opened.worksheets.getItem('组合消融').getRange('H7:H18').values
for(const [i,k] of order.entries())assert(Math.abs(diffs[i][0]-cases.results[k].vs_base.AP.delta)<1e-8)
const s=opened.worksheets.getItem('组合消融')
for(const val of [0,60.25,cases.results.ref.metrics.AP]){
 set(s,'G7',val);opened.recalculate()
 assert(Math.abs(s.getRange('H18').values[0][0]-cases.results.joint_size.metrics.AP+val)<1e-8)
}
const check=await opened.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:15},maxChars:500})
console.log(check.ndjson)
console.log('VERIFIED',names.length,top.length,diffs.length)
