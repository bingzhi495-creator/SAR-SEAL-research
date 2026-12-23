// Spreadsheet input is limited to the public aggregate summaries.
import {FileBlob,SpreadsheetFile,Workbook} from '@oai/artifact-tool'
import fs from 'node:fs/promises'
import assert from 'node:assert/strict'
import path from 'node:path'
const [root,out,tmp]=process.argv.slice(2)
const read=async (p)=>JSON.parse(await fs.readFile(p,'utf8'))
const src=async name=>read(path.join(root,'results',name+'.json'))
const prev=async name=>read(path.join(root,'../sar_gain_20261223/results',name+'.json'))
const own=await prev('historical'),configs=await prev('selected'),speed=(await src('speed')).systems
const mm=(await src('replay')).results, mmTime=(await src('matched_speed')).results
const old=(await src('archive')).results,cats=await src('cat_index'),paper=await src('reported')
const diagnostics=await src('pairs')
const modelText=n=>n.replaceAll('*','＊')
const models=[]
function add(id,label,family,metrics,timing,px,desc){
 const t=timing||{}
 models.push({id,label,family,metrics,params:t.parameters?t.parameters/1e6:null,fps:t.fps??null,px,desc,timing:t})
}
for(const [id,n,kind,detail] of [
 ['deep_opt','含 RF 扩展','本项目','两个带细节反馈的 R50、R101、RF 和双分割器'],
 ['deep_pair','自研组合','本项目','R50 与 R101 检测，双分割器'],
 ['base_edge','自研单路','本项目','R50 检测，单分割器']]){
 const t=speed[id]
 add(id,n,kind,own.checked[id+'.main_quality'].metrics,{...t,parameters:t.total_parameters},'多尺度',detail)
}
for(const id of ['cat','cat_base']){
 const r=cats[id];add(id,r.label,'作者权重',r.metrics,r.timing,'1000','CATNet 公开 HRSID 权重，长宽补齐到 1024')
}
for(const [id,name]of [['instaboost','Mask R-CNN + InstaBoost'],['maskrcnn','Mask R-CNN'],['dcn','Mask R-CNN + DCN'],['point_rend','PointRend']]){
 const r=mm[id],t=mmTime[id]
 assert.equal(t.weights_sha256,r.run.weights_sha256)
 add(id,name,'本地权重',r.metrics,t,String(r.run.pipeline[0][0]),'第 '+r.run.epoch+' 轮，按训练记录的 80 类头加载，保留船类')
}
for(const [id,n] of [['yolact','YOLACT'],['solo','SOLO']]){
 let r=old[id];add(id,n,'存档重评',r.metrics,null,String(r.input_side),id==='solo'?'训练名单和导出权重未完全核实':'保留 6,065 条空掩膜计分')
}
const wb=Workbook.create({defaultFont:'Helvetica Neue'})
const names=['本机复评','公开成绩','与公开标杆差值','整链速度','项目版本','来源与条件','邻船与漏检']
const [local,lit,gap,perf,ownTab,ref,near]=names.map(n=>wb.worksheets.add(n))
const L=n=>String.fromCharCode(65+n)
const rng=(s,v)=>s.getRange(v)
const set=(s,v,t)=>rng(s,v).values=[[t]]
const num=(s,v,n)=>rng(s,v).setNumberFormat(n)
const H='#13384C',T='#006A60',ink='#193A4C'
function base(s,widths,title,subtitle){
 const end=L(widths.length)
 s.showGridLines=false
 rng(s,'A1:A42').format.columnWidth=2
 widths.forEach((w,i)=>{rng(s,L(i+1)+'1:'+L(i+1)+'42').format.columnWidthPx=w})
 const r=rng(s,'B2:'+end+'40')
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
 s.tabColor=s===local||s===lit?T:H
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
const fields=['AP','AP50','AP75','AP90','AP95','APs','APm','APl','AR100']
const fm=['AP','AP50','AP75','APs','APm','APl']
base(local,[202,105,87,85,85,85,85,86,86,86,92,106,87,106,380],
 'HRSID 舰船实例分割性能对照','同一官方测试集 1,962 张图、5,922 条标注。COCO 掩膜 AP 以百分制报告，每图最多 100 条。空白表示没有核实的数据。')
let n=body(local,['方法','结果来源',...fields,'参数量 M','FPS','输入 px','配置说明'],models.map(r=>[r.label,r.family,...fields.map(k=>r.metrics[k]),r.params,r.fps,r.px,r.desc]),'LocalModels')
datafmt(local,'D7:N'+n)
rng(local,'O7:O'+n).format.horizontalAlignment='center'
tint(local,'B7:D9')
rng(local,'B7:C'+n).format.horizontalAlignment='left'
foot(local,n+2,'本项目采用 main_quality，多视角推理并保留低分备用掩膜。单掩膜得分与参数构成请看“项目版本”。')
foot(local,n+3,'本机同图复评统一评分。权重、训练预算和输入尺寸不同。作者报告与论文对照另列在“公开成绩”。')
foot(local,n+4,'速度为同机验证图在线实测。SOLO 和 YOLACT 只有可核对的存档预测，参数与速度留空。')
base(lit,[206,106,86,86,86,86,86,86,110,102,78,90,222,550],
 '有开源实现的 HRSID 论文对照','保留论文或仓库的原报告精度。空白为该版本未核实，不能用其他版本的参数或速度代填。数据源代号见“来源与条件”。')
n=body(lit,['方法','证据',...fm,'参数量 M','GFLOPs','FPS','来源','变体说明','公开实现'],paper.data.map(r=>[modelText(r.model),r.origin,...fm.map(k=>r[k]),r.params_M,r.GFLOPs,r.fps,r.source,r.note,r.code]),'ReportedModels')
datafmt(lit,'D7:I'+n,'0.0');datafmt(lit,'J7:J'+n,'0.00');datafmt(lit,'K7:L'+n,'0.0')
rng(lit,'O7:O'+n).format.font={color:'#105FA4',underline:'single',size:9}
rng(lit,'M7:M'+n).format.horizontalAlignment='center'
foot(lit,n+2,'不同论文的硬件、视角、预训练和后处理不同。此页不与本机 FPS 计算加速比。')
foot(lit,n+3,'星号与剑号沿用作者版本命名。公开代码可用，不代表每一个变体都发布了完整权重。')
base(gap,[206,178,138,127,127,127,127,127],
 '本机成绩与两项公开成绩的差值','数值为本项目减去公开报告值，单位为 AP 点。正数表示本地数值更高，空白表示缺少相同指标。')
const pairs=[]
for(const target of ['LFG-Net*','DACF-Net‡'])for(const s of models.slice(0,3))pairs.push([s.label,modelText(target)])
body(gap,['本项目','公开参照',...fm.map(k=>k+' 差值')],pairs.map(a=>[...a,...fm.map(()=>null)]),'',6,false)
for(let i=7;i<=12;i++){
 for(const [j,l]of ['D','E','F','I','J','K'].entries()){
   const ext=L(3+j),z=L(3+j)+i
   const x="INDEX('本机复评'!"+l+"$7:"+l+"$17,MATCH($B"+i+",'本机复评'!$B$7:$B$17,0))"
   const y="INDEX('公开成绩'!"+ext+"$7:"+ext+"$29,MATCH($C"+i+",'公开成绩'!$B$7:$B$29,0))"
   rng(gap,z).formulas=[['=IF(OR(ISBLANK('+x+'),ISBLANK('+y+')),"",'+x+'-'+y+')']]
 }
}
datafmt(gap,'D7:I12','+0.000;-0.000;0.000')
for(const [op,fill,fg]of [['greaterThan','#DEF5EA','#005948'],['lessThan','#FFE8DD','#A23C21']])
 rng(gap,'D7:I12').conditionalFormats.add('cellIs',{operator:op,formula:0,format:{fill,font:{color:fg}}})
foot(gap,14,'APs、APm、APl 按官方 COCO 标注面积分组。公开分数有舍入，差值近似，无法据此判定同条件排名。')
foot(gap,15,'LFG-Net* 和 DACF-Net‡ 均未取得可核对的同图预测，未对两项外部差值计算统计区间。')
base(perf,[200,156,94,129,126,128,148,154,310],'单图在线推理成本','RTX 3090 Ti，batch 1。固定验证名单等距取 72 张，先预热 8 张，再计时 64 张。显存为 PyTorch 峰值分配量。')
const timed=models.filter(r=>r.fps)
n=body(perf,['方法','运行环境','FPS','平均 ms','中位 ms','P95 ms','分配峰值 MiB','全图和切块视角','测试时增强'],timed.map(r=>[
 r.label,r.family==='本项目'?'PyTorch 2.10':'MMDetection 3.3',r.fps,r.timing.mean_ms,r.timing.median_ms??null,r.timing.p95_ms??null,r.timing.peak_allocated_mib??null,r.timing.estimated_views_per_image??1,
 r.family==='本项目'?'各自研检测 16 视角，各分割器 4 旋转':'按原配置单视角推理']),'TimeCost')
datafmt(perf,'D7:D'+n);datafmt(perf,'E7:G'+n,'0.00');datafmt(perf,'H7:I'+n,'#,##0')
foot(perf,n+2,'在线逐图执行，计入检测、掩膜和后处理，排除模型加载、JPEG 解码、存盘和评分。FPS 为总图数除以总秒数。')
foot(perf,n+3,'本项目离线评分采用跨图微批次。测速改为仅在单张图内拼批，最高分掩膜与离线平均 IoU 均超过 0.9996。')
base(ownTab,[168,158,115,132,154,123,119,168,116,150],'三个项目版本的训练与输出','本地训练 3,090 张，验证 552 张，历史官方测试已使用。训练分阶段执行。三组均在本轮推理前锁定。')
body(ownTab,['方法','检测器','分割器数','边界头数','验证 AP','主测试 AP','单掩膜 AP','主值增益','区间下限','区间上限'],models.slice(0,3).map((r,j)=>{
 const dif=own.paired[r.id].vs_historical.paired.AP
 return [r.label,['2×R50 + R101 + RF','R50 + R101','R50'][j],j===2?1:2,1,configs.find(x=>x.name===r.id).validation,r.metrics.AP,own.checked[r.id+'.main_one'].metrics.AP,dif.delta,dif.lo,dif.hi]}),'',6,false)
datafmt(ownTab,'F7:K9')
foot(ownTab,11,'主值增益以旧自研 62.170、旧扩展 63.392 为参照。按 136 个来源前缀配对重采样 1,000 次，给出固定预测的 95% 区间。')
foot(ownTab,12,'旧扩展主值为 main_certainty，本次为 main_quality。单掩膜 main_one 同时去除备用轮廓并调整排序。')
body(ownTab,['分支','训练输入 px','训练步数','批量','初始化或输入','任务','学习策略','备注'],[
 ['自研检测器','384',10500,8,'ImageNet','提框','AdamW','R50 或 R101'],
 ['双栅格分割器','160',9600,20,'ImageNet','实例掩膜','分阶段训练','m_iso'],
 ['原图边界头','128',4000,24,'局部图与粗掩膜','边缘修正','分阶段训练','b_edge'],
 ['RF 检测分支','多尺度',null,null,'通用 COCO','扩展提框','全参数微调','DINOv2 第 6 块后']
 ],'',14,false)
foot(ownTab,20,'RF 扩展复用既有微调检测器的冻结提案。在线测时则重新运行 RF 检测，全程不读取缓存候选。')
base(ref,[118,320,215,565,730],'比较条件与证据来源','公开参照按原作者或第三方对照列明。本机复评仅统一测试图和 COCO 评分流程，不推断相同训练成本下的排名。')
const repo='https://github.com/bingzhi495-creator/SAR-SEAL-research/tree/main/docs/'
const sources=[...Object.entries(paper.sources).map(([k,v])=>[k,v.title,v.hardware||'未核实',v.notes,v.url]),
 ['本项目','HRSID 冻结模型','RTX 3090 Ti','锁定后统一推理，复评 5,922 条原始标注。',repo+'sar_gain_20261223'],
 ['复评','HRSID 模型对照','RTX 3090 Ti','本地历史训练名单不完全可核实。计时与同图评分分开执行。',repo+'sar_compare_20261223'],
 ['数据','HRSID JPG','800 × 800','使用原始图像和原始标注 ID，保留 COCO 匹配语义。','https://github.com/chaozhong2010/HRSID'],
 ['C1','CAT 普通版训练日志','R50','与公开 57.6 掩膜 AP 及对应框 AP 同时匹配的记录。','https://huggingface.co/yeliudev/CATNet/raw/main/checkpoints/cat_mask_rcnn_r50_6x_hrsid.json'],
 ['C2','CAT 增强版训练日志','R50','与公开 59.6 掩膜 AP 及对应框 AP 同时匹配的记录。','https://huggingface.co/yeliudev/CATNet/raw/main/checkpoints/cat_mask_rcnn_r50_aug_6x_hrsid.json']]
n=body(ref,['代号','证据','硬件或模型','比较条件','链接'],sources,'Sources')
rng(ref,'F7:F'+n).format.font={color:'#105FA4',underline:'single',size:9}
rng(ref,'E7:F'+n).format.wrapText=true
rng(ref,'B7:F'+n).format.rowHeight=39
base(near,[208,95,98,106,120,100,107,106,106,98,106,114,114,115],
 '相邻两艘船能否分别匹配','默认先列分数 ≥ 0.30。每行统计所有 1,962 张图，按掩膜 IoU 一对一匹配。列名中的 50 和 75 是 IoU 判定门槛。')
const tally=[]
for(const cut of [.3,.1,.2,.4,.5,.6])for(const m of models){
 const r=diagnostics.systems[m.id].rows.find(v=>v.score===cut)
 tally.push([m.label,cut,r.detections,diagnostics.annotations,r.hits50,null,null,null,r.hits75,diagnostics.pairs,r.pairs50,null,r.pairs75,null])
}
n=body(near,['方法','分数阈值','预测数','真值数','匹配数 50','漏检 50','精确率 50','召回率 50','匹配数 75','邻船对数','成对 50','成对率 50','成对 75','成对率 75'],tally,'PairStats')
rng(near,'B7:O'+n).format.rowHeight=21
for(let j=7;j<=n;j++){
 for(const [col,f] of [['G','E@-F@'],['H','IF(D@=0,"",F@/D@)'],['I','F@/E@'],['M','L@/K@'],['O','N@/K@']])rng(near,col+j).formulas=[['='+f.replaceAll('@',String(j))]]
}
datafmt(near,'C7:C'+n,'0.00')
for(const col of ['H','I','M','O'])datafmt(near,col+'7:'+col+n,'0.00%')
tint(near,'B7:C9')
foot(near,n+2,'邻船按标注掩膜的水平外接矩形最短间距 ≤ 8 像素定义。182 张图有 834 个无序对，一艘船可属于多对。')
foot(near,n+3,'成对率要求两艘船被不同预测同时匹配。每图取前 100 条，再按分数过滤，保留空掩膜。按得分降序逐条匹配，计入全部标注。')
foot(near,n+4,'共六档显示阈值。模型分数未经统一校准，固定阈值的匹配率不能替代 COCO AP。筛选分数阈值可比较各模型的变化。')
wb.recalculate()
const fn=path.join(out,'HRSID_Model_Comparison.xlsx')
await (await SpreadsheetFile.exportXlsx(wb)).save(fn)
const opened=await SpreadsheetFile.importXlsx(await FileBlob.load(fn))
const vals=opened.worksheets.getItem('与公开标杆差值').getRange('D7:I12').values
console.log('Delta',JSON.stringify(vals))
for(let i=0;i<pairs.length;i++){
 const expected=paper.data.find(r=>modelText(r.model)===pairs[i][1])
 for(let j=0;j<6;j++){
 const v=vals[i][j],k=fm[j]
 if(expected[k]==null)assert(v==null||v==='')
 else assert(Math.abs(v-(models[i%3].metrics[k]-expected[k]))<1e-8)
 }}
for(const [i,s]of names.entries()){
 const sheet=opened.worksheets.getItem(s)
 assert.equal(sheet.getRange('B3').values[0][0],s)
 if(![2,4].includes(i))assert.equal(sheet.tables.items.length,1)
}
const counts=opened.worksheets.getItem('邻船与漏检').getRange('B7:O72').values
assert.equal(counts.length,66)
for(const [j,row] of counts.entries()){
 const orig=tally[j]
 for(const [c,val] of [[5,orig[3]-orig[4]],[6,orig[2]?orig[4]/orig[2]:null],[7,orig[4]/orig[3]],[11,orig[10]/orig[9]],[13,orig[12]/orig[9]]])
 assert(val==null?row[c]==null||row[c]==='':Math.abs(row[c]-val)<1e-9)
}
const report=await opened.inspect({kind:'table',range:'本机复评!B6:P17',include:'values,formulas',tableMaxRows:12,tableMaxCols:15,maxChars:3200})
await fs.writeFile(path.join(tmp,'inspect.txt'),report.ndjson)
const err=await opened.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:15},maxChars:500})
console.log(err.ndjson)
const view=await opened.render({sheetName:names[0],range:'A1:P21',scale:1,format:'png'})
await fs.writeFile(path.join(tmp,'preview.png'),new Uint8Array(await view.arrayBuffer()))
for(const [k,range] of [[1,'A1:O31'],[2,'A1:I16'],[3,'A1:J18'],[4,'A1:K21'],[5,'A1:F16'],[6,'A1:O18']]){
 const p=await opened.render({sheetName:names[k],range,scale:0.9,format:'png'})
 await fs.writeFile(path.join(tmp,'sheet'+k+'.png'),new Uint8Array(await p.arrayBuffer()))
}
const a=opened.worksheets.getItem('本机复评'),g=opened.worksheets.getItem('与公开标杆差值')
const before=a.getRange('D7').values[0][0]
for(const x of [before+1,0,null,before]){
 set(a,'D7',x)
 opened.recalculate()
 const ans=g.getRange('D7').values[0][0]
 if(x==null)assert(ans==null||ans==='')
 else assert(Math.abs(ans-x+paper.data[0].AP)<1e-8)
}
console.log('VERIFIED',models.length,paper.data.length,names.length)
