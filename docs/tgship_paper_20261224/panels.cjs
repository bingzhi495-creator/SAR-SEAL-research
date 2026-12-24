// 从已有的独立 SVG 结构图生成论文矢量插图，避免用图册中的跨页图号。
const { chromium } = require("playwright")
const fs = require("fs")
const path = require("path")
const names = ["05_scalenet", "07_query", "08_dualgrid", "09_support", "10_boundary"]
const input = process.argv[2] || path.join(__dirname, "../sar_architecture_20261224/paper_svg")
const output = process.argv[3] || path.join(__dirname, "figures")
const labels = [
  ["见图 09", "接入 ILS"],
  ["双网格读出", "双栅格读出"],
  ["Support    /", "ILS    /"],
  ["四旋转时奇数次 90° 交换横纵边距。先将概率逆旋转后取均值，再跨头平均。", "奇数次 90° 旋转时交换横纵边距。将预测概率逆旋转后按视图求均值。"],
  ["独立 ResNet-50 编码器与提示纹理分支", "DGS 独立 ResNet-50 编码器与提示纹理分支"],
  ["同向梯度特征与双尺度编码", "NBR 同向梯度特征与双尺度编码"],
  ["从原图采样 2.8w × 2.8h 区域", "NCR 从原图采样 2.8w × 2.8h 区域"],
  ["灰度复制为三通道，分别标准化", "TGD 灰度复制为三通道，分别标准化"]
]
;(async () => {
  const browser = await chromium.launch({channel:"chrome"})
  try {
    fs.mkdirSync(output,{recursive:true})
    const page = await browser.newPage({viewport:{width:1536,height:688}})
    for (const name of names) {
      let s = fs.readFileSync(path.join(input,name+".svg"), "utf8")
      for (const [a,b] of labels) s = s.replaceAll(a,b)
      await page.setContent('<meta charset="utf-8"><style>@page{size:1536px 688px;margin:0}body{margin:0}svg{display:block}</style>'+s)
      const failures=await page.evaluate(async()=>{
        await document.fonts.ready
        const checks=[],all=[]
        for (const t of document.querySelectorAll("svg text")) {
          const b=t.getBBox(),w=+t.getAttribute("data-w")
          if(w && b.width>w) checks.push(t.textContent)
          for (const old of all) {
            if(Math.min(old.right,b.x+b.width)>Math.max(old.x,b.x)+1 &&
               Math.min(old.bottom,b.y+b.height)>Math.max(old.y,b.y)+3)
              checks.push([t.textContent,old.name])
          }
          all.push({x:b.x,y:b.y,right:b.x+b.width,bottom:b.y+b.height,name:t.textContent})
        }
        return checks
      })
      if(failures.length) throw Error(name+JSON.stringify(failures))
      await page.pdf({path:path.join(output,name+".pdf"),printBackground:true,preferCSSPageSize:true})
    }
  } finally { await browser.close() }
})().catch(e=>{ console.error(e);process.exitCode=1 })
