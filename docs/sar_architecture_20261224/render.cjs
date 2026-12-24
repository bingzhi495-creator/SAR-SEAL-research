// Print SVG text and paths as vectors. Width checks use the same renderer as the PDF.
const {chromium}=require('playwright'), fs=require('fs')
process.chdir(__dirname)
;(async()=>{
 const browser=await chromium.launch(process.env.SAR_CHROME ? {executablePath:process.env.SAR_CHROME} : {channel:'chrome'})
 try{
 const page=await browser.newPage({viewport:{width:1600,height:900}})
 const files=JSON.parse(fs.readFileSync('index.json','utf8')).map(e=>e.file+'.svg')
 let html='<meta charset="utf-8"><style>@page{size:1600px 900px;margin:0}body{margin:0}svg{display:block;break-after:page}svg:last-child{break-after:auto}</style>'
 for (const f of files)html+=fs.readFileSync('svg/'+f,'utf8')
 await page.setContent(html)
 const report=await page.evaluate(async()=>{
   await document.fonts.ready
   return Array.from(document.querySelectorAll('svg')).map(s=>{
     let problems=[],texts=Array.from(s.querySelectorAll('text')),bounds=[]
     for (const t of texts){
       const b=t.getBBox(), w=+t.getAttribute('data-w')
       if(w&&b.width>w)problems.push([t.textContent,Math.round(b.width),w])
       if(b.x<0||b.y<0||b.x+b.width>1600||b.y+b.height>900)problems.push(['outside',t.textContent])
       for(let [q,z] of bounds)if(Math.min(q.x+q.width,b.x+b.width)>Math.max(q.x,b.x)+1&&Math.min(q.y+q.height,b.y+b.height)>Math.max(q.y,b.y)+3)problems.push(['overlap',z,t.textContent])
       bounds.push([b,t.textContent])
     }
     return {title:s.querySelector('title').textContent,labels:texts.length,issues:problems}
   })
 })
 console.log(report.filter(r=>r.issues.length).map(r=>JSON.stringify(r)).join('\n')||'All text checks passed.')
 fs.writeFileSync('layout.json',JSON.stringify(report,null,2)+'\n')
 if(report.some(p=>p.issues.length))throw Error('Review layout.json')
 fs.mkdirSync('tmp',{recursive:true})
 await page.pdf({path:'tmp/full.pdf',printBackground:true,preferCSSPageSize:true})
 await page.setContent('<meta charset="utf-8"><style>@page{size:1536px 688px;margin:0}body{margin:0}svg{display:block;break-after:page}svg:last-child{break-after:auto}</style>'+files.map(f=>fs.readFileSync('paper_svg/'+f,'utf8')).join(''))
 const outliers=await page.evaluate(async()=>{
   await document.fonts.ready
   return [...document.querySelectorAll('svg')].flatMap(s=>{
     const r=s.getBBox()
     return r.x>=32&&r.y>=148&&r.x+r.width<=1568&&r.y+r.height<=836?[]:[s.querySelector('title').textContent]
   })
 })
 if(outliers.length)throw Error('Paper panel overflow: '+outliers.join(','))
 await page.pdf({path:'tmp/panels.pdf',printBackground:true,preferCSSPageSize:true})
 }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exit(1)})
