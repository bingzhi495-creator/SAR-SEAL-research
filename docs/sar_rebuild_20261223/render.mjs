import fs from 'node:fs/promises'
import path from 'node:path'
import {pathToFileURL} from 'node:url'
import {chromium} from 'playwright'
import assert from 'node:assert/strict'
const [root,src,out,chrome]=process.argv.slice(2)
let raw=await fs.readFile(src,'utf8'),doc=JSON.parse(raw)
assert.equal(doc.panels.length,12)
if(!src.includes('preview'))assert.equal(Object.keys(doc.models).length,17)
const file=path.join(out,'SAR_Comparison.html')
await fs.mkdir(out,{recursive:true})
const templ=await fs.readFile(path.join(root,'compare.html'),'utf8')
await fs.writeFile(file,templ.replace('__DATA__',()=>raw.replaceAll('<','\\u003c')))
const errors=[],url=pathToFileURL(file).href
const browser=await chromium.launch({executablePath:chrome,headless:true,args:['--disable-background-networking','--disable-gpu']})
try{
 const p=await browser.newPage({viewport:{width:1430,height:1150},deviceScaleFactor:2})
 p.on('pageerror',e=>errors.push(e.message))
 await p.goto(url)
 await p.waitForFunction(()=>window.ready)
 for(let id of ['sar','abl','sem']){
  await p.locator('#'+id).click()
  for(let m of ['target','ins','contour','px'])await p.locator('#view').selectOption(m)
  for(let t of ['0.10','0.50','0.76','0.30'])await p.locator('#cut').selectOption(t)
  await p.locator('.tile').nth(4).click()
  assert.equal(await p.locator('#zb canvas').count(),3)
  await p.locator('#close').click()
 }
 await p.locator('summary').click()
 await p.locator('#choose select').first().selectOption('query')
 assert.equal(await p.locator('.col').nth(2).innerText(),doc.models.query)
 await p.goto(url+'?all')
 await p.waitForFunction(()=>window.ready)
 await p.emulateMedia({media:'print'})
 await p.evaluate(()=>document.fonts.ready)
 const status=await p.evaluate(()=>[...document.querySelectorAll('.plate')].map(s=>({
    tiles:s.querySelectorAll('.tile canvas').length,
    over:[...s.querySelectorAll('.rowTitle,.col,.stat')].filter(n=>n.scrollWidth>n.clientWidth+1).length,
    nan:/NaN|undefined/.test(s.innerText),height:s.getBoundingClientRect().height
 })))
 assert(status.length===9&&status.every(x=>x.tiles===28&&!x.nan&&!x.over),JSON.stringify(status))
 for(let [i,s] of [[0,'Models'],[1,'Alarms'],[2,'Inshore'],[5,'Ablation']]){
  await p.locator('.plate').nth(i).screenshot({path:path.join(out,'SAR_'+s+'.png')})
 }
 await p.pdf({path:path.join(out,'SAR_Comparison.pdf'),printBackground:true,preferCSSPageSize:true})
 assert.deepEqual(errors,[])
 console.log('VERIFIED',status)
}finally{await browser.close()}
