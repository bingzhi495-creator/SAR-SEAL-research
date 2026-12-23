// Run with Playwright, a local Chrome binary and the private cases.json from cases.py.
import {chromium} from 'playwright'
import fs from 'node:fs/promises'
import path from 'node:path'
import {pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'
const [dir,cases,out,chrome,cache]=process.argv.slice(2)
const raw=await fs.readFile(cases,'utf8')
const d=JSON.parse(raw)
d.pairs=JSON.parse(await fs.readFile(path.join(dir,'results','pairs.json'),'utf8'))
for(const [key,v] of Object.entries(d.models))assert.equal(v.sha256,d.pairs.systems[key].prediction)
assert.equal(d.panels.length,8)
assert.equal(Object.keys(d.models).length,11)
const template=await fs.readFile(path.join(dir,'gallery.html'),'utf8')
const file=path.join(out,'HRSID_Qualitative.html')
await fs.writeFile(file,template.replace('__CASEDATA__',()=>JSON.stringify(d).replaceAll('<','\\u003c')))
const browser=await chromium.launch({executablePath:chrome,headless:true,args:['--disable-background-networking','--disable-extensions','--disable-gpu']})
const errors=[]
try{
 const p=await browser.newPage({viewport:{width:1430,height:1060},deviceScaleFactor:2})
 p.on('pageerror',err=>errors.push(String(err)))
 const url=pathToFileURL(file).href
 await p.goto(url)
 await p.waitForFunction(()=>window.ready,{},{timeout:8000})
 await p.evaluate(()=>document.fonts.ready)
 for (const key of ['main','more','ours']){
   await p.locator('#'+key).click()
   for(const v of ['color','border','error'])await p.locator('#view').selectOption(v)
   for(const v of ['0.10','0.20','0.40','0.50','0.60','0.30']){
    await p.locator('#cut').selectOption(v)
    assert.equal(await p.locator('.diagnosis tbody tr').count(),11)
    const z=d.pairs.systems.deep_opt.rows.find(q=>q.score===Number(v))
    assert((await p.locator('.diagnosis tbody tr').first().innerText()).includes(z.pairs50+' 对'))
   }
   assert.equal(await p.locator('.tile canvas').count(),56)
   await p.locator('.tile').nth(4).click()
   assert.equal(await p.locator('#zbody canvas').count(),3)
   await p.locator('#close').click()
 }
 await p.locator('#main').click()
 await p.locator('summary').click()
 await p.locator('#choose select').first().selectOption('cat_base')
 assert.equal(await p.locator('.col').nth(2).innerText(),d.models.cat_base.name)
 await p.goto(url+'?printAll')
 await p.waitForFunction(()=>window.ready,{},{timeout:8000})
 await p.emulateMedia({media:'print'})
 await p.evaluate(()=>document.fonts.ready)
 assert.equal(await p.locator('.plate').count(),6)
 const status=await p.evaluate(()=>Array.from(document.querySelectorAll('.plate'),q=>({
   height:q.getBoundingClientRect().height,width:q.getBoundingClientRect().width,
   overflow:[...q.querySelectorAll('.col,.stat,.rowTitle')].filter(e=>e.scrollWidth>e.clientWidth+1).length,
   pixels:[...q.querySelectorAll('canvas')].every(c=>c.width>0 && c.width===c.height),
   textok:!q.innerText.includes('NaN')})))
 assert(status.every(v=>!v.overflow && v.pixels && v.textok))
 await p.locator('.plate').first().screenshot({path:path.join(out,'HRSID_Scenes.png')})
 await p.locator('.plate').nth(1).screenshot({path:path.join(out,'HRSID_Contrasts.png')})
 await p.locator('.diagnosis').screenshot({path:path.join(out,'HRSID_Neighbors.png')})
 await p.pdf({path:path.join(out,'HRSID_Qualitative.pdf'),printBackground:true,preferCSSPageSize:true})
 assert.deepEqual(errors,[])
 console.log('OK',status[0],status.length)
 await fs.writeFile(path.join(cache,'view_checks.json'),JSON.stringify({status,errors}))
}finally{await browser.close()}
