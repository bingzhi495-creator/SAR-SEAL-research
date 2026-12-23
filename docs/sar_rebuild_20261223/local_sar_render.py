"""Run local Playwright checks and export the same offline plate to PDF/PNG."""
from pathlib import Path
import argparse
import subprocess

CHECK=r"""
const {chromium}=require("playwright")
const assert=require("node:assert/strict")
const {pathToFileURL}=require("node:url")
const [base,chrome]=process.argv.slice(1)
;(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:chrome,args:['--disable-gpu','--disable-background-networking']})
 const errors=[]
 try{
 const page=await browser.newPage({viewport:{width:1400,height:1650},deviceScaleFactor:2})
 page.on('pageerror',e=>errors.push(e.message))
 await page.goto(pathToFileURL(base+'.html').href)
 await page.evaluate(()=>document.fonts.ready)
 const decode=()=>page.evaluate(()=>Promise.all(Array.from(document.querySelectorAll('.tile img'),x=>x.decode())))
 await decode()
 assert.equal(await page.locator('.tile').count(),24)
 assert.equal(await page.locator('.value').count(),8)
 for (let i=0;i<2;i++){
   await page.locator('#switch').click()
   await decode()
   assert.equal(await page.locator('.miss').first().isVisible(),i===1)
   await page.locator('.tile').nth(10).click()
   assert(await page.locator('dialog').isVisible())
   await page.locator('#close').click()
 }
 await page.emulateMedia({media:'print'})
 const status=await page.evaluate(()=>({
   height:Math.ceil(document.querySelector('main').getBoundingClientRect().height),
   overflow:[...document.querySelectorAll('.tile span,.obs,.legend,header,footer,.stats')].some(x=>x.scrollWidth>x.clientWidth+1),
   pixels:[...document.querySelectorAll('.tile img')].every(x=>x.naturalWidth>0&&x.naturalWidth===x.naturalHeight)
 }))
 assert(!status.overflow&&status.pixels)
 await page.locator('main').screenshot({path:base+'.png'})
 await page.pdf({path:base+'.pdf',width:'1400px',height:(status.height+3)+'px',printBackground:true})
 assert.equal(errors.length,0)
 console.log('VERIFIED',status)
 }finally{await browser.close()}
})().catch(error=>{console.error(error);process.exitCode=1})
"""

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('node','jsroot','chrome','html'):
        cli.add_argument('--'+k,type=Path,required=True)
    a=cli.parse_args()
    base=a.html.resolve().with_suffix('')
    assert a.html.is_file() and not any(base.with_suffix(s).exists() for s in ('.png','.pdf'))
    subprocess.run([str(a.node),'-e',CHECK,str(base),str(a.chrome)],cwd=a.jsroot,check=True)
