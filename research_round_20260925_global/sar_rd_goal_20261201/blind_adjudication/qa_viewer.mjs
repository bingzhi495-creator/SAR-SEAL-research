// Exercise issued packets with a temporary browser profile. No decisions reach either reader's files.
import {spawn} from "node:child_process";
import {promises as fs} from "node:fs";
import os from "node:os";
import path from "node:path";
import {pathToFileURL} from "node:url";
const [binary,root,out]=process.argv.slice(2);
if(!binary||!root||!out)throw Error("Provide a Chromium binary, packet root, and aggregate QA output path");
const work=await fs.mkdtemp(path.join(os.tmpdir(),"sar-packet-qa-"));
const profile=path.join(work,"profile"),downloads=path.join(work,"export");
await fs.mkdir(profile);await fs.mkdir(downloads);
const browser=spawn(binary,["--headless=new","--disable-background-networking","--disable-sync","--no-first-run","--no-default-browser-check","--disable-gpu",
    "--remote-debugging-port=0","--remote-debugging-address=127.0.0.1","--user-data-dir="+profile,"about:blank"],{windowsHide:true,stdio:"ignore"});
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
async function until(fn){for(let i=0;i<100;i++){try{const r=await fn();if(r)return r;}catch{}await sleep(150);}throw Error("Timed out waiting for offline UI");}
let ws;const log=[];
try{
  const port=await until(async()=>Number((await fs.readFile(path.join(profile,"DevToolsActivePort"),"utf8")).split("\n")[0]));
  const tab=(await (await fetch("http://127.0.0.1:"+port+"/json/list")).json()).find(t=>t.type==="page");
  ws=new WebSocket(tab.webSocketDebuggerUrl);await new Promise((ok,no)=>{ws.onopen=ok;ws.onerror=no;});
  const pending=new Map();let seq=0;
  ws.onmessage=e=>{const m=JSON.parse(e.data);if(!m.id)return;const task=pending.get(m.id);if(task){pending.delete(m.id);m.error?task.no(Error(m.error.message)):task.ok(m.result);}};
  const call=(method,params={})=>new Promise((ok,no)=>{const id=++seq;pending.set(id,{ok,no});ws.send(JSON.stringify({id,method,params}));});
  const run=async expression=>{const r=await call("Runtime.evaluate",{expression,returnByValue:true});if(r.exceptionDetails)throw Error("Offline UI evaluation failed");return r.result.value;};
  await call("Page.enable");await call("Browser.setDownloadBehavior",{behavior:"allow",downloadPath:downloads});
  for(const role of ["reader_A","reader_B"]){
    const expected=(await fs.readFile(path.resolve(root,role,"blank.csv"),"utf8")).trimEnd().split(/\r?\n/).length-1;
    if(expected<1)throw Error("Reader packet is empty");
    const url=pathToFileURL(path.resolve(root,role,"index.html")).href;
    await call("Page.navigate",{url});
    await until(()=>run("location.href==="+JSON.stringify(url)+" && document.getElementById('jump')?.options.length==="+expected+" && [...document.images].every(x=>x.complete&&x.naturalWidth===256)"));
    const empty=await run("['decision','confidence','quality','note'].every(k=>!document.getElementById(k).value)");
    if(!empty)throw Error("Reader form was not blank");
    const waitImages=await call("Runtime.evaluate",{expression:`(async()=>{const s=document.getElementById("jump");for(let i=0;i<s.options.length;i++){s.value=String(i);s.dispatchEvent(new Event("change"));await Promise.all([...document.images].map(im=>im.decode()));if(![...document.images].every(im=>im.naturalHeight===256))return false;}return true;})()`,awaitPromise:true,returnByValue:true});
    if(waitImages.result.value!==true)throw Error("One or more views failed to decode");
    await run(`document.getElementById("decision").selectedIndex=4;document.getElementById("decision").dispatchEvent(new Event("input"));document.getElementById("confidence").selectedIndex=4;document.getElementById("confidence").dispatchEvent(new Event("input"));document.getElementById("quality").selectedIndex=3;document.getElementById("quality").dispatchEvent(new Event("input"));document.getElementById("note").value="UI_QA_ONLY";document.getElementById("note").dispatchEvent(new Event("input"));document.getElementById("export").click();`);
    const data=await until(async()=>{for(const f of await fs.readdir(downloads)){if(!f.endsWith(".csv"))continue;const q=await fs.readFile(path.join(downloads,f),"utf8");if(q.includes("UI_QA_ONLY")){await fs.unlink(path.join(downloads,f));return q;}}});
    if(data.trimEnd().split(/\r?\n/).length!==expected+1)throw Error("Wrong export row count");
    log.push({reader:role,initially_blank:true,items_loaded:expected,four_views_per_item:true,temporary_csv_export_rows:expected});
  }
  await fs.writeFile(out,JSON.stringify({offline_browser:"Chromium file URL; isolated disposable profile",runs:log,actual_expert_entries:0},null,2)+"\n");
  console.log("Both offline readers and CSV exports passed");
  await call("Browser.close").catch(()=>{});
} finally {
  if(ws)ws.close();browser.kill();
  const authorized=path.dirname(path.resolve(work))===path.resolve(os.tmpdir())&&path.basename(work).startsWith("sar-packet-qa-");
  if(authorized)await fs.rm(work,{recursive:true,force:true,maxRetries:6,retryDelay:150}).catch(()=>{});
}
