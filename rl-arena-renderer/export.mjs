import {chromium} from 'playwright-core'
import ff from '@ffmpeg-installer/ffmpeg'
import {spawn} from 'node:child_process'
import {once} from 'node:events'
import {mkdir,writeFile} from 'node:fs/promises'
import path from 'node:path'
import {fileURLToPath} from 'node:url'

const root=fileURLToPath(new URL('.',import.meta.url))
const out=path.resolve(root,'../outputs/rl-arena/renderer')
await mkdir(out,{recursive:true})
const browser=await chromium.launch({channel:'msedge',headless:true,args:['--disable-background-networking','--no-first-run']})
let proc
try {
 const page=await browser.newPage({viewport:{width:1080,height:1440}})
 page.on('pageerror',e=>console.error(e.stack))
 page.on('console',m=>console.log(m.text().slice(0,300)))
 await page.route('**/*',async route=>{
   const u=new URL(route.request().url())
   const f=path.resolve(root,'.'+u.pathname)
   if(u.host!=='arena.local'||!f.startsWith(root)||!/[.](?:html|json|m?js)$/.test(f)) return route.abort()
   await route.fulfill({path:f,contentType:f.endsWith('.html')?'text/html':f.endsWith('.json')?'application/json':'text/javascript'})
 })
 await page.goto('http://arena.local/view.html?export')
 await page.waitForFunction(()=>typeof window.paint==='function',undefined,{timeout:20000})
 async function capture(t,jpeg=false){
   const data=await page.evaluate(([t,jpeg])=>{
     window.paint(t)
     return document.querySelector('canvas').toDataURL(jpeg?'image/jpeg':'image/png',.976).split(',')[1]
   },[t,jpeg])
   return Buffer.from(data,'base64')
 }
 const keys=[['01-approach',46.5],['02-impact',59.5],['03-counter',64.5]]
 for(const [name,t] of keys)await writeFile(path.join(out,name+'.png'),await capture(t))
 console.log('Keyframes ready')
 if(!process.argv.includes('--stills')){
   proc=spawn(ff.path,['-hide_banner','-loglevel','error','-y','-f','image2pipe','-vcodec','mjpeg','-framerate','60','-i','pipe:0','-an','-c:v','libx264','-preset','fast','-threads','4','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',path.join(out,'arena-ppo-30003.mp4')],{windowsHide:true,stdio:['pipe','ignore','inherit']})
   const done=once(proc,'close')
   for(let i=0;i<300;i++){
     const b=await capture(44+i/12,true)
     if(!proc.stdin.write(b))await once(proc.stdin,'drain')
     if(i%60===0)console.log('Frame',i)
   }
   proc.stdin.end()
   const [code]=await done
   if(code!==0)throw Error('Encoder failed: '+code)
   console.log('Done')
 }
}finally{
 if(proc?.exitCode===null)proc.kill()
 await browser.close()
}
