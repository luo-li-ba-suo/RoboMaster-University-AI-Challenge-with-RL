import {build} from 'esbuild'
import {readFile,writeFile,mkdir} from 'node:fs/promises'
import {fileURLToPath} from 'node:url'
import path from 'node:path'
const root=fileURLToPath(new URL('.',import.meta.url))
const out=path.resolve(root,'../outputs/rl-arena/renderer')
await mkdir(out,{recursive:true})
const html=await readFile(path.join(root,'view.html'),'utf8')
const replay=JSON.parse(await readFile(path.join(root,'replays/ppo-handcrafted-30003.json'),'utf8'))
const modules=await build({entryPoints:[path.join(root,'render.mjs')],bundle:true,write:false,minify:true,format:'esm',target:'es2022',legalComments:'inline'})
const src=modules.outputFiles[0].text.replaceAll('</script','<\\/script')
const license=await readFile(path.join(root,'node_modules/three/LICENSE'),'utf8')
const page=html.replace(/<script type="importmap">.*?<\/script>/s,'')
  .replace('<script type="module" src="./render.mjs"></script>',()=>'<script type="module">window.REPLAY='+JSON.stringify(replay)+';\n'+src+'\n</script>\n<!-- Three.js\n'+license+'-->')
await writeFile(path.join(out,'arena-3d.html'),page)
