import * as T from 'three'
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js'
import {robot,obstacles} from './models.mjs'
import {surface,footShadow} from './floor.mjs'
import {clamp,mix,rad,pose,drive,shotEnd,pointOnShot,contact} from './timeline.mjs'
const record=window.REPLAY??await (await fetch('replays/ppo-handcrafted-30003.json')).json()
const {frames,shots,hz,arena,teams}=record
const rolls=drive(frames)
const canvas=document.getElementById('view'), ctx=canvas.getContext('2d',{alpha:false})
const W=canvas.width,H=canvas.height
const renderer=new T.WebGLRenderer({antialias:true,alpha:false,preserveDrawingBuffer:true})
renderer.setSize(W,H,false)
renderer.shadowMap.enabled=true
renderer.shadowMap.type=T.PCFSoftShadowMap
renderer.toneMapping=T.ACESFilmicToneMapping
renderer.toneMappingExposure=1.04
const scene=new T.Scene(),camera=new T.OrthographicCamera(-100,100,133,-133,.1,1800)
scene.background=new T.Color(0x0c121b)
const pm=new T.PMREMGenerator(renderer)
scene.environment=pm.fromScene(new RoomEnvironment(),.04).texture
scene.environmentIntensity=.47
scene.add(new T.HemisphereLight(0xdbe8ff,0x475262,.83))
const key=new T.DirectionalLight(0xffecd6,2.48)
key.position.set(120,330,110);key.target.position.set(265,0,320)
key.castShadow=true
Object.assign(key.shadow.camera,{left:-246,right:246,top:246,bottom:-246,near:1,far:950})
key.shadow.mapSize.set(2048,2048)
key.shadow.normalBias=.09;key.shadow.bias=-.00019
scene.add(key,key.target)
const rim=new T.DirectionalLight(0xc9dfff,1.27)
rim.position.set(200,80,-170);scene.add(rim)
surface(scene,arena);obstacles(scene,arena)
const units=teams.map(team=>{let u=robot(scene,team);footShadow(u.root);return u})
const projection=new T.Vector3()
function screen(x,z,y=0){
 projection.set(x,y,z).project(camera)
 return [(1+projection.x)*W/2,(1-projection.y)*H/2]
}
function dot(x,y,r,color){
 ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fill()
}
function halo(x,y,r,strength){
 const g=ctx.createRadialGradient(x,y,0,x,y,r)
 g.addColorStop(0,'rgba(255,231,157,'+strength+')')
 g.addColorStop(.22,'rgba(255,156,37,'+strength*.49+')')
 g.addColorStop(1,'#ff771000')
 ctx.fillStyle=g;ctx.fillRect(x-r,y-r,2*r,2*r)
}
function trail(x,y,a,b,w){
 const grad=ctx.createLinearGradient(a,b,x,y)
 grad.addColorStop(0,'#f7902300');grad.addColorStop(.75,'#ffb64683');grad.addColorStop(1,'#ffebad')
 ctx.strokeStyle=grad;ctx.lineWidth=w;ctx.lineCap='round';ctx.beginPath();ctx.moveTo(a,b);ctx.lineTo(x,y);ctx.stroke()
}
function fx(t,rs){
 ctx.save();ctx.globalCompositeOperation='lighter'
 for(const shot of shots){
   const end=shotEnd(shot)
   if(shot.start>t||t>end+2.3)continue
   const src=rs[shot.owner], age=t-shot.start
   const theta=rad*(src.angle+src.yaw)
   if(age<.45){
     const [x,y]=screen(src.x+26*Math.cos(theta),src.y+26*Math.sin(theta),21)
     halo(x,y,44,(1-age/.45)*.88)
   }
   if(t<end){
     if(age<.215)continue
     const [wx,wz]=pointOnShot(shot,frames,t)
     const [ax,az]=pointOnShot(shot,frames,Math.max(shot.start+.2,t-.31))
     const height=21-10*clamp((t-shot.start)/(end-shot.start),0,1)
     const [x,y]=screen(wx,wz,height),[a,b]=screen(ax,az,height)
     trail(x,y,a,b,4);halo(x,y,24,.85);dot(x,y,6.7,'#ffc349');dot(x-1.3,y-1.6,3.8,'#fff7b0')
   }else if(shot.stop==='robot'&&shot.part!=='not_armor'&&frames[end-1][shot.victim].hp>0){
     const u=(t-end)/2.3
     const [x,y]=screen(...contact(shot,frames),10)
     halo(x,y,112*(.95+u*.28),Math.pow(1-u,2))
     for(let j=0;j<27;j++){
       const a=j*2.39996+shot.id*1.481, v=16+Math.sin(j*62.12+shot.id)**2*103, dist=(u*.9+.12)*v
       const dx=Math.cos(a),dy=.7*Math.sin(a)-.3
       ctx.globalAlpha=1-u
       const xx=x+dx*dist, yy=y+dy*dist+32*u*u
       trail(xx,yy,xx-dx*v*.23,yy-dy*v*.23,j%3===0?3.2:1.8)
       dot(xx,yy,1.9,'#ffbf64')
     }
     ctx.globalAlpha=1
   }
 }
 ctx.restore()
}
function label(text,x,y,size,color,weight=600,align='left',font='Bahnschrift, Arial'){
 ctx.font=weight+' '+size+'px '+font;ctx.textAlign=align;ctx.fillStyle=color;ctx.fillText(text,x,y)
}
function overlay(t,rs){
 const v=ctx.createRadialGradient(W/2,H*.48,300,W/2,H*.49,915)
 v.addColorStop(0,'#040b1500');v.addColorStop(.69,'#040a162e');v.addColorStop(1,'#040710a2')
 ctx.fillStyle=v;ctx.fillRect(0,0,W,H)
 const shade=ctx.createLinearGradient(0,0,0,245);shade.addColorStop(0,'#040a13f8');shade.addColorStop(.4,'#040a13ce');shade.addColorStop(1,'#040a1300')
 ctx.fillStyle=shade;ctx.fillRect(0,0,W,245)
 for(const i of [0,2]){
   const r=rs[i], [cx,y]=screen(r.x,r.y,0)
   const side=i===0?1:-1,base=y+side*84-40,x=cx+side*284
   const frac=clamp(r.hp/frames[0][i].hp,0,1)
   const color=i===0?'#53e6d3':'#ff6365'
   ctx.save()
   ctx.shadowColor='#060a13';ctx.shadowBlur=9
   label(i===0?'PPO':'对手',x-78,base-14,27,'#f3f5f5',600,'left',i===0?'Bahnschrift':'"Microsoft YaHei"')
   label(String(r.hp),x+78,base-14,31,color,650,'right')
   ctx.restore()
   ctx.fillStyle='#080e18c9';ctx.beginPath();ctx.roundRect(x-83,base-3,166,16,5);ctx.fill()
   ctx.fillStyle='#57606c';ctx.fillRect(x-79,base+1,158,8)
   const prior=frames[Math.max(0,Math.floor(t)-1)][i].hp/frames[0][i].hp
   if(prior>frac){
     ctx.fillStyle='rgba(255,240,207,'+(1-t%1)+')'
     ctx.fillRect(x-79+158*frac,base+1,158*(prior-frac),8)
   }
   ctx.fillStyle=color;ctx.fillRect(x-79,base+1,158*frac,8)
   for(let k=1;k<5;k++){ctx.fillStyle='#0b172796';ctx.fillRect(x-80+31.6*k,base+1,2,8)}
 }
 ctx.fillStyle='#58a9ff';ctx.save();ctx.transform(1,0,-.31,1,58,57);ctx.fillRect(0,0,13,36);ctx.fillRect(20,0,13,36);ctx.restore()
 label('PPO',105,96,53,'#f5f8ff',700)
 label('01   /   进攻型对手',241,91,28,'#d0d7e0',500,'left','"Microsoft YaHei"')
 label('0.25×',W-55,94,44,'#f8f8f4',600,'right')
 label('RL ARENA',51,H-51,31,'#dbe3ea',700)
 label('30003   /   '+(t/hz).toFixed(2)+' s',W-51,H-51,32,'#e1e9ef',500,'right','Consolas')
 ctx.fillStyle='#ffffff3d';ctx.fillRect(51,H-32,W-102,3)
 ctx.fillStyle='#95bfff';ctx.fillRect(51,H-32,(W-102)*clamp((t-44)/25,0,1),3)
}
function draw(t){
 const rs=pose(frames,rolls,t)
 for(const [i,r] of rs.entries()){
   const item=units[i]
   item.root.position.set(r.x,0,r.y);item.root.rotation.y=-r.angle*rad
   item.turret.rotation.y=-r.yaw*rad
   item.wheels.forEach((w,j)=>{w.rotation.z=r.roll[j]})
   item.led.color.set(r.hp>0?teams[i]?0xff4146:0x40fff3:0x111820)
 }
 const u=clamp((t-44)/25,0,1)
 const x=260+27*(1-clamp((t-44)/10,0,1))**2,z=313
 const width=198-9*u
 camera.left=-width/2;camera.right=width/2;camera.top=width*2/3;camera.bottom=-camera.top
 camera.position.set(x-88,420,z+348);camera.lookAt(x,0,z)
 camera.updateProjectionMatrix();camera.updateMatrixWorld()
 renderer.render(scene,camera)
 ctx.drawImage(renderer.domElement,0,0)
 fx(t,rs);overlay(t,rs)
}
window.paint=draw
draw(55.4)
if(!location.search.includes('export')){
 let start=performance.now(),paused=false,elapsed=0
 function toggle(){
   if(paused)start=performance.now()-elapsed
   paused=!paused
   canvas.setAttribute('aria-pressed',String(paused))
 }
 canvas.title='点击或按空格暂停和继续'
 canvas.setAttribute('role','button')
 canvas.setAttribute('aria-label',canvas.title)
 canvas.addEventListener('click',toggle)
 window.addEventListener('keydown',e=>{
   if(e.code==='Space'||e.code==='Enter'){e.preventDefault();if(!e.repeat)toggle()}
 })
 function tick(time){
   if(!paused){elapsed=Math.max(0,time-start);draw(44+(elapsed/200)%25)}
   requestAnimationFrame(tick)
 }
 requestAnimationFrame(tick)
}
