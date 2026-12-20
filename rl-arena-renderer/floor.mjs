import * as T from 'three'
export function surface(scene,field){
 const c=document.createElement('canvas'),k=c.getContext('2d')
 const W=field.w,H=field.h
 c.width=W*5;c.height=H*5
 let seed=5678
 const rng=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296)
 const pixels=k.createImageData(c.width,c.height)
 for(let j=0;j<pixels.data.length;j+=4){
   let q=(rng()+rng()-1)*10
   pixels.data[j]=43+q;pixels.data[j+1]=48+q;pixels.data[j+2]=57+q;pixels.data[j+3]=255
 }
 k.putImageData(pixels,0,0)
 k.scale(5,5)
 for(let x=4;x<W;x+=80)for(let y=-16;y<H;y+=80){
   k.strokeStyle='rgba(9,12,16,.57)';k.lineWidth=.43;k.strokeRect(x,y,80,80)
   k.strokeStyle='rgba(220,227,240,.14)';k.lineWidth=.22;k.strokeRect(x+.28,y+.28,79.8,79.8)
   k.fillStyle='rgba(0,0,0,'+rng()*.07+')';k.fillRect(x+.5,y+.5,79,79)
   for(const dx of [2,78])for(const dy of [2,78]){
     k.fillStyle='#171c2380';k.beginPath();k.arc(x+dx,y+dy,.48,0,Math.PI*2);k.fill()
     k.fillStyle='#ffffff33';k.fillRect(x+dx-.3,y+dy+.4,.7,.19)
   }
 }
 for(let j=0;j<550;j++){
   let x=W*rng(),y=H*rng(),r=5+60*rng()
   const grad=k.createRadialGradient(x,y,0,x,y,r)
   grad.addColorStop(0,rng()<.5?'#00000010':'#ffffff08');grad.addColorStop(1,'#00000000')
   k.fillStyle=grad;k.fillRect(x-r,y-r,2*r,2*r)
 }
 for(let j=0;j<35;j++){
   let x=W*rng(),y=H*rng(),r=25+90*rng(),a=rng()*6
   for(let l=0;l<35;l++){
     k.beginPath();k.strokeStyle='rgba(5,8,12,'+rng()*.065+')';k.lineWidth=rng()*.7
     k.arc(x,y,r+rng()*6,a+rng()*.35,a+.45+rng()*.8);k.stroke()
   }
 }
 k.strokeStyle='#b2b6b571';k.lineWidth=1.05;k.strokeRect(6,6,W-12,H-12)
 k.setLineDash([6,3]);k.lineWidth=.42;k.strokeStyle='#e1e1d448'
 k.beginPath();k.moveTo(0,224);k.lineTo(W,224);k.moveTo(404,0);k.lineTo(404,H);k.stroke()
 k.setLineDash([])
 for(let x=30;x<W;x+=115)for(let y=46;y<H;y+=124){
   k.fillStyle='#dcddcd5c';k.fillRect(x-3,y-.23,6,.46);k.fillRect(x-.23,y-3,.46,6)
 }
 for(const [i,[x1,x2,y1,y2]] of field.walls.entries()){
   k.save();k.translate((x1+x2)/2,(y1+y2)/2)
   const d=field.diamond[i],w=d?25:x2-x1,h=d?25:y2-y1
   if(d)k.rotate(Math.PI/4)
   for(const a of [-1,1])for(const b of [-1,1]){
     k.save();k.scale(a,b);k.translate(w/2+4,h/2+4)
     k.fillStyle='#dfdfd372';k.fillRect(-8,0,9,1.2);k.fillRect(0,-8,1,8);k.restore()
   }
   for(let j=0;j<25;j++){
     k.fillStyle='#05091409';k.fillRect(-w/2-j*.28,-h/2-j*.28,w+j*.56,h+j*.56)
   }
   k.restore()
 }
 for(let j=0;j<30000;j++){
   const x=rng()*W,y=rng()*H
   k.fillStyle=rng()<.5?'#151a2366':'#ede9d828';k.fillRect(x,y,.2+rng()*.5,.21)
 }
 const map=new T.CanvasTexture(c)
 map.colorSpace=T.SRGBColorSpace;map.anisotropy=8
 const surface=new T.Mesh(new T.PlaneGeometry(W,H),new T.MeshStandardMaterial({map,roughness:.88,metalness:.1}))
 surface.position.set(W/2,0,H/2);surface.rotation.x=-Math.PI/2;surface.receiveShadow=true;scene.add(surface)
 const outside=new T.Mesh(new T.PlaneGeometry(W*3,H*3),new T.MeshBasicMaterial({color:0x0c111a}))
 outside.rotation.x=-Math.PI/2;outside.position.y=-.25;scene.add(outside)
}
export function footShadow(root){
 const c=document.createElement('canvas'), k=c.getContext('2d');c.width=c.height=256
 for(let j=0;j<65;j++){
   k.fillStyle='#00030a09';k.beginPath();k.roundRect(55-j*.79,57-j*.81,146+j*1.58,142+j*1.62,26+j*.3);k.fill()
 }
 const v=new T.Mesh(new T.PlaneGeometry(85,59),new T.MeshBasicMaterial({map:new T.CanvasTexture(c),transparent:true,depthWrite:false}))
 v.rotation.x=-Math.PI/2;v.position.y=.16;root.add(v)
}
