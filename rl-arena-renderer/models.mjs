import * as T from 'three'
import {mergeGeometries} from 'three/addons/utils/BufferGeometryUtils.js'

const pi=Math.PI, cache=new Map()
export function group(parent,x=0,y=0,z=0) {
  const v=new T.Group()
  parent.add(v)
  v.position.set(x,y,z)
  return v
}
function material(color,metalness=.2,roughness=.52){
  return new T.MeshStandardMaterial({color,metalness,roughness})
}
function mesh(parent,geom,m,x,y,z){
  const obj=new T.Mesh(geom,m)
  obj.position.set(x,y,z)
  obj.castShadow=obj.receiveShadow=true
  parent.add(obj)
  return obj
}
// Compute bevel normals in unit-cube space before stretching long, thin panels.
function bevel(w,h,d,radius){
  const r=Math.min(radius,w*.48,h*.48,d*.48)
  const g=new T.BoxGeometry(1,1,1,5,5,5)
  const {position:p,normal:n}=g.attributes
  const a=new T.Vector3(),v=new T.Vector3()
  for(let i=0;i<p.count;i++){
    a.fromBufferAttribute(p,i)
    const part=q=>Math.sign(q)*Math.max(0,Math.abs(q)-.10001)
    v.set(part(a.x),part(a.y),part(a.z)).normalize()
    n.setXYZ(i,v.x,v.y,v.z)
    p.setXYZ(i,Math.sign(a.x)*(w/2-r)+v.x*r,
      Math.sign(a.y)*(h/2-r)+v.y*r,Math.sign(a.z)*(d/2-r)+v.z*r)
  }
  return g
}
function box(p,m,x,y,z,w,h,d,r=.25){
  const key=[w,h,d,r].join(',')
  if (!cache.has(key)) cache.set(key,r>.12?bevel(w,h,d,r):new T.BoxGeometry(w,h,d))
  return mesh(p,cache.get(key),m,x,y,z)
}
function tube(p,m,x,y,z,r,h,axis='y',segments=20){
  const key=[r,h,segments].join(',')
  if(!cache.has(key))cache.set(key,new T.CylinderGeometry(r,r,h,segments))
  const part=mesh(p,cache.get(key),m,x,y,z)
  if(axis==='x')part.rotation.z=pi/2
  if(axis==='z')part.rotation.x=pi/2
  return part
}
// Batch static parts with the same finish. Pivots remain independent.
function bake(g){
  g.updateMatrixWorld(true)
  const inverse=g.matrixWorld.clone().invert(), batches=new Map()
  g.traverse(o=>{
    if(!o.isMesh)return
    if(!batches.has(o.material))batches.set(o.material,[])
    const geom=o.geometry.index?o.geometry.toNonIndexed():o.geometry.clone()
    batches.get(o.material).push(geom.applyMatrix4(new T.Matrix4().multiplyMatrices(inverse,o.matrixWorld)))
  })
  g.clear()
  for(const [m,geos] of batches)mesh(g,mergeGeometries(geos),m,0,0,0)
}
const steel=material(0x76808c,.72,.34),gun=material(0x38404d,.68,.41),
      black=material(0x13181f,.36,.46),rubber=material(0x17191f,.02,.76),
      recess=material(0x060a0f,.08,.65),bolt=material(0xbdc5c7,.77,.32),
      paint=material(0xece6d3,.21,.37),enemy=material(0x424b5a,.52,.35),
      mint=material(0x10bda4,.32,.37),red=material(0xe5343f,.25,.34),
      glass=material(0x152539,.65,.17),floorEdge=material(0x424b57,.28,.65),
      lightBand=material(0xb5b6ae,.32,.47)
const signs=[-1,1]
function wheel(g,x,z){
  const w=group(g,x,7.6,z)
  tube(w,black,0,0,0,5.7,5.1,'z')
  for(const k of signs){
    tube(w,gun,0,0,2.6*k,5.35,.6,'z')
    tube(w,steel,0,0,3*k,3.5,.5,'z')
    tube(w,black,0,0,3.3*k,2.95,.4,'z')
    tube(w,bolt,0,0,3.65*k,1.45,.5,'z',6)
    for(let i=0;i<6;i++)tube(w,steel,2.3*Math.cos(i*pi/3),2.3*Math.sin(i*pi/3),k*3.6,.32,.35,'z',8)
  }
  for(let i=0;i<10;i++){
    const a=i*pi/5,roller=group(w,6.2*Math.cos(a),6.2*Math.sin(a),0)
    roller.rotation.z=a
    roller.rotation.x=pi/2+Math.sign(x*z)*.59
    mesh(roller,new T.CapsuleGeometry(1.53,5.2,4,10),rubber,0,0,0)
    tube(roller,steel,0,0,0,.58,9.3)
  }
  bake(w);return w
}
function cable(g,m,pts,thick=.29){
  const line=new T.CatmullRomCurve3(pts.map(a=>new T.Vector3(...a)))
  mesh(g,new T.TubeGeometry(line,20,thick,8),m,0,0,0)
}
export function robot(scene,team){
  const root=group(scene),body=group(root),shell=team?enemy:paint,accent=team?red:mint
  const led=new T.MeshBasicMaterial({color:team?0xff4146:0x40fff3})
  box(body,black,0,6,0,51,7,24,1.6)
  box(body,gun,0,10,0,49,3.7,23,1.2)
  box(body,black,0,12,0,45,1,20,.6)
  box(body,steel,0,12.6,0,25,.55,19)
  for(const s of signs){
    box(body,gun,0,6,s*13,28,5,2)
    box(body,black,0,9.5,s*16,17,9,3,.85)
    box(body,shell,0,10,s*17.55,15,7,1.35,.6)
    box(body,accent,0,10,s*18.28,10,4,.35,.1)
    box(body,led,0,13.08,s*18.3,9,.52,.3,.05)
    box(body,shell,0,14.1,s*14.15,15.9,1.5,7.7,.6)
    box(body,accent,0,14.93,s*14.15,9,.2,7.1,.05)
    if(!team)box(body,paint,0,15.06,s*14.15,1.8,.1,7.2,.02)
    box(body,black,26.9*s,8.25,0,4,11,24,1.4)
    box(body,shell,28.8*s,9,0,2.45,9.6,20,1)
    box(body,accent,30*s,9,0,.53,6.9,9.5,.16)
    box(body,shell,23.3*s,14,0,10.5,2.2,21,.85)
    for (const t of signs){
      box(body,accent,23.4*s,15.14,t*3,10,.2,team?5.9:3.8,.06)
      box(body,steel,16*s,12,t*11.35,13,3,1.7,.38)
      box(body,black,22*s,13.45,t*10.65,7,1,2)
      box(body,led,28.7*s,14,t*7.1,.53,.8,4)
      for (const f of signs) {
        tube(body,gun,23.4*s+f*3.4,15.17,8*t,.53,.28,'y',8)
        tube(body,bolt,s*30.1,9+f*2.99,8*t,.5,.3,'x',8)
        tube(body,gun,f*6,15.04,t*14,.51,.36,'y',8)
      }
    }
    box(body,gun,14*s,13.2,0,7,2,16,.6)
    for(let k=-3;k<=3;k++)box(body,recess,14*s,14.2,k*1.85,5,.4,1,.2)
    for (const t of signs)tube(body,bolt,9.7*s,13.1,8*t,.71,.6,'y',6)
  }
  cable(body,red,[[-18,12,9],[-15,15,9],[-10,16,8],[-6,15,6]])
  cable(body,black,[[-18,12,8],[-15,14.7,8],[-10,15.6,7],[-6,15,5]],.45)
  tube(body,black,0,14.3,0,9,3.1)
  tube(body,steel,0,15.95,0,8.4,.5)
  for(let i=0;i<12;i++)tube(body,black,7.7*Math.cos(i*pi/6),16.38,7.7*Math.sin(i*pi/6),.39,.52,'y',6)
  bake(body)
  const wheels=signs.flatMap(s=>signs.map(t=>wheel(root,s*17.6,15.05*t)))
  const turret=group(root)
  tube(turret,gun,0,16.93,0,6.97,1.8)
  box(turret,black,-.5,19,0,12,5,10,1)
  for (const s of signs){
    box(turret,gun,0,21,s*5.5,9,8,1.5,.7)
    box(turret,shell,.6,22.9,s*6,8.8,4,1,.53)
    tube(turret,steel,0,21,s*6.52,2.3,1.1,'z')
    tube(turret,black,0,21,s*7.12,1.35,.6,'z',6)
  }
  box(turret,gun,0,21.6,0,13,6.3,7.9,1.45)
  box(turret,black,-3,25.5,0,4.3,2.5,5)
  box(turret,shell,-2,27,0,5.3,4,12,1.1)
  box(turret,black,.7,27,0,.8,3.45,10.9,.37)
  for (const s of signs){
    tube(turret,gun,1,27,3.2*s,1.6,1,'x')
    tube(turret,glass,1.6,27,3.2*s,1.21,.4,'x')
    tube(turret,bolt,1.85,27.4,3.2*s,.29,.1,'x')
  }
  box(turret,led,1.23,27,0,.28,.77,2.8)
  box(turret,accent,-2,29,0,2.3,.23,8)
  tube(turret,black,14,21,0,1.83,21,'x')
  tube(turret,steel,9,21,0,2.6,5.2,'x')
  for(const x of [7,9.5,12,17])tube(turret,gun,x,21,0,2.75,.87,'x')
  tube(turret,gun,21.6,21,0,2.4,8.5,'x')
  for(let k=0;k<3;k++){
    const x=19.2+k*2.25
    box(turret,recess,x,23.39,0,1.2,.22,1.35,.08)
    for(const s of signs)box(turret,recess,x,21,s*2.37,1.2,1.42,.22,.08)
  }
  tube(turret,steel,25.5,21,0,2.47,.95,'x')
  tube(turret,recess,26.02,21,0,1.81,.1,'x')
  bake(turret)
  return {root,wheels,turret,led}
}

export function obstacles(scene,field){
  const staticGroup=group(scene)
  field.walls.forEach(([x1,x2,y1,y2],i)=>{
    const wall=group(staticGroup,(x1+x2)/2,0,(y1+y2)/2)
    const d=field.diamond[i], low=field.low[i], w=d?25:Math.max(x2-x1,y2-y1),h=low?6:23,b=d?25:Math.min(x2-x1,y2-y1)
    wall.rotation.y=d?pi/4:y2-y1>x2-x1?pi/2:0
    box(wall,black,0,h/2,0,w,h,b,1)
    box(wall,floorEdge,0,h*.52,0,w-.45,h*.74,b+.1,.6)
    box(wall,steel,0,h-.95,0,w,.85,b,.3)
    box(wall,gun,0,h+.07,0,w-1.3,1.4,b-1.35,.6)
    for(const s of signs){
      box(wall,black,s*(w/2-3.1),h+1,0,4.45,.6,b-2,.25)
      for (const t of signs) {
        tube(wall,steel,s*(w/2-3.1),h+1.4,t*(b/2-3.5),.66,.3,'y',6)
        box(wall,black,s*(w/2-3),h/2,t*(b/2),5.2,h,.7,.25)
      }
      if(!d)for(let k=0;k<3;k++) {
        const x=s*(w/2-9-4.2*k)
        box(wall,low?lightBand:steel,x,h+.82,0,2,.15,10,.05).rotation.y=-.38
      }
    }
  })
  for(const s of signs){
    box(staticGroup,gun,field.w/2,5,s<0?-3:field.h+3,field.w,11,6,.6)
    box(staticGroup,gun,s<0?-3:field.w+3,5,field.h/2,6,11,field.h,.6)
  }
  bake(staticGroup)
}
