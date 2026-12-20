export const rad=Math.PI/180
export const mix=(a,b,t)=>a+(b-a)*t
export const clamp=(x,a,b)=>Math.min(b,Math.max(a,x))
export const angle=(a,b,t)=>a+((b-a+540)%360-180)*t

// Chassis +X is forward, +Z is right. Roll an X-pattern mecanum drive
// from measured local displacement. Motor telemetry is not available.
export function drive(frames){
  const rolls=[frames[0].map(()=>[0,0,0,0])]
  for(let n=1;n<frames.length;n++) {
    rolls.push(frames[n].map((r,j)=>{
      const p=frames[n-1][j],theta=rad*angle(p.angle,r.angle,.5)
      const dx=r.x-p.x,dy=r.y-p.y,turn=rad*(angle(p.angle,r.angle,1)-p.angle)
      const f=dx*Math.cos(theta)+dy*Math.sin(theta), lateral=-dx*Math.sin(theta)+dy*Math.cos(theta)
      return rolls[n-1][j].map((a,i)=>{
        const x=i<2?-1:1, z=i%2===0?-1:1
        return a-(f+x*z*lateral-z*32.65*turn)/7.6
      })
    }))
  }
  return rolls
}
export function pose(frames,rolls,t){
  t=clamp(t,0,frames.length-1)
  const i=Math.floor(t),j=Math.min(i+1,frames.length-1),u=t-i
  return frames[i].map((r,k)=>{
    const s=frames[j][k]
    return {...r,x:mix(r.x,s.x,u),y:mix(r.y,s.y,u),angle:angle(r.angle,s.angle,u),yaw:mix(r.yaw,s.yaw,u),
      roll:rolls[i][k].map((v,l)=>mix(v,rolls[j][k][l],u))}
  })
}
export const shotEnd=s=>s.start+s.path.length-1
export function contact(s,frames){
  const end=shotEnd(s),v=frames[end][s.victim],p=s.path.at(-1)
  if(!v||s.part==='not_armor')return p
  const [x,z]={front:[30,0],behind:[-30,0],left:[0,-18.5],right:[0,18.5]}[s.part]
  // Use the center of the reported plate, not a fabricated exact collision point.
  return [v.x+x*Math.cos(v.angle*rad)-z*Math.sin(v.angle*rad),v.y+x*Math.sin(v.angle*rad)+z*Math.cos(v.angle*rad)]
}
export function pointOnShot(shot,frames,t){
  const f=clamp(t-shot.start,0,shot.path.length-1),i=Math.min(Math.floor(f),shot.path.length-2)
  const a=shot.path[i],b=i===shot.path.length-2?contact(shot,frames):shot.path[i+1]
  return [mix(a[0],b[0],f-i),mix(a[1],b[1],f-i)]
}
