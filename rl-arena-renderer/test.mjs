import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {angle,pose,drive,shotEnd,pointOnShot} from './timeline.mjs'
const data=file=>JSON.parse(readFileSync(new URL('./replays/'+file+'.json',import.meta.url)))
const checks=data('checks')
assert.equal(checks.length,4)
let turns=0,count=0,same=0,hits=0,hp=0
const signatures=new Map()
for(const row of checks){
 const {frames,hz,result,shots}=data(row.name)
 assert(row.recorded_equals_clean_equals_original)
 assert.equal(result.steps+1,frames.length)
 assert.equal(hz,20)
 if(signatures.has(row.seed))assert.equal(signatures.get(row.seed),result.initial_state_sha256)
 signatures.set(row.seed,result.initial_state_sha256)
 const rolls=drive(frames)
 assert.equal(shots.length,row.shots)
 for(const [i,s] of shots.entries()){
   assert.equal(s.id,i)
   assert(s.start>=0 && shotEnd(s)<frames.length && s.path.length>=2)
   assert(['range','boundary','wall','cut','robot'].includes(s.stop),s.stop)
   for(let f=s.start;f<=shotEnd(s);f+=.25)assert(pointOnShot(s,frames,f).every(Number.isFinite))
   if(s.stop==='robot'){
     hits++
     assert(Number.isInteger(s.victim))
     if(s.path.length===2)same++
   }
   count++
 }
 for(let i=1;i<frames.length;i++){
   const before=pose(frames,rolls,i-.0001),cur=pose(frames,rolls,i)
   for(let j=0;j<4;j++){
     const prev=frames[i-1][j]
     assert.equal(before[j].hp,prev.hp)
     assert.equal(cur[j].hp,frames[i][j].hp)
     assert(cur[j].roll.every(Number.isFinite))
     if(cur[j].hp<prev.hp){
       hp++
       assert(shots.some(s=>s.victim===j && shotEnd(s)===i && s.part!=='not_armor'))
     }
   }
   turns++
 }
}
assert.equal(signatures.size,2)
assert.equal(angle(177,-177,.5),180)
assert.equal(angle(-178,178,.5),-180)
console.log({turns,count,hits,same,hp})
