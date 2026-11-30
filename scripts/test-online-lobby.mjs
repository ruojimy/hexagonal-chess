import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {mkdtemp,readFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {createHash,randomBytes} from 'node:crypto';
import {once} from 'node:events';
const key=randomBytes(32).toString('hex');
const dir=await mkdtemp(join(tmpdir(),'hex-room-test-'));
const child=spawn(process.execPath,['online/server.mjs'],{env:{...process.env,HEX_HOST:'127.0.0.1',HEX_PORT:'0',HEX_DATA:dir,HEX_OWNER_SHA256:createHash('sha256').update(key).digest('hex')}});
try{
  const [line]=await once(child.stdout,'data');const url=String(line).match(/http:\/\/localhost:(\d+)/);assert.ok(url);
  const api=async(path,method='GET',payload,auth)=>{
    const r=await fetch('http://127.0.0.1:'+url[1]+path,{method,headers:{'Content-Type':'application/json',...(auth?{Authorization:'Bearer '+auth}:{})},body:payload===undefined?undefined:JSON.stringify(payload)});
    return [r.status,await r.json()];
  };
  for(const variant of ['classic','dark-reveal']){
    const [code,red]=await api('/api/rooms','POST',{variant});assert.equal(code,201);
    const path='/api/rooms/'+red.id;
    assert.equal((await api(path))[0],403);
    const [,green]=await api(path+'/join','POST',{});assert.equal((await api(path+'/join','POST',{}))[0],409);
    const [,s]=await api(path,'GET',undefined,red.key);assert.equal(s.pieces.length,40);
    if(variant==='dark-reveal')assert(s.pieces.every(p=>p.type===null&&!('royalRole' in p)));
    const p=s.pieces.find(p=>p.c===5&&p.r===2);
    const [,moves]=await api(path+'/moves?rev='+s.revision+'&piece='+p.id,'GET',undefined,red.key);
    const action={piece:p.id,i:moves[0].i,rev:s.revision};
    assert.equal((await api(path+'/play','POST',action,green.key))[0],409);
    const waiting=api(path+'?since='+s.revision,'GET',undefined,green.key);
    const [played,next]=await api(path+'/play','POST',action,red.key);assert.equal(played,200);
    assert.equal((await waiting)[1].revision,next.revision);
    assert.equal((await api(path+'/play','POST',action,red.key))[0],409);
    await api(path+'/leave','POST',{},green.key);
  }
  const [,champ]=await api('/api/champion');
  const record={variant:'classic',generation:champ.generation,seed:42,games:64,score:0.625,redScore:0.625,greenScore:0.625,weights:{...champ.weights,control:champ.weights.control+0.01}};
  const [code,{id}]=await api('/api/candidates','POST',record);assert.equal(code,201);
  assert.equal((await api('/api/candidates','POST',record))[1].id,id);
  assert.equal((await api('/api/candidates','POST',{...record,generation:0}))[0],409);
  assert.equal((await api('/api/owner/inbox'))[0],403);
  const [,inbox]=await api('/api/owner/inbox','GET',undefined,key);assert.equal(inbox.length,1);assert.equal(inbox[0].id,id);
  assert.deepEqual(JSON.parse(await readFile(join(dir,'candidates.json'))),inbox);
  const incoming={...record,weights:{...record.weights,control:record.weights.control+0.01}};
  const [,later]=await api('/api/candidates','POST',incoming);
  await api('/api/owner/inbox','POST',{received:[id]},key);
  await api('/api/owner/inbox','POST',{received:[id]},key);
  assert.deepEqual((await api('/api/owner/inbox','GET',undefined,key))[1].map(c=>c.id),[later.id]);
  await api('/api/owner/inbox','POST',{received:[later.id]},key);
  assert.equal((await api('/api/owner/inbox','GET',undefined,key))[1].length,0);
  assert.equal((await api('/api/champion'))[1].generation,champ.generation);
  console.log('classic, private dark state, turns, simultaneous watch, duplicate requests, candidate receipt and acknowledgement OK');
}finally{child.kill();}

