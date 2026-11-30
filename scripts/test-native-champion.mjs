import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
const source=readFileSync(new URL('../native/client.js',import.meta.url),'utf8');

for(const platform of ['windows','android']){
  const store=new Map([['hex-server','http://192.168.1.2:5186']]);
  const ctx={URL,Response,Headers,clearTimeout,setTimeout,location:new URL('https://hexchess.local/solo.html'),
    localStorage:{getItem:k=>store.get(k),setItem:(k,v)=>store.set(k,v)}};
  let reply,mode='online',delayed;
  const sent=[];
  function send(msg){
    sent.push(msg);
    const generation=msg.path.includes('dark-reveal')?21:11289;
    const result={id:msg.id,status:mode==='down'?503:200,body:JSON.stringify({generation,weights:mode==='invalid'?{}:{control:9}})};
    if(mode==='slow'){delayed=()=>reply(result);return;}
    queueMicrotask(()=>reply(result));
  }
  ctx.window=ctx;ctx.addEventListener=()=>{};
  if(platform==='windows')ctx.chrome={webview:{postMessage:send,addEventListener:(name,handler)=>reply=r=>handler({data:r})}};
  else{ctx.HexDevice={send:raw=>send(JSON.parse(raw))};reply=r=>ctx.hexNativeReply(r.id,r);}
  ctx.fetch=async path=>Response.json({generation:path.startsWith('/dark')?0:11288,weights:{control:1}});
  vm.runInNewContext(source,ctx);
  const read=async v=>(await ctx.fetch('/api/champion?variant='+v)).json();
  mode='down';assert.equal((await read('classic')).generation,11288);
  mode='online';assert.equal((await read('classic')).weights.control,9);
  assert.equal((await read('dark-reveal')).generation,21);
  assert(sent.every(m=>m.endpoint==='https://47.119.190.111'&&m.key===''));
  mode='invalid';assert.equal((await read('classic')).generation,11289);
  ctx.location=new URL('https://hexchess.local/index.html');
  mode='down';assert.equal((await read('dark-reveal')).generation,21);
  const timer=ctx.setTimeout;ctx.setTimeout=(fn,ms)=>ms===2500?timer(fn,1):timer(fn,ms);
  mode='slow';assert.equal((await read('classic')).generation,11289);delayed();
  mode='online';await ctx.fetch('/api/rooms',{headers:{Authorization:'Bearer seat'}});assert.equal(sent.at(-1).endpoint,'http://192.168.1.2:5186');
}
console.log('native champion sync, per-variant cache, invalid responses, slow network and direct room routing OK');
