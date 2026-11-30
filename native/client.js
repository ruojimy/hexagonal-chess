// Only included in the installed clients.
(() => {
const platform=window.chrome?.webview?'windows':'android';
const pending=new Map();let next=0;
window.hexNativeReply=(id,payload)=>{const finish=pending.get(id);if(finish){pending.delete(id);finish(payload);}};
if(platform==='windows')window.chrome.webview.addEventListener('message',e=>window.hexNativeReply(e.data.id,e.data));
function call(command,data={}){
  const id=++next;
  return new Promise((resolve,reject)=>{
    const timer=setTimeout(()=>{pending.delete(id);reject(Error('连接超时，请检查网络或直连地址'));},40000);
    pending.set(id,value=>{clearTimeout(timer);value.error?reject(Error(value.error)):resolve(value);});
    const msg={id,command,...data};
    if(platform==='windows')window.chrome.webview.postMessage(msg);else HexDevice.send(JSON.stringify(msg));
  });
}
const publicUrl='https://47.119.190.111';
const target=()=>localStorage.getItem('hex-server')||publicUrl;
const original=window.fetch.bind(window);
async function publishedChampion(url) {
  const dark=url.searchParams.get('variant')==='dark-reveal';
  const cacheKey='hex-published-v1-'+(dark?'dark-reveal':'classic');
  const bundled=await (await original(dark?'/dark-champion.json':'/champion.json')).json();
  const keys=Object.keys(bundled.weights);
  function valid(model) {
    return model && Number.isSafeInteger(model.generation) && model.generation>=0 &&
      model.weights && keys.every(key=>Number.isFinite(model.weights[key]));
  }
  let fallback=bundled;
  try {
    const cached=JSON.parse(localStorage.getItem(cacheKey));
    if(valid(cached)&&cached.generation>=bundled.generation)fallback=cached;
  }catch{}
  const remote=call('request',{endpoint:publicUrl,path:url.pathname+url.search,method:'GET',key:'',body:''})
    .then(r=>{
      if(r.status!==200)throw Error('读取冠军失败');
      const model=JSON.parse(r.body);
      if(!valid(model))throw Error('冠军参数不完整');
      try{localStorage.setItem(cacheKey,JSON.stringify(model));}catch{}
      return model;
    }).catch(()=>fallback);
  let timer;
  try {
    const model=await Promise.race([remote,new Promise(resolve=>{timer=setTimeout(()=>resolve(fallback),2500);})]);
    return new Response(JSON.stringify(model),{headers:{'Content-Type':'application/json'}});
  }finally{clearTimeout(timer);}
}
window.fetch=async(input,options={})=>{
  const u=new URL(typeof input==='string'?input:input.url,location.href);
  if(u.origin!==location.origin||!u.pathname.startsWith('/api/'))return original(input,options);
  if(u.pathname==='/api/champion')return publishedChampion(u);
  const isContribution=u.pathname==='/api/candidates';
  const h=new Headers(options.headers);const init={endpoint:isContribution?publicUrl:target(),path:u.pathname+u.search,method:options.method||'GET',key:isContribution?'':h.get('Authorization')||'',body:options.body||''};
  const r=await call('request',init);return new Response(r.status===204?null:r.body,{status:r.status,headers:{'Content-Type':'application/json'}});
};
window.hexInviteUrl=(id)=>target()+'/?room='+id;
window.addEventListener('DOMContentLoaded',()=>{
  const pane=document.querySelector('#connection');if(!pane)return;
  const info=document.getElementById('connectionState'),addr=document.getElementById('endpoint'),host=document.getElementById('hostHere');
  addr.value=target()===publicUrl?'':target();
  info.textContent=target()===publicUrl?'当前连接公共大厅':'当前直连 '+target();
  function use(url){if(sessionStorage.getItem('hex-seat'))throw Error('请先退出当前房间');localStorage.setItem('hex-server',url);location.replace('/index.html');}
  const handler=f=>async()=>{try{await f();}catch(e){info.textContent=e.message;}};
  document.getElementById('toPublic').onclick=handler(()=>use(publicUrl));
  document.getElementById('toDirect').onclick=handler(()=>{
    let v=addr.value.trim();if(!v)throw Error('请填写房主 IP 或网址');
    if(!v.includes('://')){if(!v.startsWith('[')&&(v.match(/:/g)||[]).length>1)v='['+v+']';v='http://'+v;}
    const u=new URL(v);if(!['http:','https:'].includes(u.protocol)||u.username||u.password)throw Error('地址格式无效');
    if(!u.port&&u.protocol==='http:')u.port='5186';use(u.origin);
  });
  host.hidden=platform!=='windows';
  host.onclick=handler(async()=>{
    if(sessionStorage.getItem('hex-seat'))throw Error('请先退出当前房间');
    const r=await call('host');localStorage.setItem('hex-host-addresses',r.body);use('http://127.0.0.1:5186');
  });
  if(target()==='http://127.0.0.1:5186')info.textContent='本机房主 · 对手直连 '+(localStorage.getItem('hex-host-addresses')||'');
});
})();
