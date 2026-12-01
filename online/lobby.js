import {PIECES,SIDES} from '/src/game.js';
const $=id=>document.getElementById(id);
const label=v=>v==='classic'?'经典':'揭棋';
let seat=JSON.parse(sessionStorage.getItem('hex-seat')||'null'), game=null, selected=null, moves=[], busy=false, serial=0;
const message=s=>{$('notice').textContent=s;};
async function request(url,method='GET',data){
  const headers={};if(seat)headers.Authorization='Bearer '+seat.key;
  if(data)headers['Content-Type']='application/json';
  const r=await fetch(url,{method,headers,body:data?JSON.stringify(data):undefined,cache:'no-store'});
  if(r.status===204)return null; const v=await r.json();if(!r.ok)throw Object.assign(Error(v.error),{status:r.status});return v;
}
function action(fn){return async()=>{try{message('');await fn();}catch(e){message(e.message);}};}
function button(text,fn){const b=document.createElement('button');b.textContent=text;b.onclick=action(fn);return b;}
const endpoint=()=>'/api/rooms/'+seat.id;
function enter(value){seat=value;sessionStorage.setItem('hex-seat',JSON.stringify(seat));game=null;selected=null;moves=[];serial++;$('foyer').hidden=true;$('match').hidden=false;void watch(serial);}
function clearSeat(){seat=null;sessionStorage.removeItem('hex-seat');serial++;game=null;selected=null;moves=[];$('match').hidden=true;$('foyer').hidden=false;history.replaceState(null,'','/');void refresh().catch(e=>message(e.message));}
async function refresh(){
  if(seat)return;const list=await request('/api/rooms');$('list').replaceChildren();
  for(const r of list){const d=document.createElement('div');d.className='roomrow';d.textContent=label(r.variant)+' · '+r.id;d.append(button('加入',async()=>enter(await request('/api/rooms/'+r.id+'/join','POST',{}))));$('list').append(d);}
  if(!list.length)$('list').textContent='暂时没有空房，你可以创建一间。';
}
async function watch(epoch){
  while(epoch===serial&&seat){try{
    const next=await request(endpoint()+(game?'?since='+game.revision:''));
    if(epoch!==serial)return;if(next){apply(next);}message('');
  }catch(e){if(epoch!==serial)return;if([403,404].includes(e.status)){clearSeat();message(e.message);return;}message('连接中断，正在重连…');await new Promise(r=>setTimeout(r,2500));}}
}
function apply(v){if(game&&v.revision<=game.revision)return; game=v;selected=null;moves=[];draw();}
function draw(){
  const g=game;if(!g)return;
  $('roomname').textContent=label(g.variant)+' · '+g.id;
  $('gameinfo').textContent='你执'+SIDES[g.side].short+' · '+(!g.joined?'等待对手加入':g.winner?g.status:g.status+' · '+(g.turn===g.side?'轮到你':'等待对手'));
  $('taken').textContent='被吃棋子　'+g.captured.map(p=>SIDES[p.side].short+(PIECES[p.type]||'暗')).join(' ');
  const cells=[];for(let c=1;c<=10;c++)for(let r=1;r<=10;r++){
    const x=41+(c-1)*46.5,y=38+(10-r)*53.69+(c%2?26.85:0),p=g.pieces.find(p=>p.c===c&&p.r===r);
    const legal=moves.some(m=>m.to.c===c&&m.to.r===r||(p&&m.rook===p.id));
    const points=Array.from({length:6},(_,i)=>[x+31*Math.cos(i*Math.PI/3),y+31*Math.sin(i*Math.PI/3)].join(',')).join(' ');
    const chosen = p && p.id === selected;
    const tone = (r + (c % 2 ? 1 : 0)) % 3;
    cells.push(`<g class="cell-group" data-c="${c}" data-r="${r}">
      <polygon class="hex tone-${tone} ${chosen ? 'selected' : ''} ${legal ? 'legal' : ''}" points="${points}"/>
      ${chosen ? `<polygon class="selection-ring" points="${points}"/>` : ''}
      ${p ? `<g class="piece-token ${p.side} ${p.type ? '' : 'hidden'}"><circle cx="${x}" cy="${y}" r="20"/><text x="${x}" y="${y+7}">${PIECES[p.type] || '暗'}</text></g>` : ''}
      ${legal ? `<circle class="move-dot" cx="${x}" cy="${p ? y+18 : y}" r="5"/>` : ''}
    </g>`);
  }
  $('board').innerHTML=cells.join('');$('promotion').replaceChildren();
  if(g.promotion&&g.side===g.turn&&!g.winner)for(const side of ['red','green'])for(const type of Object.keys(PIECES).filter(t=>t!=='king'&&(t!=='pawn'||side!==g.side)))$('promotion').append(button('升为'+SIDES[side].short+PIECES[type],()=>play({side,type})));
}
async function play(data){if(busy)return;busy=true;const epoch=serial;try{const next=await request(endpoint()+'/play','POST',{...data,rev:game.revision});if(epoch===serial)apply(next);}finally{busy=false;}}
$('board').onclick=async e=>{try{
  const cell=e.target.closest('[data-c]');if(!cell||busy||!game?.joined||game.winner||game.turn!==game.side||game.promotion)return;
  const c=+cell.dataset.c,r=+cell.dataset.r,p=game.pieces.find(p=>p.c===c&&p.r===r);
  const m=moves.find(m=>m.to.c===c&&m.to.r===r||(p&&m.rook===p.id));if(m){await play({piece:selected,i:m.i});return;}
  selected=p?.side===game.side?p.id:null;moves=[];draw();if(!selected)return;
  const id=selected,rev=game.revision,epoch=serial;const reply=await request(endpoint()+'/moves?piece='+encodeURIComponent(id)+'&rev='+rev);
  if(epoch===serial&&game?.revision===rev&&selected===id){moves=reply;draw();}
}catch(e){message(e.message);}};
$('create').onclick=action(async()=>{if(busy)return;busy=true;try{enter(await request('/api/rooms','POST',{variant:$('variant').value}));}finally{busy=false;}});
$('refresh').onclick=action(refresh);
$('leave').onclick=action(async()=>{if(!game?.winner&&game?.joined&&!confirm('退出将结束这盘棋。确定退出？'))return;await request(endpoint()+'/leave','POST',{});clearSeat();});
$('invite').onclick=action(async()=>{const url=location.origin+'/?room='+seat.id;$('inviteText').textContent=url;if(navigator.clipboard)await navigator.clipboard.writeText(url);});
let worker=null,lastCandidate=null,round=0;
function stop(){worker?.terminate();worker=null;$('train').textContent='开始贡献算力';$('trainVariant').disabled=false;}
$('train').onclick=action(async()=>{
  if(worker){stop();$('progress').textContent='已停止';return;}
  const variant=$('trainVariant').value;$('trainVariant').disabled=true;
  const w=new Worker('/arena-worker.js',{type:'module'});worker=w;$('train').textContent='停止训练';round=0;
  w.onerror=e=>{stop();$('progress').textContent=e.message||'训练线程中止';};
  let champion;
  async function next(){
    if(worker!==w)return;
    try{
      const latest=await request('/api/champion?variant='+variant);
      if(worker!==w)return;
      if(champion?.generation!==latest.generation)round=0;
      champion=latest;
    }catch(e){
      if(worker!==w)return;
      if(!champion){stop();$('progress').textContent=e.message;return;}
    }
    round++;
    $('progress').textContent='第 '+round+' 轮 · 冠军第 '+champion.generation+' 代 · 准备换边擂台';
    w.postMessage({champion,variant,round,seed:crypto.getRandomValues(new Uint32Array(1))[0]});
  }
  w.onmessage=async({data})=>{
    if(worker!==w)return;
    if(data.progress){$('progress').textContent='第 '+round+' 轮 · 已完成 '+data.progress+' / 64 局';return;}
    if(data.error){stop();$('progress').textContent=data.error;return;}
    if(data.candidate){lastCandidate=data.candidate;$('download').hidden=false;try{await request('/api/candidates','POST',lastCandidate);message('候选参数已送达作者收件箱');}catch(e){message(e.message+'，可保存候选参数');}}
    next();
  };
  await next();
});
$('download').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(lastCandidate)],{type:'application/json'}));a.download='hex-candidate.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);};
const invited=new URLSearchParams(location.search).get('room');
if(seat)enter(seat);else{if(invited&&/^[a-f0-9]{10}$/.test(invited)){$('foyer').prepend(button('加入受邀房间 '+invited,async()=>enter(await request('/api/rooms/'+invited+'/join','POST',{}))));}void refresh().catch(e=>message(e.message));}
setInterval(()=>{if(!seat&&!document.hidden)void refresh().catch(()=>{});},20000);
