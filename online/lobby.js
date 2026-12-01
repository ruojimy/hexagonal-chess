import {PIECES,SIDES,tileTone} from '/src/game.js?v=rooms-1.3';
import {pieceTokenSvg,capturedIconSvg} from '/src/pieceIcons.js';
const $=id=>document.getElementById(id);
const label=v=>v==='classic'?'经典':'揭棋';
let seat=JSON.parse(sessionStorage.getItem('hex-seat')||'null'), game=null, selected=null, moves=[], busy=false, serial=0;
const message=s=>{$('notice').textContent=s;};
let clockStamp=0;
function timeText(seconds){
  const s=Math.max(0,Math.ceil(seconds));
  return Math.floor(s/60)+':'+String(s%60).padStart(2,'0');
}
function paintClocks(){
  if(!game?.clock||!seat)return;
  for(const side of ['red','green']){
    const active=game.clock.active===side;
    const ms=game.clock[side]-(active?performance.now()-clockStamp:0);
    const face=$(side+'Time');face.textContent=timeText(ms/1000);
    face.parentElement.classList.toggle('running',active);
    face.parentElement.classList.toggle('low',active&&ms<=30000);
  }
}
setInterval(()=>{if(game?.clock?.active&&!document.hidden)paintClocks();},250);
document.addEventListener('visibilitychange',async()=>{
  if(document.hidden||!seat||!game?.clock?.active)return;
  const epoch=serial,revision=game.revision;
  try{const next=await request(endpoint());if(epoch!==serial)return;
    if(game?.revision===revision&&next.revision===revision){game.clock=next.clock;clockStamp=performance.now();paintClocks();}
    else apply(next);
  }catch{}
});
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
  for(const r of list){const d=document.createElement('div');d.className='roomrow';d.textContent=label(r.variant)+' · '+r.id+(r.hostSide==='green'?' · 加入执红先手':' · 加入执绿后手')+(r.seconds?' · 每方 '+timeText(r.seconds):' · 不限时');d.append(button('加入',()=>joinRoom(r.id)));$('list').append(d);}
  if(!list.length)$('list').textContent='暂时没有空房，你可以创建一间。';
}
async function watch(epoch){
  while(epoch===serial&&seat){try{
    const next=await request(endpoint()+(game?'?since='+game.revision:''));
    if(epoch!==serial)return;if(next){apply(next);}message('');
  }catch(e){if(epoch!==serial)return;if([403,404].includes(e.status)){clearSeat();message(e.message);return;}message('连接中断，正在重连…');await new Promise(r=>setTimeout(r,2500));}}
}
function apply(v){if(game&&v.revision<=game.revision)return; if($('resignDialog').open)$('resignDialog').close();game=v;clockStamp=performance.now();selected=null;moves=[];draw();}
async function joinRoom(id){enter(await request('/api/rooms/'+id+'/join','POST',{roomControls:1,drawOffers:true}));}
let resignSnapshot=null;
function askResign(){
  const dialog=$('resignDialog');
  resignSnapshot=game;
  dialog.showModal();
  $('cancelResign').focus();
}
$('cancelResign').onclick=()=>$('resignDialog').close();
$('confirmResign').onclick=action(async()=>{
  const dialog=$('resignDialog');
  if(!dialog.open)return;
  dialog.close();
  if(game===resignSnapshot&&seat?.id===game.id&&!game.winner&&!game.closed)await roomAction('resign',{});
});
async function roomAction(path,values){
  if(busy||!game)return;
  busy=true;const epoch=serial;
  try{
    const next=await request(endpoint()+'/'+path,'POST',{...values,rev:game.revision});
    if(epoch===serial)apply(next);
  }finally{busy=false;}
}
function drawRoomActions(g){
  const box=$('roomActions');box.replaceChildren();
  if(!g.round){box.textContent='房主服务更新至 1.3 后可在本房间调整先后手和重开。';return;}
  if(g.closed){box.textContent='对手已退出房间';return;}
  if(!g.joined){
    if(g.isHost)for(const [value,text] of [['red','执红先手'],['green','执绿后手'],['random','随机先后手']]){
      const control=button(text,()=>roomAction('seat',{hostSide:value}));
      control.disabled=value===g.side;box.append(control);
    }
    return;
  }
  if(!g.winner)box.append(button('认输',askResign));
  if(g.drawOffer){
    const respond=decision=>roomAction('draw',{decision});
    if(g.drawOffer.mine)box.append('已向对方提和',button('撤回提和',()=>respond('cancel')));
    else box.append('对方向你提和',button('同意和棋',()=>respond('accept')),button('拒绝提和',()=>respond('decline')));
    return;
  }
  if(!g.winner&&!g.rematch&&g.canDraw)box.append(button('提和',()=>roomAction('draw',{decision:'offer'})));
  if(!g.peerCanRematch){box.append('对手更新到 1.3 后，双方可在原房重开。');return;}
  const respond=decision=>roomAction('rematch',{decision});
  if(!g.rematch){
    for(const [text,swap] of [['原先后手重开',false],['换先后手重开',true]])
      box.append(button(text,()=>roomAction('rematch',{decision:'offer',swap})));
    return;
  }
  const order=g.rematch.swap?'交换先后手':'保持先后手';
  box.append(g.rematch.mine?'等待对方同意重开（'+order+'）':'对方申请重开（'+order+'）');
  if(g.rematch.mine)box.append(button('撤回',()=>respond('cancel')));
  else box.append(button('同意重开',()=>respond('accept')),button('拒绝',()=>respond('decline')));
}
function drawScore(g){
  const table=$('roomScore');
  table.hidden=!g.joined||!g.score;
  if(table.hidden)return;
  const {hostWins,guestWins,draws}=g.score;
  const body=table.tBodies[0];
  body.replaceChildren();
  for(const [name,mine,wins,losses] of [['房主',g.isHost,hostWins,guestWins],['客方',!g.isHost,guestWins,hostWins]]){
    const row=body.insertRow(),player=document.createElement('th');
    player.scope='row';player.textContent=name+(mine?'（你）':'（对手）');
    row.append(player);
    for(const value of [wins,draws,losses,wins+draws/2])row.insertCell().textContent=value;
  }
}
function draw(){
  const g=game;if(!g)return;
  $('roomname').textContent=label(g.variant)+' · '+g.id+(g.round?' · 第 '+g.round+' 局':'');
  drawRoomActions(g);
  drawScore(g);
  const active=g.joined&&!g.winner&&!g.closed;
  const turn=active?(g.turn===g.side?'轮到你行棋':'等待对手行棋'):g.joined?g.status:'等待对手加入';
  $('turnStrip').dataset.side=active?g.turn:'';
  $('turnText').textContent=active?SIDES[g.turn].name+'回合 · '+turn:turn;
  $('clocks').hidden=!g.clock;paintClocks();
  $('gameinfo').textContent='你执'+SIDES[g.side].short+' · '+(!g.joined?'等待对手加入':g.winner?g.status:g.status+' · '+(g.turn===g.side?'轮到你':'等待对手'));
  $('captureTray').innerHTML=g.captured.length
    ? g.captured.map(p=>capturedIconSvg(p.side,p.type)).join('')
    : '<span class="empty-token">暂无</span>';
  const cells=[];for(let c=1;c<=10;c++)for(let r=1;r<=10;r++){
    const x=41+(c-1)*46.5,y=38+(10-r)*53.69+(c%2?26.85:0),p=g.pieces.find(p=>p.c===c&&p.r===r);
    const legal=moves.some(m=>m.to.c===c&&m.to.r===r||(p&&m.rook===p.id));
    const points=Array.from({length:6},(_,i)=>[x+31*Math.cos(i*Math.PI/3),y+31*Math.sin(i*Math.PI/3)].join(',')).join(' ');
    const chosen = p && p.id === selected;
    const last=[g.last?.from,g.last?.to].some(s=>s?.c===c&&s.r===r);
    const tone = tileTone(c,r);
    cells.push(`<g class="cell-group" data-c="${c}" data-r="${r}">
      <polygon class="hex tone-${tone} ${chosen ? 'selected' : ''} ${legal ? 'legal' : ''}" points="${points}"/>
      ${last&&!chosen ? `<polygon class="last-move-mark" points="${points}"/>` : ''}
      ${chosen ? `<polygon class="selection-ring" points="${points}"/>` : ''}
      ${p ? pieceTokenSvg(p.side,p.type,x,y) : ''}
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
$('timeLimit').onchange=()=>{$('customTime').hidden=$('timeLimit').value!=='custom';};
$('create').onclick=action(async()=>{
  if(busy)return;
  let seconds=Number($('timeLimit').value);
  if($('timeLimit').value==='custom'){
    const m=$('customMinutes').valueAsNumber,s=$('customSeconds').valueAsNumber;
    seconds=m*60+s;
    if(!Number.isInteger(m)||!Number.isInteger(s)||m<0||s<0||s>59||seconds<1||seconds>7200)throw Error('请输入 1 秒至 120 分钟的每方总用时');
  }
  busy=true;try{enter(await request('/api/rooms','POST',{variant:$('variant').value,hostSide:$('hostSide').value,roomControls:1,drawOffers:true,seconds}));}finally{busy=false;}
});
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
if(seat)enter(seat);else{if(invited&&/^[a-f0-9]{10}$/.test(invited)){$('foyer').prepend(button('加入受邀房间 '+invited,()=>joinRoom(invited)));}void refresh().catch(e=>message(e.message));}
setInterval(()=>{if(!seat&&!document.hidden)void refresh().catch(()=>{});},20000);
