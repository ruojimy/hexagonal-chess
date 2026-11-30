import http from 'node:http';
import { randomBytes, createHash } from 'node:crypto';
import { readFileSync, existsSync, mkdirSync, writeFileSync, renameSync, createReadStream, statSync } from 'node:fs';
import { join, extname, dirname } from 'node:path';
import { networkInterfaces } from 'node:os';
import { fileURLToPath } from 'node:url';
import { createInitialState, createDarkRevealState, VARIANTS, getLegalMoves, getPieceById, applyMoveToState, promotePawn } from '../src/game.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const data = process.env.HEX_DATA || join(root, 'online-data');
const rooms = new Map();
const quotas = new Map();
const stamp = () => Date.now();
const token = () => randomBytes(24).toString('base64url');
const champion = JSON.parse(readFileSync(join(root, 'online/champion.json')));
const candidatesFile = join(data, 'candidates.json');
const candidates = existsSync(candidatesFile) ? JSON.parse(readFileSync(candidatesFile)) : [];
const fail = (code, message) => { throw Object.assign(new Error(message), {code}); };
const classic = VARIANTS.classic;
const dark = VARIANTS.darkReveal;
const base = variant => variant === classic ? champion : darkBase;
import { createEvolutionModel } from '../src/ai.js';
const darkBase = createEvolutionModel().champion;
const known = new Map(Object.entries({
  '/':'online/lobby.html', '/lobby.js':'online/lobby.js','/lobby.css':'online/lobby.css',
  '/solo':'online/solo.html','/arena-worker.js':'online/arena-worker.js','/solo-worker.js':'online/solo-worker.js',
  '/az-worker.js':'online/az-worker.js','/az-weights.bin':'online/az-weights.bin','/az-layout.json':'online/az-layout.json','/tf.min.js':'online/tf.min.js',
  '/hexchess-host.zip':'online/hexchess-host.zip'
}));
for (const file of ['game.js','app.js','styles.css','ai.js','tableEngine.js','nnueLeafNet.js','linearLeafFeatures.js','evolution-worker.js']) known.set('/src/'+file,'src/'+file);
const mime = {'.html':'text/html; charset=utf-8','.css':'text/css','.js':'text/javascript','.json':'application/json','.bin':'application/octet-stream','.zip':'application/zip'};
function limit(key, max, ms) {
  const now = stamp();
  let entry = quotas.get(key);
  if (!entry || entry.until <= now) {
    if (!entry && quotas.size >= 8192) fail(429,'请求繁忙，请稍后再试');
    entry = {count:0, until:now+ms}; quotas.set(key,entry);
  }
  if (++entry.count > max) fail(429,'操作频繁，请稍后再试');
}
function send(res,status,obj) {
  if (res.destroyed || res.writableEnded) return;
  res.writeHead(status,{'Content-Type':'application/json; charset=utf-8','Cache-Control':'no-store'}); res.end(JSON.stringify(obj));
}
async function body(req) {
  if (req.headers['content-type']?.split(';')[0] !== 'application/json') fail(415,'需要 JSON');
  const chunks=[];let size=0;
  for await (const chunk of req) {
    if ((size+=chunk.length)>8192) fail(413,'数据过大');
    chunks.push(chunk);
  }
  try { const obj=JSON.parse(Buffer.concat(chunks)); if (obj && typeof obj==='object' && !Array.isArray(obj)) return obj; } catch {}
  fail(400,'无效数据');
}
function publicRoom(room) {return {id:room.id,variant:room.state.variant,joined:!!room.green,revision:room.revision};}
function view(room,side) {
  const state=room.state;
  return {...publicRoom(room),side,turn:state.turn,status:state.status,winner:state.winner,promotion:!!state.pendingPromotion,
    pieces:state.pieces.map(p=>({id:p.id,c:p.c,r:p.r,side:p.side,type:p.hidden?null:p.type,face:p.hidden?p.moveType:null})),
    captured:state.captured.map(p=>({side:p.side,type:p.hiddenAtCapture && p.capturedBy!==side?null:p.type})),
    last:room.last,ply:state.moveLog.length};
}
function notify(room) {
  room.revision++;room.updated=stamp();
  for(const finish of [...room.watch.values()]) finish();
}
function acceptCandidate(b,ip) {
  if (![classic,dark].includes(b.variant)) fail(400,'未知变体');
  const parent=base(b.variant);
  if (b.generation!==parent.generation) fail(409,'基准代数已更新');
  const keys=Object.keys(parent.weights).sort();
  if (!b.weights || Object.keys(b.weights).length!==keys.length || !keys.every(k=>Number.isFinite(b.weights[k]) && Math.abs(b.weights[k])<=10000)) fail(400,'参数格式错误');
  if (!Number.isInteger(b.seed)||b.seed<0||b.seed>4294967295||b.games!==64|| ![b.score,b.redScore,b.greenScore].every(s=>Number.isFinite(s)&&s>=0.58&&s<=1)) fail(400,'擂台成绩无效');
  if(keys.every(k=>b.weights[k]===parent.weights[k])) fail(400,'参数与冠军相同');
  const weights=Object.fromEntries(keys.map(k=>[k,b.weights[k]]));
  const id=createHash('sha256').update(JSON.stringify([b.variant,b.generation,weights])).digest('hex');
  if(candidates.some(c=>c.id===id)) return {id};
  limit('candidate:'+ip,8,3600000);
  if(candidates.length>=512) fail(503,'候选箱已满，请保存参数后重试');
  const record={id,received:new Date().toISOString(),variant:b.variant,generation:b.generation,seed:b.seed,games:b.games,score:b.score,redScore:b.redScore,greenScore:b.greenScore,weights};
  mkdirSync(data,{recursive:true});
  writeFileSync(candidatesFile+'.tmp',JSON.stringify([...candidates,record]),{mode:0o600});
  renameSync(candidatesFile+'.tmp',candidatesFile);candidates.push(record);return {id};
}
const server=http.createServer(async(req,res)=>{
  try {
    res.setHeader('X-Content-Type-Options','nosniff');
    res.setHeader('Referrer-Policy','no-referrer');
    const u=new URL(req.url,'http://localhost');
    const path=u.pathname;
    if((req.method==='GET'||req.method==='HEAD')&&known.has(path)){
      const file=join(root,known.get(path));
      if(path==='/hexchess-host.zip'&&!existsSync(file)){res.writeHead(302,{Location:'https://47.119.190.111/hexchess-host.zip'});res.end();return;}
      if(!existsSync(file)) fail(404,'文件不存在');
      const size=statSync(file).size;
      res.writeHead(200,{'Content-Type':mime[extname(file)],'Content-Length':size,'Cache-Control':path==='/'||path==='/solo'?'no-cache':'public,max-age=600'});
      if(req.method==='HEAD') res.end();else createReadStream(file).on('error',()=>res.destroy()).pipe(res);return;
    }
    const ip=process.env.HEX_TRUST_LOCAL_PROXY==='1' && req.socket.remoteAddress==='127.0.0.1' ? String(req.headers['x-real-ip']||'local') : req.socket.remoteAddress;
    limit('request:'+ip,360,60000);
    if(req.method==='GET'&&path==='/health') return send(res,200,{ok:true,rooms:rooms.size});
    if(req.method==='GET'&&path==='/api/champion') return send(res,200,base(u.searchParams.get('variant')===dark?dark:classic));
    if(req.method==='GET'&&path==='/api/rooms') return send(res,200,[...rooms.values()].filter(r=>!r.green&&!r.state.winner).map(publicRoom));
    if(req.method==='POST' && req.headers.origin && new URL(req.headers.origin).host!==req.headers.host) fail(403,'来源不符');
    if(path==='/api/owner/inbox'){
      const digest=createHash('sha256').update(String(req.headers.authorization||'').replace(/^Bearer /,'')).digest('hex');
      if(!process.env.HEX_OWNER_SHA256 || digest!==process.env.HEX_OWNER_SHA256) fail(403,'需要作者凭证');
      if(req.method==='GET')return send(res,200,candidates);
      if(req.method==='POST'){
        const b=await body(req);
        if(!Array.isArray(b.received)||b.received.length>64)fail(400,'无效回执');
        const ids=new Set(b.received),remain=candidates.filter(c=>!ids.has(c.id));
        if(remain.length!==candidates.length){writeFileSync(candidatesFile+'.tmp',JSON.stringify(remain),{mode:0o600});renameSync(candidatesFile+'.tmp',candidatesFile);candidates.splice(0,candidates.length,...remain);}
        return send(res,200,{ok:true});
      }
    }
    if(req.method==='POST'&&path==='/api/candidates') return send(res,201,acceptCandidate(await body(req),ip));
    if(req.method==='POST'&&path==='/api/rooms'){
      const b=await body(req); if(![classic,dark].includes(b.variant)) fail(400,'未知变体');
      limit('create:'+ip,12,600000);if(rooms.size>=64) fail(503,'大厅已满');
      const id=randomBytes(5).toString('hex'),room={id,red:token(),green:null,state:b.variant===dark?createDarkRevealState():createInitialState(),revision:0,updated:stamp(),watch:new Map(),last:null};
      rooms.set(id,room);return send(res,201,{id,key:room.red,side:'red'});
    }
    const m=path.match(/^\/api\/rooms\/([a-f0-9]{10})(?:\/(join|moves|play|leave))?$/);
    const room=m&&rooms.get(m[1]);if(!room) fail(404,'房间已关闭或不存在');
    const action=m[2];const b=req.method==='POST'?await body(req):{};
    if(rooms.get(room.id)!==room) fail(404,'房间已关闭');
    if(req.method==='POST'&&action==='join'){
      if(room.green||room.state.winner) fail(409,'房间已满或已结束');
      room.green=token();notify(room);return send(res,200,{id:room.id,key:room.green,side:'green'});
    }
    const key=req.headers.authorization?.slice(7);
    const side=key && (key===room.red?'red':key===room.green?'green':null);
    if(!side) fail(403,'座位凭证无效');
    if(req.method==='GET'&&!action){
      if(u.searchParams.get('since')!==String(room.revision)) return send(res,200,view(room,side));
      room.watch.get(side)?.();
      const finish=()=>{clearTimeout(timer);room.watch.delete(side);res.off('close',finish);
        if(room.revision===Number(u.searchParams.get('since'))) {if(!res.destroyed) {res.writeHead(204);res.end();}} else send(res,200,view(room,side));};
      const timer=setTimeout(finish,22000);room.watch.set(side,finish);res.on('close',finish);return;
    }
    if(req.method==='POST'&&action==='leave'){
      if(!room.state.winner){room.state.winner=side==='red'?'green':'red';room.state.status=room.green?'对方离开，棋局结束':'房间已关闭';notify(room);}
      if(!room.green)rooms.delete(room.id);return send(res,200,{ok:true});
    }
    const state=room.state;
    if(!room.green||state.winner||state.turn!==side) fail(409,'当前无法行棋');
    if(req.method==='GET'&&action==='moves'){
      if(Number(u.searchParams.get('rev'))!==room.revision) fail(409,'局面已更新');
      const p=getPieceById(state.pieces,u.searchParams.get('piece'));
      if(!p||p.side!==side||state.pendingPromotion) fail(400,'请选择己方棋子');
      return send(res,200,getLegalMoves(p,state).map((move,i)=>({i,to:move.to,rook:move.castle?getPieceById(state.pieces,move.rookId)?.id:null})));
    }
    if(req.method!=='POST'||action!=='play') fail(404,'未知操作');
    if(b.rev!==room.revision) fail(409,'局面已更新');
    if(state.pendingPromotion){
      if(!['red','green'].includes(b.side)||!['queen','rook','bishop','knight','advisor',...(side===b.side?[]:['pawn'])].includes(b.type)) fail(400,'无效升变');
      room.state=promotePawn(state,{side:b.side,type:b.type});
    }else{
      const p=getPieceById(state.pieces,b.piece);
      const move=p?.side===side&&Number.isInteger(b.i)&&getLegalMoves(p,state)[b.i];
      if(!move) fail(400,'非法走法');
      room.state=applyMoveToState(state,p,move);room.last={from:move.from,to:move.to};
    }
    if(room.state.moveLog.length>=1600&&!room.state.winner){room.state.winner='draw';room.state.status='达到联机步数上限，和棋';}
    notify(room);return send(res,200,view(room,side));
  }catch(e){send(res,Number.isInteger(e.code)?e.code:500,{error:Number.isInteger(e.code)?e.message:'服务暂时不可用'});}
});
setInterval(()=>{const now=stamp();for(const r of rooms.values()){const ttl=r.state.winner?600000:r.green?7200000:900000;if(now-r.updated>ttl){rooms.delete(r.id); for(const f of [...r.watch.values()]) f();}}for(const [key,v] of quotas) if(now>=v.until) quotas.delete(key);},30000).unref();
server.maxConnections=300;
server.listen(Number(process.env.HEX_PORT||5186),process.env.HEX_HOST||'::',()=>{
  const port=server.address().port;console.log('Hex chess online http://localhost:'+port);
  if(!process.env.HEX_HOST)for(const iface of Object.values(networkInterfaces()).flat()){
    if(iface.internal||iface.address.startsWith('fe80:'))continue;
    console.log('http://'+(iface.family==='IPv6'?'['+iface.address+']':iface.address)+':'+port+'/');
  }
});

