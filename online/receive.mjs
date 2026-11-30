import {readFile,writeFile,mkdir,rename} from 'node:fs/promises';
import {join} from 'node:path';
import {homedir} from 'node:os';
const privateDir=process.env.HEX_OWNER_DIR||join(process.env.LOCALAPPDATA||homedir(),'HexChessOnline');
const key=(await readFile(join(privateDir,'publisher.key'),'utf8')).trim();
const headers={Authorization:'Bearer '+key,'Content-Type':'application/json'};
const endpoint='https://47.119.190.111/api/owner/inbox';
const response=await fetch(endpoint,{headers,redirect:'error'});
if(!response.ok)throw Error('收取失败 '+response.status);
const rows=await response.json(), dir=join(privateDir,'candidates');await mkdir(dir,{recursive:true});
for(let i=0;i<rows.length;i+=64){
  const batch=rows.slice(i,i+64);
  for(const c of batch){
    if(!/^[0-9a-f]{64}$/.test(c.id))throw Error('候选标识无效');
    const file=join(dir,c.id+'.json'),tmp=file+'.'+process.pid+'.tmp';
    await writeFile(tmp,JSON.stringify(c,null,2),{mode:0o600});await rename(tmp,file);
  }
  const ack=await fetch(endpoint,{method:'POST',headers,redirect:'error',body:JSON.stringify({received:batch.map(c=>c.id)})});if(!ack.ok)throw Error('归档成功，回执待重试 '+ack.status);
}
console.log('已收取 '+rows.length+' 组候选参数 · '+dir);

