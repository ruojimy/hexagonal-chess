import {chooseTableEngineMove} from '/src/tableEngine.js';
self.onmessage=({data:{state,weights}})=>{try{
  const chosen=chooseTableEngineMove(state,{weights,timeMs:2400,nodeBudget:30000,maxDepth:4,qDepth:3,qBranchLimit:14,rootSearchLimit:28,searchBranchLimit:18,rootStaticLimit:24,rootStaticTimeMs:900});
  if(!chosen)throw Error('没有合法走法');
  postMessage({pieceId:chosen.piece.id,to:chosen.move.to});
}catch(e){postMessage({error:e.message});}};

