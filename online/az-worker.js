// Classic worker loads the self-hosted TensorFlow.js distribution on first use.
importScripts('/tf.min.js');
const engine=Promise.all([import('/src/game.js'),fetch('/az-layout.json').then(r=>r.json()),fetch('/az-weights.bin').then(r=>r.arrayBuffer())]).then(async([rules,layout,buffer])=>{
  await tf.ready();const tensors={};
  for(const [name,[offset,shape]] of Object.entries(layout.tensors)){
    const count=shape.reduce((a,b)=>a*b,1);tensors[name]=tf.tensor(new Float32Array(buffer,offset*4,count),shape);
  }return {rules,layout,tensors};
});
const kinds=['king','queen','rook','bishop','knight','advisor','pawn'];
function predict(state,layout,w){
  const input=new Float32Array(1800);
  for(let i=0;i<100;i++){input[i*18+16]=Number(state.turn==='red');input[i*18+17]=Math.min(1,(state.halfmoveClock||0)/60);}
  for(const p of state.pieces){const i=((p.r-1)*10+p.c-1)*18;input[i+(p.side==='red'?0:7)+kinds.indexOf(p.hidden?p.moveType:p.type)]=1;input[i+14]=+!!p.moved;input[i+15]=+!!p.generated;}
  return tf.tidy(()=>{
    const conv=(x,k)=>tf.add(tf.conv2d(x,w[k+'W'],1,'same'),w[k+'B']);
    let x=conv(tf.tensor4d(input,[1,10,10,18]),'stem').relu();
    for(let i=0;i<layout.blocks;i++){const residual=x;x=conv(conv(x,'b'+i+'_1').relu(),'b'+i+'_2').add(residual).relu();}
    const policy=conv(x,'policy').relu().transpose([0,3,1,2]).flatten().dataSync();
    const v=conv(x,'value').relu().transpose([0,3,1,2]).reshape([1,-1]);
    const value=v.matMul(w.fc1W).add(w.fc1B).relu().matMul(w.fc2W).add(w.fc2B).tanh().dataSync()[0];
    return {policy,value};
  });
}
const idx=p=>(p.r-1)*10+p.c-1;
function node(prior=1){return {n:0,sum:0,prior,children:null};}
self.onmessage=async({data:{state}})=>{try{
  const {rules,layout,tensors}=await engine,root=node();
  function search(n,s){
    let v;
    if(s.winner)v=s.winner==='draw'?0:s.winner===s.turn?1:-1;
    else if(!n.children){
      const result=predict(s,layout,tensors);v=result.value;const all=[];
      for(const p of s.pieces.filter(p=>p.side===s.turn))for(const move of rules.getLegalMoves(p,s))all.push({p,move,logit:result.policy[idx(move.from)*100+idx(move.to)]});
      const max=Math.max(...all.map(m=>m.logit));const probs=all.map(m=>Math.exp(m.logit-max));const sum=probs.reduce((a,b)=>a+b,0);
      n.children=all.map((m,i)=>({...m,child:node(probs[i]/sum)}));
    }else if(n.children.length){
      const score=a=>-a.child.sum/(a.child.n||1)+1.35*a.child.prior*Math.sqrt(n.n||1)/(1+a.child.n);
      const edge=n.children.reduce((a,b)=>score(a)>=score(b)?a:b);
      if(!edge.state){edge.state=rules.applyMoveToState(s,edge.p,edge.move);if(edge.state.pendingPromotion)edge.state=rules.promotePawn(edge.state,'queen');}
      v=-search(edge.child,edge.state);
    }else v=0;
    n.n++;n.sum+=v;return v;
  }
  for(let i=0;i<=12;i++)search(root,state);
  const best=root.children.reduce((a,b)=>a.child.n>b.child.n||a.child.n===b.child.n&&a.child.prior>=b.child.prior?a:b);
  postMessage({pieceId:best.p.id,to:best.move.to});
}catch(e){postMessage({error:e.message});}};

