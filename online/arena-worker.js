import {createEvolutionModel,runParameterTuningChunk} from '/src/ai.js';
self.onmessage=({data:{champion,variant,seed,round}})=>{
  try{
    const model=createEvolutionModel();Object.assign(model,{champion,weights:champion.weights});model.tuning.generation=champion.generation;
    const cycle=(Math.max(1,round)-1)%12;
    const mutationProfile={phase:cycle<3?'explore':'anneal',campaignRound:round,stepScale:0.6*Math.pow(0.84,cycle)};
    const {result:r}=runParameterTuningChunk(model,{variant,seed,mutationProfile,games:64,maxPlies:72,onProgress:p=>self.postMessage({progress:p.played})});
    self.postMessage({candidate:r.accepted?{variant,generation:champion.generation,seed,games:r.games,score:r.score,redScore:r.redScore,greenScore:r.greenScore,weights:r.candidateWeights}:null});
  }catch(e){self.postMessage({error:String(e.message)});}
};
