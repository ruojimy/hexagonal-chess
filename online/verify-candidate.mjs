import {readFileSync} from 'node:fs';
import {randomInt} from 'node:crypto';
import {createEvolutionModel,runParameterTuningChunk,calibrateTuningArenaResult} from '../src/ai.js';
const c=JSON.parse(readFileSync(process.argv[2],'utf8')),model=createEvolutionModel();
if(!['classic','dark-reveal'].includes(c.variant))throw Error('未知规则');
if(c.variant==='classic')model.champion=JSON.parse(readFileSync(new URL('./champion.json',import.meta.url)));
if(c.generation!==model.champion.generation)throw Error('基准代数不同');
model.weights=model.champion.weights;model.tuning.generation=c.generation;
const seed=randomInt(0,2**32);
const opts={variant:c.variant,games:64,seed,openingSeedBase:seed,maxPlies:72};
const candidate=runParameterTuningChunk(model,{...opts,candidateWeights:c.weights}).result;
const baseline=runParameterTuningChunk(model,{...opts,candidateWeights:model.weights}).result;
const result=calibrateTuningArenaResult(candidate,baseline);
console.log(JSON.stringify({id:c.id,seed,generation:c.generation,accepted:result.accepted,calibration:result.calibration},null,2));

