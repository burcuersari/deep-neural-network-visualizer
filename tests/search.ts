import { initLayers, forward, backward, applyUpdate, evaluate, isFiniteDeep } from '../src/engine.ts';
import type { DenseLayer } from '../src/engine.ts';
const XOR = [{x:[0,0],y:[0]},{x:[0,1],y:[1]},{x:[1,0],y:[1]},{x:[1,1],y:[0]}];
const arch = (hb:number): DenseLayer[] => [
 {id:'L1',name:'Layer 1',kind:'hidden',inputDim:2,outputDim:4,activation:'relu',initialization:'he',biasInit:hb,weights:[],biases:[]},
 {id:'L2',name:'Layer 2',kind:'output',inputDim:4,outputDim:1,activation:'sigmoid',initialization:'xavier',biasInit:0,weights:[],biases:[]}];
const round = (L:DenseLayer[]) => L.map(l=>({...l,weights:l.weights.map(r=>r.map(v=>Math.round(v*1000)/1000)),biases:l.biases.map(v=>Math.round(v*1000)/1000)}));
function train(L:DenseLayer[], eta:number, maxEp:number, stopDead=false){
  for(let ep=1;ep<=maxEp;ep++){ for(let s=0;s<4;s++){ const c=forward(L,XOR[s].x); const g=backward(L,c,XOR[s].y,'mse'); L=applyUpdate(L,g,eta); if(!isFiniteDeep(L.map(l=>l.weights))) return {ep,div:true};
     if(stopDead){const e=evaluate(L,XOR,'mse'); if(e.dead[0].some(Boolean)) return {ep,dead:e.dead[0].filter(Boolean).length,step:(ep-1)*4+s+1,loss:e.loss};} }
    if(!stopDead){const e=evaluate(L,XOR,'mse'); if(e.loss<0.01) return {ep,loss:e.loss};} }
  return {ep:-1};
}
const mode=process.argv[2];
for(let seed=1;seed<400;seed++){
  if(mode==='xor'){ const L=round(initLayers(arch(0.1),seed)); const e0=evaluate(L,XOR,'mse'); if(e0.dead[0].some(Boolean)) continue; const r=train(L,0.5,4000); if(r.ep>150&&r.ep<400) console.log(seed,JSON.stringify(r),JSON.stringify(L.map(l=>[l.weights,l.biases])));}
  else { const L=round(initLayers(arch(0),seed)); const e0=evaluate(L,XOR,'mse'); if(e0.dead[0].some(Boolean)) continue; const r:any=train(L,3.5,200,true); if(r.dead===1&&r.ep>=5&&r.ep<=60) console.log(seed,JSON.stringify(r),JSON.stringify(L.map(l=>[l.weights,l.biases])));}
}
