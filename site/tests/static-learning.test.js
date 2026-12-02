import test from 'node:test';
import assert from 'node:assert/strict';
import * as m from '../dist/static-learning-math.js';
import {flatSceneImage,flatSceneLoads,flatSceneDumps} from '../dist/render-foundations.js';
const close=(a,b,t=1e-9)=>assert.ok(Math.abs(a-b)<t,`${a} != ${b}`);
test('flat reverse pass agrees with reference renderer and central perturbations',()=>{
  const target=m.flatTarget(8),scene=m.flatInitial(target,8,8,2,'random'),r=m.flatLossGradient(scene,target),ref=flatSceneImage(scene).flat(2);r.image.forEach((v,i)=>close(v,ref[i],2e-14));
  for(let i=0;i<2;i++)for(const [name,count] of [['center_px',2],['scales_px',2],['color_linear',3],['opacity',1]])for(let k=0;k<count;k++){const a=structuredClone(scene),b=structuredClone(scene),e=1e-5;let g;if(name==='opacity'){a.layers[i][name]+=e;b.layers[i][name]-=e;g=r.gradients[i][name];}else{a.layers[i][name][k]+=e;b.layers[i][name][k]-=e;g=r.gradients[i][name][k];}close(g,(m.flatLossGradient(a,target).loss-m.flatLossGradient(b,target).loss)/(2*e),2e-9);}
});
test('a real sequence reduces the image error and a saved scene reproduces pixels',()=>{
  const target=m.flatTarget(),start=m.flatInitial(target),before=m.flatLossGradient(start,target).loss;let scene=start;for(let i=0;i<60;i++)scene=m.flatStep(scene,target);assert.ok(m.flatLossGradient(scene,target).loss<before*.75);assert.deepEqual(flatSceneImage(flatSceneLoads(flatSceneDumps(scene))),flatSceneImage(scene));
});
test('one-view scale ambiguity is removed by a second camera',()=>{const r=m.parameterLoss({ray_scale:1.6});assert.ok(r.per_camera[0]<1e-28);assert.ok(r.per_camera[1]>1e-5);});
test('Adam trace agrees with numeric Python fixture and exact JSON resume',()=>{
  const r=m.adamStep({parameter:1,m:0,v:0,step:0},.2,.1,.9,.99);close(r.parameter,.9000000049999998,1e-14);close(r.m,.02,1e-14);close(r.v,.0004,1e-14);
  const c=m.adamCheckpoint(),full=m.continueAdam(c,30).checkpoint,half=m.continueAdam(c,12).checkpoint,continued=m.continueAdam(JSON.parse(JSON.stringify(half)),18).checkpoint;assert.deepEqual(continued,full);const broken=structuredClone(half);broken.state.m=broken.state.v=0;assert.ok(Math.abs(m.continueAdam(broken,18).checkpoint.state.parameter-full.state.parameter)>.001);
});
