import test from 'node:test';
import assert from 'node:assert/strict';
import {lossTrace,densityScene,densityChange,densityProfile,screenGradientStats,rasterScene,rasterImage,rasterComparison,backwardLayers,directionalFit} from '../dist/static-training-lab-math.js';
const close=(a,b,tol=1e-9)=>assert.ok(Math.abs(a-b)<tol,`${a} != ${b}`);
test('weighted SSIM analytic derivatives match independent finite differences',()=>{
 const a=[.2,.55,.7],b=[.1,.5,.9],w=[1,2,1],r=lossTrace(a,b,w);
 for(let i=0;i<3;i++){const p=[...a],m=[...a];p[i]+=1e-6;m[i]-=1e-6;close(r.ssim_gradient[i],(lossTrace(p,b,w).ssim-lossTrace(m,b,w).ssim)/2e-6);}
 close(lossTrace(b,b).ssim,1);assert.throws(()=>lossTrace(a,b,[0,0,0]));
});
test('density mutation keeps survivor optimizer rows and changes optical influence',()=>{
 const original=densityScene(),split=densityChange(original,'split');assert.deepEqual(split[0],original[1]);assert.deepEqual(split.slice(2).map(x=>[x.m,x.v]),[[0,0],[0,0]]);assert.equal(original.length,3);
 close(densityProfile(densityChange(original.slice(0,1),'clone'),[0])[0],.84);close(densityProfile(original.slice(0,1),[0])[0],.6);
 assert.ok(screenGradientStats(original).mean_magnitude.every(v=>v>=0));
 const reset=densityChange(original,'reset');assert.deepEqual(reset[2],original[2]);assert.deepEqual([reset[0].opacity,reset[0].m,reset[0].v],[.01,0,0]);
});
test('alpha backward accounts for the complete suffix',()=>{
 const r=backwardLayers([[1,0,0],[0,0,1]],[.5,.5],[1,1,1]);assert.deepEqual(r.color,[.75,.25,.5]);assert.deepEqual(r.alpha_derivatives,[[.5,-.5,-1],[-.5,-.5,0]]);
});
test('tile size alone preserves pixels and finite-difference gradients',()=>{
 const scene=rasterScene(),truth=structuredClone(scene);truth[0].x+=.7;const target=rasterImage(truth).image;
 const r=rasterImage(scene,{target,tileSize:32}),tile=rasterImage(scene,{target,tileSize:4});assert.deepEqual(r.image,tile.image);close(r.center_gradient,tile.center_gradient,1e-12);
 const loss=s=>Array.from(rasterImage(s).image,(v,i)=>(v-target[i])**2).reduce((a,b)=>a+b,0)/target.length,p=structuredClone(scene),m=structuredClone(scene);p[0].x+=1e-5;m[0].x-=1e-5;close(r.center_gradient,(loss(p)-loss(m))/2e-5,1e-10);
 const comparison=rasterComparison();assert.ok(comparison.fast.evaluations<comparison.exact.evaluations);assert.ok(comparison.max_error<.01);
});
test('directional fitting actually lowers training loss while held-out data stay separate',()=>{
 const r=directionalFit();assert.ok(r.history.at(-1).train<r.history[0].train*.2);assert.equal(r.train.length,12);assert.equal(r.held.length,72);assert.equal(r.coefficients.length,4);
 const sparse=directionalFit({degree:3,coverage:'equator',steps:200});assert.ok(sparse.history.at(-1).held>sparse.history.at(-1).train);
});
