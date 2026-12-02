import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {manualScene,pixelLedger,renderImage,pixelAverage,sceneDumps,sceneLoads,validateScene,sceneFromSfm} from '../dist/render-scene.js';
const close=(a,b,t=1e-10)=>{a=Array.isArray(a)||ArrayBuffer.isView(a)?Array.from(a).flat(Infinity):[a];b=Array.isArray(b)||ArrayBuffer.isView(b)?Array.from(b).flat(Infinity):[b];assert.equal(a.length,b.length);a.forEach((v,i)=>assert.ok(Math.abs(v-b[i])<t,`${v} != ${b[i]}`));};
test('manual 3D scene, neighbor, RGB encoding and camera motion match independent numbers',()=>{
  const s=manualScene();close(pixelLedger(s,[4,3]).color_linear,[.75,.25,.5]);close(pixelLedger(s,[4,3]).color_srgb,[.8808250210902997,.5370987304831942,.7353569830524495]);
  const a=.5*Math.exp(-.5);close(pixelLedger(s,[5,3]).color_linear,[a+(1-a)**2,(1-a)**2,1-a]);
  s.camera.center[0]=.5;const r=pixelLedger(s,[4,3]);close(r.layers.map(l=>l.center_px),[[3,3],[10/3,3]]);close(r.color_linear,[.7212169460311526,.4173610314930316,.696144085461879]);
});
test('order swaps actual RGB; center outside frame still contributes; clipped centers do not',()=>{
  const s=manualScene();s.splats[0].center[2]=7;close(pixelLedger(s,[4,3]).color_linear,[.5,.25,.75]);
  s.splats=s.splats.slice(0,1);s.splats[0].center=[-2.5,0,4];assert.ok(pixelLedger(s,[0,3]).layers[0].alpha>0);
  s.splats[0].center[2]=.01;const r=pixelLedger(s,[0,3]);close(r.color_linear,[1,1,1]);assert.equal(r.clipped.length,1);
});
test('complete area averaging and compensated Gaussian filter differ from center sampling',()=>{
  const s=manualScene(),image=renderImage(s,'box',16),i=(3*9+4)*3;close(image.linear.slice(i,i+3),pixelAverage(s,[4,3],16));
  close(renderImage(s,'gaussian').linear.slice(i,i+3),[.7514792899408285,.28994082840236685,.5384615384615384]);
  assert.throws(()=>renderImage(s,'box',0));assert.throws(()=>pixelLedger(s,[4,3],'box'));
});
test('portable scene roundtrip preserves image, validates units and normalizes without mutation',()=>{
  const s=manualScene();s.splats[0].rotation_wxyz=[2,0,0,0];const restored=sceneLoads(sceneDumps(s));close(renderImage(restored).linear,renderImage(s).linear);assert.equal(s.splats[0].rotation_wxyz[0],2);
  for(const value of [-.1,1.1,NaN]){const bad=structuredClone(s);bad.splats[0].opacity=value;assert.throws(()=>validateScene(bad));}
  s.color_space='srgb';assert.throws(()=>validateScene(s));
});
test('SH is evaluated in world camera-to-splat direction and explicitly clipped',()=>{
  const s=manualScene();s.splats=s.splats.slice(0,1);s.splats[0].opacity=1;s.splats[0].sh_coefficients=[[0,0,0],[0,0,0],[.5,0,0],[0,0,0]];close(pixelLedger(s,[4,3]).color_linear,[.5+.5*Math.sqrt(3/(4*Math.PI)),.5,.5]);
  s.splats[0].sh_coefficients[0][0]=100;const r=pixelLedger(s,[4,3]);assert.ok(r.layers[0].raw_color_linear[0]>1);assert.equal(r.color_linear[0],1);
});
test('real SfM handoff retains world positions, pose and half-pixel resize',()=>{
  const source=JSON.parse(fs.readFileSync(new URL('../dist/data/sfm-example/scene.json',import.meta.url),'utf8')),s=sceneFromSfm(source,{width:96,maxPoints:256});assert.deepEqual(s.image_size_px,[96,64]);assert.equal(s.splats.length,256);close(s.camera.intrinsics.slice(2),[47.5,31.5]);assert.deepEqual(s.camera.center,source.views[0].camera_to_world.C);
  for(const p of s.splats)assert.deepEqual(p.center,source.points.find(q=>String(q.id)===p.id).xyz);
  assert.deepEqual(sceneFromSfm(source,{width:100}).image_size_px,[100,67]);
  assert.ok(Array.from(renderImage(s).linear).every(Number.isFinite));source.cameras[0].distortion.k1=.1;assert.throws(()=>sceneFromSfm(source));
});
test('empty scene roundtrips and renders only its background',()=>{
  const s=manualScene();s.splats=[];const restored=sceneLoads(sceneDumps(s));assert.deepEqual(pixelLedger(restored,[4,3]).layers,[]);assert.ok(Array.from(renderImage(restored).linear).every(x=>x===1));
});
