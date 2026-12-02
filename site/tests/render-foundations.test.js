import test from 'node:test';
import assert from 'node:assert/strict';
import {gaussian1d,gaussianTrace,gaussianRadius,covariance2d,covarianceFromSamples,gaussian2d,gaussian2dTrace,
 compositeFrontToBack,FLAT_FORMAT,flatSceneLoads,flatSceneDumps,flatScenePixel,flatSceneImage,validateFlatScene} from '../dist/render-foundations.js';
import {linearToSrgb,srgbToLinear} from '../dist/camera-math.js';
const close=(a,b,tol=1e-12)=>{a=[a].flat(Infinity);b=[b].flat(Infinity);assert.equal(a.length,b.length);a.forEach((v,i)=>assert.ok(Math.abs(v-b[i])<tol,`${v} != ${b[i]}`));};

test('Gaussian operations, units and inverse logarithm match Python reference values',()=>{
  const t=gaussianTrace(4,2,2);close([t.delta,t.relative,t.squared,t.exponent,t.weight],[2,1,1,-.5,.6065306597126334]);
  close(gaussian1d([0,4,6],2,2),gaussian1d([0,400,600],200,200));
  close(2*gaussianRadius(.5,2),4.709640090061899);
  for(const w of [.01,.5,1])close(gaussian1d(3+gaussianRadius(w,2),3,2),w);
  for(const s of [0,-1,Infinity,NaN,true,'2'])assert.throws(()=>gaussian1d(0,0,s));
  for(const w of [0,-1,1.1,NaN])assert.throws(()=>gaussianRadius(w));
});
test('covariance and inverse reproduce both rotated data and the hand-computed pixel',()=>{
  close(covarianceFromSamples([[-2,-1],[-2,1],[2,-1],[2,1]]).covariance,[[4,0],[0,1]]);
  const c=covariance2d([2,1],45);close(c,[[2.5,1.5],[1.5,2.5]]);
  const t=gaussian2dTrace([2,0],[0,0],c);close(t.inverse,[[.625,-.375],[-.375,.625]]);
  close([t.determinant,t.squared,t.weight],[4,2.5,.2865047968601901]);
  close(gaussian2d([2,0],[0,0],c),t.weight);
  close(covariance2d([2,2],13),covariance2d([2,2],79));
  for(const bad of [[[1,2],[2,1]],[[1,1],[1,1]],[[1,0],[1,1]],[[0,0],[0,0]],[[1,0],[0,Infinity]]])assert.throws(()=>gaussian2d([1,0],[0,0],bad));
});
test('front-to-back uses visibility once and preserves opaque background weight',()=>{
  const x=compositeFrontToBack([[1,0,0],[0,0,1]],[.5,.25]);
  close(x.color_linear,[.875,.375,.5]);close(x.layers.map(l=>l.effective_weight),[.5,.125]);
  close([x.transmittance,x.weight_sum],[.375,1]);
  close(compositeFrontToBack([[0,0,1],[1,0,0]],[.25,.5]).color_linear,[.75,.375,.625]);
  close(compositeFrontToBack([],[],[.2,.3,.4]).color_linear,[.2,.3,.4]);
  close(compositeFrontToBack([[1,0,0],[0,0,1]],[1,1]).color_linear,[1,0,0]);
  close([linearToSrgb(.5),srgbToLinear(.5)],[.7353569830524495,.21404114048223255]);
  const white=compositeFrontToBack(Array.from({length:256},()=>[1,1,1]),Array.from({length:256},(_,i)=>(i*71%257)/257));
  close(linearToSrgb(white.color_linear),[1,1,1]);
  for(const [c,a] of [[[[1,0,0]],[1.01]],[[[1,0,0]],[]],[[[1,-.1,0]],[.5]],[[[1,0,0]],[[.5]]]])assert.throws(()=>compositeFrontToBack(c,a));
});
test('scene JSON round trip retains linear color, screen coordinates and layer order',()=>{
  const scene={format:FLAT_FORMAT,size_px:[5,4],background_linear:[1,1,1],layers:[
    {name:'Red',center_px:[2,1],scales_px:[2,1],angle_deg:45,color_linear:[1,0,0],opacity:.5},
    {name:'Blue',center_px:[2,1],scales_px:[1,2],angle_deg:0,color_linear:[0,0,1],opacity:.25}]};
  const restored=flatSceneLoads(flatSceneDumps(scene));assert.deepEqual(restored,scene);
  const image=flatSceneImage(restored);close(image[1][2],[.875,.375,.5]);close(image[0][3],flatScenePixel(scene,[3,0]).color_linear);
  restored.layers[0].center_px[0]=99;assert.equal(scene.layers[0].center_px[0],2);
  for(const [key,value] of [['format','gs-course-scene-v1'],['size_px',[4.5,4]],['background_linear',[2,0,0]]])assert.throws(()=>validateFlatScene({...scene,[key]:value}));
});
