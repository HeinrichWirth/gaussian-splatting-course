import test from 'node:test';
import assert from 'node:assert/strict';
import * as g from '../dist/render-geometry.js';

const close=(a,b,tol=1e-10)=>{
  if(Array.isArray(a)){assert.equal(a.length,b.length);a.forEach((x,i)=>close(x,b[i],tol));}
  else assert.ok(Math.abs(a-b)<=tol,`${a} != ${b}`);
};
test('wxyz normalization, sign and large magnitudes preserve right-to-down turn',()=>{
  for(const scale of [1,-3,1e300,1e-300])close(g.quaternionMatrix([scale,0,0,scale]),[[0,-1,0],[1,0,0],[0,0,1]]);
  close(g.axisAngleQuaternion([1,1,1],120),[.5,.5,.5,.5]);
  assert.throws(()=>g.normalizeQuaternion([0,0,0,0]));
});
test('volume covariance and principal directions reproduce the numerical lesson',()=>{
  const q=g.axisAngleQuaternion([0,0,1],45),cov=g.covarianceFromScaleRotation([2,.75,1],q);
  close(cov,[[2.28125,1.71875,0],[1.71875,2.28125,0],[0,0,1]]);
  const axes=g.principalAxes(cov);close(axes.scales,[2,1,.75]);
  close(g.gaussianShape([1.5,0,0],[0,0,0],cov),Math.exp(-2.28125/2));
});
test('Python parity fixtures include every projection intermediate and tilted covariance',()=>{
  // Independently derived in test_render_geometry.py and the S05 numerical cells.
  const result=g.projectGaussian([1,.5,4],[[.16,.08,0],[.08,.13,.06],[0,.06,.4]],{intrinsics:[80,64,100,60]});
  close(result.center,[120,68]);close(result.jacobian,[[20,0,-5],[0,16,-2]]);
  close(result.covariance,[[74,24.8],[24.8,31.04]]);close(result.determinant,1681.92);
  close(result.conic,[[31.04/1681.92,-24.8/1681.92],[-24.8/1681.92,74/1681.92]]);
});
test('camera translation changes the Jacobian while world units cancel',()=>{
  const cov=g.covarianceFromScaleRotation([.5,.5,.25],[1,0,0,0]);
  const base=g.projectGaussian([0,0,4],cov,{intrinsics:[8,8,4,3]});close(base.covariance,[[1,0],[0,1]]);
  const moved=g.projectGaussian([0,0,4],cov,{intrinsics:[8,8,4,3],cameraCenter:[.5,0,0]});
  close(moved.center,[3,3]);close(moved.covariance,[[1.00390625,0],[0,1]]);
  const millimeters=g.projectGaussian([0,0,4000],cov.map(row=>row.map(x=>x*1e6)),{intrinsics:[8,8,4,3],cameraCenter:[500,0,0],near:50});
  close(millimeters.center,moved.center);close(millimeters.covariance,moved.covariance);
});
test('near crossing, center clipping and offscreen support are separate decisions',()=>{
  const cov=[[.25,0,0],[0,.25,0],[0,0,1]];
  assert.equal(g.projectGaussian([0,0,.2],cov,{near:.2}).valid,false);
  assert.equal(g.projectGaussian([0,0,2],cov,{near:.2}).supportCrossesNear,true);
  const outside=g.projectGaussian([-2.5,0,4],cov,{intrinsics:[8,8,4,3],imageSize:[9,7]});
  close(outside.center,[-1,3]);assert.equal(outside.intersectsImage,true);
  assert.equal(g.footprintIntersectsImage([-1.3,-1.3],[[1,0],[0,1]],[9,7],1),false);
  assert.equal(g.footprintIntersectsImage([-1,-1],[[1,0],[0,1]],[9,7],1),true);
});
test('skew, reflections and indefinite shapes cannot silently become valid pinhole splats',()=>{
  close(g.intrinsicsTuple([[80,0,100],[0,64,60],[0,0,1]]),[80,64,100,60]);
  assert.throws(()=>g.intrinsicsTuple([[80,1,100],[0,64,60],[0,0,1]]));
  assert.throws(()=>g.conicFromCovariance([[1,2],[2,1]]));
  assert.throws(()=>g.covarianceFromScaleRotation([1,0,1],[1,0,0,0]));
  assert.throws(()=>g.projectGaussian([0,0,4],[[1,0,0],[0,1,0],[0,0,1]],{worldToCamera:[[1,0,0],[0,1,0],[0,0,-1]]}));
});
