import test from 'node:test';
import assert from 'node:assert/strict';
import {eigenSymmetric,multiply,matVec,transpose,norm,eightPoint,sampson,ransacF,ransacIterations,syntheticPair,selectPose,triangulate,patchStudy,poseMatrix,project} from '../dist/sfm-math.js';
test('Jacobi eigensystem preserves each eigenvector equation',()=>{
  const a=[[4,2,-1],[2,3,.5],[-1,.5,2]],e=eigenSymmetric(a);
  e.vectors.forEach((v,i)=>assert.ok(norm(matVec(a,v).map((x,k)=>x-e.values[i]*v[k]))<1e-10));
});
test('normalised eight-point solution predicts observations and stays rank two',()=>{
  const s=syntheticPair(),F=eightPoint(s.a,s.b);
  assert.ok(Math.max(...s.a.map((p,i)=>sampson(F,p,s.b[i])))<1e-6);
  const eig=eigenSymmetric(multiply(transpose(F),F));assert.ok(Math.abs(eig.values[0])<1e-12);
  assert.throws(()=>eightPoint(Array(8).fill([1,1]),Array(8).fill([2,2])));
});
test('RANSAC recovers geometric support from deliberately false pairs',()=>{
  const s=syntheticPair({noise:.15,outliers:.25}),fit=ransacF(s.a,s.b,{threshold:1,iterations:350});
  assert.ok(fit.count>=23);assert.ok(fit.inliers.slice(0,s.falseCount).filter(Boolean).length<=1);
  assert.equal(ransacIterations(.5,.99,8),1177);
});
test('four essential solutions have one positive-depth reconstruction',()=>{
  const s=syntheticPair(),solutions=selectPose(s.E,s.a,s.b,s.K);
  const winners=solutions.filter(r=>r.positive===s.a.length);assert.equal(winners.length,1);
  const tri=triangulate([s.a[0],s.b[0]],s.poses,s.K);assert.ok(norm(tri.point.map((v,i)=>v-s.points[0][i]))<1e-7);
  assert.ok(tri.angle>1);
  const scaled=selectPose(s.E.map(row=>row.map(v=>v*1e-14)),s.a,s.b,s.K);
  assert.equal(scaled.filter(r=>r.positive===s.a.length).length,1);
});
test('nearly opposing collinear rays correctly signal ill-conditioned depth',()=>{
  const K=[800,800,319.5,239.5],poses=[[0,0,0,0,0,0],[0,180,0,0,0,8]].map(poseMatrix),point=[.001,0,4],pixels=poses.map(p=>project(point,K,p).uv);
  const truth=triangulate(pixels,poses,K);assert.ok(truth.angle<.03);
  pixels[1][0]+=.1;const noisy=triangulate(pixels,poses,K);assert.ok(noisy.angle<.03);assert.ok(Math.abs(noisy.point[2]-4)>1);assert.ok(noisy.rms<1e-6);
});
test('descriptor ratio rejects repeated texture and normalization removes unsaturated brightness',()=>{
  assert.ok(patchStudy({brightness:20}).distances[0]<1e-12);
  assert.equal(patchStudy({repeated:true}).accepted,false);
  assert.ok(patchStudy({blur:.8}).distances[0]>.1);
  const clipped=patchStudy({gain:.1,brightness:-80});assert.equal(clipped.valid,false);assert.equal(clipped.accepted,false);
});
test('track reconstruction rejects infinity and behind-camera solutions before refinement',()=>{
  const K=[800,800,319.5,239.5],poses=[[0,0,0,0,0,0],[0,0,0,-.02,0,0]].map(poseMatrix),truth=[.2,.1,4],pixels=poses.map(p=>project(truth,K,p).uv);
  pixels[1][0]+=4;assert.throws(()=>triangulate(pixels,poses,K,{refine:true}));
  pixels[1][0]+=2;assert.throws(()=>triangulate(pixels,poses,K,{refine:true}),/Nonpositive/);
});
test('R07 browser triangulation reproduces the two-view and three-view notebook calculations',()=>{
  const K=[800,800,319.5,239.5],poses=[[0,0,0,0,0,0],[0,0,0,-.5,0,0],[0,0,0,-1,0,0]].map(poseMatrix),truth=[.2,.1,4],pixels=poses.map(p=>project(truth,K,p).uv);
  pixels[1][0]+=1;pixels[1][1]-=.4;
  for(const [n,expected,rms] of [[2,[.20202020202027662,.09999999999987554,4.0404040403987755],.2],[3,[.20166666666676764,.09933333333326033,3.9999999999970584],.5077182070575774]]){
    const result=triangulate(pixels.slice(0,n),poses.slice(0,n),K,{refine:true});
    assert.ok(norm(result.point.map((v,i)=>v-expected[i]))<1e-7);assert.ok(Math.abs(result.rms-rms)<1e-9);
  }
});
