import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {eulerMatrix,matVec,transpose,projectCamera,projectWorld,cropResizeIntrinsics,distortNormalized,
  undistortNormalized,residualMetrics,fitIntrinsics,lmStep,calibrationResidual} from '../dist/calibration-math.js';
const close=(a,b,tol=1e-8)=>{a.flat(Infinity).forEach((x,i)=>assert.ok(Math.abs(x-b.flat(Infinity)[i])<tol,`${x} != ${b.flat(Infinity)[i]}`));};

test('coordinate conventions and pixel centers agree with manual projection',()=>{
  const r=eulerMatrix([0,30,0]);close(matVec(transpose(r),[1,1,4]),[-1.13397459621556,1,3.96410161513775]);
  close(projectCamera([[1,.5,4]],[800,800,319.5,239.5]),[[519.5,339.5]]);
  close(cropResizeIntrinsics([800,800,319.5,239.5],[80,40],[.5,.5]),[400,400,119.5,99.5]);
  assert.throws(()=>projectCamera([[0,0,-1]],[800,800,320,240]));
});
test('radial and tangential terms preserve the worked inverse',()=>{
  const d=[-.2,.03,.001,-.002],p=distortNormalized([.4,.3],d);close(p,[.37985,.2855125]);
  close(undistortNormalized(p,d).point,[.4,.3]);
});
test('residual units and known-pose fitting distinguish MSE from point RMS',()=>{
  const m=residualMetrics([[3,4],[-2,1],[0,-3],[1,2]],Array.from({length:4},()=>[0,0]));
  close([m.sse,m.component_mae_px,m.component_mse_px2,m.point_rms_px],[44,2,5.5,Math.sqrt(11)]);
  const points=[[-.2,-.1,1],[0,.1,1],[.2,0,1]],k=[800,780,320,240];
  close(fitIntrinsics(points,projectCamera(points,k)),k);
  assert.throws(()=>fitIntrinsics([[0,0,1],[0,0,1]],[[320,240],[320,240]]));
});
test('scaled Gauss-Newton step matches hand calculation and rejects negative depth',()=>{
  const residual=([z,c])=>{if(z<=0)throw Error('Behind camera');return [-.2,0,.2].map((x,i)=>800*x/z+c-[240,320,400][i]);};
  const step=lmStep(residual,[1.5,325],[2,100],0);close(step.parameters,[1.875,320]);
  close([step.cost_candidate],[28.44444444444],1e-6);
  const bad=lmStep(residual,[5,325],[2,100],100);assert.equal(bad.accepted,false);close(bad.parameters,[5,325]);
});
test('joint camera fitting uses the same observations and first step as Python',()=>{
  const d=JSON.parse(fs.readFileSync(new URL('../dist/data/calibration-study.json',import.meta.url),'utf8'));
  const residual=p=>calibrationResidual(p,d.board,d.observations);
  const step=lmStep(residual,d.initial,d.scales,1);
  close(step.parameters,d.first_step_reference.parameters,2e-7);
  close([step.cost_candidate],[d.first_step_reference.cost_candidate],1e-7);
  let p=d.initial,lambda=1;
  for(let i=0;i<25;i++){const state=lmStep(residual,p,d.scales,lambda);p=state.parameters;lambda=state.next_damping;}
  close(p.slice(0,8),d.fit_reference.slice(0,8),2e-4);
  assert.ok(residual(p).reduce((s,x)=>s+x*x,0)<2);
  assert.ok(d.test_evaluation_indices.every(i=>!d.test_pose_indices.includes(i)));
});
