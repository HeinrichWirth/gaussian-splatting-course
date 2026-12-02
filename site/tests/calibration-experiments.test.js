import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {estimateIntrinsics,intrinsicStudy,poseStudy,poseResidual,refineParameters,heldoutCalibration,stepSettled} from '../dist/calibration-experiments.js';
import {projectCamera,projectWorld,residualMetrics,calibrationResidual,matVec} from '../dist/calibration-math.js';
test('known-depth measurements recover intrinsics, while noise changes the estimate',()=>{
  const exact=estimateIntrinsics(0),noisy=estimateIntrinsics(1);
  exact.forEach((v,i)=>assert.ok(Math.abs(v-intrinsicStudy.truth[i])<1e-10));
  assert.ok(Math.abs(noisy[0]-exact[0])>.1);
});
test('pose fitting predicts points excluded from pose estimation',()=>{
  const fit=refineParameters(poseResidual,poseStudy.initial,poseStudy.scales);
  const metrics=residualMetrics(projectWorld(poseStudy.heldout,poseStudy.intrinsics,fit.parameters),projectWorld(poseStudy.heldout,poseStudy.intrinsics,poseStudy.truth));
  assert.ok(metrics.max_point_error_px<1e-7);
  assert.ok(fit.trace.length<20,'stop after convergence before damping grows on identical candidates');
  assert.ok(stepSettled(fit.trace.at(-1)));
});
test('joint calibration predicts a new view using only its pose subset',()=>{
  const study=JSON.parse(fs.readFileSync(new URL('../dist/data/calibration-study.json',import.meta.url),'utf8'));
  const fit=refineParameters(p=>calibrationResidual(p,study.board,study.observations),study.initial,study.scales);
  const result=heldoutCalibration(study,fit.parameters);
  assert.ok(Math.abs(result.metrics.point_rms_px-.02382372947)<1e-6);
  const changed=structuredClone(study);changed.test_observations[study.test_evaluation_indices[0]][0]+=10;
  const altered=heldoutCalibration(changed,fit.parameters);
  assert.deepEqual(altered.pose,result.pose,'scored points must never influence held-out pose');
  assert.ok(altered.metrics.point_rms_px>2);
});
test('photographic browser projections reproduce all saved independent Python scores',()=>{
  const root=new URL('../../data/calibration-example/',import.meta.url);
  const report=JSON.parse(fs.readFileSync(new URL('calibration.json',root),'utf8'));
  const observations=JSON.parse(fs.readFileSync(new URL('observations.json',root),'utf8'));
  const camera=report.camera,k=[camera.K[0][0],camera.K[1][1],camera.K[0][2],camera.K[1][2]],
    d=['k1','k2','p1','p2','k3'].map(name=>camera.distortion[name]);
  const points=Array.from({length:54},(_,i)=>[i%9,Math.floor(i/9),0]);
  for(const view of [...report.fit_views,...report.selection.views,...report.test.views]) {
    const observed=observations.views.find(v=>v.id===view.id),pose=view.pose.world_to_camera;
    const predicted=projectCamera(points.map(p=>matVec(pose.R,p).map((v,j)=>v+pose.t[j])),k,d);
    const ids=observed.role==='fit'?points.map((_,i)=>i):report.score_indices;
    const metric=residualMetrics(ids.map(i=>predicted[i]),ids.map(i=>observed.corners_px[i]));
    assert.ok(Math.abs(metric.point_rms_px-(view.metrics||view.score_metrics).rms_px)<1e-10,view.id);
  }
});
