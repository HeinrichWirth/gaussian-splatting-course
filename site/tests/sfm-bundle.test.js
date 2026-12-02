import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {bundleFixture,packBundle,unpackBundle,bundleResidual,bundleScales,bundleHuberCost,bundleStep,bundleMetrics} from '../dist/sfm-math.js';

const source=JSON.parse(readFileSync(new URL('../dist/data/sfm-study.json',import.meta.url),'utf8'));
function close(actual,expected,tolerance=1e-7,label='value') {
  const a=Array.isArray(actual)?actual.flat(Infinity):[actual];
  const b=Array.isArray(expected)?expected.flat(Infinity):[expected];
  assert.equal(a.length,b.length,`${label}: same number of scalars`);
  a.forEach((v,i)=>assert.ok(Number.isFinite(v)&&Math.abs(v-b[i])<=tolerance,`${label}[${i}]: ${v} vs ${b[i]}`));
}
function fit(study,{huber=2,steps=25}={}) {
  let parameters=packBundle(study.initialPoses,study.initialPoints),damping=.1;
  const trace=[];
  for(let i=0;i<steps;i++) {
    const step=bundleStep(parameters,study,{huber,damping});
    parameters=step.parameters;damping=step.next_damping;trace.push(step);
    if(step.converged)break;
  }
  return {parameters,trace,metrics:bundleMetrics(parameters,study)};
}
function checkMetrics(metrics,expected,tolerance=1e-6) {
  for(const [js,python] of [['shape','shape_rmse_units'],['camera','camera_center_rmse_units'],['rotation','rotation_rmse_deg'],['test','heldout_rms_px']])
    close(metrics[js],expected[python],tolerance,python);
}

test('R08 browser uses the actual notebook observations, calibration and gauge',()=>{
  const study=bundleFixture(source),parameters=packBundle(study.initialPoses,study.initialPoints);
  assert.deepEqual(study.K,[800,800,319.5,239.5]);
  assert.equal(study.initialPoses[1][3],-.6);assert.equal(parameters.length,35);
  close(study.observations.flatMap(o=>o.uv),source.observations.flatMap(o=>o.uv),1e-12,'measurements');
  const unpacked=unpackBundle(parameters,study);
  assert.deepEqual(unpacked.poses,source.poses_initial);assert.deepEqual(unpacked.points,source.points_initial);
  close(bundleScales(parameters,study),source.reference.first_step.parameter_scales,0,'scales');
  checkMetrics(bundleMetrics(parameters,study),source.reference.errors_before,1e-9);
});

test('R08 first IRLS step matches Python raw residual, fixed weights, Jacobian and every increment',()=>{
  const study=bundleFixture(source),parameters=packBundle(study.initialPoses,study.initialPoints);
  const step=bundleStep(parameters,study),expected=source.reference.first_step;
  close(step.residual,expected.residual,1e-10,'raw residual');
  close(step.weights,expected.weights,1e-11,'radial Huber weights');
  close(step.jacobian_scaled,expected.jacobian_scaled,1e-7,'raw-residual Jacobian');
  close(step.delta_scaled,expected.delta_scaled,1e-7,'scaled update');
  close(step.parameter_scales,expected.parameter_scales,0,'parameter scales');
  const expectedCandidate=parameters.map((p,i)=>p+expected.parameter_scales[i]*expected.delta_scaled[i]);
  close(step.candidate,expectedCandidate,1e-7,'candidate parameters');
  close(step.cost_before,511.41881087008767,1e-8,'initial robust cost');
  close(step.cost_candidate,.6743299912027068,1e-7,'candidate actual robust cost');
  close(step.cost_candidate,bundleHuberCost(bundleResidual(step.candidate,study),2),1e-12,'acceptance cost');
  assert.equal(step.accepted,true);assert.equal(step.next_damping,.1/3);
});

test('R08 full browser solve reproduces Python final cameras, points and independent metrics',()=>{
  const study=bundleFixture(source),result=fit(study);
  close(result.parameters,packBundle(source.reference.poses,source.reference.points),1e-6,'final parameters');
  checkMetrics(result.metrics,source.reference.errors_after,1e-6);
  assert.deepEqual(result.metrics.poses[0],source.poses_initial[0]);
  assert.equal(result.metrics.poses[1][3],source.poses_initial[1][3]);
  for(const step of result.trace)if(step.accepted)assert.ok(step.cost_candidate<step.cost_before);
  const alternative=bundleFixture(source);alternative.testPixels[0][0]+=20;
  const other=fit(alternative);
  close(other.parameters,result.parameters,0,'no evaluation observation in fitting');
  assert.notEqual(other.metrics.test,result.metrics.test);
});

test('R08 noisy and outlier experiments match Python, including the imperfect Huber holdout result',()=>{
  const results={};
  for(const [name,reference] of Object.entries(source.diagnostic_references)) {
    const study=bundleFixture(source,{noise:reference.noise,outlier:reference.outlier});
    const result=fit(study,{huber:reference.huber,steps:reference.steps});
    close(result.parameters,packBundle(reference.poses,reference.points),3e-5,`${name} parameters`);
    checkMetrics(result.metrics,reference.errors,3e-5);results[name]=result.metrics;
  }
  assert.ok(results.noisy.shape>source.reference.errors_before.shape_rmse_units);
  assert.ok(results.robust.camera<results.squared.camera);
  assert.ok(results.robust.test>results.squared.test);
});

test('Huber is radial and invalid inputs fail before a numerical update',()=>{
  assert.equal(bundleHuberCost([3,4],2),8);assert.equal(bundleHuberCost([0,5],2),8);
  assert.equal(bundleHuberCost([.3,.4],2),.125);
  assert.throws(()=>bundleFixture());assert.throws(()=>bundleFixture(source,{noise:-1}));
  const study=bundleFixture(source),parameters=packBundle(study.initialPoses,study.initialPoints);
  assert.throws(()=>bundleStep(parameters,study,{damping:0}));
  assert.throws(()=>bundleStep(parameters,study,{huber:0}));
  assert.throws(()=>unpackBundle(parameters.slice(1),study));
});
