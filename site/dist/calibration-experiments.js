import {projectCamera,projectWorld,fitIntrinsics,residualMetrics,lmStep} from './calibration-math.js';

export const intrinsicStudy = {
  points:[[-.4,-.2,2],[0,0,2],[.4,.2,2],[-.3,.3,3],[.3,-.3,3]],
  heldout:[[-.3,.1,1.5],[.2,-.1,2.5]],
  truth:[800,820,319.5,239.5], initial:[720,750,329.5,229.5],
};
export function intrinsicObservations(amplitude=1) {
  return projectCamera(intrinsicStudy.points,intrinsicStudy.truth).map((p,i)=>
    [p[0]+amplitude*Math.sin(i*1.7),p[1]+amplitude*Math.cos(i*2.1)]);
}
export function estimateIntrinsics(amplitude=1) {
  return fitIntrinsics(intrinsicStudy.points,intrinsicObservations(amplitude));
}
export const poseStudy = {
  points:[-.15,.15].flatMap(x=>[-.15,.15].flatMap(y=>[-.1,.1].map(z=>[x,y,z]))),
  heldout:[[0,-.15,0],[.15,0,0],[0,.15,.1]],
  intrinsics:[800,820,319.5,239.5], truth:[10,-15,5,.03,-.02,1.5],
  initial:[0,0,0,0,0,1.6], scales:[20,20,20,.2,.2,1],
};
export function poseResidual(pose) {
  const observed=projectWorld(poseStudy.points,poseStudy.intrinsics,poseStudy.truth);
  return projectWorld(poseStudy.points,poseStudy.intrinsics,pose).flatMap((p,i)=>p.map((v,j)=>v-observed[i][j]));
}
export function stepSettled(step,tolerance=1e-9) {
  return Math.hypot(...step.delta_scaled)<tolerance;
}
export function refineParameters(fn,initial,scales,steps=35,damping=1) {
  let parameters=[...initial],trace=[];
  for(let i=0;i<steps;i++) {
    const step=lmStep(fn,parameters,scales,damping);trace.push(step);
    parameters=step.parameters;damping=step.next_damping;
    if(stepSettled(step))break;
  }
  return {parameters,trace,damping};
}
export function heldoutCalibration(study,parameters) {
  const selected=study.test_pose_indices,scored=study.test_evaluation_indices;
  const k=parameters.slice(0,4),d=parameters.slice(4,8);
  const fn=pose=>projectWorld(selected.map(i=>study.board[i]),k,pose,d)
    .flatMap((p,j)=>p.map((v,c)=>v-study.test_observations[selected[j]][c]));
  const {parameters:pose}=refineParameters(fn,[0,0,0,0,0,1],[30,30,30,1,1,1]);
  const predicted=projectWorld(study.board,k,pose,d);
  return {pose,predicted,metrics:residualMetrics(scored.map(i=>predicted[i]),scored.map(i=>study.test_observations[i]))};
}
