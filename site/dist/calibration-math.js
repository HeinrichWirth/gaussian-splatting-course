// Camera axes: right, down, forward. Pose maps world/board points to camera.
import {dot,transpose,matVec,multiply} from './geometry-math.js';
export {dot,transpose,matVec,multiply};
export const norm = vector => Math.hypot(...vector);
export function eulerMatrix(anglesDeg) {
  const [x,y,z]=anglesDeg.map(v=>v*Math.PI/180),[cx,cy,cz]=[x,y,z].map(Math.cos),[sx,sy,sz]=[x,y,z].map(Math.sin);
  return multiply(multiply([[cz,-sz,0],[sz,cz,0],[0,0,1]],[[cy,0,sy],[0,1,0],[-sy,0,cy]]),[[1,0,0],[0,cx,-sx],[0,sx,cx]]);
}
export function distortNormalized([x,y], coefficients=[0,0,0,0,0]) {
  const [k1=0,k2=0,p1=0,p2=0,k3=0]=coefficients,r2=x*x+y*y,g=1+k1*r2+k2*r2*r2+k3*r2*r2*r2;
  return [x*g+2*p1*x*y+p2*(r2+2*x*x),y*g+p1*(r2+2*y*y)+2*p2*x*y];
}
export function undistortNormalized(observed,coefficients,iterations=30,tolerance=1e-10) {
  let point=[...observed];
  for(let i=0;i<iterations;i++){
    const prediction=distortNormalized(point,coefficients),d=observed.map((v,j)=>v-prediction[j]);
    if(!d.every(Number.isFinite)||Math.max(...d.map(Math.abs))>1e4)break;
    point=point.map((v,j)=>v+d[j]);if(Math.max(...d.map(Math.abs))<=tolerance)break;
  }
  return {point,residual:norm(distortNormalized(point,coefficients).map((v,j)=>v-observed[j]))};
}
export function projectCamera(points,intrinsics,distortion=[0,0,0,0,0]) {
  const [fx,fy,cx,cy]=intrinsics;
  if(!intrinsics.every(Number.isFinite)||fx<=0||fy<=0)throw new RangeError('Positive finite focal lengths required');
  return points.map(([x,y,z])=>{
    if(![x,y,z].every(Number.isFinite)||z<=0)throw new RangeError('Positive camera depth required');
    const [a,b]=distortNormalized([x/z,y/z],distortion);return [fx*a+cx,fy*b+cy];
  });
}
export function projectWorld(points,intrinsics,pose,distortion=[0,0,0,0,0]) {
  const r=eulerMatrix(pose.slice(0,3));
  return projectCamera(points.map(p=>matVec(r,p).map((v,i)=>v+pose[i+3])),intrinsics,distortion);
}
export function cropResizeIntrinsics([fx,fy,cx,cy],[left,top]=[0,0],[sx,sy]=[1,1]) {
  if(sx<=0||sy<=0)throw new RangeError('Positive resize scales required');
  return [fx*sx,fy*sy,(cx-left+.5)*sx-.5,(cy-top+.5)*sy-.5];
}
export function residualMetrics(predicted,observed) {
  const r=predicted.map((p,i)=>p.map((v,j)=>v-observed[i][j])),flat=r.flat(),sse=dot(flat,flat);
  return {residual:r,sse,component_mae_px:flat.reduce((s,v)=>s+Math.abs(v),0)/flat.length,
    component_mse_px2:sse/flat.length,point_rms_px:Math.sqrt(sse/r.length),max_point_error_px:Math.max(...r.map(norm))};
}
export function fitLine(x,y) {
  const n=x.length,mx=x.reduce((s,v)=>s+v,0)/n,my=y.reduce((s,v)=>s+v,0)/n;
  const denominator=x.reduce((s,v)=>s+(v-mx)**2,0);
  if(denominator<1e-12)throw new RangeError('Repeated directions cannot identify two parameters');
  const slope=x.reduce((s,v,i)=>s+(v-mx)*(y[i]-my),0)/denominator;
  return [slope,my-slope*mx];
}
export function fitIntrinsics(points,observed) {
  const xy=points.map(p=>[p[0]/p[2],p[1]/p[2]]),x=fitLine(xy.map(p=>p[0]),observed.map(p=>p[0])),y=fitLine(xy.map(p=>p[1]),observed.map(p=>p[1]));
  return [x[0],y[0],x[1],y[1]];
}
export function solveLinear(matrix,rhs) {
  const n=rhs.length,a=matrix.map((r,i)=>[...r,rhs[i]]);
  for(let k=0;k<n;k++){
    let pivot=k;for(let i=k+1;i<n;i++)if(Math.abs(a[i][k])>Math.abs(a[pivot][k]))pivot=i;
    if(Math.abs(a[pivot][k])<1e-12)throw new RangeError('Singular system');
    [a[k],a[pivot]]=[a[pivot],a[k]];
    for(let i=k+1;i<n;i++){const factor=a[i][k]/a[k][k];for(let j=k;j<=n;j++)a[i][j]-=factor*a[k][j];}
  }
  const x=Array(n).fill(0);for(let i=n-1;i>=0;i--){let s=a[i][n];for(let j=i+1;j<n;j++)s-=a[i][j]*x[j];x[i]=s/a[i][i];}return x;
}
export function finiteJacobian(fn,parameters,scales=parameters.map(()=>1),epsilon=1e-5) {
  const columns=parameters.map((_,i)=>{
    const plus=[...parameters],minus=[...parameters];plus[i]+=epsilon*scales[i];minus[i]-=epsilon*scales[i];
    const a=fn(plus),b=fn(minus);return a.map((v,j)=>(v-b[j])/(2*epsilon));
  });return transpose(columns);
}
export function lmStep(fn,parameters,scales,damping=1) {
  if(damping<0||!scales.every(v=>v>0))throw new RangeError('Invalid damping or scales');
  const residual=fn(parameters),j=finiteJacobian(fn,parameters,scales),jt=transpose(j),n=parameters.length;
  const normal=jt.map((row,i)=>jt.map((column,k)=>dot(row,column)+(i===k?damping:0)));
  const delta=solveLinear(normal,matVec(jt,residual).map(v=>-v)),candidate=parameters.map((v,i)=>v+scales[i]*delta[i]);
  const cost=dot(residual,residual)/2;let next=Infinity;
  try{const r=fn(candidate);next=dot(r,r)/2;if(!Number.isFinite(next))next=Infinity;}catch{}
  const accepted=next<cost;
  return {parameters:accepted?candidate:[...parameters],candidate,delta_scaled:delta,jacobian_scaled:j,residual,
    cost_before:cost,cost_candidate:next,accepted,damping,next_damping:accepted?Math.max(1e-10,damping/3):Math.max(1e-6,damping*10)};
}
export function calibrationResidual(parameters,board,observations,distortionCount=4) {
  const intrinsics=parameters.slice(0,4),distortion=parameters.slice(4,4+distortionCount),offset=4+distortionCount;
  return observations.flatMap((observed,i)=>projectWorld(board,intrinsics,parameters.slice(offset+6*i,offset+6*(i+1)),distortion).flatMap((p,k)=>p.map((v,j)=>v-observed[k][j])));
}
