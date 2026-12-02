// Small, inspectable SfM calculations. Pixels have integer centres; camera z points forward.
import {dot,matVec,multiply,transpose,eulerMatrix,projectWorld,lmStep} from './calibration-math.js';
export {dot,matVec,multiply,transpose,eulerMatrix,projectWorld,lmStep};
export const norm=a=>Math.hypot(...a);
const eye=n=>Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>+(i===j)));
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const unit=a=>{const n=norm(a);if(n<1e-14)throw Error('Zero direction');return a.map(v=>v/n);};
const det=a=>dot(a[0],cross(a[1],a[2]));
const outer=(a,b)=>a.map(x=>b.map(y=>x*y));
const add=(a,b)=>a.map((r,i)=>r.map((v,j)=>v+b[i][j]));
export function eigenSymmetric(matrix) {
  const a=matrix.map(r=>[...r]),n=a.length,v=eye(n);
  for(let k=0;k<100*n*n;k++) {
    let p=0,q=1,max=0;for(let i=0;i<n;i++)for(let j=i+1;j<n;j++)if(Math.abs(a[i][j])>max){max=Math.abs(a[i][j]);p=i;q=j;}
    if(max<1e-13*Math.max(1,...a.map((r,i)=>Math.abs(r[i]))))break;
    const angle=.5*Math.atan2(2*a[p][q],a[q][q]-a[p][p]),c=Math.cos(angle),s=Math.sin(angle),pp=a[p][p],qq=a[q][q],pq=a[p][q];
    for(let i=0;i<n;i++)if(i!==p&&i!==q){const ip=a[i][p],iq=a[i][q];a[i][p]=a[p][i]=c*ip-s*iq;a[i][q]=a[q][i]=s*ip+c*iq;}
    a[p][p]=c*c*pp-2*c*s*pq+s*s*qq;a[q][q]=s*s*pp+2*c*s*pq+c*c*qq;a[p][q]=a[q][p]=0;
    for(let i=0;i<n;i++){const ip=v[i][p],iq=v[i][q];v[i][p]=c*ip-s*iq;v[i][q]=s*ip+c*iq;}
  }
  const order=Array.from({length:n},(_,i)=>i).sort((i,j)=>a[i][i]-a[j][j]);
  return {values:order.map(i=>a[i][i]),vectors:order.map(i=>v.map(r=>r[i]))};
}
export function svd3(a) {
  const eig=eigenSymmetric(multiply(transpose(a),a)),vs=eig.vectors.slice().reverse(),s=eig.values.slice().reverse().map(v=>Math.sqrt(Math.max(0,v)));
  if(s[1]<1e-12)throw Error('Rank below two');
  let u0=unit(matVec(a,vs[0])),u1=matVec(a,vs[1]);u1=unit(u1.map((v,i)=>v-dot(u0,u1)*u0[i]));
  const u2=unit(cross(u0,u1)),v2=unit(cross(vs[0],vs[1]));
  // Proper orthogonal factors are sufficient for rank-two F and essential matrices.
  return {u:transpose([u0,u1,u2]),v:transpose([vs[0],vs[1],v2]),s};
}
export function normalizePoints(points) {
  const mean=[0,1].map(i=>points.reduce((s,p)=>s+p[i],0)/points.length),distance=points.reduce((s,p)=>s+norm(p.map((v,i)=>v-mean[i])),0)/points.length;
  if(distance<1e-10)throw Error('Repeated image points');
  const scale=Math.SQRT2/distance,T=[[scale,0,-scale*mean[0]],[0,scale,-scale*mean[1]],[0,0,1]];
  return {points:points.map(p=>matVec(T,[...p,1])),T};
}
export function eightPoint(a,b) {
  if(a.length!==b.length||a.length<8)throw Error('Eight pairs required');
  const x=normalizePoints(a),y=normalizePoints(b),rows=x.points.map(([u,v],i)=>{const [p,q]=y.points[i];return [p*u,p*v,p,q*u,q*v,q,u,v,1];});
  const eig=eigenSymmetric(multiply(transpose(rows),rows));
  if(eig.values[1]<Math.max(1,eig.values[8])*1e-11)throw Error('Degenerate point layout');
  const raw=[eig.vectors[0].slice(0,3),eig.vectors[0].slice(3,6),eig.vectors[0].slice(6)],svd=svd3(raw);
  const rank2=add(outer(svd.u.map(r=>r[0]*svd.s[0]),svd.v.map(r=>r[0])),outer(svd.u.map(r=>r[1]*svd.s[1]),svd.v.map(r=>r[1])));
  const f=multiply(multiply(transpose(y.T),rank2),x.T),length=norm(f.flat());return f.map(r=>r.map(v=>v/length));
}
export function sampson(F,a,b) {
  const x=[...a,1],y=[...b,1],fx=matVec(F,x),fty=matVec(transpose(F),y),den=Math.hypot(fx[0],fx[1],fty[0],fty[1]);
  return den>1e-15?Math.abs(dot(y,fx))/den:Infinity;
}
export function ransacIterations(w,p=.99,s=8) {
  if(w<=0)return Infinity;if(w>=1)return 1;return Math.ceil(Math.log1p(-p)/Math.log1p(-Math.pow(w,s)));
}
export function random(seed=7){let state=seed>>>0;return ()=>{state=(Math.imul(1664525,state)+1013904223)>>>0;return state/4294967296;};}
export function ransacF(a,b,{threshold=1,iterations=200,seed=7}={}) {
  const rng=random(seed);let best=null,valid=0;
  for(let it=0;it<iterations;it++){
    const ids=[];while(ids.length<8&&ids.length<a.length){const i=Math.floor(rng()*a.length);if(!ids.includes(i))ids.push(i);}
    try {const F=eightPoint(ids.map(i=>a[i]),ids.map(i=>b[i])),errors=a.map((p,i)=>sampson(F,p,b[i])),inliers=errors.map(d=>d<=threshold),count=inliers.filter(Boolean).length,score=errors.reduce((s,d)=>s+Math.min(d*d,threshold*threshold),0);valid++;
      if(!best||count>best.count||(count===best.count&&score<best.score))best={F,errors,inliers,count,score,iteration:it+1};
    }catch{}
  }
  if(!best)throw Error('No non-degenerate hypothesis');
  if(best.count>=8){try {const F=eightPoint(a.filter((_,i)=>best.inliers[i]),b.filter((_,i)=>best.inliers[i])),errors=a.map((p,i)=>sampson(F,p,b[i])),inliers=errors.map(d=>d<=threshold),count=inliers.filter(Boolean).length,score=errors.reduce((s,d)=>s+Math.min(d*d,threshold*threshold),0);if(count>=best.count&&score<=best.score)best={...best,F,errors,inliers,count,score};}catch{}}
  return {...best,valid,iterations};
}
export function essentialPoses(E) {
  const scale=Math.max(...E.flat().map(Math.abs));if(!Number.isFinite(scale)||scale===0)throw Error('Zero or non-finite essential matrix');
  const {u,v}=svd3(E.map(row=>row.map(x=>x/scale))),W=[[0,-1,0],[1,0,0],[0,0,1]],t=u.map(r=>r[2]);
  return [W,transpose(W)].flatMap(w=>{let R=multiply(multiply(u,w),transpose(v));if(det(R)<0)R=R.map(r=>r.map(x=>-x));return [1,-1].map(sign=>({R,t:t.map(x=>x*sign)}));});
}
export const poseMatrix=pose=>({R:eulerMatrix(pose.slice(0,3)),t:pose.slice(3)});
export function cameraCenter(pose){return matVec(transpose(pose.R),pose.t).map(v=>-v);}
export function project(point,K,pose){const q=matVec(pose.R,point).map((v,i)=>v+pose.t[i]);return {uv:[K[0]*q[0]/q[2]+K[2],K[1]*q[1]/q[2]+K[3]],depth:q[2]};}
export function triangulate(pixels,poses,K,{refine=false}={}) {
  const rows=[];
  pixels.forEach(([u,v],i)=>{const p=poses[i],x=(u-K[2])/K[0],y=(v-K[3])/K[1],P=p.R.map((row,j)=>[...row,p.t[j]]);rows.push(P[2].map((z,j)=>x*z-P[0][j]),P[2].map((z,j)=>y*z-P[1][j]));});
  const eig=eigenSymmetric(multiply(transpose(rows),rows)),h=eig.vectors[0];
  if(Math.abs(h[3])<1e-10)throw Error('Point at infinity');
  let point=h.slice(0,3).map(v=>v/h[3]);
  const linearPoint=[...point];
  if(refine){let damping=1e-4;const residual=p=>poses.flatMap((pose,i)=>{const q=project(p,K,pose);if(q.depth<=0)throw Error('Nonpositive depth');return q.uv.map((v,j)=>v-pixels[i][j]);});residual(point);
    for(let i=0;i<20;i++){const step=lmStep(residual,point,[1,1,1],damping);point=step.parameters;damping=step.next_damping;if(norm(step.delta_scaled)<1e-10)break;}}
  const predictions=poses.map(p=>project(point,K,p)),rays=poses.map(p=>unit(point.map((v,i)=>v-cameraCenter(p)[i])));
  let angle=0;for(let i=0;i<rays.length;i++)for(let j=i+1;j<rays.length;j++){const theta=Math.acos(Math.min(1,Math.max(-1,dot(rays[i],rays[j]))))*180/Math.PI;angle=Math.max(angle,Math.min(theta,180-theta));}
  return {point,linearPoint,predictions,angle,rms:Math.sqrt(predictions.reduce((s,p,i)=>s+norm(p.uv.map((v,j)=>v-pixels[i][j]))**2,0)/pixels.length)};
}
export function selectPose(E,a,b,K) {
  const first={R:eye(3),t:[0,0,0]};
  return essentialPoses(E).map(pose=>{const points=a.map((p,i)=>{try{return triangulate([p,b[i]],[first,pose],K);}catch{return null;}}),positive=points.filter(p=>p&&p.predictions.every(q=>q.depth>1e-8)).length;return {pose,points,positive};});
}
export function syntheticPair({baseline=1,noise=0,outliers=0,seed=27,n=32}={}) {
  const rng=random(seed),K=[500,500,320,240],R=eulerMatrix([1,-5,2]),t=[-baseline,.03*baseline,.05*baseline],poses=[{R:eye(3),t:[0,0,0]},{R,t}];
  const points=Array.from({length:n},()=>[(rng()-.5)*3,(rng()-.5)*2,3+rng()*4]);
  const a=points.map(p=>project(p,K,poses[0]).uv),b=points.map(p=>project(p,K,poses[1]).uv.map(v=>v+(rng()-.5)*2*noise));
  const falseCount=Math.round(n*outliers);for(let i=0;i<falseCount;i++)b[i]=[30+rng()*580,30+rng()*420];
  const E=multiply([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]],R);
  return {points,a,b,K,poses,E,falseCount};
}
export function patchStudy({gain=2,brightness=17,blur=0,repeated=false,threshold=.8}={}) {
  const size=2,source=[10,20,40,30],transformed=source.map(v=>Math.max(0,Math.min(255,gain*v+brightness)));
  const truth=transformed.map((v,i)=>(1-blur)*v+blur*transformed[(i+3)%4]);
  const wrong=repeated?[...truth]:[12,20,38,33];
  const normalize=a=>{const mean=a.reduce((s,v)=>s+v,0)/a.length,centered=a.map(v=>v-mean),length=norm(centered);return length>1e-10?centered.map(v=>v/length):null;};
  const d=normalize(source),candidates=[truth,wrong],descriptors=candidates.map(normalize),valid=descriptors.every(Boolean),distances=descriptors.map(p=>p?norm(p.map((v,i)=>v-d[i])):Infinity),order=[0,1].sort((i,j)=>distances[i]-distances[j]);
  const ratio=valid?(distances[order[1]]>1e-12?distances[order[0]]/distances[order[1]]:1):NaN;
  return {source,candidates,distances,order,ratio,valid,accepted:valid&&ratio<threshold,rawSSD:candidates.map(p=>p.reduce((s,v,i)=>s+(v-source[i])**2,0)),size};
}
export function bundleFixture(source,{noise=source?.noise_px,outlier=0}={}) {
  if(!source||!Array.isArray(source.points_true)||!Array.isArray(source.poses_true))throw new TypeError('The shared R08 fixture is required');
  if(!Number.isFinite(noise)||noise<0||!Number.isFinite(outlier)||!(source.noise_px>0))throw new RangeError('Finite nonnegative noise and finite outlier required');
  const clone=value=>JSON.parse(JSON.stringify(value));
  const K=clone(source.intrinsics),poses=clone(source.poses_true),points=clone(source.points_true);
  const exact=poses.map(pose=>projectWorld(points,K,pose));
  const observations=source.observations.map(o=>{
    const originalOutlier=o.camera===2&&o.point===3?[source.outlier_px||0,-.75*(source.outlier_px||0)]:[0,0];
    const addedOutlier=o.camera===2&&o.point===3?[outlier,-.75*outlier]:[0,0];
    return {camera:o.camera,point:o.point,uv:o.uv.map((v,i)=>exact[o.camera][o.point][i]+(v-exact[o.camera][o.point][i]-originalOutlier[i])*noise/source.noise_px+addedOutlier[i])};
  });
  return {K,poses,points,testPose:clone(source.heldout_pose),testPixels:clone(source.heldout_pixels),observations,
    initialPoses:clone(source.poses_initial),initialPoints:clone(source.points_initial),noise,outlier,reference:source.reference};
}
export function packBundle(poses,points) {
  return [...poses.slice(1).flat().filter((_,i)=>i!==3),...points.flat()];
}
export function unpackBundle(parameters,reference) {
  const poseCount=reference.poses.length,pointCount=reference.points.length,expected=6*(poseCount-1)-1+3*pointCount;
  if(parameters.length!==expected||!parameters.every(Number.isFinite))throw new RangeError('Invalid bundle parameter vector');
  const full=[...parameters];full.splice(3,0,reference.poses[1][3]);
  const poseSize=6*(poseCount-1);
  return {poses:[[...reference.poses[0]],...Array.from({length:poseCount-1},(_,i)=>full.slice(i*6,i*6+6))],
    points:Array.from({length:pointCount},(_,i)=>full.slice(poseSize+3*i,poseSize+3*i+3))};
}
export function bundleScales(parameters,study) {
  const poseSize=6*(study.poses.length-1),full=Array.from({length:poseSize},(_,i)=>i%6<3?1:.1);
  full.splice(3,1);full.push(...Array(study.points.length*3).fill(.1));
  if(full.length!==parameters.length)throw new RangeError('Invalid bundle parameter count');
  return full;
}
export function bundleResidual(parameters,study) {
  const scene=unpackBundle(parameters,study);
  return study.observations.flatMap(o=>{
    const prediction=projectWorld([scene.points[o.point]],study.K,scene.poses[o.camera])[0];
    return prediction.map((v,i)=>v-o.uv[i]);
  });
}
export function bundleHuberCost(residual,huber=2) {
  if(!(huber>0)||!Number.isFinite(huber)||residual.length%2)throw new RangeError('Positive Huber threshold and paired residuals required');
  let cost=0;
  for(let i=0;i<residual.length;i+=2){const length=Math.hypot(residual[i],residual[i+1]);cost+=length<=huber?.5*length*length:huber*(length-.5*huber);}
  return cost;
}
function bundleLeastSquares(matrix,target) {
  // Householder QR solves the same damped augmented least-squares system as
  // NumPy lstsq without squaring its condition number in normal equations.
  const a=matrix.map((row,i)=>[...row,target[i]]),m=a.length,n=matrix[0].length;
  for(let k=0;k<n;k++){
    const length=Math.hypot(...a.slice(k).map(row=>row[k]));
    if(!(length>1e-14))throw new RangeError('Singular augmented bundle system');
    const alpha=a[k][k]>=0?-length:length,v=a.slice(k).map(row=>row[k]);v[0]-=alpha;
    const inverseLength=1/Math.hypot(...v);for(let i=0;i<v.length;i++)v[i]*=inverseLength;
    for(let j=k;j<=n;j++){
      let projection=0;for(let i=k;i<m;i++)projection+=v[i-k]*a[i][j];
      for(let i=k;i<m;i++)a[i][j]-=2*v[i-k]*projection;
    }
  }
  const solution=Array(n).fill(0);
  for(let i=n-1;i>=0;i--){let value=a[i][n];for(let j=i+1;j<n;j++)value-=a[i][j]*solution[j];solution[i]=value/a[i][i];}
  return solution;
}
export function bundleStep(parameters,study,{huber=2,damping=.1,epsilon=1e-5}={}) {
  if(!(damping>0)||!Number.isFinite(damping)||!(epsilon>0)||!Number.isFinite(epsilon))throw new RangeError('Positive finite damping and derivative step required');
  const scales=bundleScales(parameters,study),residual=bundleResidual(parameters,study),weights=[];
  const costBefore=bundleHuberCost(residual,huber);
  for(let i=0;i<residual.length;i+=2)weights.push(Math.min(1,huber/Math.max(Math.hypot(residual[i],residual[i+1]),1e-15)));
  // Differentiate the raw pixel residual. IRLS weights stay fixed throughout
  // this linear solve; differentiating a robust-transformed residual differs.
  const columns=parameters.map((_,i)=>{
    const plus=[...parameters],minus=[...parameters];plus[i]+=epsilon*scales[i];minus[i]-=epsilon*scales[i];
    const a=bundleResidual(plus,study),b=bundleResidual(minus,study);
    return a.map((v,j)=>(v-b[j])/(2*epsilon));
  });
  const jacobian=transpose(columns),count=parameters.length;
  const augmented=jacobian.map((row,i)=>row.map(v=>v*Math.sqrt(weights[Math.floor(i/2)])));
  const target=residual.map((v,i)=>-v*Math.sqrt(weights[Math.floor(i/2)]));
  for(let i=0;i<count;i++){augmented.push(Array.from({length:count},(_,j)=>i===j?Math.sqrt(damping):0));target.push(0);}
  const delta=bundleLeastSquares(augmented,target),candidate=parameters.map((v,i)=>v+scales[i]*delta[i]);
  let costCandidate=Infinity;
  try{costCandidate=bundleHuberCost(bundleResidual(candidate,study),huber);if(!Number.isFinite(costCandidate))costCandidate=Infinity;}catch{}
  const accepted=costCandidate<costBefore;
  return {parameters:accepted?candidate:[...parameters],candidate,delta_scaled:delta,jacobian_scaled:jacobian,
    parameter_scales:scales,weights,residual,cost_before:costBefore,cost_candidate:costCandidate,accepted,damping,
    next_damping:accepted?Math.max(1e-10,damping/3):damping*10,converged:norm(delta)<1e-8,
    rms_px:Math.sqrt(dot(residual,residual)/study.observations.length)};
}
export function bundleMetrics(parameters,study) {
  const scene=unpackBundle(parameters,study),errors=bundleResidual(parameters,study);
  const prediction=projectWorld(scene.points,study.K,study.testPose),truth=study.testPixels;
  const centres=scene.poses.map(p=>cameraCenter(poseMatrix(p))),correct=study.poses.map(p=>cameraCenter(poseMatrix(p)));
  const angles=scene.poses.map((pose,i)=>{
    const relative=multiply(eulerMatrix(pose.slice(0,3)),transpose(eulerMatrix(study.poses[i].slice(0,3))));
    const trace=relative[0][0]+relative[1][1]+relative[2][2];
    return Math.acos(Math.max(-1,Math.min(1,(trace-1)/2)))*180/Math.PI;
  });
  return {fit:Math.sqrt(dot(errors,errors)/study.observations.length),
    test:Math.sqrt(prediction.reduce((s,p,i)=>s+norm(p.map((v,j)=>v-truth[i][j]))**2,0)/prediction.length),
    shape:Math.sqrt(scene.points.reduce((s,p,i)=>s+norm(p.map((v,j)=>v-study.points[i][j]))**2,0)/scene.points.length),
    camera:Math.sqrt(centres.reduce((s,p,i)=>s+norm(p.map((v,j)=>v-correct[i][j]))**2,0)/centres.length),
    rotation:Math.sqrt(dot(angles,angles)/angles.length),...scene};
}
