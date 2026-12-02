import {matVec,multiply,transpose,dot,norm} from './sfm-math.js';
const fail=message=>{throw new Error(message);};
const vector=(a,n)=>Array.isArray(a)&&a.length===n&&a.every(Number.isFinite);
const matrix=(a,n)=>Array.isArray(a)&&a.length===n&&a.every(r=>vector(r,n));
export function validateSfmScene(scene) {
  if(scene?.format!=='gs-course-sfm-v1')fail('Expected gs-course-sfm-v1');
  if(scene.conventions?.pixel_centers!=='integer coordinates'||scene.conventions?.camera_axes!=='x right, y down, z forward')fail('Unsupported coordinate convention');
  for(const key of ['cameras','views','points'])if(!Array.isArray(scene[key])||!scene[key].length)fail('Missing '+key);
  if(scene.points.length>100000||scene.views.length>5000)fail('This browser viewer supports at most 100000 points and 5000 views');
  const cameras=new Map(),views=new Map(),pointIds=new Set();let count=0;
  for(const camera of scene.cameras){if(!Number.isSafeInteger(camera.id)||cameras.has(camera.id)||!matrix(camera.K,3)||camera.K[0][0]<=0||camera.K[1][1]<=0||!vector(camera.image_size_px,2)||camera.image_size_px.some(v=>!Number.isInteger(v)||v<=0)||camera.K[0][1]!==0||camera.K[1][0]!==0||camera.K[2].some((v,i)=>v!==+(i===2)))fail('Invalid camera');
    for(const key of ['k1','k2','p1','p2','k3','k4','k5','k6'])if(!Number.isFinite(camera.distortion?.[key]))fail('Missing distortion coefficient');cameras.set(camera.id,camera);}
  for(const view of scene.views){const p=view.world_to_camera;if(!Number.isSafeInteger(view.id)||views.has(view.id)||!cameras.has(view.camera_id)||typeof view.name!=='string'||!matrix(p?.R,3)||!vector(p?.t,3))fail('Invalid camera pose');
    const rr=multiply(p.R,transpose(p.R));if(rr.some((row,i)=>row.some((v,j)=>Math.abs(v-+(i===j))>1e-5)))fail('Rotation is not orthonormal');
    const det=p.R[0][0]*(p.R[1][1]*p.R[2][2]-p.R[1][2]*p.R[2][1])-p.R[0][1]*(p.R[1][0]*p.R[2][2]-p.R[1][2]*p.R[2][0])+p.R[0][2]*(p.R[1][0]*p.R[2][1]-p.R[1][1]*p.R[2][0]);if(det<0)fail('Rotation reflects coordinates');views.set(view.id,view);}
  for(const point of scene.points){if(!Number.isSafeInteger(point.id)||pointIds.has(point.id)||!vector(point.xyz,3)||!vector(point.rgb,3)||point.rgb.some(v=>v<0||v>255)||!Number.isFinite(point.mean_error_px)||point.mean_error_px<0||!Array.isArray(point.observations)||point.observations.length<2)fail('Invalid point or track');pointIds.add(point.id);const seen=new Set(),viewIds=new Set();
    for(const o of point.observations){const key=o.view_id+':'+o.feature_id;if(!views.has(o.view_id)||!Number.isSafeInteger(o.feature_id)||o.feature_id<0||seen.has(key)||!vector(o.xy,2)||!vector(o.reprojection_xy,2)||!vector(o.residual_px,2)||!Number.isFinite(o.depth))fail('Invalid observation');seen.add(key);viewIds.add(o.view_id);if(++count>1000000)fail('Too many observations for this viewer');}if(viewIds.size<2)fail('A point requires at least two distinct views');}
  return {cameras,views,observations:count};
}
export function reprojectSfm(point,view,camera) {
  const p=matVec(view.world_to_camera.R,point.xyz).map((v,i)=>v+view.world_to_camera.t[i]),x=p[0]/p[2],y=p[1]/p[2],r2=x*x+y*y,r4=r2*r2,r6=r4*r2,d=camera.distortion;
  const radial=(1+d.k1*r2+d.k2*r4+d.k3*r6)/(1+d.k4*r2+d.k5*r4+d.k6*r6),xd=x*radial+2*d.p1*x*y+d.p2*(r2+2*x*x),yd=y*radial+d.p1*(r2+2*y*y)+2*d.p2*x*y;
  return {pixel:[camera.K[0][0]*xd+camera.K[0][2],camera.K[1][1]*yd+camera.K[1][2]],depth:p[2],cameraPoint:p};
}
export function auditSfmScene(scene) {
  const checked=validateSfmScene(scene);let nonpositive=0,count=0,sse=0,maxStoredDifference=0;
  for(const point of scene.points)for(const obs of point.observations){const view=checked.views.get(obs.view_id),camera=checked.cameras.get(view.camera_id),p=reprojectSfm(point,view,camera);if(p.depth<=0)nonpositive++;if(!p.pixel.every(Number.isFinite))fail('Projection is not finite');sse+=norm(p.pixel.map((v,i)=>v-obs.xy[i]))**2;maxStoredDifference=Math.max(maxStoredDifference,norm(p.pixel.map((v,i)=>v-obs.reprojection_xy[i])));count++;}
  return {count,rms:Math.sqrt(sse/count),maxStoredDifference,nonpositive};
}
