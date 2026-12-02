// Same affine, centre-sorted forward model as render_scene.py.
import {linearToSrgb,srgbToLinear} from './camera-math.js';
import {compositeFrontToBack,gaussian2dTrace} from './render-foundations.js';
import {normalizeQuaternion,covarianceFromScaleRotation,projectGaussian,intrinsicsTuple,conicFromCovariance,cameraGeometry} from './render-geometry.js';
import {evaluateSH,filterCovariance} from './render-appearance.js';
export const FORMAT='gs-course-render-v1';
const eye=()=>[[1,0,0],[0,1,0],[0,0,1]],clip=x=>Math.max(0,Math.min(1,x));
function array(value,n,name){if(!Array.isArray(value)||value.length!==n||!value.every(Number.isFinite))throw Error(name+' must contain '+n+' finite numbers');return [...value];}
function rgb(value,name){const a=array(value,3,name);if(a.some(x=>x<0||x>1))throw Error(name+' must lie in [0,1]');return a;}
export function validateScene(scene){
  if(scene?.format!==FORMAT||scene.color_space!=='linear-srgb'||scene.camera_axes!=='right-down-forward')throw Error('Expected gs-course-render-v1 with linear-srgb and right-down-forward conventions');
  const size=array(scene.image_size_px,2,'image size');if(size.some(x=>!Number.isInteger(x)||x<1||x>2048))throw Error('Image dimensions must be integers in [1,2048]');
  const c=scene.camera,K=intrinsicsTuple(c.intrinsics),C=array(c.center,3,'camera center'),R=c.world_to_camera;
  cameraGeometry([0,0,1],eye(),R,C);
  const near=c.near??.05;if(!Number.isFinite(near)||near<=0)throw Error('Near must be positive');
  if(!Array.isArray(scene.splats)||scene.splats.length>4096)throw Error('At most 4096 splats supported');
  const ids=new Set(),splats=scene.splats.map(s=>{
    if(typeof s.id!=='string'||!s.id||ids.has(s.id))throw Error('Unique nonempty splat IDs required');ids.add(s.id);
    const center=array(s.center,3,'center'),scales=array(s.scales,3,'scales'),q=normalizeQuaternion(s.rotation_wxyz);
    covarianceFromScaleRotation(scales,q);
    if(!Number.isFinite(s.opacity)||s.opacity<0||s.opacity>1)throw Error('Opacity must lie in [0,1]');
    const item={id:s.id,center,scales,rotation_wxyz:q,opacity:s.opacity,color_linear:rgb(s.color_linear,'color')};
    if(s.sh_coefficients!==undefined){if(!Array.isArray(s.sh_coefficients)||![1,4,9,16].includes(s.sh_coefficients.length))throw Error('SH needs 1,4,9 or 16 RGB coefficients');item.sh_coefficients=s.sh_coefficients.map(row=>array(row,3,'SH coefficients'));}
    return item;
  });
  const out={format:FORMAT,camera_axes:'right-down-forward',color_space:'linear-srgb',image_size_px:size,background_linear:rgb(scene.background_linear,'background'),camera:{intrinsics:[...K],center:C,world_to_camera:R.map(r=>[...r]),near},splats};
  if(scene.provenance!==undefined)out.provenance=structuredClone(scene.provenance);return out;
}
export const sceneDumps=scene=>JSON.stringify(validateScene(scene),null,2);
export const sceneLoads=text=>validateScene(JSON.parse(text));
export function manualScene(){return {format:FORMAT,camera_axes:'right-down-forward',color_space:'linear-srgb',image_size_px:[9,7],background_linear:[1,1,1],camera:{intrinsics:[8,8,4,3],center:[0,0,0],world_to_camera:eye(),near:.05},splats:[{id:'red',center:[0,0,4],scales:[.5,.5,.25],rotation_wxyz:[1,0,0,0],opacity:.5,color_linear:[1,0,0]},{id:'blue',center:[0,0,6],scales:[.75,.75,.3],rotation_wxyz:[1,0,0,0],opacity:.5,color_linear:[0,0,1]}]};}
export function prepareScene(scene,filterMode='point'){
  scene=validateScene(scene);if(!['point','gaussian','box'].includes(filterMode))throw Error('Unknown filter');
  const camera=scene.camera,projected=[],clipped=[];
  scene.splats.forEach((s,index)=>{
    const p=projectGaussian(s.center,covarianceFromScaleRotation(s.scales,s.rotation_wxyz),{worldToCamera:camera.world_to_camera,cameraCenter:camera.center,intrinsics:camera.intrinsics,near:camera.near,imageSize:scene.image_size_px});
    if(!p.valid){clipped.push({id:s.id,depth:p.depth,reason:p.reason});return;}
    const raw=s.sh_coefficients?evaluateSH(s.sh_coefficients,s.center.map((v,j)=>v-camera.center[j])):s.color_linear;
    let amplitude=1;
    if(filterMode==='gaussian'){const f=filterCovariance(p.covariance);p.covariance=f.covariance;p.conic=conicFromCovariance(p.covariance).conic;amplitude=f.amplitude_scale;}
    projected.push({...p,id:s.id,index,opacity:s.opacity,color_linear:raw.map(clip),raw_color_linear:raw,amplitude});
  });
  projected.sort((a,b)=>a.depth-b.depth||a.index-b.index);return {scene,projected,clipped};
}
function ledger(prepared,pixel){
  pixel=array(pixel,2,'pixel');const {scene,projected,clipped}=prepared,details=[],alphas=[];
  for(const p of projected){const trace=gaussian2dTrace(pixel,p.center,p.covariance),weight=trace.weight*p.amplitude;alphas.push(p.opacity*weight);details.push({id:p.id,depth:p.depth,center_px:p.center,covariance_px2:p.covariance,...trace,filtered_weight:weight,amplitude:p.amplitude,color_linear:p.color_linear,raw_color_linear:p.raw_color_linear,support_crosses_near:p.supportCrossesNear});}
  const result=compositeFrontToBack(projected.map(p=>p.color_linear),alphas,scene.background_linear);
  result.layers=result.layers.map((l,i)=>({...details[i],...l}));result.color_srgb=linearToSrgb(result.color_linear.map(clip));result.clipped=clipped;return result;
}
export function pixelLedger(scene,pixel,filterMode='point'){if(filterMode==='box')throw Error('Box integration needs pixelAverage');return ledger(prepareScene(scene,filterMode),pixel);}
function offsets(samples){if(!Number.isInteger(samples)||samples<1||samples>64)throw Error('Samples must be an integer in [1,64]');return Array.from({length:samples},(_,i)=>(i+.5)/samples-.5);}
function sample(prepared,x,y){
  let T=1;const color=[0,0,0];for(const p of prepared.projected){const dx=x-p.center[0],dy=y-p.center[1],q=p.conic[0][0]*dx*dx+2*p.conic[0][1]*dx*dy+p.conic[1][1]*dy*dy,alpha=p.opacity*p.amplitude*Math.exp(-.5*Math.max(0,q));for(let j=0;j<3;j++)color[j]+=T*alpha*p.color_linear[j];T*=1-alpha;}
  return color.map((v,j)=>v+T*prepared.scene.background_linear[j]);
}
export function pixelAverage(scene,pixel,samples=16){array(pixel,2,'pixel');const p=prepareScene(scene),o=offsets(samples),result=[0,0,0];for(const dy of o)for(const dx of o){const c=sample(p,pixel[0]+dx,pixel[1]+dy);for(let j=0;j<3;j++)result[j]+=c[j]/o.length**2;}return result;}
export function renderImage(scene,filterMode='point',samples=8){
  const prepared=prepareScene(scene,filterMode),[width,height]=prepared.scene.image_size_px,o=filterMode==='box'?offsets(samples):[0],linear=new Float64Array(width*height*3),srgb=new Uint8ClampedArray(width*height*4);
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    const c=[0,0,0];for(const dy of o)for(const dx of o){const value=sample(prepared,x+dx,y+dy);for(let j=0;j<3;j++)c[j]+=value[j]/o.length**2;}
    const i=y*width+x;for(let j=0;j<3;j++)linear[3*i+j]=c[j];const enc=linearToSrgb(c.map(clip));for(let j=0;j<3;j++)srgb[4*i+j]=Math.round(255*enc[j]);srgb[4*i+3]=255;
  }
  return {width,height,linear,srgb};
}
export function sceneFromSfm(source,{viewId=null,width=160,maxPoints=256,opacity=.6,radiusPx=1.2}={}){
  if(source?.format!=='gs-course-sfm-v1'||source.conventions?.camera_axes!=='x right, y down, z forward'||source.conventions?.pixel_centers!=='integer coordinates')throw Error('Unsupported SfM format/conventions');
  if(!Number.isInteger(width)||width<1||width>2048||!Number.isInteger(maxPoints)||maxPoints<1||maxPoints>4096||!Number.isFinite(radiusPx)||radiusPx<=0)throw Error('Invalid preview dimensions/count/radius');
  const view=source.views.find(v=>viewId===null||v.id===viewId);if(!view)throw Error('View not found');
  const camera=source.cameras.find(c=>c.id===view.camera_id),d=camera.distortion??{};
  if(!['PINHOLE','SIMPLE_PINHOLE'].includes(camera.model)||['k1','k2','p1','p2','k3','k4','k5','k6'].some(k=>Number(d[k]??0)!==0))throw Error('An undistorted PINHOLE camera is required');
  const [oldW,oldH]=camera.image_size_px,height=Math.max(1,Math.round(oldH*width/oldW)),sx=width/oldW,sy=height/oldH,[fx,fy,cx,cy]=intrinsicsTuple(camera.K),K=[fx*sx,fy*sy,(cx+.5)*sx-.5,(cy+.5)*sy-.5],R=view.world_to_camera.R,C=view.camera_to_world.C;
  const candidates=[...source.points].sort((a,b)=>a.id-b.id).map(p=>[p,R[2].reduce((s,v,j)=>s+v*(p.xyz[j]-C[j]),0)]).filter(([,z])=>z>0),count=Math.min(maxPoints,candidates.length),splats=[];
  for(let i=0;i<count;i++){const [p,z]=candidates[count===1?0:Math.floor(i*(candidates.length-1)/(count-1))],scale=radiusPx*z/Math.sqrt(K[0]*K[1]);splats.push({id:String(p.id),center:p.xyz,scales:[scale,scale,scale],rotation_wxyz:[1,0,0,0],opacity,color_linear:srgbToLinear(p.rgb.map(v=>v/255))});}
  return validateScene({format:FORMAT,camera_axes:'right-down-forward',color_space:'linear-srgb',image_size_px:[width,height],background_linear:[1,1,1],camera:{intrinsics:K,center:C,world_to_camera:R,near:candidates.length?Math.min(...candidates.map(c=>c[1]))*.01:.05},splats,provenance:{kind:'untrained-sfm-preview',source_view:view.name,world_scale:'unknown',selection:'evenly spaced point IDs',radius_px:radiusPx,source_points:source.points.length,rendered_points:splats.length}});
}
