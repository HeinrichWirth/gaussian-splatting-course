import {validateFlatScene,flatSceneImage} from './render-foundations.js';
import {manualScene,renderImage} from './render-scene.js';

const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
export function flatTarget(size=24){
  if(!Number.isInteger(size)||size<8||size>128)throw Error('size must be integer in [8,128]');
  const image=new Float64Array(size*size*3).fill(1);
  for(let y=0;y<size;y++)for(let x=0;x<size;x++){let c=null,X=x/(size-1),Y=y/(size-1);if((X-.30)**2+(Y-.35)**2<.20**2)c=[.75,.08,.03];if(X>.51&&X<.87&&Y>.48&&Y<.82)c=[.04,.18,.65];if(c)image.set(c,3*(y*size+x));}return image;
}
export function flatInitial(target,width=24,height=24,count=16,placement='grid',seed=7){
  if(target.length!==width*height*3||!Array.from(target).every(x=>Number.isFinite(x)&&x>=0&&x<=1)||!Number.isInteger(count)||count<1||count>64)throw Error('invalid image or count');
  if(!['grid','random','center'].includes(placement))throw Error('invalid placement');
  let r=seed>>>0||1;const random=()=>{r^=r<<13;r^=r>>>17;r^=r<<5;return (r>>>0)/4294967296;};const side=Math.ceil(Math.sqrt(count)),layers=[];
  for(let i=0;i<count;i++){let x,y;if(placement==='grid'){x=(i%side+.5)*width/side-.5;y=(Math.floor(i/side)+.5)*height/side-.5;}else if(placement==='random'){x=random()*(width-1);y=random()*(height-1);}else{x=(width-1)/2+(random()-.5)*2;y=(height-1)/2+(random()-.5)*2;}const p=3*(clamp(Math.floor(y+.5),0,height-1)*width+clamp(Math.floor(x+.5),0,width-1));layers.push({name:'splat-'+(i+1),center_px:[x,y],scales_px:[width/(2*side),height/(2*side)],angle_deg:0,color_linear:Array.from(target.slice(p,p+3),v=>.8*v+.1),opacity:.65});}
  return {format:'gs-course-flat-linear-v1',size_px:[width,height],background_linear:[1,1,1],layers};
}
export function flatLossGradient(input,target){
  const scene=validateFlatScene(input),[w,h]=scene.size_px,N=w*h;
  if(scene.layers.some(s=>s.angle_deg!==0))throw Error('L01 fixes all angles at zero');
  if(target.length!==N*3||!Array.from(target).every(x=>Number.isFinite(x)&&x>=0&&x<=1))throw Error('target does not match scene');
  const image=new Float64Array(N*3),T=new Float64Array(N).fill(1),cached=[];
  for(const s of scene.layers){const a=new Float64Array(N),g=new Float64Array(N),before=T.slice();for(let p=0;p<N;p++){const dx=p%w-s.center_px[0],dy=Math.floor(p/w)-s.center_px[1];g[p]=Math.exp(-.5*((dx/s.scales_px[0])**2+(dy/s.scales_px[1])**2));a[p]=s.opacity*g[p];for(let c=0;c<3;c++)image[3*p+c]+=T[p]*a[p]*s.color_linear[c];T[p]*=1-a[p];}cached.push({a,g,before});}
  const adjoint=new Float64Array(N*3),behind=new Float64Array(N*3);let loss=0;
  for(let p=0;p<N;p++)for(let c=0;c<3;c++){image[3*p+c]+=T[p]*scene.background_linear[c];behind[3*p+c]=scene.background_linear[c];const d=image[3*p+c]-target[3*p+c];loss+=d*d/(N*3);adjoint[3*p+c]=2*d/(N*3);}
  const gradients=[];for(let i=scene.layers.length-1;i>=0;i--){const s=scene.layers[i],{a,g,before}=cached[i],grad={center_px:[0,0],scales_px:[0,0],color_linear:[0,0,0],opacity:0};for(let p=0;p<N;p++){let da=0;for(let c=0;c<3;c++){da+=adjoint[3*p+c]*before[p]*(s.color_linear[c]-behind[3*p+c]);grad.color_linear[c]+=adjoint[3*p+c]*before[p]*a[p];behind[3*p+c]=a[p]*s.color_linear[c]+(1-a[p])*behind[3*p+c];}const d=[p%w-s.center_px[0],Math.floor(p/w)-s.center_px[1]];for(let k=0;k<2;k++){grad.center_px[k]+=da*a[p]*d[k]/s.scales_px[k]**2;grad.scales_px[k]+=da*a[p]*d[k]**2/s.scales_px[k]**3;}grad.opacity+=da*g[p];}gradients.unshift(grad);}return {loss,image,gradients};
}
export function flatStep(scene,target,rate=1){
  if(!Number.isFinite(rate)||rate<0||rate>20)throw Error('rate must lie in [0,20]');
  const result=flatLossGradient(scene,target),next=structuredClone(scene),bound=Math.max(...scene.size_px);
  next.layers.forEach((s,i)=>{const g=result.gradients[i];for(const [name,base,low,high] of [['center_px',20,-bound,2*bound],['scales_px',5,.25,bound],['color_linear',3,0,1]])s[name]=s[name].map((v,k)=>clamp(v-rate*base*g[name][k],low,high));s.opacity=clamp(s.opacity-rate*3*g.opacity,0,1);});return next;
}
export function onePixelChain(center=0,position=1,scale=1,opacity=.5,color=.2,background=1,target=.6){
  if(scale<=0||![center,position,scale,opacity,color,background,target].every(Number.isFinite))throw Error('finite values and positive scale required');
  const displacement=position-center,weight=Math.exp(-.5*(displacement/scale)**2),alpha=opacity*weight,prediction=alpha*color+(1-alpha)*background,residual=prediction-target,factors=[2*residual,color-background,opacity,weight,displacement/scale**2];return {displacement,weight,alpha,prediction,residual,loss:residual**2,gradient_center:factors.reduce((a,b)=>a*b,1),factors};
}
export function parameterTrace(logScale=Math.log(.5),logitOpacity=0,raw=[2,0,0,1]){
  if(raw.length!==4||!raw.every(Number.isFinite)||Math.hypot(...raw)<1e-12||![logScale,logitOpacity].every(Number.isFinite))throw Error('finite parameters and nonzero quaternion required');
  const scale=Math.exp(logScale),opacity=1/(1+Math.exp(-logitOpacity)),norm=Math.hypot(...raw),q=raw.map(x=>x/norm);
  return {scale,opacity,scale_derivative:scale,opacity_derivative:opacity*(1-opacity),quaternion:q,quaternion_norm:norm,normalization_jacobian:q.map((v,i)=>q.map((w,j)=>((i===j?1:0)-v*w)/norm))};
}
export function parameterScene(values={},cameraX=0){
  const p={center_x:.15,depth:4,log_scale:Math.log(.6),logit_opacity:Math.log(.6/.4),quaternion_z:1,ray_scale:1,...values},trace=parameterTrace(p.log_scale,p.logit_opacity,[2,0,0,p.quaternion_z]),k=p.ray_scale,s=manualScene();
  s.image_size_px=[17,13];s.camera.intrinsics=[16,16,8,6];s.camera.center=[cameraX,0,0];s.splats=[{id:'shared',center:[p.center_x*k,0,p.depth*k],scales:[trace.scale*k,.25*k,.15*k],rotation_wxyz:trace.quaternion,opacity:trace.opacity,color_linear:[.7,.1,.2]}];return s;
}
export function parameterLoss(values={},cameras=[0,.8]){
  const per_camera=cameras.map(c=>{const a=renderImage(parameterScene(values,c)).linear,b=renderImage(parameterScene({},c)).linear;return a.reduce((sum,x,i)=>sum+(x-b[i])**2/a.length,0);});return {per_camera,mean:per_camera.reduce((a,b)=>a+b,0)/per_camera.length};
}
export function adamStep(state,gradient,rate=.1,beta1=.9,beta2=.999,epsilon=1e-8){
  if(![gradient,rate,beta1,beta2,epsilon,state.parameter,state.m,state.v,state.step].every(Number.isFinite)||beta1<0||beta1>=1||beta2<0||beta2>=1||rate<0||epsilon<=0||state.v<0||!Number.isInteger(state.step)||state.step<0)throw Error('invalid Adam inputs');
  const t=state.step+1,m=beta1*state.m+(1-beta1)*gradient,v=beta2*state.v+(1-beta2)*gradient**2,cm=1-beta1**t,cv=1-beta2**t,mh=m/cm,vh=v/cv,denominator=Math.sqrt(vh)+epsilon,update=rate*mh/denominator;
  return {parameter:state.parameter-update,m,v,step:t,gradient,rate,m_correction:cm,v_correction:cv,m_hat:mh,v_hat:vh,denominator,update};
}
export function adamCheckpoint(state={parameter:0,m:0,v:0,step:0},target=1,initialRate=.1,decay=.95,beta1=.9,beta2=.999,epsilon=1e-8){return {format:'gs-course-scalar-adam-v1',state:Object.fromEntries(['parameter','m','v','step'].map(k=>[k,state[k]])),target,initial_rate:initialRate,decay,beta1,beta2,epsilon};}
export function continueAdam(checkpoint,steps=1){
  const c=structuredClone(checkpoint);if(c.format!=='gs-course-scalar-adam-v1'||!Number.isInteger(steps)||steps<0||steps>10000||!['target','initial_rate','decay','beta1','beta2','epsilon'].every(k=>typeof c[k]==='number'&&Number.isFinite(c[k]))||c.decay<=0||c.decay>1)throw Error('invalid Adam checkpoint');
  const history=[];for(let i=0;i<steps;i++){const s=c.state,row=adamStep(s,s.parameter-c.target,c.initial_rate*c.decay**s.step,c.beta1,c.beta2,c.epsilon);c.state=Object.fromEntries(['parameter','m','v','step'].map(k=>[k,row[k]]));history.push(row);}return {checkpoint:c,history};
}
