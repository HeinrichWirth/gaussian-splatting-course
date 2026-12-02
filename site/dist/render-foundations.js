// S01–S03: peak-one kernels and straight linear RGB; x right, y down.
const finite=(x,name)=>{if(typeof x!=='number'||!Number.isFinite(x))throw new RangeError(`${name} must be finite`);return x;};
const vector=(x,n,name)=>{if(!Array.isArray(x)||x.length!==n)throw new RangeError(`${name} must have ${n} entries`);return x.map(v=>finite(v,name));};
const unit=(x,name)=>{finite(x,name);if(x<0||x>1)throw new RangeError(`${name} must be in [0, 1]`);return x;};
const rgb=(x,name)=>vector(x,3,name).map(v=>unit(v,name));
const positive=(x,name)=>{finite(x,name);if(x<=0)throw new RangeError(`${name} must be positive`);return x;};
const keys=(x,names)=>x&&typeof x==='object'&&!Array.isArray(x)&&Object.keys(x).length===names.length&&names.every(k=>Object.hasOwn(x,k));

export function gaussian1d(x,mu=0,sigma=1){
  finite(mu,'mu');positive(sigma,'sigma');
  if(Array.isArray(x))return x.map(v=>gaussian1d(v,mu,sigma));
  finite(x,'x');return Math.exp(-.5*((x-mu)/sigma)**2);
}
export function gaussianTrace(x,mu=0,sigma=1){
  finite(x,'x');finite(mu,'mu');positive(sigma,'sigma');
  const delta=x-mu,relative=delta/sigma,squared=relative*relative;
  [delta,relative,squared].forEach(v=>finite(v,'trace intermediate'));
  const exponent=-squared/2;
  return {delta,relative,squared,exponent,weight:Math.exp(exponent)};
}
export function gaussianRadius(weight,sigma=1){
  positive(weight,'weight');positive(sigma,'sigma');if(weight>1)throw new RangeError('weight must be <= 1');
  return finite(sigma*Math.sqrt(-2*Math.log(weight)),'radius');
}
function covariance(matrix){
  if(!Array.isArray(matrix)||matrix.length!==2)throw new RangeError('covariance must be 2 by 2');
  const row0=vector(matrix[0],2,'covariance'),row1=vector(matrix[1],2,'covariance');
  const a=row0[0],c=row1[1],scale=Math.max(...row0.map(Math.abs),...row1.map(Math.abs));
  if(scale===0||Math.abs(row0[1]-row1[0])>1e-12*scale)throw new RangeError('covariance must be symmetric positive definite');
  const b=row0[1]/2+row1[0]/2;
  // Scaled Cholesky avoids overflowing a*c for the validity check.
  if(a<=0||c<=0||c/scale-(b/scale)*(b/a)<=0)throw new RangeError('covariance must be positive definite');
  return [[a,b],[b,c]];
}
export function covariance2d(scales=[2,1],angleDeg=0){
  const [s1,s2]=vector(scales,2,'scales').map(v=>positive(v,'scale'));
  const angle=(finite(angleDeg,'angle_deg')%360)*Math.PI/180,c=Math.cos(angle),s=Math.sin(angle);
  const a=s1*s1,d=s2*s2,b=c*s*(a-d);
  return covariance([[c*c*a+s*s*d,b],[b,s*s*a+c*c*d]]);
}
export function covarianceFromSamples(points){
  if(!Array.isArray(points)||points.length===0)throw new RangeError('points must be a nonempty N by 2 array');
  points=points.map(p=>vector(p,2,'point'));
  const mean=[0,1].map(k=>finite(points.reduce((s,p)=>s+p[k],0)/points.length,'mean'));
  const deviations=points.map(p=>p.map((v,k)=>v-mean[k]));
  const matrix=[0,1].map(i=>[0,1].map(j=>finite(deviations.reduce((s,d)=>s+d[i]*d[j],0)/points.length,'covariance')));
  return {mean,deviations,covariance:matrix};
}
function solve2(matrix,d){
  // Cholesky solve: L z=d followed by L^T v=z.
  const a=Math.sqrt(matrix[0][0]),b=matrix[1][0]/a,c=Math.sqrt(matrix[1][1]-b*b);
  const z0=d[0]/a,z1=(d[1]-b*z0)/c,v1=z1/c,v0=(z0-b*v1)/a;
  return [v0,v1];
}
export function gaussian2d(points,center=[0,0],matrix=[[4,0],[0,1]]){
  center=vector(center,2,'center');matrix=covariance(matrix);
  const evaluate=p=>{
    if(Array.isArray(p)&&Array.isArray(p[0]))return p.map(evaluate);
    const d=vector(p,2,'point').map((v,i)=>v-center[i]),v=solve2(matrix,d);
    const q=d[0]*v[0]+d[1]*v[1],result=Math.exp(-.5*Math.max(0,q));
    if(Number.isNaN(result))throw new RangeError('Gaussian calculation exceeds numeric range');
    return result;
  };
  return evaluate(points);
}
export function gaussian2dTrace(point,center=[0,0],matrix=[[4,0],[0,1]]){
  point=vector(point,2,'point');center=vector(center,2,'center');matrix=covariance(matrix);
  const a=matrix[0][0],b=matrix[0][1],c=matrix[1][1],determinant=finite(a*c-b*b,'determinant');
  if(determinant<=0)throw new RangeError('determinant exceeds numeric range');
  const inverse=[[c/determinant,-b/determinant],[-b/determinant,a/determinant]];
  inverse.flat().forEach(v=>finite(v,'inverse'));
  const delta=point.map((v,i)=>v-center[i]),transformed=inverse.map(row=>row[0]*delta[0]+row[1]*delta[1]);
  const squared=finite(delta[0]*transformed[0]+delta[1]*transformed[1],'squared');
  return {delta,covariance:matrix,determinant,inverse,transformed,squared,exponent:-squared/2,weight:Math.exp(-Math.max(0,squared)/2)};
}
export function compositeFrontToBack(colorsLinear,alphas,backgroundLinear=[1,1,1]){
  if(!Array.isArray(alphas)||!Array.isArray(colorsLinear)||colorsLinear.length!==alphas.length)throw new RangeError('one RGB row is required per alpha');
  alphas=alphas.map(v=>unit(v,'alpha'));colorsLinear=colorsLinear.map(v=>rgb(v,'color_linear'));
  const background=rgb(backgroundLinear,'background_linear'),color=[0,0,0],layers=[];
  let transmittance=1;
  for(let index=0;index<alphas.length;index++){
    const alpha=alphas[index],before=transmittance,effective=before*alpha;
    const contribution=colorsLinear[index].map(v=>v*effective);
    contribution.forEach((v,k)=>color[k]+=v);transmittance=before*(1-alpha);
    layers.push({index,alpha,transmittance_before:before,effective_weight:effective,contribution,transmittance_after:transmittance});
  }
  const backgroundContribution=background.map(v=>v*transmittance);
  // Remove endpoint roundoff from an otherwise bounded convex combination.
  return {color_linear:color.map((v,k)=>Math.max(0,Math.min(1,v+backgroundContribution[k]))),layers,transmittance,
    background_contribution:backgroundContribution,weight_sum:layers.reduce((s,l)=>s+l.effective_weight,0)+transmittance};
}

export const FLAT_FORMAT='gs-course-flat-linear-v1';
export function validateFlatScene(scene){
  if(!keys(scene,['format','size_px','background_linear','layers'])||scene.format!==FLAT_FORMAT)throw new RangeError(`scene must use ${FLAT_FORMAT} and exactly its fields`);
  const size=vector(scene.size_px,2,'size_px');
  if(size.some(v=>!Number.isInteger(v)||v<1||v>2048))throw new RangeError('size_px must contain width/height integers in [1, 2048]');
  const background=rgb(scene.background_linear,'background_linear');
  if(!Array.isArray(scene.layers)||scene.layers.length>256)throw new RangeError('layers must contain at most 256 entries');
  const layers=scene.layers.map(layer=>{
    if(!keys(layer,['name','center_px','scales_px','angle_deg','color_linear','opacity']))throw new RangeError('invalid layer fields');
    if(typeof layer.name!=='string'||!layer.name.trim()||layer.name.length>80)throw new RangeError('layer name must contain 1 to 80 characters');
    const center=vector(layer.center_px,2,'center_px'),scales=vector(layer.scales_px,2,'scales_px');
    covariance2d(scales,layer.angle_deg);
    return {name:layer.name,center_px:center,scales_px:scales,angle_deg:layer.angle_deg,
      color_linear:rgb(layer.color_linear,'color_linear'),opacity:unit(layer.opacity,'opacity')};
  });
  return {format:FLAT_FORMAT,size_px:size,background_linear:background,layers};
}
export const flatSceneDumps=scene=>JSON.stringify(validateFlatScene(scene),null,2);
export function flatSceneLoads(text){
  if(typeof text!=='string'||text.length>1_000_000)throw new RangeError('scene JSON must be at most 1,000,000 characters');
  return validateFlatScene(JSON.parse(text));
}
function pixel(scene,point){
  point=vector(point,2,'point');
  const weights=scene.layers.map(l=>gaussian2d(point,l.center_px,covariance2d(l.scales_px,l.angle_deg)));
  const ledger=compositeFrontToBack(scene.layers.map(l=>l.color_linear),scene.layers.map((l,i)=>l.opacity*weights[i]),scene.background_linear);
  ledger.layers.forEach((row,i)=>Object.assign(row,{name:scene.layers[i].name,gaussian_weight:weights[i],opacity:scene.layers[i].opacity}));
  return ledger;
}
export const flatScenePixel=(scene,point)=>pixel(validateFlatScene(scene),point);
export function flatSceneImage(scene){
  scene=validateFlatScene(scene);
  const layers=scene.layers.map(l=>{
    const matrix=covariance2d(l.scales_px,l.angle_deg),a=Math.sqrt(matrix[0][0]),b=matrix[1][0]/a,c=Math.sqrt(matrix[1][1]-b*b);
    return {...l,a,b,c};
  });
  return Array.from({length:scene.size_px[1]},(_,y)=>Array.from({length:scene.size_px[0]},(_,x)=>{
    const color=[0,0,0];let transmittance=1;
    for(const l of layers){
      const dx=x-l.center_px[0],dy=y-l.center_px[1],z0=dx/l.a,z1=(dy-l.b*z0)/l.c;
      const alpha=l.opacity*Math.exp(-.5*(z0*z0+z1*z1)),weight=transmittance*alpha;
      for(let k=0;k<3;k++)color[k]+=weight*l.color_linear[k];
      transmittance*=1-alpha;
    }
    return color.map((v,k)=>Math.max(0,Math.min(1,v+transmittance*scene.background_linear[k])));
  }));
}
