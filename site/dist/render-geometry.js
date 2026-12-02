// Column vectors, camera right/down/forward, scalar-first (w,x,y,z) quaternions.
const finite = (v,n,name) => {
  if (!Array.isArray(v) || v.length!==n || !v.every(Number.isFinite)) throw new Error(`${name} must contain ${n} finite numbers`);
  return v.slice();
};
const matrix = (a,n,name) => {
  if (!Array.isArray(a)||a.length!==n) throw new Error(`${name} must be ${n}x${n}`);
  return a.map(row=>finite(row,n,name));
};
const transpose=a=>a[0].map((_,j)=>a.map(row=>row[j]));
const multiply=(a,b)=>a.map(row=>transpose(b).map(col=>row.reduce((s,x,i)=>s+x*col[i],0)));
const mv=(a,v)=>a.map(row=>row.reduce((s,x,i)=>s+x*v[i],0));
const eye=()=>[[1,0,0],[0,1,0],[0,0,1]];
const det3=a=>a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1])-a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0])+a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0]);
function covariance(a,n) {
  a=matrix(a,n,'covariance');
  for(let i=0;i<n;i++)for(let j=0;j<n;j++)if(Math.abs(a[i][j]-a[j][i])>1e-14+1e-12*Math.abs(a[j][i]))throw new Error('covariance must be symmetric');
  a=a.map((row,i)=>row.map((x,j)=>(x+a[j][i])/2));
  const l=Array.from({length:n},()=>Array(n).fill(0));
  for(let i=0;i<n;i++)for(let j=0;j<=i;j++){
    let s=a[i][j];for(let k=0;k<j;k++)s-=l[i][k]*l[j][k];
    if(i===j){if(!(s>0))throw new Error('covariance must be positive definite');l[i][j]=Math.sqrt(s);}
    else l[i][j]=s/l[j][j];
  }
  return a;
}
function rotation(w){
  w=matrix(w,3,'world-to-camera rotation');
  const product=multiply(w,transpose(w));
  if(product.some((row,i)=>row.some((x,j)=>Math.abs(x-(i===j?1:0))>2e-10))||Math.abs(det3(w)-1)>2e-10)throw new Error('matrix must be a proper rotation');
  return w;
}
export function normalizeQuaternion(q){
  q=finite(q,4,'quaternion');const largest=Math.max(...q.map(Math.abs));
  if(largest===0)throw new Error('quaternion must be nonzero');
  q=q.map(x=>x/largest);const length=Math.hypot(...q);return q.map(x=>x/length);
}
export function axisAngleQuaternion(axis,angleDeg){
  axis=finite(axis,3,'axis');if(!Number.isFinite(angleDeg))throw new Error('angle must be finite');
  const scale=Math.max(...axis.map(Math.abs));if(scale===0)throw new Error('axis must be nonzero');
  axis=axis.map(x=>x/scale);const length=Math.hypot(...axis),half=angleDeg*Math.PI/360;
  return [Math.cos(half),...axis.map(x=>x/length*Math.sin(half))];
}
export function quaternionMatrix(q){
  const [w,x,y,z]=normalizeQuaternion(q);
  return [[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
    [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
    [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]];
}
export function covarianceFromScaleRotation(scales,q){
  scales=finite(scales,3,'scales');if(scales.some(x=>x<=0))throw new Error('scales must be positive');
  const basis=quaternionMatrix(q).map(row=>row.map((x,j)=>x*scales[j]));
  return covariance(multiply(basis,transpose(basis)),3);
}
export function gaussianShape(point,mean,cov){
  point=finite(point,3,'point');mean=finite(mean,3,'mean');cov=covariance(cov,3);
  const l=Array.from({length:3},()=>Array(3).fill(0)),h=[];
  for(let i=0;i<3;i++)for(let j=0;j<=i;j++){
    let v=cov[i][j];for(let k=0;k<j;k++)v-=l[i][k]*l[j][k];
    l[i][j]=i===j?Math.sqrt(v):v/l[j][j];
  }
  for(let i=0;i<3;i++){let v=point[i]-mean[i];for(let j=0;j<i;j++)v-=l[i][j]*h[j];h[i]=v/l[i][i];}
  return Math.exp(-.5*h.reduce((sum,x)=>sum+x*x,0));
}
export function principalAxes(cov){
  let a=covariance(cov,3),v=eye();
  for(let iteration=0;iteration<40;iteration++){
    let p=0,q=1;for(const [i,j]of [[0,2],[1,2]])if(Math.abs(a[i][j])>Math.abs(a[p][q])){p=i;q=j;}
    if(Math.abs(a[p][q])<1e-15*Math.max(...a.map((row,i)=>Math.abs(row[i]))))break;
    const angle=.5*Math.atan2(2*a[p][q],a[q][q]-a[p][p]),c=Math.cos(angle),s=Math.sin(angle),r=eye();
    r[p][p]=c;r[q][q]=c;r[p][q]=s;r[q][p]=-s;
    a=multiply(multiply(transpose(r),a),r);v=multiply(v,r);
  }
  const order=[0,1,2].sort((i,j)=>a[j][j]-a[i][i]);
  return {scales:order.map(i=>Math.sqrt(a[i][i])),directions:v.map(row=>order.map(i=>row[i]))};
}
export function intrinsicsTuple(k){
  if(Array.isArray(k)&&k.length===3){
    k=matrix(k,3,'intrinsics');if(k[0][1]!==0||k[1][0]!==0||k[2][0]!==0||k[2][1]!==0||k[2][2]!==1)throw new Error('K must be unskewed pinhole');
    k=[k[0][0],k[1][1],k[0][2],k[1][2]];
  }
  k=finite(k,4,'intrinsics');if(k[0]<=0||k[1]<=0)throw new Error('focal lengths must be positive');return k;
}
export function cameraGeometry(meanWorld,covarianceWorld,worldToCamera=null,cameraCenter=[0,0,0]){
  const w=rotation(worldToCamera??eye()),mean=finite(meanWorld,3,'mean'),c=finite(cameraCenter,3,'camera center'),cov=covariance(covarianceWorld,3);
  return [mv(w,mean.map((x,i)=>x-c[i])),multiply(multiply(w,cov),transpose(w))];
}
export function projectionJacobian(cameraXYZ,focal){
  const [x,y,z]=finite(cameraXYZ,3,'camera point');
  const [fx,fy]=typeof focal==='number'?[focal,focal]:finite(focal,2,'focal lengths');
  if(!(z>0&&Number.isFinite(fx)&&Number.isFinite(fy)&&fx>0&&fy>0))throw new Error('depth and focal lengths must be positive');
  return [[fx/z,0,-fx*x/(z*z)],[0,fy/z,-fy*y/(z*z)]];
}
export function conicFromCovariance(cov){
  cov=covariance(cov,2);const [[a,b],[,d]]=cov,determinant=a*d-b*b;
  if(!Number.isFinite(determinant)||determinant<=0)throw new Error('projected covariance is numerically singular');
  return {conic:[[d/determinant,-b/determinant],[-b/determinant,a/determinant]],determinant};
}
function dimensions(size){size=finite(size,2,'image size');if(size.some(x=>x<=0||!Number.isInteger(x)))throw new Error('dimensions must be positive integers');return size;}
export function footprintIntersectsImage(center,conic,imageSize,supportSigma=3){
  center=finite(center,2,'screen center');conic=covariance(conic,2);const size=dimensions(imageSize);
  if(!Number.isFinite(supportSigma)||supportSigma<=0)throw new Error('supportSigma must be positive');
  const lo=center.map(x=>-.5-x),hi=size.map((x,i)=>x-.5-center[i]);
  if(lo.every(x=>x<=0)&&hi.every(x=>x>=0))return true;
  const clip=(x,a,b)=>Math.max(a,Math.min(b,x)),candidates=[];
  for(const x of [lo[0],hi[0]])candidates.push([x,clip(-conic[0][1]*x/conic[1][1],lo[1],hi[1])]);
  for(const y of [lo[1],hi[1]])candidates.push([clip(-conic[0][1]*y/conic[0][0],lo[0],hi[0]),y]);
  return Math.min(...candidates.map(p=>p[0]**2*conic[0][0]+2*p[0]*p[1]*conic[0][1]+p[1]**2*conic[1][1]))<=supportSigma**2;
}
export function projectGaussian(meanWorld,covarianceWorld,options={}){
  const {worldToCamera=null,cameraCenter=[0,0,0],intrinsics=[80,80,100,60],near=.05,imageSize=null,supportSigma=3,pixelVariance=0}=options;
  if(!Number.isFinite(near)||near<0||!Number.isFinite(supportSigma)||supportSigma<=0||!Number.isFinite(pixelVariance)||pixelVariance<0)throw new Error('invalid projection limits');
  const [fx,fy,cx,cy]=intrinsicsTuple(intrinsics),[mean,cov]=cameraGeometry(meanWorld,covarianceWorld,worldToCamera,cameraCenter);
  if(imageSize!==null)dimensions(imageSize);
  const result={cameraMean:mean,cameraCovariance:cov,depth:mean[2],supportCrossesNear:mean[2]-supportSigma*Math.sqrt(cov[2][2])<=near};
  if(mean[2]<=near)return {...result,valid:false,reason:'center_clipped',intersectsImage:false};
  const center=[cx+fx*mean[0]/mean[2],cy+fy*mean[1]/mean[2]],jacobian=projectionJacobian(mean,[fx,fy]);
  const projected=multiply(multiply(jacobian,cov),transpose(jacobian));projected[0][0]+=pixelVariance;projected[1][1]+=pixelVariance;
  const {conic,determinant}=conicFromCovariance(projected),radius=[0,1].map(i=>supportSigma*Math.sqrt(projected[i][i]));
  return {...result,valid:true,reason:null,center,jacobian,covariance:projected,conic,determinant,
    bounds:[center[0]-radius[0],center[1]-radius[1],center[0]+radius[0],center[1]+radius[1]],
    intersectsImage:imageSize===null?null:footprintIntersectsImage(center,conic,imageSize,supportSigma)};
}
