// S07–S08. Linear RGB, camera-to-splat world directions, integer pixel centers.
const finiteArray = a => Array.isArray(a) && a.every(Number.isFinite);
function checkedDegree(degree) {
  if (!Number.isInteger(degree) || degree < 0 || degree > 3) throw new Error('degree must be 0..3');
  return degree;
}
const factorial = n => n < 2 ? 1 : n * factorial(n - 1);
export function realSHBasis(direction, degree=3) {
  checkedDegree(degree);
  if (!finiteArray(direction) || direction.length !== 3 || !Math.hypot(...direction)) throw new Error('nonzero finite direction required');
  const length=Math.hypot(...direction), [x,y,z]=direction.map(v=>v/length), phi=Math.atan2(y,x), radial=Math.sqrt(Math.max(0,1-z*z));
  const basis=Array((degree+1)**2).fill(0);
  let pmm=1;
  for(let m=0;m<=degree;m++) {
    if(m) pmm*=-(2*m-1)*radial;
    let previous=0,current=pmm;
    for(let l=m;l<=degree;l++) {
      const p=l===m?pmm:l===m+1?(2*m+1)*z*pmm:((2*l-1)*z*current-(l+m-1)*previous)/(l-m);
      const normalization=Math.sqrt((2*l+1)/(4*Math.PI)*factorial(l-m)/factorial(l+m)), index=l*l+l;
      if(m===0) basis[index]=normalization*p;
      else {basis[index-m]=Math.SQRT2*normalization*p*Math.sin(m*phi);basis[index+m]=Math.SQRT2*normalization*p*Math.cos(m*phi);}
      previous=current;current=p;
    }
  }
  return basis;
}
export function evaluateSH(coefficients,direction,{degree=Math.sqrt(coefficients.length)-1,offset=.5,clip=false}={}) {
  const basis=realSHBasis(direction,degree);
  if(coefficients.length!==basis.length || !coefficients.every(row=>finiteArray(row)&&row.length===3) || !Number.isFinite(offset)) throw new Error('finite (K,3) coefficients required');
  return [0,1,2].map(channel=>{
    const value=offset+basis.reduce((s,b,i)=>s+b*coefficients[i][channel],0);
    return clip?Math.max(0,Math.min(1,value)):value;
  });
}
export function fitSH(directions,colors,{degree=3,ridge=0,offset=.5}={}) {
  if(!directions.length || colors.length!==directions.length || !colors.every(r=>finiteArray(r)&&r.length===3) || !Number.isFinite(ridge) || ridge<0 || !Number.isFinite(offset)) throw new Error('invalid SH observations');
  const a=directions.map(d=>realSHBasis(d,degree)), n=a.length,k=a[0].length;
  // One-sided Jacobi SVD: orthogonalize columns directly, never form A^T A.
  const b=a.map(r=>r.slice()),v=Array.from({length:k},(_,i)=>Array.from({length:k},(_,j)=>+(i===j)));
  let converged=false;
  for(let sweep=0;sweep<100;sweep++) {
    let changed=false;
    for(let p=0;p<k;p++) for(let q=p+1;q<k;q++) {
      let aa=0,bb=0,ab=0;
      for(let i=0;i<n;i++){aa+=b[i][p]**2;bb+=b[i][q]**2;ab+=b[i][p]*b[i][q];}
      if(Math.abs(ab)<=1e-14*Math.sqrt(aa*bb) || aa===0 || bb===0) continue;
      const tau=(bb-aa)/(2*ab),t=(tau>=0?1:-1)/(Math.abs(tau)+Math.hypot(1,tau)),c=1/Math.hypot(1,t),s=c*t;
      for(const matrix of [b,v]) for(const row of matrix){const bp=row[p],bq=row[q];row[p]=c*bp-s*bq;row[q]=s*bp+c*bq;}
      changed=true;
    }
    if(!changed){converged=true;break;}
  }
  const singular=Array.from({length:k},(_,j)=>Math.hypot(...b.map(r=>r[j]))),largest=Math.max(...singular),threshold=Math.max(n,k)*Number.EPSILON*largest;
  const active=singular.map(s=>s>threshold),rank=active.filter(Boolean).length;
  const coefficients=Array.from({length:k},()=>[0,0,0]);
  for(let j=0;j<k;j++) if(active[j]) for(let c=0;c<3;c++) {
    const projection=b.reduce((sum,row,i)=>sum+row[j]*(colors[i][c]-offset),0)/(singular[j]**2+ridge);
    for(let i=0;i<k;i++) coefficients[i][c]+=v[i][j]*projection;
  }
  const residual=a.map((row,i)=>[0,1,2].map(c=>row.reduce((s,x,j)=>s+x*coefficients[j][c],offset)-colors[i][c]));
  return {coefficients,rank,singular_values:singular.slice().sort((a,b)=>b-a),condition:rank===k?largest/Math.min(...singular):Infinity,
    residual,rmse:Math.sqrt(residual.flat().reduce((s,x)=>s+x*x,0)/(3*n)),converged};
}
function checkedCovariance(covariance) {
  if(!Array.isArray(covariance)||covariance.length!==2||!covariance.every(r=>finiteArray(r)&&r.length===2))throw new Error('finite 2x2 covariance required');
  const [[a,b],[c,d]]=covariance,det=a*d-b*c;
  if(Math.abs(b-c)>1e-12*Math.max(1,Math.abs(b),Math.abs(c))||a<=0||d<=0||det<=0)throw new Error('positive definite symmetric covariance required');
  return {a,b,d,det};
}
export function filterCovariance(covariance,filterVariance=1/12) {
  const {a,b,d,det}=checkedCovariance(covariance);
  if(!Number.isFinite(filterVariance)||filterVariance<0)throw new Error('nonnegative finite filter variance required');
  return {covariance:[[a+filterVariance,b],[b,d+filterVariance]],amplitude_scale:Math.sqrt(det/((a+filterVariance)*(d+filterVariance)-b*b))};
}
export function gaussianFootprint(point,center,covariance) {
  const {a,b,d,det}=checkedCovariance(covariance);
  if(!finiteArray(point)||point.length!==2||!finiteArray(center)||center.length!==2)throw new Error('finite pixel coordinates required');
  const x=point[0]-center[0],y=point[1]-center[1];
  return Math.exp(-.5*(d*x*x-2*b*x*y+a*y*y)/det);
}
export function gaussianPixelAverage(pixelCenter,center,covariance,samples=32) {
  if(!Number.isInteger(samples)||samples<1||samples>512)throw new Error('samples must be 1..512');
  let sum=0;
  for(let iy=0;iy<samples;iy++)for(let ix=0;ix<samples;ix++)sum+=gaussianFootprint([pixelCenter[0]+(ix+.5)/samples-.5,pixelCenter[1]+(iy+.5)/samples-.5],center,covariance);
  return sum/(samples*samples);
}
