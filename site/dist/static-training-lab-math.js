/* Inspectable numerical experiments for L04–L06. Full 3D fitting runs in Python. */
import {realSHBasis} from './render-appearance.js';
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
export function lossTrace(a,b,weights=null){
  if(!Array.isArray(a)||!a.length||a.length!==b.length||![...a,...b].every(Number.isFinite))throw Error('Matching finite windows required');
  let w=weights??a.map(()=>1);if(w.length!==a.length||!w.every(v=>Number.isFinite(v)&&v>=0)||w.reduce((s,x)=>s+x,0)<=0)throw Error('Invalid weights');
  const sum=w.reduce((s,x)=>s+x,0);w=w.map(v=>v/sum);
  const ma=a.reduce((s,x,i)=>s+w[i]*x,0),mb=b.reduce((s,x,i)=>s+w[i]*x,0),va=a.reduce((s,x,i)=>s+w[i]*(x-ma)**2,0),vb=b.reduce((s,x,i)=>s+w[i]*(x-mb)**2,0),cov=a.reduce((s,x,i)=>s+w[i]*(x-ma)*(b[i]-mb),0);
  const A=2*ma*mb+.0001,B=2*cov+.0009,C=ma*ma+mb*mb+.0001,D=va+vb+.0009,ssim=A*B/(C*D);
  return {mean_prediction:ma,mean_target:mb,variance_prediction:va,variance_target:vb,covariance:cov,A,B,C,D,weights:w,ssim,
    ssim_gradient:a.map((x,i)=>(2*w[i]*mb*B+A*2*w[i]*(b[i]-mb))/(C*D)-ssim*(2*w[i]*ma/C+2*w[i]*(x-ma)/D)),
    mse:mean(a.map((x,i)=>(x-b[i])**2)),l1:mean(a.map((x,i)=>Math.abs(x-b[i]))),mse_gradient:a.map((x,i)=>2*(x-b[i])/a.length),l1_gradient:a.map((x,i)=>Math.sign(x-b[i])/a.length)};
}
export function directionalFit({degree=1,steps=80,rate=.8,coverage='sphere',noise=.02}={}){
  const rays=(n,phase,restricted=false)=>Array.from({length:n},(_,i)=>{const z=restricted?0:1-2*(i+.5)/n,p=i*2.399963229728653+phase;return [Math.sqrt(1-z*z)*Math.cos(p),Math.sqrt(1-z*z)*Math.sin(p),z];});
  const truth=d=>.45+.2*d[2]+.12*d[0]*d[1];
  const train=rays(12,0,coverage==='equator'),held=rays(72,.37),design=train.map(d=>realSHBasis(d,degree)),target=train.map((d,i)=>truth(d)+noise*Math.sin(2.3*i));
  let coefficients=Array((degree+1)**2).fill(0);const history=[];
  for(let k=0;k<=steps;k++){
    const prediction=design.map(y=>.5+y.reduce((s,v,j)=>s+v*coefficients[j],0));
    const test=held.map(d=>.5+realSHBasis(d,degree).reduce((s,v,j)=>s+v*coefficients[j],0));
    history.push({train:mean(prediction.map((v,i)=>(v-target[i])**2)),held:mean(test.map((v,i)=>(v-truth(held[i]))**2))});
    if(k<steps)coefficients=coefficients.map((v,j)=>v-rate*2*mean(prediction.map((p,i)=>(p-target[i])*design[i][j])));
  }
  return {coefficients,history,train,held,truth:held.map(truth),prediction:held.map(d=>.5+realSHBasis(d,degree).reduce((s,v,j)=>s+v*coefficients[j],0))};
}
export const densityScene=()=>[{id:'broad',x:0,scale:1.4,opacity:.6,m:.04,v:.003},{id:'small',x:-2,scale:.3,opacity:.35,m:-.02,v:.001},{id:'weak',x:2,scale:.5,opacity:.003,m:.01,v:.0005}];
export function densityChange(splats,operation='none',index=0){
  const result=structuredClone(splats);if(operation==='none')return result;
  if(index<0||index>=result.length)throw Error('Selected splat is missing');const p=result[index];
  if(operation==='clone')result.push({...p,id:p.id+'-clone',m:0,v:0});
  else if(operation==='split'){result.splice(index,1);for(const sign of [-1,1])result.push({...p,id:p.id+`-child${sign<0?'-1':'+1'}`,x:p.x+sign*.5*p.scale,scale:p.scale/1.6,m:0,v:0});}
  else if(operation==='prune')result.splice(index,1);
  else if(operation==='reset'){for(const p of result)if(p.opacity>.01){p.opacity=.01;p.m=p.v=0;}}
  else throw Error('Unknown topology operation');return result;
}
export function densityProfile(splats,grid){return grid.map(x=>1-splats.reduce((t,s)=>t*(1-s.opacity*Math.exp(-.5*((x-s.x)/s.scale)**2)),1));}
export const densityTarget=grid=>densityProfile([{x:-.65,scale:.35,opacity:.8},{x:.65,scale:.35,opacity:.8},{x:-2.15,scale:.25,opacity:.5}],grid);
export function screenGradientStats(splats,shifts=[-.25,0,.25]){
  const per_view=shifts.map(shift=>{const grid=Array.from({length:31},(_,i)=>-3+i*.2+shift),pred=densityProfile(splats,grid),target=densityTarget(grid),alpha=splats.map(s=>grid.map(x=>s.opacity*Math.exp(-.5*((x-s.x)/s.scale)**2)));
    return splats.map((s,j)=>mean(grid.map((x,k)=>2*(pred[k]-target[k])*alpha[j][k]*(x-s.x)/s.scale**2*splats.reduce((p,_,i)=>i===j?p:p*(1-alpha[i][k]),1))));});
  return {per_view,mean_magnitude:splats.map((_,i)=>mean(per_view.map(row=>Math.abs(row[i]))))};
}
export function rasterScene(count=24){return Array.from({length:count},(_,i)=>{const overlap=i<12;return {id:`s${i}`,x:overlap?15+.18*Math.sin(i):3+(i*7)%27,y:overlap?11+.18*Math.cos(i):2+(i*5)%20,sx:overlap?3.2:.7+i%3*.35,sy:overlap?2.6:.6+i%4*.25,opacity:overlap?.65:.35,color:[.2+.6*((i*3)%7)/6,.15+.65*((i*5)%9)/8,.2+.5*(i%5)/4],depth:2+i*.1};});}
export function rasterImage(splats,{width=32,height=24,tileSize=8,cutoff=0,stop=0,target=null}={}){
  if(!(cutoff>=0&&cutoff<1&&stop>=0&&stop<=1&&Number.isInteger(tileSize)&&tileSize>=1))throw Error('Invalid approximation settings');
  const image=new Float64Array(width*height*3),ordered=splats.map((s,i)=>({s,i})).sort((a,b)=>a.s.depth-b.s.depth||a.i-b.i),qmax=cutoff?-2*Math.log(cutoff):Infinity;
  let evaluations=0,skipped=0,terminated_pixels=0,tile_references=0,max_tile_splats=0,center_gradient=0;
  for(let ty=0;ty<height;ty+=tileSize)for(let tx=0;tx<width;tx+=tileSize){const x1=Math.min(tx+tileSize,width)-1,y1=Math.min(ty+tileSize,height)-1,tile=ordered.filter(({s})=>s.x+Math.sqrt(qmax)*s.sx>=tx&&s.x-Math.sqrt(qmax)*s.sx<=x1&&s.y+Math.sqrt(qmax)*s.sy>=ty&&s.y-Math.sqrt(qmax)*s.sy<=y1);tile_references+=tile.length;max_tile_splats=Math.max(max_tile_splats,tile.length);
    for(let y=ty;y<=y1;y++)for(let x=tx;x<=x1;x++){let T=1,value=[0,0,0];const ledger=[],offset=(y*width+x)*3;
      for(const {s,i}of tile){if(T<stop){terminated_pixels++;break;}evaluations++;const dx=x-s.x,dy=y-s.y,q=(dx/s.sx)**2+(dy/s.sy)**2;if(q>qmax){skipped++;continue;}const a=s.opacity*Math.exp(-q/2);ledger.push({s,i,a,T,dx});value=value.map((v,c)=>v+T*a*s.color[c]);T*=1-a;}
      value=value.map(v=>v+T);image.set(value,offset);
      if(target){let behind=[1,1,1];for(let j=ledger.length-1;j>=0;j--){const {s,i,a,T,dx}=ledger[j];if(i===0)center_gradient+=value.reduce((g,v,c)=>g+2*(v-target[offset+c])*T*(s.color[c]-behind[c])*a*dx/s.sx**2,0)/(width*height*3);behind=behind.map((v,c)=>a*s.color[c]+(1-a)*v);}}
    }
  }
  return {image,center_gradient,evaluations,skipped,terminated_pixels,tile_references,max_tile_splats,image_bytes:image.byteLength,width,height};
}
export function rasterComparison({cutoff=.001,stop=.001,tileSize=8,count=24}={}){
  const scene=rasterScene(count),shifted=structuredClone(scene);shifted[0].x+=.7;
  const target=rasterImage(shifted).image,exact=rasterImage(scene,{target}),fast=rasterImage(scene,{target,cutoff,stop,tileSize});
  const differences=Array.from(exact.image,(v,i)=>fast.image[i]-v),mse=mean(differences.map(x=>x*x));
  return {scene,target,exact,fast,max_error:Math.max(...differences.map(Math.abs)),rmse:Math.sqrt(mse),gradient_error:Math.abs(fast.center_gradient-exact.center_gradient)};
}
export function backwardLayers(colors,alpha,background){
  let T=1;const transmission=alpha.map(a=>{const before=T;T*=1-a;return before;}),derivatives=[];let behind=[...background];
  for(let i=alpha.length-1;i>=0;i--){derivatives[i]=colors[i].map((c,j)=>transmission[i]*(c-behind[j]));behind=behind.map((v,j)=>alpha[i]*colors[i][j]+(1-alpha[i])*v);}
  return {color:behind,alpha_derivatives:derivatives,transmittance:transmission};
}
