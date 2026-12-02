import test from 'node:test';
import assert from 'node:assert/strict';
import {realSHBasis,evaluateSH,fitSH,filterCovariance,gaussianFootprint,gaussianPixelAverage} from '../dist/render-appearance.js';
const close=(a,b,tol=1e-10)=>assert.ok(Math.abs(a-b)<tol,`${a} != ${b}`);
test('all SH degrees follow official signs, parity and normalized poles',()=>{
  const north=realSHBasis([0,0,4]);
  [0,2,6,12].forEach((k,l)=>close(north[k],Math.sqrt((2*l+1)/(4*Math.PI))));
  const plus=realSHBasis([1,2,3]),minus=realSHBasis([-1,-2,-3]);
  plus.forEach((x,k)=>close(minus[k],x*(-1)**Math.floor(Math.sqrt(k))));
  close(plus[1],-Math.sqrt(3/(4*Math.PI))*2/Math.sqrt(14));
  close(plus[10],Math.sqrt(105/(4*Math.PI))*6/(14*Math.sqrt(14)));
});
test('all sixteen values match the independently checked Python fixture',()=>{
  const expected=[.28209479177387814,-.261169028265409,.3917535423981135,-.13058451413270453,.15607834722743988,-.4682350416823196,.29286359630591147,-.23411752084115986,-.11705876042057986,.022527968946608534,.3310921731627339,-.5409527810353756,.06411572363594455,-.27047639051768785,-.24831912987205035,.12390382920634714];
  realSHBasis([1,2,3]).forEach((value,j)=>close(value,expected[j],2e-14));
});
const directions=Array.from({length:70},(_,i)=>{const z=1-2*(i+.5)/70,p=i*2.399963229728653;return [Math.sqrt(1-z*z)*Math.cos(p),Math.sqrt(1-z*z)*Math.sin(p),z];});
test('Jacobi SVD fits all 16 coefficients and predicts held-out RGB',()=>{
  const coefficients=Array.from({length:16},(_,i)=>[.1*Math.sin(i),.07*Math.cos(i),.02*i/16]);
  const fit=fitSH(directions,directions.map(d=>evaluateSH(coefficients,d)));
  assert.equal(fit.rank,16);assert.ok(fit.converged);assert.ok(fit.rmse<1e-12);
  const held=[.2,-.3,.8];evaluateSH(fit.coefficients,held).forEach((x,c)=>close(x,evaluateSH(coefficients,held)[c]));
});
test('equatorial rank deficiency remains visible with regularization',()=>{
  const d=Array.from({length:32},(_,i)=>[Math.cos(i*Math.PI/16),Math.sin(i*Math.PI/16),0]);
  const fit=fitSH(d,d.map(()=>[.2,.3,.4]),{ridge:.01});
  assert.equal(fit.rank,7);assert.equal(fit.condition,Infinity);assert.ok(fit.rmse>0);
});
test('pixel filtering conserves continuous mass and differs from box average',()=>{
  const covariance=[[.0144,0],[0,.0144]],filtered=filterCovariance(covariance);
  close(filtered.amplitude_scale*Math.sqrt(filtered.covariance[0][0]*filtered.covariance[1][1]),.0144);
  close(gaussianPixelAverage([0,0],[0,0],covariance,128),.09047227648554718,2e-6);
  assert.ok(Math.abs(gaussianPixelAverage([0,0],[0,0],covariance)-filtered.amplitude_scale)>.04);
  close(gaussianFootprint([0,0],[0,0],covariance),1);
});
test('finite direction, coefficient shape and positive covariance are enforced',()=>{
  assert.throws(()=>realSHBasis([0,0,0]));assert.throws(()=>filterCovariance([[1,2],[2,1]]));
  assert.throws(()=>gaussianPixelAverage([0,0],[0,0],[[1,0],[0,1]],2.5));
  assert.throws(()=>evaluateSH([[1,2,3],[1,2,3]],[0,0,1]));
});
