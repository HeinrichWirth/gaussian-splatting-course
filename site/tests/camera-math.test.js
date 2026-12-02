import test from 'node:test';
import assert from 'node:assert/strict';
import * as camera from '../dist/camera-math.js';

const close=(actual,expected,tolerance=1e-10)=>assert.ok(Math.abs(actual-expected)<=tolerance,`${actual} != ${expected}`);

test('sensor pitch distinguishes size from pixel count',()=>{
  assert.deepEqual(camera.sensorSampling(36,6000),{pitch_mm:.006,pitch_um:6});
  assert.equal(camera.sensorSampling(36,3000).pitch_um,12);
});

test('one complete stripe period per pixel aliases at centers but averages to gray',()=>{
  for (const x of camera.sampleStripes(8,8,0,false)) close(x,0);
  for (const x of camera.sampleStripes(8,8,.5,false)) close(x,1);
  for (const phase of [0,.5]) for (const x of camera.sampleStripes(8,8,phase,true)) close(x,.5);
});

test('box stripes count bright area exactly and reveal a center-sampling alias',()=>{
  for(const x of camera.sampleBoxStripes(8,8))close(x,.5);
  assert.deepEqual(camera.sampleBoxStripes(8,8,0,false),Array(8).fill(0));
  assert.deepEqual(camera.sampleBoxStripes(16,3,.17,false),camera.sampleBoxStripes(16,35,.17,false));
  const a=camera.sampleBoxStripes(16,3,.17),b=camera.sampleBoxStripes(16,35,.17);
  assert.ok(Math.max(...a.map((x,i)=>Math.abs(x-b[i])))>.4);
});

test('rectilinear field follows the sensor/focal ratio',()=>{
  close(camera.fieldOfView(18,36),90);
  close(camera.fieldWidth(50,36,2),1.44);
  close(camera.fieldWidth(50,18,2),.72);
  close(camera.fieldOfView(50,18),camera.fieldOfView(100,36));
});

test('thin lens and defocus match a manual similar-triangle calculation',()=>{
  close(camera.imageDistance(50,2),2000/39);
  assert.equal(camera.imageDistance(50,Infinity),50);
  assert.equal(camera.defocusCircle(50,4,2,2).diameter_mm,0);
  const disc=camera.defocusCircle(50,4,2,1,6);
  close(disc.aperture_mm,12.5);
  close(disc.diameter_mm,25/78);
  close(disc.diameter_px,(25/78)/.006);
  close(camera.defocusCircle(50,8,2,1).diameter_mm,disc.diameter_mm/2);
});

test('depth of field boundaries actually produce the chosen circle diameter',()=>{
  for (const [f,n,s,c] of [[50,4,2,.03],[35,8,5,.02]]) {
    const limits=camera.depthOfField(f,n,s,c);
    assert.ok(limits.near_m<s && limits.far_m>s);
    for (const distance of Object.values(limits)) close(camera.defocusCircle(f,n,s,distance).diameter_mm,c);
  }
  const distant=camera.depthOfField(50,8,Infinity,.03);
  assert.equal(distant.far_m,Infinity);
  close(camera.defocusCircle(50,8,Infinity,distant.near_m).diameter_mm,.03);
});

test('aperture/exposure reciprocity changes collected light without ISO',()=>{
  assert.equal(camera.exposureRatio(.01,4),1);
  assert.equal(camera.exposureRatio(.04,8),1);
  assert.equal(camera.exposureRatio(.02,4),2);
  assert.equal(camera.exposureRatio(0,4),0);
});

test('exposure blur and row readout are distinct and vanish in their own limits',()=>{
  assert.equal(camera.motionBlur(-400,.01),4);
  assert.equal(camera.rollingShutterOffset(400,.02,1),8);
  assert.equal(camera.rollingShutterOffset(-400,.02,.5),-4);
  assert.equal(camera.rollingShutterOffset(400,0,1),0);
  assert.equal(camera.rollingShutterOffset(0,.02,1),0);
  assert.equal(camera.motionBlur(0,.1),0);
});

test('same encoded brightness from more light has better SNR than pure gain',()=>{
  const low=camera.sensorSignal(100,3,100),gain=camera.sensorSignal(100,3,400),light=camera.sensorSignal(400,3,100);
  assert.equal(low.snr,gain.snr);
  assert.equal(gain.expected_electrons,100);
  assert.equal(gain.linear,light.linear);
  assert.ok(light.snr>gain.snr);
  close(low.total_noise_e,Math.sqrt(109));
  const clipped=camera.sensorSignal(3000,3,400);
  assert.equal(clipped.well_clipped,false);
  assert.equal(clipped.output_clipped,true);
  assert.equal(clipped.linear,1);
  assert.equal(camera.sensorSignal(11000).well_clipped,true);
});

test('seeded sensor draws keep gain separate and have expected shot/read statistics',()=>{
  const input=Array.from({length:160},()=>Array(160).fill(100));
  const one=camera.sampleSensor(input,3,100,100,10000,71),two=camera.sampleSensor(input,3,200,100,10000,71);
  assert.deepEqual(one.electrons,two.electrons);
  for (let y=0;y<160;y++) for(let x=0;x<160;x++) close(two.linear[y][x],2*one.linear[y][x]);
  const values=one.electrons.flat(),mean=values.reduce((a,b)=>a+b,0)/values.length;
  const variance=values.reduce((s,v)=>s+(v-mean)**2,0)/values.length;
  close(mean,100,.3);close(variance,109,3);
  const small=camera.sampleSensor(input.map(row=>row.map(()=>4)),0,100,100,10000,31).electrons.flat();
  const smallMean=small.reduce((a,b)=>a+b,0)/small.length;
  close(smallMean,4,.08);close(small.reduce((s,v)=>s+(v-smallMean)**2,0)/small.length,4,.15);
  assert.deepEqual(camera.sampleSensor([[0,0]],0).linear,[[0,0]]);
});

test('sRGB reference values and roundtrip preserve linear light',()=>{
  close(camera.linearToSrgb(.18),.46135612950044164);
  close(camera.linearToSrgb(.003),.03876);
  close(camera.srgbToLinear(.5),.21404114048223255);
  close(camera.linearToSrgb(.5),.7353569830524495);
  for (let i=0;i<=1000;i++) close(camera.srgbToLinear(camera.linearToSrgb(i/1000)),i/1000);
  assert.deepEqual(camera.srgbToLinear([[0,1],[1,0]]),[[0,1],[1,0]]);
});

test('white balance adjusts linear channels and exposes lost highlights',()=>{
  assert.deepEqual(camera.whiteBalance([.1,.2,.4],[2,1,.5]).linear,[.2,.2,.2]);
  const clipped=camera.whiteBalance([.8,.4,.1],[2,1,1]);
  assert.deepEqual(clipped.unclipped,[1.6,.4,.1]);
  assert.deepEqual(clipped.clipped,[true,false,false]);
  assert.equal(clipped.linear[0]/2,.5);
});

test('invalid camera/color inputs fail before misleading output',()=>{
  for (const call of [()=>camera.sensorSampling(36,2.5),()=>camera.fieldOfView(0,36),
    ()=>camera.imageDistance(50,.01),()=>camera.defocusCircle(50,0,2,1),
    ()=>camera.rollingShutterOffset(10,.01,1.1),()=>camera.exposureRatio(-1,4),
    ()=>camera.sensorSignal(-1),()=>camera.sensorSignal(1,3,0),()=>camera.sampleSensor([1,2]),
    ()=>camera.sampleSensor([[1]],3,100,100,10000,-1),()=>camera.linearToSrgb(1.1),
    ()=>camera.srgbToLinear(NaN),()=>camera.whiteBalance([1,1,1],[1,-1,1])]) assert.throws(call,RangeError);
});
