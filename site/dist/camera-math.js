// Camera models matching camera_math.py. Length/time units are in the names.
// Thin, paraxial lens without aberrations/diffraction; distant-focus FOV.
// Fixed input-referred read noise, independent shot noise, ISO as pure gain.
// References: https://visionbook.mit.edu/lenses.html
// https://www.emva.org/wp-content/uploads/EMVA1288Linear_4.0Release.pdf
// https://registry.color.org/rgb-registry/srgb

function finite(value, name, positive=false, nonnegative=false) {
  if (!Number.isFinite(value) || (positive && value<=0) || (nonnegative && value<0))
    throw new RangeError(`${name} must be finite and in its physical range`);
  return value;
}
function count(value) {
  if (!Number.isSafeInteger(value) || value<=0) throw new RangeError('Pixel count must be a positive integer');
  return value;
}
const clamp = x => Math.max(0, Math.min(1,x));

export function sensorSampling(sensorWidthMm,widthPx) {
  const pitch=finite(sensorWidthMm,'Sensor width',true)/count(widthPx);
  return {pitch_mm:pitch,pitch_um:1000*pitch};
}
export function sampleStripes(widthPx,cycles,phaseCycles=0,integrate=true) {
  const n=count(widthPx),frequency=finite(cycles,'Cycles',false,true),phase=finite(phaseCycles,'Phase');
  const angle=Math.PI*frequency/n;
  const attenuation=integrate && angle!==0 ? Math.sin(angle)/angle : 1;
  return Array.from({length:n},(_,i)=>clamp(.5+.5*attenuation*Math.cos(2*Math.PI*(frequency*(i+.5)/n+phase))));
}
export function sampleBoxStripes(widthPx,cycles,phaseCycles=0,integrate=true) {
  const n=count(widthPx),f=finite(cycles,'Cycles',false,true),phase=finite(phaseCycles,'Phase');
  if (!integrate || !f) return Array.from({length:n},(_,i)=>{
    const x=f*(i+.5)/n+phase;return x-Math.floor(x)<.5?1:0;
  });
  const integral=x=>{const whole=Math.floor(x);return whole*.5+Math.min(x-whole,.5);};
  return Array.from({length:n},(_,i)=>clamp((integral(f*(i+1)/n+phase)-integral(f*i/n+phase))/(f/n)));
}
export function fieldOfView(focalMm,sensorMm) {
  return 2*Math.atan(finite(sensorMm,'Sensor size',true)/(2*finite(focalMm,'Focal length',true)))*180/Math.PI;
}
export function fieldWidth(focalMm,sensorMm,distanceM) {
  return finite(distanceM,'Distance',true)*finite(sensorMm,'Sensor size',true)/finite(focalMm,'Focal length',true);
}
export function imageDistance(focalMm,objectM) {
  const f=finite(focalMm,'Focal length',true);
  if (objectM===Infinity) return f;
  const u=1000*finite(objectM,'Object distance',true);
  if (u<=f) throw new RangeError('Object must be farther than the focal length');
  return f*u/(u-f);
}
export function defocusCircle(focalMm,fNumber,focusM,objectM,pixelPitchUm=6) {
  const f=finite(focalMm,'Focal length',true),aperture=f/finite(fNumber,'F-number',true);
  const pitch=finite(pixelPitchUm,'Pixel pitch',true),sensor=imageDistance(f,focusM),plane=imageDistance(f,objectM);
  const diameter=aperture*Math.abs(sensor-plane)/plane;
  return {aperture_mm:aperture,sensor_distance_mm:sensor,image_distance_mm:plane,diameter_mm:diameter,diameter_px:1000*diameter/pitch};
}
export function depthOfField(focalMm,fNumber,focusM,circleMm=.03) {
  const f=finite(focalMm,'Focal length',true),n=finite(fNumber,'F-number',true),c=finite(circleMm,'Circle diameter',true);
  if (c>=f/n) throw new RangeError('Circle tolerance must be smaller than the aperture');
  imageDistance(f,focusM);
  if (focusM===Infinity) return {near_m:f*f/(n*c)/1000,far_m:Infinity};
  const s=focusM*1000,allowance=n*c*(s-f),denominator=f*f-allowance;
  return {near_m:s*f*f/(f*f+allowance)/1000,far_m:denominator>0?s*f*f/denominator/1000:Infinity};
}
export function exposureRatio(exposureS,fNumber,referenceS=.01,referenceFNumber=4) {
  return finite(exposureS,'Exposure',false,true)/finite(referenceS,'Reference exposure',true)*
    (finite(referenceFNumber,'Reference f-number',true)/finite(fNumber,'F-number',true))**2;
}
export function motionBlur(speedPxS,exposureS) {
  return Math.abs(finite(speedPxS,'Image speed'))*finite(exposureS,'Exposure',false,true);
}
export function rollingShutterOffset(speedPxS,readoutS,rowFraction) {
  const speed=finite(speedPxS,'Image speed'),readout=finite(readoutS,'Readout',false,true),row=finite(rowFraction,'Row fraction');
  if (row<0 || row>1) throw new RangeError('Row fraction must lie in [0,1]');
  return speed*readout*row;
}
export function sensorSignal(expectedElectrons,readNoiseE=3,iso=100,baseIso=100,fullWellE=10000) {
  const mean=finite(expectedElectrons,'Expected electrons',false,true),read=finite(readNoiseE,'Read noise',false,true);
  const gain=finite(iso,'ISO',true)/finite(baseIso,'Base ISO',true),well=finite(fullWellE,'Full well',true);
  const noise=Math.sqrt(mean+read*read),unclipped=Math.min(mean,well)*gain/well;
  return {expected_electrons:mean,shot_noise_e:Math.sqrt(mean),read_noise_e:read,total_noise_e:noise,
    snr:noise?mean/noise:0,gain,linear_unclipped:unclipped,linear:Math.min(1,unclipped),well_clipped:mean>well,output_clipped:unclipped>1};
}
function randomGenerator(seed) {
  if (!Number.isInteger(seed) || seed<0 || seed>0xffffffff) throw new RangeError('Seed must be a uint32 integer');
  let state=seed;
  const uniform=()=>{state=(Math.imul(1664525,state)+1013904223)>>>0;return (state+.5)/4294967296;};
  const normal=()=>Math.sqrt(-2*Math.log(uniform()))*Math.cos(2*Math.PI*uniform());
  const electrons=mean=>{
    if (!mean) return 0;
    if (mean<30) {
      const limit=Math.exp(-mean);let product=1,k=0;
      while (product>limit) { product*=uniform();k++; }
      return k-1;
    }
    // Large-count normal approximation. Small counts above use exact Poisson.
    return Math.max(0,Math.floor(mean+Math.sqrt(mean)*normal()+.5));
  };
  return {normal,electrons};
}
export function sampleSensor(expectedElectrons,readNoiseE=3,iso=100,baseIso=100,fullWellE=10000,seed=7) {
  // Nonempty rectangular 2D expected photoelectron map; before color processing.
  // Charge saturates before independent read noise; output clips after gain.
  // Returned electrons are before gain/output clipping and may be negative.
  const width=expectedElectrons?.[0]?.length;
  if (!Array.isArray(expectedElectrons) || !expectedElectrons.length || !width ||
      !expectedElectrons.every(row=>Array.isArray(row) && row.length===width && row.every(x=>Number.isFinite(x) && x>=0)))
    throw new RangeError('Expected electrons must be a nonempty finite nonnegative 2D array');
  const spec=sensorSignal(0,readNoiseE,iso,baseIso,fullWellE),rng=randomGenerator(seed);
  const electrons=expectedElectrons.map(row=>row.map(mean=>Math.min(rng.electrons(mean),fullWellE)+spec.read_noise_e*rng.normal()));
  return {electrons,linear:electrons.map(row=>row.map(x=>clamp(x*spec.gain/fullWellE)))};
}
function channelMap(value,fn) {
  if (Array.isArray(value) || ArrayBuffer.isView(value)) return Array.from(value,x=>channelMap(x,fn));
  finite(value,'Color channel');
  if (value<0 || value>1) throw new RangeError('Color channels must lie in [0,1]');
  return fn(value);
}
export function linearToSrgb(linear) {
  return channelMap(linear,x=>x<=.0031308?12.92*x:1.055*x**(1/2.4)-.055);
}
export function srgbToLinear(encoded) {
  return channelMap(encoded,x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4);
}
export function whiteBalance(rgb,gains) {
  if (rgb?.length!==3 || gains?.length!==3 || !Array.from(gains).every(x=>Number.isFinite(x) && x>=0))
    throw new RangeError('RGB and gains must have three entries; gains must be finite and nonnegative');
  const channels=channelMap(rgb,x=>x);
  if (!channels.every(Number.isFinite)) throw new RangeError('RGB must be a three-value vector');
  const unclipped=channels.map((x,i)=>x*gains[i]);
  return {unclipped,linear:unclipped.map(clamp),clipped:unclipped.map(x=>x>1)};
}
