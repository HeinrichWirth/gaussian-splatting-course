import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {validateSfmScene,auditSfmScene,reprojectSfm} from '../dist/sfm-data.js';
const scene=JSON.parse(fs.readFileSync(new URL('../../data/sfm-example/scene.json',import.meta.url),'utf8'));
test('browser recomputes every exported photographic observation including pixel origin',()=>{
  const audit=auditSfmScene(scene);
  assert.equal(audit.count,scene.reprojection.count);
  assert.ok(Math.abs(audit.rms-scene.reprojection.rms_px)<1e-10);
  assert.ok(audit.maxStoredDifference<1e-9);assert.equal(audit.nonpositive,0);
  const bad=structuredClone(scene);for(const camera of bad.cameras){camera.K[0][2]+=.5;camera.K[1][2]+=.5;}
  assert.ok(Math.abs(auditSfmScene(bad).maxStoredDifference-Math.SQRT1_2)<1e-9);
});
test('import rejects incompatible axes, missing references and reflections',()=>{
  const axes=structuredClone(scene);axes.conventions.pixel_centers='image corner';assert.throws(()=>validateSfmScene(axes));
  const refs=structuredClone(scene);refs.points[0].observations[0].view_id=-1;assert.throws(()=>validateSfmScene(refs));
  const reflection=structuredClone(scene);reflection.views[0].world_to_camera.R[0]=reflection.views[0].world_to_camera.R[0].map(v=>-v);assert.throws(()=>validateSfmScene(reflection));
});
test('Brown rational projection includes radial denominator and tangential terms',()=>{
  const camera={K:[[500,0,319.5],[0,600,239.5],[0,0,1]],distortion:{k1:.1,k2:.01,k3:.001,k4:.02,k5:.003,k6:.0004,p1:.002,p2:-.003}};
  const view={world_to_camera:{R:[[1,0,0],[0,1,0],[0,0,1]],t:[0,0,0]}},point={xyz:[1,2,5]};
  const q=reprojectSfm(point,view,camera),x=.2,y=.4,r2=.2;
  const radial=(1+.1*r2+.01*r2*r2+.001*r2**3)/(1+.02*r2+.003*r2*r2+.0004*r2**3);
  const expected=[500*(x*radial+2*.002*x*y-.003*(r2+2*x*x))+319.5,600*(y*radial+.002*(r2+2*y*y)+2*(-.003)*x*y)+239.5];
  assert.ok(Math.hypot(...q.pixel.map((v,i)=>v-expected[i]))<1e-10);
});
