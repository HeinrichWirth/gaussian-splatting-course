import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {renderStudy,studyScene} from '../dist/static-study-math.js';
const read=path=>JSON.parse(fs.readFileSync(new URL('../dist/data/static-training-example/'+path,import.meta.url),'utf8'));
test('photographic study reproduces Python evaluation on all three data splits',()=>{
  const study=read('study.json'),views=read('views.json'),run=study.cases.find(c=>c.id==='mixed'),scene=read(run.scene_path);
  for(const split of ['train','validation','test']){
    const view=views.find(v=>v.split===split),result=renderStudy(scene,view),reference=run.views.find(v=>v.name===view.name);
    assert.ok(Math.abs(result.metrics.mse-reference.mse)<2e-7);
    assert.ok(Math.abs(result.metrics.l1-reference.l1)<2e-7);
    assert.ok(Array.from(result.image.linear).every(Number.isFinite));
  }
});
test('study controls change actual colors and preserve the saved model',()=>{
  const study=read('study.json'),view=read('views.json')[0],scene=read(study.cases.at(-1).scene_path),before=JSON.stringify(scene),initial=renderStudy(scene,view);
  for(const adjustment of [{opacity:.375},{scale:.8},{shift:.125}]){
    const changed=renderStudy(scene,view,adjustment);
    assert.ok(Math.abs(changed.metrics.mse-initial.metrics.mse)>1e-6);
    assert.notDeepEqual(changed.image.linear,initial.image.linear);
  }
  assert.equal(JSON.stringify(scene),before);
  assert.throws(()=>studyScene(scene,view,{scale:0}));
});
