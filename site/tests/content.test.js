import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import katex from '../dist/vendor/katex/dist/katex.mjs';
for(const lang of ['ru','en'])test(`${lang} long camera substitutions stay in scrollable display formulas`,()=>{
  const lessons=JSON.parse(fs.readFileSync(new URL(`../dist/content/${lang}.json`,import.meta.url),'utf8'));
  for(const id of ['geometry-04','geometry-06','calibration-02','calibration-03','sfm-05','learning-04']) {
    const prose=lessons.find(lesson=>lesson.number===id).cells.filter(c=>c.type==='text').map(c=>c.source).join('\n');
    const inlineOnly=prose.replace(/\$\$[\s\S]*?\$\$/g,'');
    assert.doesNotMatch(inlineOnly,/\$[^$\n]*(?:419\.5-80\+0\.5|x_1=\(0\.37985|y_1=\(0\.2855125|0\.375\\cdot10\+0\.125\\cdot20|0\.1066667\+0\.0009|\[0\.592311,-0\.733871|\[10\.004726,-8\.251676|R_yR_xP_w\\approx\[-0\.112658655|-0\.381906,0\.298367,-0\.162070,-0\.236875,0\.390047)[^$\n]*\$/);
  }
});
for (const lang of ['ru', 'en']) test(`${lang} lessons have visible titles after export`, () => {
  const lessons = JSON.parse(fs.readFileSync(new URL(`../dist/content/${lang}.json`, import.meta.url), 'utf8'));
  for (const lesson of lessons) {
    assert.ok(lesson.title?.trim(), `${lang}/${lesson.number}: missing lesson title`);
  }
});
// A single mistyped closing delimiter used to leave a formula as raw text.
for (const lang of ['ru', 'en']) test(`${lang} has no unclosed math delimiters`, () => {
  const lessons = JSON.parse(fs.readFileSync(new URL(`../dist/content/${lang}.json`, import.meta.url), 'utf8'));
  for (const lesson of lessons) for (const cell of lesson.cells.filter(cell => cell.type === 'text')) {
    const prose = cell.source.replace(/```[\s\S]*?```|`[^`\n]*`/g, '');
    const remaining = prose.replace(/\$\$[\s\S]*?\$\$|\$[^$\n]+\$/g, '');
    assert.ok(!/(^|[^\\])\$/.test(remaining), `${lang}/${lesson.number}, cell ${cell.cell}: unmatched $`);
  }
});
for(const lang of ['ru','en'])test(`all 74 ${lang} lessons, assets, code, and every formula render`,()=>{const lessons=JSON.parse(fs.readFileSync(new URL(`../dist/content/${lang}.json`,import.meta.url),'utf8'));assert.equal(lessons.length,74);let formulaCount=0;for(const lesson of lessons){assert.ok(lesson.cells.some(c=>c.type==='lab'),String(lesson.number));assert.ok(lesson.cells.filter(c=>c.type==='code').length>=4,String(lesson.number));for(const cell of lesson.cells){if(cell.type==='image')assert.ok(fs.existsSync(new URL('../dist/'+cell.src,import.meta.url)));if(cell.type==='text'){assert.ok(!/\]\([^)]*\.ipynb\)/.test(cell.source));for(const match of cell.source.matchAll(/(```[\s\S]*?```|`[^`\n]*`)|(\$\$([\s\S]*?)\$\$)|(\$([^$\n]+)\$)/g)){if(match[1])continue;formulaCount++;assert.doesNotThrow(()=>katex.renderToString((match[3]??match[5]).trim(),{displayMode:!!match[2],throwOnError:true,strict:'ignore'}),`${lang}/${lesson.number}: ${match[0]}`)}}}}assert.ok(formulaCount>400);console.log(`${lang}: ${formulaCount} formulas checked`)});

for (const lang of ['ru','en']) test(`${lang} renderer color sum uses a scrollable display formula`,()=>{
  const lesson=JSON.parse(fs.readFileSync(new URL(`../dist/content/${lang}.json`,import.meta.url),'utf8')).find(l=>l.number==='render-06');
  const inline=lesson.cells.filter(c=>c.type==='text').map(c=>c.source).join('\n').replace(/\$\$[\s\S]*?\$\$/g,'');
  assert.ok(!inline.includes('(0,0,0.5)+(0.25,0,0)+(0.25,0.25,0.25)='));
});
