import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {experiments} from '../dist/experiments.js';
import {blocks, names, descriptions, lessonNumbers, orderedLessons, lessonInfo, blockForLesson, parseRoute} from '../dist/curriculum.js';

test('published lessons have a block, both languages, and working deep routes', () => {
  assert.deepEqual(lessonNumbers, Array.from({length: 30}, (_, index) => index + 1));
  for (const lang of ['ru','en']) {
    assert.equal(names[lang].length, lessonNumbers.length);
    assert.equal(descriptions[lang].length, lessonNumbers.length);
    for (const number of lessonNumbers) {
      assert.deepEqual(parseRoute(`#/${lang}/${number}`), {language: lang, number});
      assert.deepEqual(parseRoute(`#/${lang}/${number}?s=4`), {language: lang, number});
      assert.ok(blockForLesson(number).lessons.includes(number));
    }
  }
  assert.deepEqual(blocks.map(block => block.lessons.length), [5,4,6,6,5,4]);
});

test('a future lesson number cannot silently open a different lesson', () => {
  for (const hash of ['#/ru/31','#/en/99','#/ru/6oops','#/en/camera-08','#/ru/prep-04']) assert.equal(parseRoute(hash).number,0);
});

test('preparation, camera, geometry, estimation and calibration preserve the existing lesson URLs',()=>{
  assert.equal(orderedLessons.length,74);
  assert.deepEqual(orderedLessons.slice(0,3),['prep-01','prep-02','prep-03']);
  assert.equal(orderedLessons[9],'camera-07');assert.equal(orderedLessons[10],'geometry-01');
  assert.equal(orderedLessons[16],'estimation-01');assert.equal(orderedLessons[20],'calibration-01');
  assert.equal(orderedLessons[23],'sfm-01');assert.equal(orderedLessons[28],'sfm-06');assert.equal(orderedLessons[29],'render-01');assert.equal(orderedLessons[36],'render-08');assert.equal(orderedLessons[37],'learning-01');assert.equal(orderedLessons[43],'learning-07');assert.equal(orderedLessons[44],1);
  for(const lang of ['ru','en'])for(const number of orderedLessons){
    assert.deepEqual(parseRoute(`#/${lang}/${number}?s=3`),{language:lang,number});
    assert.ok(lessonInfo(number,lang).title);assert.ok(lessonInfo(number,lang).description);
    assert.ok(blockForLesson(number));
  }
});

test('every bilingual notebook opens its registered browser experiment', () => {
  const content = ['ru', 'en'].map(lang => {
    const url = new URL(`../dist/content/${lang}.json`, import.meta.url);
    return JSON.parse(readFileSync(url, 'utf8'));
  });
  const names = content.map(lessons => lessons.map(lesson => {
    const labs = lesson.cells.filter(cell => cell.type === 'lab');
    for (const lab of labs) assert.equal(typeof experiments[lab.name]?.[0], 'function', lab.name);
    return labs.map(lab => lab.name);
  }));
  assert.deepEqual(names[0], names[1]);
  assert.equal(new Set(names[0].flat()).size, Object.keys(experiments).length);
});
