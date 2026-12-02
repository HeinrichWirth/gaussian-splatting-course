import test from 'node:test';
import assert from 'node:assert/strict';
import {loadLessonContent} from '../dist/content-loader.js';

test('out-of-order language responses keep their own content and revalidate HTTP cache', async () => {
  const cache = {}, pending = new Map(), requests = [];
  const request = (url, options) => {
    requests.push({url, options});
    return new Promise(resolve => pending.set(url, resolve));
  };
  const ru = loadLessonContent(cache, 'ru', request);
  const en = loadLessonContent(cache, 'en', request);
  const russian = [{title: 'Камера'}], english = [{title: 'Camera'}];
  pending.get('content/en.json')({ok: true, json: async () => english});
  assert.deepEqual(await en, english);
  pending.get('content/ru.json')({ok: true, json: async () => russian});
  assert.deepEqual(await ru, russian);
  assert.deepEqual(cache, {ru: russian, en: english});
  assert.deepEqual(requests, [
    {url: 'content/ru.json', options: {cache: 'no-cache'}},
    {url: 'content/en.json', options: {cache: 'no-cache'}},
  ]);
  assert.equal(await loadLessonContent(cache, 'ru', request), russian);
  assert.equal(requests.length, 2);
});

test('an unsuccessful response does not replace cached lessons or prevent a retry', async () => {
  const cache = {ru: [{title: 'Камера'}]};
  await assert.rejects(loadLessonContent(cache, 'en', async () => ({ok: false})), /unavailable/);
  assert.equal(cache.en, undefined);
  assert.equal(cache.ru[0].title, 'Камера');
  const english = [{title: 'Camera'}];
  assert.deepEqual(await loadLessonContent(cache, 'en', async () => ({ok: true, json: async () => english})), english);
});
