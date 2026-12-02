// Capture the requested language before waiting for the network response.
export async function loadLessonContent(cache, language, request = fetch) {
  if (!cache[language]) {
    const response = await request(`content/${language}.json`, {cache: 'no-cache'});
    if (!response.ok) throw new Error('Lesson content unavailable');
    cache[language] = await response.json();
  }
  return cache[language];
}
