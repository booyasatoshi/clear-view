// SPDX-License-Identifier: Apache-2.0
// Run with node --test tests/player.test.mjs. Exercise the shipped player without a browser.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import {setImmediate as settle} from 'node:timers/promises';
import {Script} from 'node:vm';

const html = readFileSync(new URL('../web/index.html', import.meta.url), 'utf8');
const begin = html.indexOf('// Opened clips stay pinned');
const end = html.indexOf('// Mutating requests', begin);
assert.ok(begin >= 0 && end > begin);
const player = new Script(html.slice(begin, end), {filename: 'web/index.html'});
const original = '/first.mp4', copy = '/first-H264.mp4';

function open({head = () => 200, play = () => Promise.resolve()} = {}) {
  const elements = {}, requests = [], played = [], timers = new Set();
  const $ = id => elements[id] ??= {
    dataset: {},
    getAttribute(key) { return this[key] ?? null; },
    removeAttribute(key) { delete this[key]; },
  };
  Object.assign($('player'), {
    showModal() { this.open = true; },
    close() { this.open = false; this.onclose(); },
  });
  const video = Object.assign($('clipVideo'), {
    play() { this.paused = false; played.push(this.src); return play(this.src); },
    pause() { this.paused = true; },
    load() { this.error = null; },
  });
  const document = {hidden: false, addEventListener(name, fn) { this[name] = fn; }};
  const env = {
    $, document, location: new URL('http://localhost/'), URL, AbortController,
    num: String, bytes: String, timecode: String, refresh() {},
    text(id, value) { $(id).textContent = value; },
    visible(id, value) { $(id).hidden = !value; },
    setTimeout(fn) { timers.add(fn); return fn; },
    clearTimeout(fn) { timers.delete(fn); },
    async fetch(url, options) {
      requests.push([options.method, url]);
      const status = await head(url);
      return {status, ok: status >= 200 && status < 300};
    },
  };
  player.runInNewContext(env);
  const update = (url, compat_url) => env.updateClip({
    source_fps: 24, clip: {url, compat_url, start: 0, end: 24, bytes: 5000, filename: 'clip.mp4'},
  });
  update(original, copy);
  $('playLatest').onclick();
  return {
    $, video, requests, played, timers, update,
    fail(code) { video.error = {code}; video.onerror?.(); },
    hide(hidden) { document.hidden = hidden; document.visibilitychange(); },
    poll() {
      assert.equal(timers.size, 1);
      const [next] = timers;
      timers.delete(next);
      next();
    },
  };
}

for (const code of [3, 4]) {
  test(`HEVC error ${code} falls back once and honors an explicit switch back`, async () => {
    const p = open();
    p.fail(code);
    await settle();
    assert.deepEqual(p.requests, [['HEAD', original], ['HEAD', copy]]);
    assert.deepEqual(p.played, [original, copy]);
    p.$('compatClip').onclick();
    p.fail(code);
    await settle();
    assert.deepEqual(p.played, [original, copy, original]);
    assert.equal(p.requests.filter(([, url]) => url === copy).length, 1);
  });
}

test('a rejected play promise falls back, then stops if H.264 also fails', async () => {
  const p = open({play: () => Promise.reject(new DOMException('', 'NotSupportedError'))});
  await settle();
  assert.deepEqual(p.played, [original, copy]);
  p.fail(4);
  await settle();
  assert.deepEqual(p.requests, [['HEAD', original], ['HEAD', copy]]);
  assert.equal(p.timers.size, 0);
  assert.equal(p.$('retryClip').hidden, false);
  p.$('retryClip').onclick();
  await settle();
  assert.deepEqual(p.played, [original, copy, copy]);
});

test('a media error and play rejection from one attempt request the copy just once', async () => {
  const p = open({play: async url => {
    if (url === original) throw new DOMException('', 'NotSupportedError');
  }});
  p.fail(4);
  await settle();
  assert.deepEqual(p.requests, [['HEAD', original], ['HEAD', copy]]);
  assert.deepEqual(p.played, [original, copy]);
});

test('polls only while visible and keeps the opened clip pinned across updates', async () => {
  let busy = true;
  const p = open({head: url => url === copy && busy ? 202 : 200});
  p.fail(3);
  await settle();
  assert.equal(p.timers.size, 1);
  p.hide(true);
  assert.ok(p.video.paused);
  assert.equal(p.timers.size, 0);
  p.update('/next.mp4', '/next-H264.mp4');
  p.hide(false);
  await settle();
  busy = false;
  p.poll();
  await settle();
  assert.deepEqual(p.played, [original, copy]);
  assert.equal(p.$('downloadClip').href, original);
  assert.equal(p.$('switchClip').hidden, false);
});

for (const action of ['dismissPlayer', 'switchClip']) {
  test(`${action} ignores a stale successful HEAD`, async () => {
    let release;
    const pending = new Promise(resolve => { release = resolve; });
    const p = open({head: url => url === original ? 200 : pending});
    p.fail(4);
    await settle();
    assert.deepEqual(p.requests.at(-1), ['HEAD', copy]);
    p.update('/next.mp4', '/next-H264.mp4');
    p.$(action).onclick();
    release(200);
    await settle();
    assert.deepEqual(p.played, action === 'switchClip' ? [original, '/next.mp4'] : [original]);
    assert.equal(p.timers.size, 0);
  });
}

for (const status of [404, 503]) {
  test(`original HEAD ${status} does not request a transcode`, async () => {
    const p = open({head: () => status});
    p.fail(4);
    await settle();
    assert.deepEqual(p.requests, [['HEAD', original]]);
    assert.deepEqual(p.played, [original]);
    assert.equal(p.$('retryClip').hidden, status === 404);
  });
}

test('a network error is not confused with unsupported HEVC', async () => {
  const p = open();
  p.fail(2);
  await settle();
  assert.deepEqual(p.requests, [['HEAD', original]]);
  assert.deepEqual(p.played, [original]);
});

test('autoplay denial leaves the original ready for a manual click', async () => {
  const p = open({play: () => Promise.reject(new DOMException('', 'NotAllowedError'))});
  await settle();
  assert.deepEqual(p.requests, []);
  assert.equal(p.video.src, original);
  assert.match(p.$('playerStatus').textContent, /press play/i);
});
