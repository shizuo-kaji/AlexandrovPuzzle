import assert from 'node:assert/strict';
import test from 'node:test';
import { searchHingeDesign, searchMinimumHingeEdge } from '../web/optimize-client.js';
import { ALL_PATTERNS, getPattern } from '../web/geometry.js';

test('cancelling a search terminates a pending layout check', async (t) => {
  let terminated = false;
  const old = globalThis.Worker;
  t.after(() => { globalThis.Worker = old; });
  globalThis.Worker = class {
    postMessage() {}
    terminate() { terminated = true; }
  };
  const controller = new AbortController();
  const promise = searchHingeDesign(['C'], { signal: controller.signal });
  controller.abort();
  await assert.rejects(promise, { name: 'AbortError' });
  assert.equal(terminated, true);
});

test('a host that blocks module workers can still run and cancel the search', async (t) => {
  const old = globalThis.Worker;
  t.after(() => { globalThis.Worker = old; });
  globalThis.Worker = class {
    constructor() { throw new DOMException('Worker is blocked', 'SecurityError'); }
  };
  const { patterns, edgeMm } = await searchHingeDesign(['C']);
  assert.deepEqual(patterns, ['C0']);
  assert.equal(edgeMm, 20);
  const controller = new AbortController();
  await assert.rejects(searchHingeDesign(['C', 'T'], {
    signal: controller.signal,
    onProgress: () => controller.abort(),
  }), { name: 'AbortError' });
});

test('the selected patterns and edited creases determine the automatic edge', async () => {
  async function minimum(patterns, edits) {
    const all = Object.fromEntries(patterns.map((id) => [id, getPattern(id).creases.map((c) => c.id)]));
    return searchMinimumHingeEdge({ patterns, selections: { ...all, ...edits } });
  }
  assert.equal(await minimum(['O1', 'Q0']), 39.8);
  assert.equal(await minimum(['C0', 'P0', 'O0', 'T1']), 86.6);
  assert.equal(await minimum(['T0'], { T0: ['F1'] }), 20);
  assert.equal(await minimum(['Q0', 'T0'], { T0: ['F1'] }), 27.3);
  assert.equal(await minimum(ALL_PATTERNS.map((p) => p.id)), null);
  assert.equal(await minimum([]), null);
});

test('a size that fits reaches the caller before the smallest one', async () => {
  const selections = { C0: getPattern('C0').creases.map((c) => c.id) };
  const events = [];
  const edgeMm = await searchMinimumHingeEdge({ patterns: ['C0'], selections, hingeSettings: { style: 'sprung' } },
    { onProgress: (p) => events.push(p) });
  assert.equal(edgeMm, 40);
  const bound = events.find((p) => p.phase === 'bound');
  assert.ok(bound && bound.edgeMm >= 40);
  assert.ok(events.indexOf(bound) < events.length - 1 || bound.edgeMm === 40);
});
