import assert from 'node:assert/strict';
import test from 'node:test';
import { ALL_PATTERNS, getPattern } from '../web/geometry.js';
import { createHingeKit, hingeSizeBounds } from '../web/hinge-kit.js';
import { findBestHingeDesign, hingeDesignSearch, searchTicks, sizeLadder } from '../web/optimize-design.js';
import { combinedNet } from '../web/net.js';
import { MIN_EDGE_MM } from '../web/dimensions.js';

test('single-family optimization agrees with an independent 0.1 mm scan of originals and mirrors', () => {
  const variants = ALL_PATTERNS.filter((p) => p.id.startsWith('T'));
  const result = findBestHingeDesign(['T']);
  for (let tick = MIN_EDGE_MM * 10; tick <= Math.round(result.edgeMm * 10); tick++) {
    const fits = [];
    for (const target of variants) {
      try {
        const edgeMm = tick / 10;
        const { panelCount, hingeCount, sizeMm } = createHingeKit(target, {
          edgeMm, completeTargets: [target], measureSize: true,
        });
        fits.push({ patterns: [target.id], edgeMm, panelCount, hingeCount, sizeMm });
      } catch (error) {
        assert.ok(error instanceof RangeError);
      }
    }
    if (tick < Math.round(result.edgeMm * 10)) assert.equal(fits.length, 0);
    else {
      fits.sort((a, b) => a.panelCount - b.panelCount || a.hingeCount - b.hingeCount);
      assert.deepEqual(result, fits[0]);
    }
  }
});

test('all five families search 256 combinations and return the smallest supported combined layout', () => {
  const updates = [];
  const result = findBestHingeDesign(['O', 'P', 'Q', 'T', 'C', 'C'], (p) => updates.push(p));
  const { sizeMm, ...design } = result;
  assert.deepEqual(design, {
    patterns: ['C0', 'T0', 'Q0', 'P0', 'O0'], edgeMm: 72.1, panelCount: 30, hingeCount: 37,
  });
  assert.ok(sizeMm.every((n, i) => Math.abs(n - [239.596173, 239.596173, 7.65][i]) < 1e-4));
  assert.deepEqual(updates[0], { phase: 'bounds', checked: 0, total: 256 });
  assert.ok(updates.some((p) => p.phase === 'bounds' && p.checked === 256));
  assert.equal(updates.at(-1).edgeMm, result.edgeMm);

  const targets = result.patterns.map(getPattern);
  const model = combinedNet(targets[0], new Set(targets[0].creases.map((c) => c.id)), targets.slice(1));
  const bounds = hingeSizeBounds(model);
  assert.ok(result.edgeMm - 0.1 < bounds.minimum && bounds.minimum <= result.edgeMm);
  assert.throws(() => createHingeKit(model, { edgeMm: 72.0, completeTargets: targets }), RangeError);
  const kit = createHingeKit(model, { edgeMm: result.edgeMm, completeTargets: targets });
  assert.equal(kit.panelCount, result.panelCount);
  assert.equal(kit.hingeCount, result.hingeCount);
});

test('an empty search has no design and an incremental search can be cancelled during preparation', () => {
  assert.equal(findBestHingeDesign([]), null);
  assert.throws(() => findBestHingeDesign(['Z']), RangeError);
  const search = hingeDesignSearch('CTQPO');
  assert.deepEqual(search.next().value, { phase: 'bounds', checked: 0, total: 256 });
  const progress = search.next().value;
  assert.ok(progress.checked > 0 && progress.checked < progress.total);
  search.return();
  assert.ok(search.next().done);
});

test('a mirrored variant wins when it uses fewer panels at the same size', () => {
  const { patterns, panelCount, edgeMm } = findBestHingeDesign(['O', 'P']);
  assert.deepEqual(patterns, ['P1', 'O0m']);
  assert.equal(panelCount, 16);
  assert.equal(edgeMm, 39.8);
});

test('CTQ compares all sixteen independent orientations with one symmetric cube pattern', () => {
  const variants = ['C', 'T', 'Q'].map((family) =>
    ALL_PATTERNS.filter((p) => p.id.startsWith(family)).map((p) => p.id));
  assert.deepEqual(variants, [['C0'], ['T0', 'T1', 'T0m', 'T1m'], ['Q0', 'Q1', 'Q0m', 'Q1m']]);
  const bounds = [];
  const result = findBestHingeDesign(['C', 'T', 'Q'], (p) => {
    if (p.phase === 'bounds') bounds.push(p);
  });
  assert.deepEqual(bounds.at(-1), { phase: 'bounds', checked: 16, total: 16 });
  assert.deepEqual(result.patterns, ['C0', 'T0', 'Q1']);
  assert.equal(result.edgeMm, 39.8);
});

function runTicks(start, stride, fits) {
  const calls = [], events = [];
  const search = searchTicks(start, stride, (tick) => {
    calls.push(tick);
    return fits(tick);
  });
  let step = search.next();
  while (!step.done) {
    events.push(step.value);
    step = search.next();
  }
  return { result: step.value, calls, events };
}

test('the size ladder climbs by at most 15% to the largest size, on the stride', () => {
  for (const [start, stride] of [[200, 1], [352, 1], [2990, 1], [400, 50]]) {
    const ladder = sizeLadder(start, stride);
    assert.equal(ladder[0], start);
    assert.equal(ladder.at(-1), 3000);
    assert.ok(ladder.length <= 21);
    for (const [i, tick] of ladder.entries()) {
      assert.equal(tick % stride, 0);
      if (i) assert.ok(tick > ladder[i - 1] && tick <= Math.ceil(ladder[i - 1] * 1.15 / stride) * stride);
    }
  }
});

test('a kit that fits at no size is ruled out on the ladder, without a fine scan', () => {
  const { result, calls } = runTicks(352, 1, () => false);
  assert.equal(result, null);
  assert.deepEqual(calls, sizeLadder(352));
});

test('the first rung that fits is yielded at once, then the scan finds the smallest size', () => {
  const { result, calls, events } = runTicks(352, 1, (tick) => tick >= 597);
  assert.equal(result, 597);
  const bounds = events.filter((e) => e.phase === 'bound');
  assert.equal(bounds.length, 1);
  assert.ok(bounds[0].edgeMm >= 59.7 && bounds[0].edgeMm <= 59.7 * 1.15 + 0.1);
  // No size is built twice, and every size below the result was tried.
  assert.equal(new Set(calls).size, calls.length);
  for (let tick = 352; tick < 597; tick++) assert.ok(calls.includes(tick));
  for (const e of events) assert.ok(e.checked < e.total);

  // A kit that fits at its first size needs one build and reports no bound.
  const first = runTicks(352, 1, () => true);
  assert.equal(first.result, 352);
  assert.deepEqual(first.calls, [352]);
  assert.ok(!first.events.some((e) => e.phase === 'bound'));

  // The sprung-cheek stride is kept throughout.
  const sprung = runTicks(400, 50, (tick) => tick >= 1100);
  assert.equal(sprung.result, 1100);
  assert.ok(sprung.calls.every((tick) => tick % 50 === 0));
});

test('a kit that fits only at isolated sizes is found when a rung lands on one', () => {
  // Double-cone latches for C0 + T1 + P1m + O0m fit at 288 mm and not at 300.
  assert.equal(runTicks(352, 1, (tick) => tick === 2880).result, 2880);
  // Between the rungs it is missed: the search reports no size.
  assert.equal(runTicks(352, 1, (tick) => tick === 2700).result, null);
});
