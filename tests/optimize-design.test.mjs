import assert from 'node:assert/strict';
import test from 'node:test';
import { ALL_PATTERNS, getPattern } from '../web/geometry.js';
import { createHingeKit, hingeSizeBounds } from '../web/hinge-kit.js';
import { findBestHingeDesign, hingeDesignSearch } from '../web/optimize-design.js';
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
