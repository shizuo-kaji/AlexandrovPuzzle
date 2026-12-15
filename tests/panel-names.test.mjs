import assert from 'node:assert/strict';
import test from 'node:test';
import { ALL_PATTERNS, getPattern, partitionCross } from '../web/geometry.js';
import { selectedNet } from '../web/net.js';
import { resolvePrintDesign } from '../web/export-design.js';
import { buildKitParts } from '../web/kits.js';
import { arrangementCode, isPanelName, panelNaming, parsePanelName } from '../web/panel-names.js';
import { objectName, partLabel } from '../web/reprint-plan.js';

const every = (ids) => Object.fromEntries(ids.map((id) => [id, getPattern(id).creases.map((c) => c.id)]));
const cellsOf = (ids) => partitionCross(selectedNet(ids, every(ids)).net.creases);
const centroid = (loop) => {
  let a = 0, x = 0, y = 0;
  loop.forEach(([u, v], i) => {
    const [s, t] = loop[(i + 1) % loop.length], w = u * t - s * v;
    a += w; x += (u + s) * w; y += (v + t) * w;
  });
  return [x / (3 * a), y / (3 * a)];
};

test('a panel keeps its name however the partition lists it', () => {
  const cells = cellsOf(['C0', 'P1m', 'O0']);
  const { code, names } = panelNaming(cells);
  assert.match(code, /^[A-HJ-NP-Z]{3}$/);
  // Reversed list, each ring started elsewhere, turned the other way, with
  // a point added in the middle of a side.
  const shuffled = [...cells].reverse().map((ring, k) => {
    const turned = k % 2 ? [...ring].reverse() : ring;
    const start = [...turned.slice(1), turned[0]];
    const [p, q] = start;
    return [p, [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2], ...start.slice(1)];
  });
  const again = panelNaming(shuffled);
  assert.equal(again.code, code);
  assert.deepEqual([...again.names].reverse(), names);
});

test('panels are numbered along the rows of the net from the top, left to right', () => {
  for (const ids of [['C0'], ['C0', 'T1', 'P1m', 'O0m']]) {
    const cells = cellsOf(ids), { numbers } = panelNaming(cells);
    const byNumber = cells.map((ring, i) => [numbers[i], centroid(ring)]).sort((a, b) => a[0] - b[0]);
    assert.deepEqual(byNumber.map(([n]) => n), cells.map((_, i) => i + 1));
    for (let k = 1; k < byNumber.length; k++) {
      const [[, [x0, y0]], [, [x1, y1]]] = [byNumber[k - 1], byNumber[k]];
      const [r0, r1] = [Math.floor(y0 + 1e-9), Math.floor(y1 + 1e-9)];
      assert.ok(r0 < r1 || (r0 === r1 && x0 <= x1), `panel ${k} before ${k + 1}`);
    }
  }
  // The cube: one square at the top, three across, then two below.
  const cube = cellsOf(['C0']), { numbers } = panelNaming(cube);
  const rowOf = cube.map((ring) => Math.floor(centroid(ring)[1]));
  assert.deepEqual(cube.map((_, i) => rowOf[numbers.indexOf(i + 1)]), [0, 1, 1, 1, 2, 3]);
});

test('different nets get different codes', () => {
  const nets = [...ALL_PATTERNS.map((p) => [p.id]),
    ['C0', 'P1m', 'O0'], ['C0', 'T1', 'P1m', 'O0m'], ['C0', 'T0', 'Q0', 'P0', 'O0'], ['C0', 'T0', 'Q0', 'P1', 'O1'], ['C0', 'Q0', 'P1', 'O1']];
  const codes = nets.map((ids) => arrangementCode(cellsOf(ids)));
  assert.equal(new Set(codes).size, nets.length, codes.join(' '));
  // Leaving out a crease changes the panels, and so the code.
  const cube = getPattern('C0');
  const fewer = partitionCross(cube.creases.slice(1));
  assert.notEqual(arrangementCode(fewer), arrangementCode(cellsOf(['C0'])));
});

test('typed names resolve to the parts of a kit', () => {
  assert.deepEqual(parsePanelName('qbp12'), { code: 'QBP', number: 12 });
  assert.deepEqual(parsePanelName('P12'), { code: null, number: 12 });
  assert.deepEqual(parsePanelName('12'), { code: null, number: 12 });
  assert.deepEqual(parsePanelName('panel-12'), { code: null, number: 12 });
  assert.equal(parsePanelName('O0m'), null);
  assert.ok(isPanelName('QBP12') && !isPanelName('QB12') && !isPanelName('QIP12'));
  const names = ['QBP1', 'QBP12', 'link-3', 'pins'];
  assert.equal(objectName('qbp12', names), 'QBP12');
  assert.equal(objectName('12', names), 'QBP12');
  assert.equal(objectName('P12', names), 'QBP12');
  assert.equal(objectName('L3', names), 'link-3');
  assert.throws(() => objectName('XCT12', names), /not of this kit: its panels are QBP1/);
  // Kits written before these names.
  assert.equal(objectName('P14', ['panel-14']), 'panel-14');
  assert.equal(partLabel('QBP12'), 'QBP12');
  assert.equal(partLabel('panel-14'), 'P14');
});

test('every kit gives the same panel the same name', async () => {
  const ids = ['C0'];
  const base = { format: 'kit', target: 'C0', patterns: ids, selections: every(ids), edgeMm: 60, lang: 'en', paper: 'A4', fileType: '3mf' };
  const kits = [['tape'], ['magnet'], ['snap'], ['hinge', 'cone'], ['hinge', 'filament'], ['hinge', 'sprung']];
  const named = [];
  for (const [method, style] of kits) {
    const { net, options } = resolvePrintDesign({ ...base, method, ...(style ? { hingeSettings: { style } } : {}) });
    const { panelSplits, details } = await buildKitParts(method, net, options, false);
    const [split] = Object.values(panelSplits);
    assert.ok(split, `${style ?? method} names its panels`);
    assert.equal(details.panelCode, arrangementCode(cellsOf(ids)));
    named.push([style ?? method, [...split.names].sort()]);
  }
  for (const [kind, names] of named) assert.deepEqual(names, named[0][1], kind);
});
