import assert from 'node:assert/strict';
import test from 'node:test';
import { exportDesign } from '../web/export-design.js';
import { getPattern, OUTLINE } from '../web/geometry.js';
import { createNetPDF } from '../web/net-pdf.js';

const mm = 25.4 / 72;
const close = (a, b) => Math.abs(a - b) < 0.001;
const patterns = ['C0', 'Q0'];
const selections = { C0: getPattern('C0').creases.map((c) => c.id), Q0: ['F1'] };

test('small sheets stay on one page and tiling starts at the printable width or height', async () => {
  const model = getPattern('C0');
  for (const [paper, fits, exceeds] of [['A4', 63.66, 63.67], ['Letter', 60.34, 60.36]]) {
    const one = await createNetPDF(model, { paper, edgeMm: fits }).text();
    assert.match(one, /\/Count 1\b/);
    assert.ok(!one.includes(' re W n'));
    const tiled = await createNetPDF(model, { paper, edgeMm: exceeds }).text();
    assert.ok(tiled.includes(' re W n'));
    assert.ok(Number(/\/Count (\d+)/.exec(tiled)[1]) > 1);
  }
  for (const edgeMm of [19.99, 300.01, NaN]) assert.throws(() => createNetPDF(model, { edgeMm }), RangeError);
});

function readTile(page, pageHeight) {
  const body = /q ([-.\d ]+) re W n\n([\s\S]*?)\nQ/.exec(page);
  const [left, bottom, width, height] = body[1].split(' ').map((n) => Number(n) * mm);
  const top = pageHeight - bottom - height;
  const outline = body[2].split('\n').find((line) => line.endsWith(' h S'));
  const points = [...outline.matchAll(/([-\d.]+) ([-\d.]+) [ml]/g)].map((m) => [
    Number(m[1]) * mm, pageHeight - Number(m[2]) * mm,
  ]);
  const xs = points.map((p) => p[0]), ys = points.map((p) => p[1]);
  const ox = Math.min(...xs), oy = Math.min(...ys);
  const registration = [];
  for (const m of page.matchAll(/\[\] 0 d ([-\d.]+) ([-\d.]+) m ([-\d.]+) ([-\d.]+) l S/g)) {
    const [x1, y1, x2, y2] = m.slice(1).map((n) => Number(n) * mm);
    if (!close(y1, y2) || !close(x2 - x1, 3.2)) continue;
    const y = pageHeight - y1;
    if (y > top && y < top + height) registration.push([(x1 + x2) / 2 - ox, y - oy]);
  }
  return {
    label: /BT \/B 12 Tf [^\n]*?\(([A-Z]\d+)\) Tj/.exec(page)[1],
    bounds: [left - ox, top - oy, left + width - ox, top + height - oy],
    points: points.map(([x, y]) => [x - ox, y - oy]),
    margins: [left, top, bottom],
    registration,
  };
}

for (const [paper, pageHeight, lang] of [['A4', 297, 'ja'], ['Letter', 279.4, 'en']]) {
  test(paper + ' poster tiles preserve the outline, overlaps and registration of every assembly key', async () => {
    const edgeMm = 300;
    const { blob } = await exportDesign({
      format: 'pdf', target: patterns[0], patterns, selections, paper, lang, edgeMm,
    });
    const pdf = await blob.text();
    assert.ok(pdf.includes('/PrintScaling /None'));
    const streams = [...pdf.matchAll(/\nstream\n([\s\S]*?)\nendstream/g)]
      .map((m) => m[1]).filter((s) => s.startsWith('BT '));
    const perSheet = streams.length / (1 + patterns.length);
    const tiles = streams.slice(0, perSheet).map((s) => readTile(s, pageHeight));
    assert.ok(tiles.length > 1);
    const labels = tiles.map((tile) => tile.label);
    assert.equal(new Set(labels).size, perSheet);
    for (const [i, page] of streams.entries()) {
      assert.ok(page.includes('(' + (i + 1) + ' / ' + streams.length + ') Tj'));
      const tile = readTile(page, pageHeight);
      assert.deepEqual(tile, tiles[i % perSheet]);
      const group = Math.floor(i / perSheet);
      if (group) {
        assert.ok(page.includes('(' + patterns[group - 1] + ') Tj'));
        assert.equal((page.match(/\[5\.102 3\.26\] 0 d/g) || []).length, selections[patterns[group - 1]].length + 1);
      }
    }
    for (const tile of tiles) {
      assert.ok(tile.margins.every((v) => v >= 8.99));
      assert.equal(tile.points.length, OUTLINE.length);
      tile.points.forEach((p, i) =>
        assert.ok(p.every((v, axis) => close(v, OUTLINE[i][axis] * edgeMm)), 'Scale or orientation changed'),
      );
      const col = tile.label.charCodeAt(0), row = Number(tile.label.slice(1));
      for (const [axis, label] of [[0, String.fromCharCode(col + 1) + row], [1, tile.label[0] + (row + 1)]]) {
        const neighbor = tiles.find((t) => t.label === label);
        if (!neighbor) continue;
        assert.ok(close(tile.bounds[axis + 2] - neighbor.bounds[axis], 10), 'Overlap in mm');
        const shared = tile.registration.filter((p) =>
          neighbor.registration.some((q) => close(p[0], q[0]) && close(p[1], q[1])),
        );
        assert.equal(shared.length, 2, 'Two alignment crosses must coincide');
      }
    }
    // Check the printable cross, including its outermost edges and recesses.
    for (let x = 0; x <= 3 * edgeMm; x += 5) {
      for (let y = 0; y <= 4 * edgeMm; y += 5) {
        if ((x < edgeMm || x > 2 * edgeMm) && (y < edgeMm || y > 2 * edgeMm)) continue;
        assert.ok(tiles.some(({ bounds: [x0, y0, x1, y1] }) => x >= x0 && x <= x1 && y >= y0 && y <= y1));
      }
    }
  });
}
