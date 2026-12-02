import assert from 'node:assert/strict';
import test from 'node:test';
import { edgeLength } from '../web/dimensions.js';
import { exportDesign } from '../web/export-design.js';
import { getPattern } from '../web/geometry.js';
import { unpack } from './archive-helpers.mjs';

test('fabrication accepts fractional lengths through 300 mm and rejects out-of-range sizes', () => {
  for (const value of [20, 60, 142.3, 299.9, '300']) assert.equal(edgeLength(value), Number(value));
  for (const value of [19.9, 300.1, Infinity, NaN, '']) assert.throws(() => edgeLength(value), RangeError);
});

test('all four kit ZIPs retain the chosen 300 mm edge and include a full-size template', async () => {
  const cube = getPattern('C0');
  const request = {
    format: 'kit', target: cube.id, patterns: [cube.id],
    selections: { C0: cube.creases.map((c) => c.id) }, edgeMm: 300, paper: 'A4', lang: 'en',
  };
  for (const method of ['tape', 'magnet', 'snap', 'hinge']) {
    const { blob, filename } = await exportDesign({ ...request, method });
    assert.ok(filename.endsWith('-300mm.zip'));
    const files = await unpack(blob);
    const template = new TextDecoder().decode(files['template.pdf']);
    assert.ok(template.includes('(300 mm)'));
    assert.ok(Number(/\/Count (\d+)/.exec(template)[1]) > 1);
    const panelName = Object.keys(files).find((name) => name.startsWith('panels') && name.endsWith('.stl'));
    const bytes = files[panelName];
    const data = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    let minY = Infinity, maxY = -Infinity;
    for (let face = 84; face < bytes.byteLength; face += 50) {
      for (const offset of [16, 28, 40]) {
        const y = data.getFloat32(face + offset, true);
        minY = Math.min(minY, y);
        maxY = Math.max(maxY, y);
      }
    }
    assert.ok(maxY - minY > 1190 && maxY - minY < 1200, method + ' panel span at 300 mm');
  }
});
