import assert from 'node:assert/strict';
import test from 'node:test';
import { getPattern } from '../web/geometry.js';
import { normalizeHingeSettings, DEFAULT_HINGE_SETTINGS } from '../web/hinge-settings.js';
import { createHingeCoupon, createHingeKit } from '../web/hinge-kit.js';
import { searchHingeDesign, searchMinimumHingeEdge } from '../web/optimize-client.js';
import { exportDesign, resolvePrintDesign } from '../web/export-design.js';
import { create3MF } from '../web/three-mf.js';
import { buildPrintPreviewMesh } from '../web/print-preview.js';
import { unpack } from './archive-helpers.mjs';

test('legacy settings use the original dimensions and invalid entries cannot reach fabrication', () => {
  assert.deepEqual(normalizeHingeSettings(), DEFAULT_HINGE_SETTINGS);
  assert.deepEqual(normalizeHingeSettings({ axialGap: '0.65' }), { ...DEFAULT_HINGE_SETTINGS, axialGap: 0.65 });
  for (const bad of [null, '', true, 0.1, 0.9, 0.623, NaN, Infinity]) {
    assert.throws(() => createHingeCoupon({ hingeSettings: { radialClearance: bad } }), RangeError);
  }
  // At a 5.6 mm panel gap the low-axis barrel hits the adjacent T0 panel
  // during folding. Keep the limit on the geometry as well as the UI.
  assert.throws(() => createHingeKit(getPattern('T0'), { edgeMm: 60, hingeSettings: { panelGap: 5.6 } }), RangeError);
});

test('friction hinges reject unsupported fit corrections before producing a sample', () => {
  assert.throws(() => createHingeCoupon({ hingeSettings: { style: 'obsolete' } }), RangeError);
  for (const style of ['cone', 'filament']) {
    const cone = style === 'cone';
    assert.deepEqual(normalizeHingeSettings({ style }), { style, boreOffset: cone ? -0.10 : -0.05 });
    assert.equal(normalizeHingeSettings({ style, boreOffset: -0.05 }).boreOffset, -0.05);
    assert.equal(normalizeHingeSettings({ style, boreOffset: cone ? -0.15 : -0.10 }).style, style);
    for (const boreOffset of [cone ? -0.20 : -0.15, 0.20, 0.025, NaN, null]) {
      assert.throws(() => createHingeCoupon({ hingeSettings: { style, boreOffset } }), RangeError);
    }
  }
});

test('ZIP and 3MF use the requested hinge dimensions on the sample and the complete sheet', async () => {
  const model = getPattern('C0'), edgeMm = 40;
  const hingeSettings = { radialClearance: 0.35, axialGap: 0.65, bottomRelief: 0.1, panelGap: 6.8 };
  const options = { edgeMm, hingeSettings };
  const request = {
    format: 'kit', method: 'hinge', target: model.id,
    patterns: [model.id], selections: { C0: model.creases.map((c) => c.id) }, ...options,
  };
  const files = await unpack((await exportDesign(request)).blob);
  for (const [name, stl, couponOnly] of [
    ['panels-hinged.stl', createHingeKit(model, options).panels, false],
    ['sample-hinge.stl', createHingeCoupon(options).panels, true],
  ]) {
    assert.deepEqual(files[name], new Uint8Array(await stl.arrayBuffer()));
    const expected = await unpack(await create3MF({ [name]: stl }));
    const actual = await unpack((await exportDesign({ ...request, fileType: '3mf', couponOnly })).blob);
    assert.deepEqual(actual['3D/3dmodel.model'], expected['3D/3dmodel.model']);
  }
  for (const lang of ['en', 'ja']) {
    const guide = new TextDecoder().decode(files['BUILD-' + lang + '.txt']);
    for (const mm of Object.values(hingeSettings)) assert.ok(guide.includes(mm + ' mm'));
  }
});

test('optimization and the selected net use the same custom minimum and reject the preceding tick', async () => {
  const hingeSettings = { panelGap: 7.2, axialGap: 0.8 };
  const { edgeMm, patterns } = await searchHingeDesign(['Q', 'O'], { hingeSettings });
  const selections = Object.fromEntries(patterns.map((id) => [id, getPattern(id).creases.map((c) => c.id)]));
  assert.equal(edgeMm, 35);
  assert.equal(await searchMinimumHingeEdge({ patterns, selections, hingeSettings }), edgeMm);
  assert.equal(await searchMinimumHingeEdge({ patterns, selections }), 31);
  const request = { format: 'kit', method: 'hinge', fileType: '3mf', target: patterns[0], patterns, selections, hingeSettings };
  assert.equal((await exportDesign({ ...request, edgeMm })).blob.type, 'model/3mf');
  await assert.rejects(exportDesign({ ...request, edgeMm: edgeMm - 0.1 }), RangeError);
});

test('each friction design uses its own minimum and bed layout for the O1 + Q0 overlay', async () => {
  const patterns = ['O1', 'Q0'];
  const selections = Object.fromEntries(patterns.map((id) => [id, getPattern(id).creases.map((c) => c.id)]));
  for (const style of ['cone', 'filament']) {
    const hingeSettings = { style };
    const edgeMm = await searchMinimumHingeEdge({ patterns, selections, hingeSettings });
    assert.ok(edgeMm >= 20 && edgeMm <= 60);
    if (style === 'filament') assert.ok(edgeMm < 39.8, 'Straight pins fit below the captive-hinge minimum');
    const request = { format: 'kit', method: 'hinge', target: 'O1', patterns, selections, hingeSettings, edgeMm };
    const { net, options } = resolvePrintDesign(request);
    const kit = createHingeKit(net, { ...options, measureSize: true });
    assert.equal(kit.panelCount, 16);
    assert.equal(kit.hingeCount, 17);
    const bed = await buildPrintPreviewMesh(request);
    for (let i = 0; i < 3; i++) assert.ok(Math.abs(bed.dimensions[i] - kit.sizeMm[i]) < 1e-6);
    if (edgeMm > 20) assert.throws(() => createHingeKit(net, { ...options, edgeMm: edgeMm - 0.1 }), RangeError);
  }
});
