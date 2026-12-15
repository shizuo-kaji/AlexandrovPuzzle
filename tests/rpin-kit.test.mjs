import assert from 'node:assert/strict';
import test from 'node:test';
import { getPattern } from '../web/geometry.js';
import { exportDesign, resolvePrintDesign } from '../web/export-design.js';
import { buildKitParts } from '../web/kits.js';
import { placedMeshes } from '../web/three-mf.js';
import { buildAssembledKitParts } from '../web/assembled-kit.js';
import { HINGE_STYLES, STUDIO_HINGE_SETTINGS, hingeSettingFields, normalizeHingeSettings } from '../web/hinge-settings.js';
import { strings } from '../web/strings.js';
import { hingeDesignSearch, minimumHingeEdgeSearch } from '../web/optimize-design.js';
import { buildPrintPreviewMesh } from '../web/print-preview.js';
import { instructionsText } from '../web/build-guide.js';
import { unpack } from './archive-helpers.mjs';

const ids4 = ['C0', 'T1', 'P1m', 'O0m'];
const every = (list) => Object.fromEntries(list.map((id) => [id, getPattern(id).creases.map((c) => c.id)]));
const hingeSettings = { style: 'rpin' };
const request = (overrides = {}) => ({
  format: 'kit', method: 'hinge', target: 'C0', patterns: ids4, selections: every(ids4),
  edgeMm: 75, lang: 'ja', paper: 'A4', hingeSettings, ...overrides,
});
const extent = (points, k) => {
  let lo = Infinity, hi = -Infinity;
  for (const p of points) { lo = Math.min(lo, p[k]); hi = Math.max(hi, p[k]); }
  return hi - lo;
};
const run = (search) => {
  let step = search.next();
  while (!step.done) step = search.next();
  return step.value;
};

test('the R-pin kit generalizes across non-Q patterns and rejects flat-folding Q', async () => {
  const minC0 = run(minimumHingeEdgeSearch({ patterns: ['C0'], selections: every(['C0']), hingeSettings }));
  assert.ok(minC0 !== null && minC0 <= 25, `C0 min edge ${minC0}`);

  const minCT = run(minimumHingeEdgeSearch({ patterns: ['C0', 'T1'], selections: every(['C0', 'T1']), hingeSettings }));
  assert.ok(minCT !== null && minCT <= 58, `C0+T1 min edge ${minCT}`);

  const min4 = run(minimumHingeEdgeSearch({ patterns: ids4, selections: every(ids4), hingeSettings }));
  assert.ok(min4 !== null && min4 <= 66, `C0+T1+P1m+O0m min edge ${min4}`);

  // Reject Q shapes
  assert.equal(run(minimumHingeEdgeSearch({ patterns: ['Q0'], selections: every(['Q0']), hingeSettings })), null);
  assert.equal(run(minimumHingeEdgeSearch({ patterns: ['C0', 'Q0'], selections: every(['C0', 'Q0']), hingeSettings })), null);
  const { net: qNet, options: qOpts } = resolvePrintDesign(request({ target: 'Q0', patterns: ['Q0'], selections: every(['Q0']), edgeMm: 60 }));
  await assert.rejects(buildKitParts('hinge', qNet, qOpts), /Q/);

  // 4-shape design search finds a fit within a few seconds
  const best = run(hingeDesignSearch(['C', 'T', 'P', 'O'], hingeSettings));
  assert.ok(best && best.patterns.length === 4 && best.edgeMm <= 75, `Design search found ${best?.patterns?.join('+')} at ${best?.edgeMm}`);
  assert.ok(best.panelCount >= 24 && best.hingeCount >= 28 && best.sizeMm.length === 3);
});

test('the R-pin kit builds 1-piece compact multi-shape and partial-crease kits cleanly', async () => {
  // 2-shape 1-piece plate at 58 mm (compact auto-1-piece threshold)
  const req2 = request({ target: 'C0', patterns: ['C0', 'T1'], selections: every(['C0', 'T1']), edgeMm: 58 });
  const { net, options } = resolvePrintDesign(req2);
  const { parts, panelCounts, panelSplits } = await buildKitParts('hinge', net, options);
  const { files, details } = await buildKitParts('hinge', net, options, false, true);
  const objects = await placedMeshes(parts, panelCounts, panelSplits);
  const names = objects.map((o) => o.name);
  assert.equal(names.filter((n) => /^[A-Z]{3}\d+$/.test(n)).length, 14);
  assert.equal(names.filter((n) => n.startsWith('waist-pin-') || n.startsWith('r-pin-')).length, 0);
  assert.equal(details.seamJointCount, 7);
  const all = objects.flatMap((o) => o.vertices);
  for (const k of [0, 1]) assert.ok(extent(all, k) < 256 - 10, `1-piece span ${extent(all, k).toFixed(1)} mm`);
  assert.equal(all.filter(([x, y]) => x > 152 && x < 217 && y > 234).length, 0, 'clears P2S wipe zone');
  assert.ok(files['hinge-placement.svg'].includes('C0 + T1'));

  for (const id of ['C0', 'T1']) {
    const folded = await buildAssembledKitParts('hinge', resolvePrintDesign(request({ target: id, patterns: ['C0', 'T1'], selections: every(['C0', 'T1']), edgeMm: 58 })));
    const [mesh] = await placedMeshes(folded);
    const size = [0, 1, 2].map((k) => extent(mesh.vertices, k));
    assert.ok(Math.max(...size) < 2.5 * 58, `${id} folds up: ${size.map((e) => e.toFixed(0))}`);
  }

  // Partial crease selection (incomplete target -> internal cone hinges only, 0 R-pins)
  const partialSel = { C0: getPattern('C0').creases.slice(0, 4).map((c) => c.id) };
  const partial = resolvePrintDesign(request({ target: 'C0', patterns: ['C0'], selections: partialSel, edgeMm: 45 }));
  const partialOut = await buildKitParts('hinge', partial.net, partial.options, false, true);
  assert.equal(partialOut.details.rPinCount, undefined);
  const partialMeshes = await placedMeshes(partialOut.parts, partialOut.panelCounts, partialOut.panelSplits);
  assert.equal(partialMeshes.filter((o) => o.name.startsWith('r-pin-')).length, 0);
});

test('the R-pin half-sheet kit lays its 25 named panels and 4 waist pins on one plate at 66 mm, and folds each shape', async () => {
  const { net, options } = resolvePrintDesign(request({ edgeMm: 66 }));
  const { parts, panelCounts, panelSplits } = await buildKitParts('hinge', net, options);
  const { files, details } = await buildKitParts('hinge', net, options, false, true);
  const objects = await placedMeshes(parts, panelCounts, panelSplits);
  const names = objects.map((o) => o.name);
  assert.equal(names.filter((n) => /^[A-Z]{3}\d+$/.test(n)).length, 25);
  assert.equal(names.filter((n) => n.startsWith('waist-pin-')).length, 4);
  assert.equal(names.filter((n) => n.startsWith('r-pin-')).length, 0);
  const all = objects.flatMap((o) => o.vertices);
  for (const k of [0, 1]) assert.ok(extent(all, k) < 256 - 20, `${extent(all, k).toFixed(1)} mm`);
  assert.ok(files['hinge-placement.svg'].includes('UUA'));
  assert.equal(details.panelCount, 25);
  assert.equal(details.waistPinCount, 4);
  assert.equal(details.seamJointCount, 7);
  const text = instructionsText('hinge', 'ja', { ...details, files: Object.keys(files) });
  assert.match(text, /スナップで留める外周の辺の組/);
  assert.match(text, /腰の差し込みピン連結（使用2本＋予備2本）　UUA\d+-UUA\d+/);
  for (const id of ids4) assert.match(text, new RegExp(`^${id}　`, 'm'));
  for (const id of ['C0', 'O0m']) {
    const folded = await buildAssembledKitParts('hinge', resolvePrintDesign(request({ target: id, edgeMm: 66 })));
    const [mesh] = await placedMeshes(folded);
    const size = [0, 1, 2].map((k) => extent(mesh.vertices, k));
    assert.ok(Math.max(...size) < 2 * 66, `${id} folds up: ${size.map((e) => e.toFixed(0))}`);
  }
});

test('the R-pin sample exports as its own named parts', async () => {
  const { blob, filename } = await exportDesign(request({ couponOnly: true }));
  assert.match(filename, /hinge-rpin/);
  const files = await unpack(blob);
  assert.ok(files['sample-hinge.stl'] && files['sample-hinge.3mf']);
  assert.match(new TextDecoder().decode(files['BUILD-ja.txt']), /試験片の中央の窓から腰ピンを差し込んで/);
});

test('the App promotes 66 mm R-pin as default and keeps 2-plate and 75 mm options cleanly', async () => {
  assert.equal(HINGE_STYLES[0], 'rpin');
  assert.deepEqual(STUDIO_HINGE_SETTINGS, {
    style: 'rpin', plateLayout: 'single', coneProfile: 'compact', mouseEars: 'on',
  });
  const fields = hingeSettingFields('rpin');
  assert.deepEqual(fields.plateLayout.options, ['single', 'two-plate']);
  assert.deepEqual(fields.coneProfile.options, ['compact', 'standard']);
  assert.deepEqual(fields.mouseEars.options, ['on', 'off']);
  for (const lang of ['ja', 'en']) {
    assert.ok(strings[lang].hingeStyle_rpin && strings[lang].hingeHint_rpin);
    for (const [key, spec] of Object.entries(fields)) {
      assert.ok(strings[lang][key] && strings[lang][`${key}Hint`], `${lang} ${key}`);
      for (const opt of spec.options) assert.ok(strings[lang][`${key}_${opt}`], `${lang} ${key}_${opt}`);
    }
  }
  assert.deepEqual(normalizeHingeSettings({ style: 'rpin' }), STUDIO_HINGE_SETTINGS);
  assert.throws(() => normalizeHingeSettings({ style: 'rpin', plateLayout: 'invalid' }), RangeError);

  // Compact profile brings C0 + T1 + P1m + O0m minimum down to <= 66 mm
  const compactSettings = { style: 'rpin', plateLayout: 'single', coneProfile: 'compact', mouseEars: 'on' };
  const minCompact = run(minimumHingeEdgeSearch({ patterns: ids4, selections: every(ids4), hingeSettings: compactSettings }));
  assert.ok(minCompact !== null && minCompact <= 66, `compact min ${minCompact}`);

  // Large 75 mm cone profile fits from <= 73 mm
  const largeSettings = { style: 'rpin', plateLayout: 'single', coneProfile: 'standard', mouseEars: 'on' };
  const minLarge = run(minimumHingeEdgeSearch({ patterns: ids4, selections: every(ids4), hingeSettings: largeSettings }));
  assert.ok(minLarge !== null && minLarge <= 73, `large min ${minLarge}`);

  // Compact coupon exports cleanly
  const compactCoupon = await unpack((await exportDesign(request({ couponOnly: true, hingeSettings: compactSettings }))).blob);
  assert.ok(compactCoupon['sample-hinge.3mf'] && compactCoupon['sample-hinge.stl']);

  // Two-plate centered 75 mm exports plate-1.3mf + plate-2.3mf in both 3mf and ZIP modes, and previews side-by-side
  const twoPlateSettings = { style: 'rpin', plateLayout: 'two-plate', coneProfile: 'standard', mouseEars: 'on' };
  const two3mf = await unpack((await exportDesign(request({ fileType: '3mf', hingeSettings: twoPlateSettings }))).blob);
  assert.ok(two3mf['plate-1.3mf'] && two3mf['plate-2.3mf']);
  const twoZip = await unpack((await exportDesign(request({ fileType: 'stl', hingeSettings: twoPlateSettings }))).blob);
  assert.ok(twoZip['plate-1.3mf'] && twoZip['plate-2.3mf'] && twoZip['plate-1.stl'] && twoZip['plate-2.stl']);
  assert.match(new TextDecoder().decode(twoZip['BUILD-ja.txt']), /plate-1/);
  const preview = await buildPrintPreviewMesh(request({ hingeSettings: twoPlateSettings }));
  assert.ok(preview.dimensions[0] > 300, '3D preview shows both centered plates side by side');
});
