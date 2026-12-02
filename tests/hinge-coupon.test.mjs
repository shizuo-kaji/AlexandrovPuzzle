import test from 'node:test';
import assert from 'node:assert/strict';
import { getPattern } from '../web/geometry.js';
import { createHingeCoupon } from '../web/hinge-kit.js';
import { DEFAULT_HINGE_SETTINGS } from '../web/hinge-settings.js';
import { exportDesign } from '../web/export-design.js';
import { unpack } from './archive-helpers.mjs';
import { inspectSTL } from './mesh-helpers.mjs';

const close = (a, b) => Math.abs(a - b) < 1e-4;

async function checkKnuckleLengths(hingeSettings) {
  const { panels, hingeCount } = createHingeCoupon({ hingeSettings });
  const { shells, bounds } = await inspectSTL(panels, { spherical: false });
  assert.equal(hingeCount, 2);
  assert.equal(shells.length, 3);
  assert.ok(bounds[0][1] - bounds[0][0] <= 43);
  assert.ok(bounds[1][1] - bounds[1][0] <= 20);
  const roofZ = bounds[2][1];
  const handlePoints = shells.map(({ faces }) => faces.flat())
    .sort((a, b) => Math.min(...a.map((p) => p[0])) - Math.min(...b.map((p) => p[0])));
  const roofs = handlePoints.map((points) => points.filter((p) => p[2] === roofZ));

  for (const [xAxis, cheek, sleeve, pinPanel, sleevePanel] of [
    [20, 2.4, 2.4, 0, 1],
    [36, 1.2, 1.6, 1, 2],
  ]) {
    const planes = roofs.map((points) => [...new Set(points.filter((p) => Math.abs(p[0] - xAxis) < 1)
      .map((p) => p[1]))].sort((a, b) => a - b));
    // Only one outer tab is connected to each side of the center handle.
    assert.equal(planes[pinPanel].length, 4);
    assert.equal(planes[sleevePanel].length, 2);
    assert.equal(planes.find((_, i) => i !== pinPanel && i !== sleevePanel).length, 0);
    const ends = planes.flat().sort((a, b) => a - b);
    const spans = ends.slice(1).map((y, i) => y - ends[i]);
    for (const [i, expected] of [cheek, hingeSettings.axialGap, sleeve, hingeSettings.axialGap, cheek].entries()) {
      assert.ok(close(spans[i], expected), 'Knuckle length or running clearance');
    }
    for (const x of [xAxis - hingeSettings.panelGap / 2, xAxis + hingeSettings.panelGap / 2]) {
      assert.ok(handlePoints.flat().some((p) => p[2] === 0 && close(p[0], x)), 'Panel inset');
    }
  }
}

test('the fit sample has independently hinged tabs of both sizes at the permitted panel and axial gaps', async () => {
  await checkKnuckleLengths(DEFAULT_HINGE_SETTINGS);
  for (const panelGap of [6.0, 7.2]) {
    for (const axialGap of [0.25, 0.8]) await checkKnuckleLengths({ panelGap, axialGap });
  }
});

function design(patterns, edgeMm, edits = {}) {
  const selections = Object.fromEntries(patterns.map((id) => [id, getPattern(id).creases.map((c) => c.id)]));
  return { format: 'kit', method: 'hinge', target: patterns[0], patterns, edgeMm, lang: 'en',
    paper: 'A4', selections: { ...selections, ...edits } };
}

async function meshHeight(bytes) {
  const { bounds } = await inspectSTL(new Blob([bytes], { type: 'model/stl' }), { spherical: false });
  return bounds[2][1];
}

test('the exported sample and sheet use the same height for complete and edited target sets', async () => {
  for (const [request, expectedHeight] of [
    [design(['C0'], 40), 5.05],
    [design(['O1', 'Q0'], 60), 7.65],
    [design(['O1', 'Q0'], 60, { Q0: ['F1'] }), 5.05],
  ]) {
    const files = await unpack((await exportDesign(request)).blob);
    const sampleHeight = await meshHeight(files['sample-hinge.stl']);
    assert.ok(close(sampleHeight, expectedHeight));
    assert.equal(sampleHeight, await meshHeight(files['panels-hinged.stl']));
  }
});

test('the raised fit sample exports even when the selected full sheet is too small', async () => {
  const request = design(['O1', 'Q0'], 20);
  await assert.rejects(exportDesign(request), RangeError);
  const files = await unpack((await exportDesign({ ...request, couponOnly: true })).blob);
  assert.ok(close(await meshHeight(files['sample-hinge.stl']), 7.65));
});
