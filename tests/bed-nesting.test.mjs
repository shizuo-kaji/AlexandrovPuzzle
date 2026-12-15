import test from 'node:test';
import assert from 'node:assert/strict';
import { nestInSquare, nestOnBed } from '../web/bed-nesting.js';
import { bedPoint, packPanelHulls } from '../web/panel-packing.js';
import { squareBedPlacement } from '../web/print-bed.js';
import { polygonGap, smallestGap } from './polygon-gap.mjs';

const triangle = (a, b) => [[0, 0], [a, 0], [0, b]];
const square = (a) => [[0, 0], [a, 0], [a, a], [0, a]];
const side = (hulls, poses) => {
  const sheet = squareBedPlacement(hulls.flatMap((hull, i) => hull.map((p) => bedPoint(poses[i], p))));
  return Math.max(sheet.width, sheet.depth);
};

test('nested panels keep the pitch apart, inside the rim and off the keep-out box', () => {
  const hulls = [
    ...Array.from({ length: 6 }, () => triangle(70, 35)), ...Array.from({ length: 4 }, () => triangle(50, 50)),
    square(50), square(40), [[0, 0], [60, 0], [45, 30], [15, 30]],
  ];
  const wipe = [[150, 232], [219, 256]];
  const nest = nestOnBed(hulls, { width: 256, rim: 6, pitch: 6, keepOut: [wipe], trials: 5 });
  assert.ok(nest);
  const placed = hulls.map((hull, i) => hull.map((p) => bedPoint(nest.poses[i], p)));
  assert.ok(smallestGap(placed) >= 6 - 1e-6, `gap ${smallestGap(placed)}`);
  for (const p of placed.flat()) for (const v of p) assert.ok(v >= 6 - 1e-6 && v <= 250 + 1e-6, `${p} inside the rim`);
  const box = [[150, 232], [219, 232], [219, 256], [150, 256]];
  for (const polygon of placed) assert.ok(polygonGap(polygon, box) >= 0, 'off the keep-out box');
  // A fixed seed: the same layout every time.
  assert.deepEqual(nestOnBed(hulls, { width: 256, rim: 6, pitch: 6, keepOut: [wipe], trials: 5 }).poses, nest.poses);
});

test('triangles nest point to base in a smaller square than the skyline gives', () => {
  const hulls = [
    ...Array.from({ length: 6 }, () => triangle(70, 35)), ...Array.from({ length: 4 }, () => triangle(50, 50)),
    [[0, 0], [60, 0], [30, 52]], [[0, 0], [60, 0], [30, 52]],
  ];
  const skyline = side(hulls, packPanelHulls(hulls, 6));
  const nested = nestInSquare(hulls, 6, skyline, { step: 4, trials: 1 });
  assert.ok(nested, 'some smaller square');
  const placed = hulls.map((hull, i) => hull.map((p) => bedPoint(nested.poses[i], p)));
  assert.ok(smallestGap(placed) >= 6 - 1e-6);
  assert.ok(side(hulls, nested.poses) < skyline - 10, `nested ${side(hulls, nested.poses).toFixed(1)} mm, skyline ${skyline.toFixed(1)} mm`);
  // Nothing fits in less than the panels' total area.
  assert.equal(nestOnBed(hulls, { width: 120, pitch: 6, trials: 3 }), null);
});
