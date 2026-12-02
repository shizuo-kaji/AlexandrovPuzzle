import test from 'node:test';
import assert from 'node:assert/strict';
import { squareBedPlacement } from '../web/print-bed.js';

const radians = (degrees) => degrees * Math.PI / 180;
function rotated(points, angle) {
  const cos = Math.cos(angle), sin = Math.sin(angle);
  return points.map(([x, y]) => [cos * x - sin * y, sin * x + cos * y]);
}
function projectedSide(points, angle) {
  const p = rotated(points, angle);
  const span = (i) => Math.max(...p.map((v) => v[i])) - Math.min(...p.map((v) => v[i]));
  return Math.max(span(0), span(1));
}

test('a slender rectangle fits best between hull-edge alignments, at equal spans', () => {
  const points = rotated([[0,0], [100,0], [100,20], [0,20]], radians(17));
  const box = squareBedPlacement(points);
  assert.ok(Math.abs(box.angle - radians(28)) < 1e-12);
  assert.ok(Math.abs(box.width - 120 / Math.sqrt(2)) < 1e-9);
  assert.ok(Math.abs(box.depth - box.width) < 1e-9);
});

test('a wide rectangle fits best on a hull edge, including translated or repeated vertices', () => {
  const p = rotated([[0,0], [100,0], [100,80], [0,80], [0,0], [45,30]], radians(-11));
  const points = p.map(([x,y]) => [x - 400, y + 30, 6]);
  const box = squareBedPlacement(points);
  assert.ok(Math.abs(box.angle - radians(11)) < 1e-12);
  assert.ok(Math.abs(box.width - 100) < 1e-9);
  assert.ok(Math.abs(box.depth - 80) < 1e-9);
});

test('the continuous optimum of an asymmetric hull matches and bounds an independent angular sweep', () => {
  const points = [[-10, 9], [13, -22], [33, -16], [77, 35], [64, 52], [19, 66], [-15, 40]];
  const box = squareBedPlacement(points);
  const best = Math.max(box.width, box.depth);
  let gridBest = Infinity;
  for (let i = 0; i < 18000; i++) gridBest = Math.min(gridBest, projectedSide(points, radians(i / 200)));
  assert.ok(best <= gridBest + 1e-9 && gridBest - best < 0.005);
  assert.ok(Math.abs(projectedSide(points, box.angle) - best) < 1e-9);
});
