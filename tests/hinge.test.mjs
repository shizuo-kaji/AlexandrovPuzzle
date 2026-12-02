import assert from 'node:assert/strict';
import test from 'node:test';
import { getPattern, partitionCross, PATTERNS } from '../web/geometry.js';
import { combinedNet } from '../web/net.js';
import { inset, simplified } from '../web/fabrication.js';
import { add, dot, next, norm, scale, sub, unit } from '../web/geometry/polygons.js';
import { createHingeCoupon, createHingeKit } from '../web/hinge-kit.js';
import { normalizeHingeSettings } from '../web/hinge-settings.js';
import { inspectSTL } from './mesh-helpers.mjs';

async function checkPanels(kit, count) {
  const { shells } = await inspectSTL(kit.panels, { spherical: false });
  assert.equal(shells.length, count, 'Each panel must be one independent shell');
  for (const { faces } of shells) {
    // Two faces per edge still allow a pinched vertex. Around each vertex,
    // the opposite edges of its incident triangles must form a single cycle.
    const links = new Map();
    for (const face of faces) {
      const keys = face.map((point) => point.join(','));
      for (let i = 0; i < 3; i++) {
        if (!links.has(keys[i])) links.set(keys[i], new Map());
        links.get(keys[i]).set(keys[(i + 1) % 3], keys[(i + 2) % 3]);
      }
    }
    for (const link of links.values()) {
      const first = link.keys().next().value;
      let current = first;
      const visited = new Set();
      while (!visited.has(current)) {
        visited.add(current);
        current = link.get(current);
      }
      assert.equal(current, first, 'Open fan around a vertex');
      assert.equal(visited.size, link.size, 'Pinched vertex');
    }
  }
  return shells;
}

// Intersect an axis-aligned line with the triangles in the printed file.
function crossings(faces, axis, point) {
  const i = (axis + 1) % 3, j = (axis + 2) % 3;
  const hits = [];
  for (const [a, b, c] of faces) {
    const bi = b[i] - a[i], bj = b[j] - a[j], ci = c[i] - a[i], cj = c[j] - a[j];
    const det = bi * cj - bj * ci;
    if (Math.abs(det) < 1e-10) continue;
    const di = point[i] - a[i], dj = point[j] - a[j];
    const u = (di * cj - dj * ci) / det, v = (bi * dj - bj * di) / det;
    if (u >= 0 && v >= 0 && u + v <= 1) hits.push(a[axis] + u * (b[axis] - a[axis]) + v * (c[axis] - a[axis]));
  }
  return hits.sort((a, b) => a - b).filter((v, i, all) => !i || v - all[i - 1] > 1e-5);
}

async function checkSample(options, axisZ) {
  const { radialClearance, bottomRelief } = normalizeHingeSettings(options.hingeSettings);
  const shells = await checkPanels(createHingeCoupon(options), 3);
  for (const xAxis of [20, 36]) {
    // Measure through the shank inside each knuckle, just off the facet vertices.
    const walls = shells.map(({ faces }) =>
      crossings(faces, 0, [xAxis, 9.13, axisZ + 0.001]).filter((x) => Math.abs(x - xAxis) < 1.6),
    ).filter((hits) => hits.length).sort((a, b) => a[0] - b[0]);
    const [bore, pin] = walls;
    assert.equal(bore.length, 2);
    assert.equal(pin.length, 2);
    assert.ok(Math.abs((pin[1] - pin[0]) - 2.0) < 0.03, 'Pin diameter');
    assert.ok(Math.abs((pin[0] - bore[0]) - radialClearance) < 0.03, 'Left radial clearance');
    assert.ok(Math.abs((bore[1] - pin[1]) - radialClearance) < 0.03, 'Right radial clearance');
    const vertical = shells.flatMap(({ faces }) => crossings(faces, 2, [xAxis + 0.01, 9.13, 0]))
      .sort((a, b) => a - b);
    assert.equal(vertical.length, 6);
    const [, floor, pinBottom] = vertical;
    assert.ok(Math.abs(floor - (axisZ - 1 - radialClearance - bottomRelief)) < 0.005, 'Bearing floor');
    assert.ok(Math.abs(pinBottom - (axisZ - Math.sqrt(3) / 2)) < 0.001, 'Flat bridge underside');
    assert.ok(Math.abs(pinBottom - floor - (1 + radialClearance + bottomRelief - Math.sqrt(3) / 2)) < 0.005);
  }
}

test('both hinge sizes keep radial clearance at each production shaft height', async () => {
  await checkSample({}, 2.2);
  await checkSample({ completeTargets: ['O1', 'Q0'].map(getPattern) }, 4.8);
  await checkSample({ hingeSettings: { radialClearance: 0.20, bottomRelief: 0 } }, 2.2);
  await checkSample({ hingeSettings: { radialClearance: 0.55, bottomRelief: 0.20 } }, 2.2);
});

test('hinged cube, initial overlay, and partial fold keep their panels separate', async () => {
  const cube = getPattern('C0');
  await checkPanels(createHingeKit(cube, { edgeMm: 60 }), 6);
  const oct = getPattern('O1');
  const net = combinedNet(oct, new Set(oct.creases.map((c) => c.id)), [getPattern('Q0')]);
  await checkPanels(createHingeKit(net, { edgeMm: 60, completeTargets: [oct, getPattern('Q0')] }), 16);
  await checkPanels(createHingeKit(cube, { selected: ['F1'], edgeMm: 40 }), 2);
  await checkPanels(createHingeKit(cube, { selected: [], edgeMm: 40 }), 1);
});

test('opposing O1 hinges clear each other when the Q0 top flap folds flat', async () => {
  const [oct, quad] = ['O1', 'Q0'].map(getPattern);
  const net = combinedNet(oct, new Set(oct.creases.map((c) => c.id)), [quad]);
  const kit = createHingeKit(net, { edgeMm: 60, completeTargets: [oct, quad] });
  const { shells, bounds } = await inspectSTL(kit.panels, { spherical: false });
  const axisZ = bounds[2][1] - 2.85; // roof height above the shaft center
  const intervals = (y, z) => shells.flatMap(({ faces }) => {
    const hits = crossings(faces, 0, [0, y, z]);
    assert.equal(hits.length % 2, 0);
    return hits.filter((_, i) => !(i % 2)).map((lo, i) => [lo, hits[2 * i + 1]]);
  });
  // Q0 closes this flap by 180° about y = 60. The centers of its O1
  // fittings used to land atop the fittings in the square immediately below.
  let upperCount = 0, lowerCount = 0;
  for (let y = 15.13; y < 45; y += 0.5) {
    const upper = intervals(y, axisZ + 0.07), lower = intervals(120 - y, axisZ - 0.07);
    for (const [a, b] of upper) {
      for (const [c, d] of lower) {
        const overlap = Math.min(b, d, 110) - Math.max(a, c, 70);
        assert.ok(overlap <= 1e-5, 'Opposing hinge barrels overlap by ' + overlap + ' mm at y=' + y);
      }
    }
    upperCount += upper.filter(([a, b]) => b > 70 && a < 110).length;
    lowerCount += lower.filter(([a, b]) => b > 70 && a < 110).length;
  }
  assert.ok(upperCount > 0 && lowerCount > 0, 'Scan must cross hinges on both layers');
});

test('hinges reject a layout too small to capture the pins', () => {
  const net = { id: 'all', creases: PATTERNS.flatMap((p) => p.creases.map((c) => ({ ...c, id: p.id + c.id }))) };
  assert.throws(() => createHingeKit(net, { edgeMm: 20 }), RangeError);
});

test('short knuckles preserve all 17 joints of the 40 mm O1 and Q0 sheet', async () => {
  const [oct, flat] = ['O1', 'Q0'].map(getPattern);
  const sheet = combinedNet(oct, new Set(oct.creases.map((c) => c.id)), [flat]);
  const kit = createHingeKit(sheet, { edgeMm: 40, completeTargets: [oct, flat] });
  assert.equal(kit.hingeCount, 17);
  await checkPanels(kit, 16);
});

test('Q0 and O0 clear the approach to the doubled sheet before the final fold', () => {
  const targets = ['Q0', 'O0'].map(getPattern);
  const net = combinedNet(targets[0], new Set(targets[0].creases.map((c) => c.id)), targets.slice(1));
  // At 30.4 mm the endpoint-only planner accepted a layout whose barrel
  // roofs penetrated each other from 86% to 93% of the fold into Q0.
  assert.throws(() => createHingeKit(net, { edgeMm: 30.4, completeTargets: targets }), RangeError);
  assert.equal(createHingeKit(net, { edgeMm: 31, completeTargets: targets }).hingeCount, 17);
});

test('at 150 mm the five-target sheet keeps all 37 panels and 50 captive hinges', async () => {
  const targets = ['C0', 'T0', 'Q0', 'P1', 'O1'].map(getPattern);
  const [cube, ...overlays] = targets;
  const net = combinedNet(cube, new Set(cube.creases.map((c) => c.id)), overlays);
  const kit = createHingeKit(net, { edgeMm: 150, completeTargets: targets });
  assert.equal(kit.hingeCount, 50);
  await checkPanels(kit, 37);
});

test('all 15 acute panel tips on the minimum five-shape sheet have a printable 0.8 mm end face', async () => {
  const targets = ['C0', 'T0', 'Q0', 'P0', 'O0'].map(getPattern);
  const net = combinedNet(targets[0], new Set(targets[0].creases.map((c) => c.id)), targets.slice(1));
  const kit = createHingeKit(net, { edgeMm: 72.1, completeTargets: targets });
  const { shells } = await inspectSTL(kit.panels, { spherical: false });
  const key = (p, q) => [p, q].map((v) => v.slice(0, 2).map(Math.fround).join(',')).sort().join('|');
  const outlineEdges = new Set();
  for (const { faces } of shells) {
    for (const face of faces) {
      const floor = face.filter((p) => p[2] === 0);
      if (floor.length === 2) outlineEdges.add(key(...floor));
    }
  }
  let tips = 0;
  for (const cell of partitionCross(net.creases)) {
    const ring = inset(simplified(cell.map((p) => scale(p, 72.1))), 3.1);
    for (const [i, p] of ring.entries()) {
      const back = unit(sub(ring[(i + ring.length - 1) % ring.length], p));
      const ahead = unit(sub(next(ring, i), p));
      if (dot(back, ahead) <= Math.cos(Math.PI / 6)) continue;
      const length = 0.8 / norm(sub(back, ahead));
      assert.ok(outlineEdges.has(key(add(p, scale(back, length)), add(p, scale(ahead, length)))));
      tips++;
    }
  }
  assert.equal(tips, 15);
});
